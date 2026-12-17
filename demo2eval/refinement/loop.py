"""Coordinate the versioned scene, one job per started round, and checkpoints."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from uuid import uuid4

from demo2eval.adapters.backends import replay_clock, snapshot
from demo2eval.adapters.datasets import read_episode
from demo2eval.domain.contracts import (
    SceneSpec,
    read_contract,
    write_contract,
)
from demo2eval.refinement.candidate import (
    check_collision_roles,
    measured_scene,
    repeated_scene,
    scene_keys,
)
from demo2eval.refinement.config import Case, write_case
from demo2eval.refinement.evaluation import (
    STALL_LIMIT_S,
    STARTUP_LIMIT_S,
    launch_replay,
    measure,
)
from demo2eval.refinement.proposal import NeedsEvidence, _propose
from demo2eval.refinement.responses import provider_limit
from demo2eval.refinement.review import _review
from demo2eval.refinement.selection import (
    _automatic_tool,
    _baseline,
    _save_local_review,
    _score_reference,
    _select,
    applicable_methods,
    compare,
    improves,
    remaining_replays,
    scores,
    stopping,
)
from demo2eval.refinement.session import (
    _cameras,
    _check_recorded_controls,
    _controller_versions,
    _manifest,
    _replay_scene,
    _source_start,
    _verify_resume,
    checkpoint_state,
    clearance_plan,
)
from demo2eval.refinement.tools import case_toolbox, scene_edit_errors
from demo2eval.refinement.verify import recorded_candidates, recording_starts, seed_evidence
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.jobs import Runner
from demo2eval.runtime.layout import atomic_json, saved
from demo2eval.runtime.process import PauseRequested, control_lock
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store
from demo2eval.simulation.audit import require_hard_servo

PROTOCOL = "full-isaac-replay-v1"
JOB = "isaac-refinement-replay"


def _stop(path, state, phase, reason, **details):
    state.update(status=phase, stop=dict(reason=reason, **details))
    checkpoint_state(path, state)
    return state


def _checkpoint(state, runner, until_round):
    return (runner.root / "PAUSE").exists() or (
        until_round is not None and len(state["rounds"]) >= until_round
    )


def _job(runner: Runner, parent: str) -> tuple[dict, bool] | None:
    ledger = runner.root / "ledger.sqlite"
    with Store(ledger) as store:
        row = store.db.execute(
            "SELECT id, started, result FROM runs WHERE parent=? AND capability=?",
            (parent, JOB),
        ).fetchone()
    if row is None:
        return None
    if not row["result"]:
        runner.recover(identities=(row["id"],))
        with Store(ledger) as store:
            row = store.db.execute(
                "SELECT started, result FROM runs WHERE id=?",
                (row["id"],),
            ).fetchone()
        if not row["result"]:
            raise RuntimeError("native job is still owned by another process")
    return json.loads(row["result"]), row["started"] is not None


def _copy_evidence(source, destination, version):
    if not destination.exists():
        staged = destination.with_suffix(destination.suffix + ".staging")
        shutil.copyfile(source, staged)
        if digest(staged) != version:
            raise ValueError(f"source changed while staging evidence: {source}")
        staged.replace(destination)
    if digest(destination) != version:
        raise ValueError(f"staged evidence changed: {destination}")
    return destination


def _save_preparation(state, pending, reason, **details):
    state["rounds"][-1].setdefault("preparation_attempts", []).append(
        dict(
            reason=reason,
            number=pending["number"],
            **details,
            tools=[
                {k: item.get(k) for k in ("id", "status", "reason", "receipt")}
                for item in pending.get("tool_attempts", ())
            ],
        )
    )


def _reject_prepared(root, runner, state, evidence):
    pending = state.get("pending") or {}
    version = pending.get("scene_sha256")
    report = saved(evidence)
    if not isinstance(report, dict) or not state.get("rounds"):
        raise ValueError("a candidate rejection needs measured parent evidence and a JSON object")
    reason = report.get("reason")
    if (
        not version
        or pending.get("job")
        or report.get("candidate_sha256") != version
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError("rejection requires the exact unlaunched candidate and an evidence reason")
    parent = f"{state['id']}:{pending['number']}:%"
    with Store(runner.root / "ledger.sqlite") as store:
        if store.db.execute("SELECT 1 FROM runs WHERE parent LIKE ?", (parent,)).fetchone():
            raise ValueError("resolve the candidate's existing ledger job before rejecting it")
    scene = root / pending["directory"] / "scene.yaml"
    if digest(scene) != version:
        raise ValueError("candidate bytes changed before rejection")
    copy = _copy_evidence(scene, scene.with_name(f"rejected-{version[:12]}.yaml"), version)
    signature = digest(evidence)
    path = _copy_evidence(evidence, copy.with_name(f"{copy.stem}-{signature[:12]}.json"), signature)
    note = dict(
        reason=reason[:1400], receipt=str(path.relative_to(root)), scene=str(copy.relative_to(root))
    )
    if pending.get("fingerprint"):
        state.setdefault("rejected_drafts", {})[pending["fingerprint"]] = note
    if not state.get("best_round"):
        state.setdefault("rejected_dynamics", {})[pending["dynamics_sha256"]] = note
    state["issues"].append(
        dict(round=pending["number"], reason="scene_architect", detail=note["reason"])
    )
    _save_preparation(state, pending, **note)
    state["pending"] = None
    return _stop(
        root / "run.json",
        state,
        "paused",
        "needs_evidence",
        round=len(state["rounds"]),
        detail=note["reason"],
    )


def _resources(root, scene):
    assets = {str(p): digest(p) for p in referenced_files(scene) if p.is_relative_to(root)}
    if not assets:
        return None
    packed = json.dumps(assets, sort_keys=True, separators=(",", ":")).encode()
    version = hashlib.sha256(packed).hexdigest()
    path = root / "resources" / (version + ".json")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".tmp").write_bytes(packed)
        path.with_suffix(".tmp").replace(path)
    return version


def _replay(case, root, runner, state, scene, bundle, source, frozen, versions, controller):
    pending = state["pending"]
    number = pending["number"]
    directory = root / pending["directory"]
    candidate_path = directory / "scene.yaml"
    candidate = measured_scene(candidate_path, pending["scene_sha256"])
    check_collision_roles(candidate, scene)
    require_hard_servo(candidate, source)
    if candidate.robots != scene.robots:
        raise ValueError("the recording's robot binding is immutable")
    parent = f"{state['id']}:{number}:{pending['attempt']}"
    native = _job(runner, parent)
    if native is None:
        count = number - int(bool(state.get("seed_evidence")))
        progress = str(count) if case.max_rounds is None else f"{count}/{case.max_rounds}"
        print(f"{scene.task.name}: launching local replay {progress}", flush=True)
        if any(digest(Path(p)) != h for p, h in versions.items() if p not in controller):
            raise ValueError("frozen inputs changed before replay")
        inputs = [
            versions[str(f)]
            for f in bundle.input_files
            if f.resolve().is_relative_to(case.recording.resolve())
        ]
        recording_key = min(
            inputs, default=hashlib.sha256(str(case.recording.resolve()).encode()).hexdigest()
        )
        admission = runner.root / "refine" / recording_key
        admission.mkdir(parents=True, exist_ok=True)
        with control_lock(admission, persistent=True):
            total = len(recording_starts(root, strict=True))
            if case.recording_max_starts is not None and total >= case.recording_max_starts:
                raise ValueError("the recording's native start budget is already exhausted")
            if total >= 5 and not case.engineering and not state.get("best_round"):
                raise ValueError("first five recording starts are already exhausted")
            prior = (
                recorded_candidates(frozen)
                if total != state["recording_starts"]
                else state["recorded_candidates"]
            )
            repeated = repeated_scene(
                pending,
                prior.values(),
                dynamics=not state.get("best_round") and bool(state["rounds"]),
                diagnostic_until_s=case.diagnostic_until_s,
            )
            if repeated and not state["plan"]["diagnostic"]:
                raise ValueError(f"candidate repeats recording start {repeated['recording_start']}")
            launch_replay(
                case, candidate, directory, root / "backend", bundle, runner, parent, source
            )
        native = _job(runner, parent)
    job, started = native
    if not started:
        pending["attempt"] += 1
        raise RuntimeError(job.get("error") or "native replay did not start")
    return candidate, job


def _record(case, root, state, bundle, candidate, job, source):
    pending = state["pending"]
    status = root / "run.json"
    directory = root / pending["directory"]
    if "task" not in pending:
        pending.update(
            stage="scoring",
            job=job["id"],
            native_state=job["state"],
            native_elapsed_s=job.get("elapsed_s"),
            native_error=job.get("error"),
        )
        checkpoint_state(status, state)
        started = time.monotonic()
        pending.update(measure(case, candidate, directory, job, bundle, source))
        pending["scoring_elapsed_s"] = round(time.monotonic() - started, 3)
        starts = recording_starts(root)
        state["recording_starts"] = len(starts)
        pending["recording_start"] = starts.get(job["id"])
        rows = state["rounds"]
        best = next((r for r in rows if r["number"] == state["best_round"]), None)
        score_reference = _score_reference(rows)
        pending["comparison"] = {
            "baseline": compare(pending, _baseline(rows)),
            "previous": compare(pending, rows[-1] if rows else None),
            "best": compare(pending, best),
            "score_best": compare(pending, score_reference),
        }
        if state["plan"]["diagnostic"] and pending["task"]["status"] != "unavailable":
            reason = "diagnostic_cutoff" if case.diagnostic_until_s else "model_admission_only"
            pending["task"].update(status="unverified", reason=reason)
        pending["meaningful_score_gain"] = improves(pending, score_reference, case)
        pending["stage"] = "review"
        checkpoint_state(status, state)
    pending["review"] = _review(case, root, pending, state, bundle)
    _select(state, pending, state["rounds"])
    pending.pop("stage")
    state["rounds"].append(pending)
    score_reference = _score_reference(state["rounds"])
    state["score_best_round"] = score_reference["number"] if score_reference else None
    state["pending"] = None
    checkpoint_state(status, state)


def _check(case, runner, scene, bundle, cameras, plan, profile, registration):
    config = case.model_dump(mode="json")
    ledger = runner.root / "ledger.sqlite"
    from demo2eval.adapters.backends import validate_hardware

    if scene.robots:
        validate_hardware(scene, case.robot_asset, case.initial_joint_tolerance_rad)
    _source_start(case, scene, bundle)
    native = (
        case.isaac_python,
        case.robodojo / "env/environment/task_env.py",
        case.robodojo / "XPolicyLab/LICENSE",
        case.robot_asset,
    )
    for path in (
        *native,
        *(case.historical_ledgers or ()),
        *case.assets,
        *referenced_files(scene),
    ):
        if not path.is_file():
            raise ValueError(f"case input is missing: {path}")
    from demo2eval.refinement.verify import _native_jobs

    inputs = {str(p): digest(p) for p in bundle.input_files}
    starts = len(
        _native_jobs(
            {
                "config": config,
                "ledger": str(ledger),
                "sha256": inputs,
                "recording_inputs": list(inputs),
            }
        )
    )
    return {
        "task": scene.task.name,
        "episode": scene.case,
        "cameras": cameras,
        "plan": plan,
        "unavailable_tools": scene_edit_errors(profile, scene.case),
        "registration": registration,
        "recording_starts": starts,
        "first_five_remaining": max(0, 5 - starts),
        "gpu_budget_s": runner.gpu_budget_s,
        "watchdog_s": {
            "startup": STARTUP_LIMIT_S,
            "stalled": STALL_LIMIT_S,
            "total": case.replay_timeout_s,
        },
    }


def _stage(case, root, state, scene, bundle, allowed, proposal, tool):
    pending = state["pending"]
    number = pending["number"]
    directory = root / pending["directory"]
    repair = any(item["after_round"] == number - 1 for item in state.get("binding_repairs", []))
    candidate, edit = (
        (scene, None)
        if number == 1 or repair
        else _propose(
            case,
            root,
            state,
            allowed,
            directory,
            proposal,
            tool,
            bundle=bundle,
        )
    )
    write_contract(directory / "scene.yaml", candidate)
    if edit is None or not {"fingerprint", "dynamics_sha256"} <= pending.keys():
        pending.update(scene_keys(candidate))
    pending.update(
        scene_sha256=digest(directory / "scene.yaml"),
        diagnostic_until_s=case.diagnostic_until_s,
        task_binding=hashlib.sha256(candidate.task.model_dump_json().encode()).hexdigest(),
        resources=_resources(root, candidate),
        parent=edit.parent if edit else number - 1 if repair else None,
        change=edit.change
        if edit
        else (
            "Retry the first scene after correcting replay input bindings"
            if repair
            else "Replay the first scene"
        ),
        evidence=edit.evidence if edit else str(case.scene),
        stage="replay",
    )
    checkpoint_state(root / "run.json", state)


def _run(
    case: Case,
    root: Path,
    runner: Runner,
    *,
    check: bool,
    until_round: int | None,
    proposal: Path | None,
    tool: str | None = None,
    review: Path | None = None,
    prepare_only: bool = False,
    reject_prepared: Path | None = None,
) -> dict:
    status = root / "run.json"
    backend = root / "backend"
    scene, source = _replay_scene(case, read_contract(case.scene, SceneSpec))
    bundle = read_episode(case.recording, bindings=case.bindings)
    if scene.case != bundle.episode or (scene.task.kind == "diagnostic") != case.diagnostic:
        raise ValueError("recording and task must match the declared diagnostic mode")
    if scene.task.sequence and scene.task.sequence.instruction != bundle.task_description:
        raise ValueError("the frozen sequence instruction differs from the recording")
    require_hard_servo(scene, source)
    _check_recorded_controls(case, scene, bundle, source)
    static = {asset.name for asset in scene.assets if not asset.dynamic}
    rejected = {i.name for i in scene.instances if i.asset in static} & set(case.contact_subjects)
    if rejected:
        raise ValueError(
            f"static geometry cannot be a rigid contact subject: {', '.join(sorted(rejected))}. "
            "It is already included as a collision filter."
        )
    cameras = _cameras(scene, bundle)
    allowed = set(referenced_files(scene)) | {p.resolve() for p in case.assets}
    if runner.gpu_budget_s <= 0 or runner.budget["gpu_accounting_only"]:
        raise ValueError("set a finite positive replay GPU budget")
    config = case.model_dump(mode="json")
    profile = case_toolbox(case)
    ledger = runner.root / "ledger.sqlite"
    seed = seed_evidence(case, scene, bundle, cameras, ledger) if case.seed_run else None
    plan = {
        "budget": case.max_rounds,
        "first_success_limit": 5,
        "replay_clock": replay_clock(scene.physics_dt_s),
        "recording_max_starts": case.recording_max_starts,
        "engineering": case.engineering,
        "diagnostic": bool(case.diagnostic or case.diagnostic_until_s),
        "diagnostic_until_s": case.diagnostic_until_s,
        "early_stop": config["early_stop"],
        "replay_source": source,
        "gripper_source": case.gripper_source or source,
        "units": {"joint_rmse_max_rad": "rad", "penetration_max_m": "m", "ssim_mean": "SSIM"},
        "selection": "paired reviewer preference after native audits",
        "agent_model": case.agents.model if case.agents else None,
        "tools": [a.id for a in profile.actions],
        "methods": applicable_methods(case, scene, profile),
        "max_observed_penetration_m": 0.001,
        "evidence": "Diagnostic frames only"
        if case.diagnostic_until_s
        else "Full PhysX replay and all recorded RGB frames",
    }
    if seed:
        plan["seed_job"] = seed[0]["job"]
    if case.source_start:
        plan["source_start"] = str(case.source_start)
    if check or not status.exists():
        registration = clearance_plan(case, scene, bundle)
        if (
            not check
            and case.support_instance
            and registration["registration_conflict"]
            and not plan["diagnostic"]
        ):
            raise ValueError(
                "recorded fingertips cross support by >1 mm. Inspect "
                "refine --check and recalibrate the mount or work surface."
            )
    if check:
        return _check(case, runner, scene, bundle, cameras, plan, profile, registration)
    prior_controller = None
    if prepare_only and not (status.is_file() or seed):
        raise ValueError("--prepare-only needs a measured run or seed_run")
    if status.is_file():
        state = saved(status)
        frozen = saved(root / "inputs.json")
        versions = _manifest(case, scene, bundle, backend)
        prior_controller = _verify_resume(
            config, versions, frozen, state, runner.root / "ledger.sqlite"
        )
    else:
        snapshot(case.robodojo, backend, runner.root / "ledger.sqlite")
        versions = _manifest(case, scene, bundle, backend)
        frozen = {
            "config": config,
            "ledger": str(ledger),
            "sha256": versions,
            "recording_inputs": [str(p) for p in bundle.input_files],
        }
        atomic_json(root / "inputs.json", frozen)
        state = {
            "registration": registration,
            "protocol": PROTOCOL,
            "id": uuid4().hex,
            "status": "running",
            "started": time.time(),
            "episode": scene.case,
            "task": scene.task.name,
            "recording_outcome": case.source_outcome,
            "plan": plan,
            "cameras": cameras,
            "rounds": [],
            "pending": None,
            "best_round": None,
            "score_best_round": None,
            "stop": None,
            "issues": [],
        }
        if seed:
            original, directory, members = seed
            relative = Path("rounds/001")
            state["seed_evidence"] = {"run": str(case.seed_run), "job": original["job"]}
            state["rounds"] = [
                {
                    **original,
                    "number": 1,
                    "parent": None,
                    "directory": str(relative),
                    "artifacts": {},
                    "comparisons": [],
                    "review_evidence_complete": False,
                    "seed_evidence": True,
                }
            ]
            state["rounds"][0].pop("review")
    if seed:
        original, directory, members = seed
        historical = state["rounds"][0]
        if historical["job"] != original["job"] or not historical.get("seed_evidence"):
            raise ValueError("the run's saved seed job changed")
        target = root / historical["directory"]
        target.mkdir(parents=True, exist_ok=True)
        for name, version in members.items():
            _copy_evidence(directory / name, target / name, version)
        historical["artifacts"].update({k: v for k, v in members.items() if k != "scene.yaml"})
    if review is not None:
        if case.agents is not None:
            raise ValueError("--review is for runs with agents disabled")
        _save_local_review(root, state, review)
        if state["status"] == "finished":
            state["stop"] = stopping(state, case)
        checkpoint_state(status, state)
    if reject_prepared is not None:
        return _reject_prepared(root, runner, state, reject_prepared)
    if state["status"] == "finished" and not (
        (state.get("stop") or {}).get("reason") == "replay_budget"
        and (case.max_rounds is None or state["plan"]["budget"] < case.max_rounds)
    ):
        return state
    if _checkpoint(state, runner, until_round):
        if state["status"] == "paused":
            return state
        return _stop(status, state, "paused", "checkpoint", round=len(state["rounds"]))
    if prepare_only and not state["rounds"]:
        raise ValueError("--prepare-only needs a measured round")
    if case.agents and not prepare_only and not (state.get("pending") or {}).get("scene_sha256"):
        if case.agents.transport == "responses":
            from demo2eval.refinement.responses import connection_settings

            connection_settings()
        elif not case.agents.executable:
            raise ValueError("CLI agent needs an executable")
    if (proposal is not None or tool is not None) and (
        not state["rounds"] or "scene_sha256" in (state.get("pending") or {})
    ):
        raise ValueError("an edit or tool requires a measured parent and an unprepared next round")
    revisions = state.setdefault("controller_revisions", [])
    if not revisions and prior_controller is not None:
        revisions.append({"after_round": 0, "sha256": prior_controller})
    controller = _controller_versions(versions)
    if not revisions or revisions[-1]["sha256"] != controller:
        revisions.append({"after_round": len(state["rounds"]), "sha256": controller})
    state["admitted_assets"] = {p: versions[p] for p in config["assets"]}
    state["plan"] = plan
    starts = recording_starts(root, strict=True)
    state["recording_starts"] = len(starts)
    for row in state["rounds"]:
        if row.get("job") in starts:
            row["recording_start"] = starts[row["job"]]
    state["recorded_candidates"] = recorded_candidates(frozen)
    write_case(root / "case.yaml", case)
    state["status"] = "running"
    state["stop"] = None
    checkpoint_state(status, state)
    print(f"{scene.task.name}: {json.dumps(plan)}", flush=True)
    reviewed_seed = bool(state["rounds"] and "review" not in state["rounds"][0])
    if reviewed_seed:
        historical = state["rounds"][0]
        state["active_stage"] = "review"
        checkpoint_state(status, state)
        historical["review"] = _review(case, root, historical, {**state, "rounds": []}, bundle)
        _select(state, historical, [])
        state.pop("active_stage", None)
        checkpoint_state(status, state)
    if not state["rounds"] and not case.engineering and state["recording_starts"] >= 5:
        return _stop(
            status,
            state,
            "paused",
            "first_success_limit",
            replays=0,
            recording_starts=state["recording_starts"],
        )
    while not (decision := stopping(state, case)):
        if _checkpoint(state, runner, until_round):
            return _stop(status, state, "paused", "checkpoint", round=len(state["rounds"]))
        number = len(state["rounds"]) + 1
        pending = state.get("pending") or {}
        prepared = pending.get("scene_sha256")
        automatic = None if proposal or tool or prepared else _automatic_tool(case, state)
        if (
            case.agents is None
            and number > 1
            and not (proposal or tool or automatic or prepared)
            and not any(
                item["after_round"] == number - 1 for item in state.get("binding_repairs", ())
            )
        ):
            return _stop(status, state, "paused", "awaiting_proposal", round=number - 1)

        if case.agents and not (proposal or tool or prepared) and state["rounds"]:
            previous = state["rounds"][-1]["review"]
            if previous["status"] == "unavailable":
                return _stop(status, state, "blocked", "review", detail=previous["reason"])
            if previous.get("kind") == "stop":
                return _stop(status, state, "paused", "needs_evidence", detail=previous["reason"])
        relative = Path("rounds") / f"{number:03d}"
        directory = root / relative
        pending = state["pending"]
        if pending is None:
            pending = {
                "number": number,
                "directory": str(relative),
                "stage": "scene_architect" if number > 1 else "seed",
                "attempt": 0,
            }
            state["pending"] = pending
            checkpoint_state(status, state)
        try:
            if not prepared:
                _stage(case, root, state, scene, bundle, allowed, proposal, tool or automatic)
                proposal = tool = None
            if prepare_only:
                return _stop(
                    status,
                    state,
                    "paused",
                    "checkpoint",
                    round=number - 1,
                    candidate=str(relative / "scene.yaml"),
                )
            candidate, job = _replay(
                case, root, runner, state, scene, bundle, source, frozen, versions, controller
            )
        except NeedsEvidence as error:
            detail = str(error)
            _save_preparation(state, pending, detail)
            state["issues"].append(
                dict(round=number, reason="scene_architect", detail=detail, time=time.time())
            )
            return _stop(
                status,
                state,
                "paused",
                "needs_evidence",
                round=number - 1,
                detail=detail,
            )
        except PauseRequested:
            return _stop(status, state, "paused", "checkpoint", round=len(state["rounds"]))
        except (OSError, ValueError, RuntimeError) as error:
            limit = provider_limit(str(error))
            issue = {"reason": limit or pending["stage"], "detail": str(error)[:1400]}
            state["issues"].append({"round": number, **issue, "time": time.time()})
            if (
                automatic
                and any(a["id"] == automatic for a in pending.get("tool_attempts", ()))
                and "scene_sha256" not in pending
            ):
                pending["stage"] = "scene_architect"
                checkpoint_state(status, state)
                continue
            return _stop(status, state, "blocked", **issue)

        _record(case, root, state, bundle, candidate, job, source)
        print(
            f"{scene.task.name}: replay {number} {pending['task']['status']}; "
            f"{scores(pending)}; review {pending['review']['status']}",
            flush=True,
        )
    state.update(status="finished", stop=decision, finished=time.time())
    checkpoint_state(status, state)
    return state


def run(
    case: Case,
    output: Path,
    workbench: Path,
    *,
    check: bool = False,
    until_round: int | None = None,
    proposal: Path | None = None,
    tool: str | None = None,
    review: Path | None = None,
    prepare_only: bool = False,
    reject_prepared: Path | None = None,
) -> dict:
    root = output.resolve()
    recording = case.recording.resolve()
    if root.is_relative_to(recording) or workbench.resolve().is_relative_to(recording):
        raise ValueError("keep output and workbench outside the recording")
    if (root / "case.yaml").exists() and not (root / "inputs.json").is_file():
        raise ValueError("choose a separate run directory to preserve the input case.yaml")
    runner = Runner(workbench, budget_path=case.budget)
    if until_round is not None and (
        until_round < 1
        or (
            case.max_rounds is not None
            and until_round > case.max_rounds + int(case.seed_run is not None)
        )
    ):
        raise ValueError("checkpoint round must be inside the case budget")
    if check:
        return _run(case, root, runner, check=True, until_round=None, proposal=None)
    if reject_prepared is not None and not (root / "run.json").is_file():
        raise ValueError("reject-prepared requires an existing run")
    root.mkdir(parents=True, exist_ok=True)
    with control_lock(root, persistent=True):
        state = _run(
            case,
            root,
            runner,
            check=False,
            until_round=until_round,
            proposal=proposal,
            tool=tool,
            review=review,
            prepare_only=prepare_only,
            reject_prepared=reject_prepared,
        )
        state.pop("recorded_candidates", None)
        stop = state.get("stop")
        if stop is not None:
            starts = len(recording_starts(root))
            state["recording_starts"] = starts
            rows = state["rounds"]
            last = rows[-1]["task"]["status"] if rows else "unavailable"
            with Store(runner.root / "ledger.sqlite") as store:
                used = store.gpu_seconds()
            stop.update(
                remaining_replays=remaining_replays(case, state, len(rows), last),
                recording_starts=starts,
                gpu_remaining_s=max(0.0, runner.gpu_budget_s - used),
                workbench_artifact_bytes=runner.artifact_bytes(),
            )
            checkpoint_state(root / "run.json", state)
        return state
