import json
import sqlite3
from collections import Counter
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import yaml

from demo2eval.adapters.datasets import read_episode
from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.refinement.config import Case
from demo2eval.refinement.evaluation import evaluate_report
from demo2eval.refinement.session import _cameras, _replay_scene
from demo2eval.runtime.layout import saved
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.replay_evidence import physical_constraints


def read_report(path: Path) -> dict:
    path = path.resolve()
    return deepcopy(_decode_report(path, digest(path)))


@lru_cache(maxsize=4)
def _decode_report(path: Path, version: str) -> dict:
    content = path.read_bytes()
    if sha256(content).hexdigest() != version:
        raise ValueError("native report changed while reading it")
    report = yaml.load(content, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(report, dict):
        raise ValueError("native report must be a mapping")
    return report


def seed_evidence(case, scene, bundle, cameras, ledger):
    """Recover an already started round as evidence without starting or editing the job."""
    root = case.seed_run.resolve(strict=True)
    manifest, state = saved(root / "inputs.json"), saved(root / "run.json")
    tracked = {ledger.resolve(), *(p.resolve() for p in case.historical_ledgers or ())}
    rounds = state["rounds"]
    row = (
        next((r for r in rounds if r["number"] == case.seed_round), None)
        if case.seed_round is not None
        else rounds[-1]
        if rounds
        else None
    )
    if (
        Path(manifest["ledger"]).resolve() not in tracked
        or state["episode"] != scene.case
        or state["cameras"] != cameras
        or state["plan"].get("diagnostic")
        or row is None
        or case.seed_round is None
        and state["pending"]
    ):
        raise ValueError("seed run needs a complete measured round of this recording and ledger")
    directory = (root / row["directory"]).resolve(strict=True)
    started = _native_jobs(manifest, evidence=True).get(row["job"])
    if not started or started[2] != "completed" or not directory.is_relative_to(root):
        raise ValueError("seed round lacks a completed native job")
    receipt = json.loads(started[3])
    raw = {str(p): digest(p) for p in bundle.input_files}
    scene_path = directory / "scene.yaml"
    inputs = {**raw, str(scene_path): row["scene_sha256"]}
    if (
        any(receipt["inputs"].get(k) != v for k, v in inputs.items())
        or digest(scene_path) != row["scene_sha256"]
    ):
        raise ValueError("seed round and declared scene must use the same frozen inputs")
    captured = read_contract(scene_path, SceneSpec)
    members = {"scene.yaml": row["scene_sha256"]}
    optional = (
        "contacts.npz",
        "semantic.npz",
        "interaction-colliders.json",
        "interaction-colliders.npz",
    )
    for name in ("replay.yaml", "replay.npz", *optional, *(f"{c}.mp4" for c in cameras)):
        path = directory / name
        if name in optional and name not in row["artifacts"]:
            continue
        version = row["artifacts"].get(name)
        if not version or receipt["outputs"].get(str(path)) != version or digest(path) != version:
            raise ValueError(f"seed round lacks attested {name}")
        members[name] = version
    report = read_report(directory / "replay.yaml")
    if captured != scene:
        from demo2eval.simulation.audit import require_hard_servo

        targets = report.get("target_sources", {})
        if (
            case.seed_round is None
            or captured.execution_profile != "plant"
            or captured.model_copy(update={"execution_profile": "replay"}) != scene
            or report.get("execution_profile") != "plant"
            or targets.get("gripper") != (case.gripper_source or "state")
        ):
            raise ValueError("seed capture and replay profile differ")
        require_hard_servo(scene, targets.get("arm"), {**report, "execution_profile": "replay"})
    physical = physical_constraints(report)
    if (
        report.get("all_views_recorded") is not True
        or physical["full_replay"] is not True
        or physical["no_state_injection"] is not True
    ):
        raise ValueError("seed report does not contain a full physical capture")
    return row, directory, members


def _native_jobs(manifest, evidence=False):
    source = manifest["config"]["recording"]
    original = Path(source).resolve()
    versions = manifest.get("sha256", {})
    recording_inputs = manifest.get("recording_inputs")
    if recording_inputs is None:
        recording_inputs = [name for name in versions if Path(name).is_relative_to(original)]
    raw_hashes = {
        versions[name]
        for name in recording_inputs
        if name in versions and Path(name).resolve().is_relative_to(original)
    }
    anchor = min(raw_hashes, default=None)
    paths = list(manifest["config"].get("historical_ledgers") or ())
    if Path(manifest["ledger"]).is_file() or evidence:
        paths.append(manifest["ledger"])
    jobs = {}
    for ledger in dict.fromkeys(Path(p).resolve(strict=True) for p in paths):
        uri = ledger.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            rows = db.execute(
                """SELECT id,parent,state,result,started,
                          json_extract(definition,'$.environment.DEMO2EVAL_RAW_ROOT') FROM runs
                   WHERE capability='isaac-refinement-replay' AND started IS NOT NULL
                   AND (json_extract(definition,'$.environment.DEMO2EVAL_RAW_ROOT') IN (?,?)
                        OR (? IS NOT NULL AND (result IS NULL OR instr(result,?)>0)))
                   ORDER BY started,rowid""",
                (
                    source,
                    str(original),
                    anchor,
                    anchor,
                ),
            )
            for job, parent, state, result, started, raw in rows:
                if raw not in (source, str(original)):
                    if not raw_hashes:
                        continue
                    if result:
                        recorded = json.loads(result).get("inputs") or {}
                    else:
                        event = db.execute(
                            "SELECT detail FROM events WHERE entity=? AND kind='job_inputs' "
                            "ORDER BY id DESC LIMIT 1",
                            (job,),
                        ).fetchone()
                        recorded = json.loads(event[0]) if event else {}
                    if not raw_hashes <= set(recorded.values()):
                        continue
                jobs.setdefault(job, (job, parent, state, result if evidence else None, started))
    ordered = sorted(jobs.values(), key=lambda row: row[-1])
    return {job[0]: (n, *job[1:-1]) for n, job in enumerate(ordered, 1)}


def recording_starts(root: Path, *, strict=False, extra_ledgers=()) -> dict[str, int]:
    try:
        manifest = saved(root / "inputs.json")
        if extra_ledgers:
            config = manifest["config"]
            config["historical_ledgers"] = (
                *(config.get("historical_ledgers") or ()),
                *extra_ledgers,
            )
        jobs = _native_jobs(manifest)
        return {key: row[0] for key, row in jobs.items()}
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        if strict:
            raise
        return {}


def recorded_candidates(manifest):
    """Recover dynamics from completed native artifacts across all runs of this recording."""
    import numpy as np

    from demo2eval.refinement.candidate import scene_keys
    from demo2eval.refinement.closeups import item_checks
    from demo2eval.refinement.evaluation import _physical
    from demo2eval.refinement.memory import observation
    from demo2eval.runtime.artifacts import referenced_files
    from demo2eval.simulation.diagnostics import contact_summary

    if not Path(manifest["ledger"]).exists():
        return {}
    candidates, histories = {}, {}
    observed = Counter()
    for job, (number, _, state, result) in reversed(_native_jobs(manifest, evidence=True).items()):
        if state != "completed" or not result:
            continue
        receipt = json.loads(result)
        trace = next((Path(p) for p in receipt["outputs"] if Path(p).name == "replay.npz"), None)
        if trace is None:
            continue
        path = trace.with_name("scene.yaml")
        report_path = trace.with_name("replay.yaml")
        report = None
        try:
            if digest(report_path) == receipt["outputs"].get(str(report_path)):
                report = read_report(report_path)
        except (OSError, ValueError, yaml.YAMLError):
            pass
        controls = (report or {}).get("target_sources") or {}
        if controls.get("discrete_gripper"):
            continue
        try:
            if digest(path) != receipt["inputs"].get(str(path)):
                continue
            scene = read_contract(path, SceneSpec)
            if any(receipt["inputs"].get(str(p)) != digest(p) for p in referenced_files(scene)):
                continue
            keys = scene_keys(scene)
        except (OSError, ValueError):
            continue
        entry = candidates[job] = {
            **keys,
            "recording_start": number,
            "diagnostic_until_s": (report or {}).get("diagnostic_until_s"),
        }
        protocol = scene.task.predicate_version
        if observed[protocol] >= 5:
            continue
        try:
            history = path.parent.parent.parent / "run.json"
            if history not in histories:
                histories[history] = {
                    r.get("job"): r.get("change", "")[:120]
                    for r in saved(history).get("rounds", ())
                }
            entry["change"] = histories[history].get(job, "")
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            if report is None or digest(trace) != receipt["outputs"].get(str(trace)):
                continue
            if report.get("scene_sha256") != receipt["inputs"][str(path)]:
                continue
            task, physical = _physical(report, scene)
            physical["item_checks"] = item_checks(
                physical.get("predicate") or {}, scene.task.objects
            )
            with np.load(trace, allow_pickle=False) as data:
                if "contacts_force_xyz_N_depth_m_count" in data:
                    physical["contact_peaks"] = contact_summary(data, limit=1)
            entry.update(
                task=task["status"], observation=observation({"task": task, "physics": physical})
            )
            observed[protocol] += 1
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            pass
    return candidates


def verify_run(root: Path, *, engineering=False, completed_rounds=False) -> dict:
    from demo2eval.refinement.candidate import check_mass_properties

    root = root.resolve(strict=True)
    state, manifest = saved(root / "run.json"), saved(root / "inputs.json")
    status, reason = state.get("status"), (state.get("stop") or {}).get("reason")
    complete = (
        status == "finished"
        or status == "paused"
        and reason in {"checkpoint", "needs_evidence"}
        or status == "blocked"
        and reason in {"review", "quota", "rate_limit"}
    )
    pending = state.get("pending") or {}
    if state["plan"].get("diagnostic"):
        raise ValueError("diagnostic replays have no task verdict")
    if not completed_rounds and (not complete or pending):
        raise ValueError("requires completed native rounds and no pending candidate")
    case = Case.model_validate(manifest["config"])
    if engineering and not case.engineering:
        raise ValueError("the run was not declared as an engineering replay")
    baseline, source = _replay_scene(case, read_contract(case.scene, SceneSpec))
    bundle = read_episode(case.recording, bindings=case.bindings)
    raw = {str(p): digest(p) for p in bundle.input_files}
    if (
        case.diagnostic
        or case.diagnostic_until_s
        or state["task"] != baseline.task.name
        or state["cameras"] != _cameras(baseline, bundle)
        or any(
            manifest["sha256"].get(k) != v
            for k, v in {**raw, str(case.scene): digest(case.scene)}.items()
        )
    ):
        raise ValueError("source, cameras or declared task no longer match the frozen inputs")
    jobs = _native_jobs(manifest, evidence=True)
    cameras = state["cameras"]
    job_ids = [
        k for k, (_, parent, _, _) in jobs.items() if (parent or "").startswith(state["id"] + ":")
    ]
    rows = [row for row in state["rounds"] if not row.get("seed_evidence")]
    declared = [r["job"] for r in rows]
    if completed_rounds and pending:
        unpublished = job_ids[len(declared) :]
        expected_parent = f"{state['id']}:{pending['number']}:{pending['attempt']}"
        if len(unpublished) > 1 or any(jobs[key][1] != expected_parent for key in unpublished):
            raise ValueError("run advanced while reading the completed rounds; retry verification")
        job_ids = job_ids[: len(declared)]
    if not cameras or not declared or job_ids != declared:
        raise ValueError("declared rounds do not match all native starts for this run")
    first = adopted = None
    report = None
    rejected = []
    binding = baseline.task
    for number, row in enumerate(rows, 1 + int(bool(case.seed_run))):
        attempt, parent, worker, result = jobs[row["job"]]
        if (
            parent != f"{state['id']}:{number}:{row['attempt']}"
            or row["number"] != number
            or row["native_state"] != worker
        ):
            raise ValueError(f"round {number} does not match its native job")
        artifacts = row["artifacts"]
        path = root / row["directory"]
        receipt = json.loads(result)
        outputs = receipt["outputs"]
        scene_path = path / "scene.yaml"
        if (
            receipt.get("state") != worker
            or path != root / "rounds" / f"{number:03d}"
            or row["scene_sha256"] != digest(scene_path)
            or any(
                receipt["inputs"].get(k) != v
                for k, v in {**raw, str(scene_path): row["scene_sha256"]}.items()
            )
        ):
            raise ValueError(f"round {number} does not match the worker's input hashes")
        if worker != "completed":
            if (
                not engineering
                or number == state["best_round"]
                or row["task"]["status"] != "unavailable"
                or not receipt.get("error")
                or receipt["error"] != row.get("native_error")
            ):
                raise ValueError(f"round {number} lacks a completed native job")
            rejected.append({"recording_start": attempt, "reason": receipt["error"]})
            continue
        if receipt.get("returncode") != 0:
            raise ValueError(f"round {number} has a nonzero worker exit")
        names = {
            "replay.yaml",
            "replay.npz",
            *(["contacts.npz"] if case.capture_contacts else []),
            "visual.yaml",
            "visual.npz",
            *(c + ".mp4" for c in cameras),
        }
        for name in names:
            file = path / name
            if digest(file) != artifacts[name] or (
                not name.startswith("visual.") and outputs[str(file)] != artifacts[name]
            ):
                raise ValueError(f"unverified artifact {name}")
        scene = read_contract(scene_path, SceneSpec)
        if scene.robots != baseline.robots:
            raise ValueError("measured robot differs from the frozen baseline")
        report = read_report(path / "replay.yaml")
        task, physical = evaluate_report(report, scene, scene_path, case, source, raw)
        if scene.task.sequence:
            import numpy as np

            from demo2eval.simulation.sequence import verify_trace

            with np.load(path / "replay.npz", allow_pickle=False) as trace:
                verify_trace(scene, report, trace)
        if task["status"] != row["task"]["status"]:
            raise ValueError(f"round {number} label disagrees with native outcome")
        if scene.task != binding:
            raise ValueError(f"round {number} changed the frozen task")
        if (
            scene.case != state["episode"]
            or scene.case != baseline.case
            or scene.physics_dt_s != baseline.physics_dt_s
            or scene.solver != baseline.solver
            or scene.task.kind == "diagnostic"
            or report.get("all_views_recorded") is not True
        ):
            raise ValueError(f"round {number}: {task['reason']}")
        score = yaml.safe_load((path / "visual.yaml").read_text())
        if not (
            row["visual"]["status"] == "measured"
            and score["all_views"]
            and score["selection_complete"]
            and score["sources"]["rollout"] == artifacts["replay.npz"]
            and set(score["views"]) == set(cameras)
            and all(
                score["views"][c]["frames"] == v["frames"]
                and score["sources"]["videos"][c] == artifacts[c + ".mp4"]
                for c, v in cameras.items()
            )
        ):
            raise ValueError("incomplete or unrelated camera evidence")
        try:
            check_mass_properties(baseline, scene)
        except ValueError as error:
            if not engineering or number == state["best_round"]:
                raise ValueError(f"round {number}: {error}") from error
            rejected.append({"recording_start": attempt, "reason": str(error)})
            continue
        audit_passed = all(v is True for v in physical["checks"].values())
        if task["status"] not in {"success", "failure"} or not audit_passed:
            if not engineering or number == state["best_round"] or task["status"] != "unverified":
                raise ValueError(f"round {number}: {task['reason']}")
            rejected.append({"recording_start": attempt, "reason": task["reason"]})
            continue
        if task["status"] == "success":
            first = first or attempt
            if number == state["best_round"]:
                adopted = number
    if first is None or (first > 5 and not engineering) or adopted is None:
        reason = (
            "no adopted native task success in this engineering run"
            if engineering
            else "no eligible task success in the first five native starts"
        )
        if first is None and report and (settling := report["predicate_protocol"].get("settling")):
            checks = {
                "home": "away from home",
                "released": "gripper closed",
                "still": "motion above limit",
            }
            missing = ", ".join(v for k, v in checks.items() if not settling[k])
            dwell = f"{settling['dwell_s']:.3f}/{settling['required_s']:.3f} s"
            reason += f" (last start {attempt}, {missing or 'dwell incomplete'}, stable {dwell})"
        raise ValueError(reason)
    result = {"task": state["task"], "first_verified_start": first, "adopted_round": adopted}
    if engineering:
        result.update(
            engineering=True,
            first_five_eligible=first <= 5,
            rejected_starts=rejected,
        )
    if completed_rounds:
        result["verified_completed_rounds"] = len(declared)
    return result
