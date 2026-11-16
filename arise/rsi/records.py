"""One compact ledger row per evaluated candidate; tool turns do not count as recursion."""

from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path

import yaml

from arise.rsi.progress import compare_progress
from arise.rsi.protocol import ResearchAction
from arise.rsi.reward import RewardPolicy, evaluate_reward, flatten_metrics, summarize_metrics
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def candidate_fingerprint(path: Path) -> str:
    value = yaml.safe_load(path.read_text())
    from arise.domain.contracts import SceneSpec

    try:
        value = SceneSpec.model_validate(value).model_dump(
            mode="json", exclude_defaults=True, exclude_none=True
        )
    except ValueError:
        pass  # Non-scene diagnostic contracts retain their own field semantics.
    resources = {}

    def semantic(node):
        if isinstance(node, dict):
            node = dict(node)
            if {"asset", "sha256", "world_frame"} <= node.keys():
                for name in ("asset", "render_recipe"):
                    if node.get(name):
                        resource = Path(node[name]).resolve()
                        resources[str(resource)] = digest(resource)
                        node[name] = {"sha256": resources[str(resource)]}
            for name in (
                "visual_asset",
                "visual_source",
                "collision_source",
                "texture",
                "transmission_texture",
                "description",
            ):
                if node.get(name):
                    resource = Path(node[name]).resolve()
                    resources[str(resource)] = digest(resource)
                    node[name] = {"sha256": resources[str(resource)]}
            for name in node.get("collision_sources", ()):
                resource = Path(name).resolve()
                resources[str(resource)] = digest(resource)
            if node.get("collision_sources"):
                node["collision_sources"] = [
                    {"sha256": resources[str(Path(p).resolve())]} for p in node["collision_sources"]
                ]
            return {k: semantic(v) for k, v in node.items() if k not in {"version", "provenance"}}
        if isinstance(node, list):
            return [semantic(v) for v in node]
        return node

    content = semantic(value)
    return hashlib.sha256(
        json.dumps([content, sorted(set(resources.values()))], sort_keys=True).encode()
    ).hexdigest()


def deltas(old: dict, new: dict) -> dict:
    before, after = flatten_metrics(old), flatten_metrics(new)
    return {
        k: after[k] - before[k] if before.get(k) is not None and after.get(k) is not None else None
        for k in before.keys() | after.keys()
    }


def export_case_study(root: Path, experiment: str, output: Path) -> dict:
    """Project the ledger and raw visible event references; never invent a retrospective."""
    with Store(root / "ledger.sqlite") as store:
        events = [
            dict(r)
            for r in store.db.execute("SELECT * FROM events ORDER BY id")
            if r["entity"] == experiment or r["entity"].startswith(experiment + "-")
        ]
        for event in events:
            event["detail"] = json.loads(event["detail"])
        identities = set()

        def method_refs(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {"candidate", "baseline", "version"} and isinstance(child, str):
                        yield child
                    else:
                        yield from method_refs(child)
            elif isinstance(value, list):
                for child in value:
                    yield from method_refs(child)

        visited = set()
        pending = set(method_refs(events))
        while pending:
            identity = pending.pop()
            visited.add(identity)
            for row in store.db.execute(
                "SELECT * FROM events WHERE entity=? AND kind LIKE 'method_%' ORDER BY id",
                (identity,),
            ):
                event = dict(row)
                event["detail"] = json.loads(event["detail"])
                if not any(e["id"] == event["id"] for e in events):
                    events.append(event)
                    pending.update(set(method_refs(event["detail"])) - visited)

        def runs(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {
                        "run",
                        "id",
                        "native_run",
                        "preparation_run",
                        "verification_run",
                    } and isinstance(child, str):
                        identities.add(child)
                    elif key in {"run_evidence", "runs", "verifications"} and isinstance(
                        child, dict
                    ):
                        identities.update(v for v in child.values() if isinstance(v, str))
                        if key == "run_evidence":
                            identities.update(child)
                    else:
                        runs(child)
            elif isinstance(value, (tuple, list)):
                for child in value:
                    runs(child)

        runs(events)
        jobs = [
            dict(r)
            for r in store.db.execute("SELECT * FROM runs ORDER BY started")
            if r["id"] in identities
        ]
        for job in jobs:
            if job["capability"] != "imagegen":
                continue
            for row in store.db.execute(
                "SELECT * FROM events WHERE entity=? OR "
                "(entity=? AND kind='native_imagegen_receipt') ORDER BY id",
                ("imagegen-" + job["id"], job["id"]),
            ):
                event = dict(row)
                if not any(e["id"] == event["id"] for e in events):
                    event["detail"] = json.loads(event["detail"])
                    events.append(event)
        events.sort(key=lambda e: e["id"])
    turns = []
    for event in events:
        if event["kind"] != "agent_turn":
            continue
        detail = event["detail"]
        turn = {
            k: detail.get(k)
            for k in (
                "session",
                "model",
                "effort",
                "cli_version",
                "argv",
                "workspace",
                "state",
                "started_unix_s",
                "ended_unix_s",
                "elapsed_s",
                "usage",
                "usage_mode",
                "usage_reported",
                "usage_reservation",
                "usage_lower_bound",
                "usage_counter_source",
                "usage_recovery_error",
                "parent_session",
                "prompt_file",
                "protected",
                "events_file",
                "error",
            )
        }
        raw = Path(detail["events_file"]) if detail.get("events_file") else None
        turn["events_sha256"] = digest(raw) if raw and raw.is_file() else None
        turns.append(turn)
        event["detail"] = turn
    token_keys = {key for t in turns for key in (t.get("usage") or {})}
    total = {
        key: sum(t["usage"][key] for t in turns)
        if all(isinstance(t["usage"], dict) and key in t["usage"] for t in turns)
        else None
        for key in token_keys
    }
    for job in jobs:
        job["definition"] = json.loads(job["definition"])
        job["result"] = json.loads(job["result"]) if job["result"] else None
    result = {
        "version": "case-study-1",
        "experiment": experiment,
        "events": events,
        "jobs": jobs,
        "cli_turns": turns,
        "tokens": total or None,
        "missing_usage_turns": sum(t["usage"] is None for t in turns),
        "monetary_cost": None,
        "scope": "recorded public actions, hypotheses, artifacts, method ancestry and costs; "
        "raw CLI JSONL retained separately; no hidden model reasoning inferred",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".new.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return {
        "output": str(output.resolve()),
        "sha256": digest(output),
        "events": len(events),
        "jobs": len(jobs),
        "cli_turns": len(turns),
    }


class RecursionLedger:
    def __init__(self, path: Path, experiment: str):
        self.path, self.experiment = path, experiment

    def rows(self) -> list[dict]:
        with Store(self.path) as store:
            return [
                json.loads(r[0])
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='recursion' ORDER BY id",
                    (self.experiment,),
                )
            ]

    def best_runnable(self, config=None, *, component_metrics=None, minimum_gain=0) -> dict | None:
        """Retain usable bytes on every exit, including unmet quality targets."""
        from arise.domain.contracts import SceneSpec, read_contract
        from arise.runtime.artifacts import referenced_files

        rows = self.rows()
        if config is not None and getattr(config, "scene", None):
            rows.insert(0, {"scene": str(config.scene), "metrics": {}, "hard_constraints": {}})

        def measured_components(row):
            if row.get("measurement_valid", row.get("reconstruction_valid")) is not True:
                return set()
            flat = flatten_metrics(row.get("metrics", {}))
            return {
                name
                for name in component_metrics or ()
                if name not in {"charged_wall_s", "cost_s"}
                and not name.startswith("cost.")
                and isinstance(flat.get(name), (int, float))
                and not isinstance(flat[name], bool)
                and isfinite(flat[name])
            }

        best = None
        for row in rows:
            source = Path(row["scene"])
            try:
                scene = read_contract(source, SceneSpec)
                resources = referenced_files(scene)
                identity = candidate_fingerprint(source)
            except (ValueError, OSError):
                continue
            if row.get("candidate", identity) != identity:
                continue
            progress = row.get("research_progress", {})
            if progress.get("promotion_allowed") is False:
                continue
            comparison = compare_progress(
                best[0] if best else None,
                row,
                component_metrics=component_metrics,
                minimum_gain=minimum_gain,
            )
            coverage = measured_components(row)
            previous_coverage = measured_components(best[0]) if best else set()
            coverage_added = bool(best is not None and coverage > previous_coverage)
            valid = row.get("measurement_valid", row.get("reconstruction_valid"))
            if comparison["allowed"] and (
                best is None
                or valid is not False
                and (
                    comparison["improved"]
                    or coverage_added
                    or identity == best[1]
                    and valid is True
                )
            ):
                best = (
                    row,
                    identity,
                    resources,
                    {
                        "reason": "initial-runnable"
                        if best is None
                        else (
                            "quality-improvement"
                            if comparison["improved"]
                            else "measurement-coverage"
                            if coverage_added
                            else "same-candidate-measurement"
                        ),
                        "quality_improved": comparison["improved"],
                        "measured_components_added": sorted(coverage - previous_coverage),
                        "causal_benefit": None,
                    },
                )
        if best is None:
            return None
        row, identity, resources, selection = best
        archive = self.path.parent / "experiments" / self.experiment / "retained" / identity
        archive.mkdir(parents=True, exist_ok=True)
        snapshot = archive / "scene.yaml"
        if not snapshot.exists():
            snapshot.write_bytes(Path(row["scene"]).read_bytes())
        elif candidate_fingerprint(snapshot) != identity:
            raise ValueError("retained candidate world differs from its recorded identity")
        bundle = archive / "bundle"
        export_error = None
        try:
            if config is not None and getattr(config, "robot_asset", None) and not bundle.exists():
                import numpy as np

                from arise.adapters.backends.bundle import (
                    BundleSource,
                    CaseSource,
                    TimingProfile,
                    create,
                )
                from arise.adapters.datasets import camera_times, read_episode
                from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
                from arise.domain.contracts import Claim, ExecutionProfile, write_contract
                from arise.runtime.config import resolve_document
                from arise.runtime.layout import project_root

                retained_scene = read_contract(snapshot, SceneSpec)
                recording = config.recordings.get(retained_scene.case)
                if recording is None:
                    batch, _ = resolve_document(config.batch)
                    recording = NpyMp4Adapter().select_episode(
                        Path(batch["raw_root"]), retained_scene.case
                    )
                evidence = read_episode(
                    recording,
                    bindings=config.recording_bindings.get(retained_scene.case),
                    check_video=False,
                )
                rates = []
                for stream in evidence.streams:
                    if stream.kind != "rgb":
                        continue
                    times = camera_times(evidence, stream.name)
                    intervals = np.diff(times)
                    intervals = intervals[intervals > 0]
                    if len(intervals):
                        rates.append(float(1 / np.median(intervals)))
                if not rates:
                    raise ValueError("portable export needs an explicit source camera clock")
                camera_hz = min(rates)
                timing_path = archive / "timing.yaml"
                write_contract(
                    timing_path,
                    TimingProfile(
                        version="dojo-evaluation-timing-1",
                        policy_hz=camera_hz,
                        camera_hz=camera_hz,
                        physics_hz={"candidate": 1 / retained_scene.physics_dt_s},
                        cadence="quantized",
                    ),
                )
                profile_path = getattr(config, "execution_profiles", None)
                if profile_path:
                    from arise.domain.contracts import ExecutionProfiles

                    profiles = tuple(
                        p
                        for p in read_contract(profile_path, ExecutionProfiles).profiles
                        if p.name in {"replay", "policy"}
                    )
                else:
                    claim = Claim(
                        kind="estimated", source="Explicit current scene execution conditions"
                    )
                    profiles = (
                        ExecutionProfile(
                            name="replay", replay_source=config.replay_source, provenance=claim
                        ),
                        ExecutionProfile(name="policy", provenance=claim),
                    )
                specification = archive / "bundle-source.yaml"
                write_contract(
                    specification,
                    BundleSource(
                        version="dojo-bundle-source-1",
                        name="retained-candidate",
                        cases={
                            "candidate": CaseSource(
                                scene=snapshot,
                                robot_asset=config.robot_asset,
                                observation_hz=camera_hz,
                                camera_hz=camera_hz,
                                frequency_basis="source median camera interval; synchronous "
                                "diagnostic only; deployment timing remains unverified",
                                execution_profiles=profiles,
                            )
                        },
                    ),
                )
                create(specification, bundle, project=project_root(), timing_profile=timing_path)
        except (ValueError, OSError, RuntimeError) as error:
            export_error = str(error)
        hard = row.get("hard_constraints", {})
        receipt = {
            "candidate": identity,
            "scene": str(snapshot),
            "source_scene": row["scene"],
            "bundle": str(bundle) if bundle.is_dir() else None,
            "bundle_error": export_error,
            "initial_state": row.get("initial_state"),
            "method": row.get("versions", {}).get("method"),
            "inputs_sha256": {str(p): digest(p) for p in (Path(row["scene"]), *resources)},
            "metrics": row.get("metrics", {}),
            "selection": selection,
            "quality_deficits": {
                key: value
                for key, value in {
                    **dict.fromkeys(
                        (
                            "source_supported",
                            "full_replay",
                            "task_success",
                            "all_views",
                            "geometry_verified",
                            "policy_agreement",
                        )
                    ),
                    **hard,
                }.items()
                if value is not True
            },
            "scope": "contract/resources runnable; native quality and policy readiness "
            "remain measured separately",
            "deployment_timing": "unidentified; portable cadence is a source-clock diagnostic",
        }
        destination = self.path.parent / "experiments" / self.experiment / "best.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".new.json")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(destination)
        return {**receipt, "receipt": str(destination)}

    def previous_cost_s(self) -> float:
        """Continue per-round cost from a linked parent's last assessed candidate."""
        rows = self.rows()
        if rows:
            return rows[-1]["cumulative_s"]
        with Store(self.path) as store:
            parent = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='research_continuation' "
                "ORDER BY id DESC LIMIT 1",
                (self.experiment,),
            ).fetchone()
            if parent is None:
                return 0.0
            previous = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='recursion' "
                "ORDER BY id DESC LIMIT 1",
                (json.loads(parent[0])["parent_experiment"],),
            ).fetchone()
            return json.loads(previous[0])["cumulative_s"] if previous else 0.0

    def run_evidence(self, feedback: dict) -> dict:
        identities = set()

        def visit(node):
            if not isinstance(node, dict):
                return
            for key, value in node.items():
                if key == "run" and isinstance(value, str):
                    identities.add(value)
                elif key in {"runs", "successful_runs"} and isinstance(value, list):
                    identities.update(v for v in value if isinstance(v, str))
                else:
                    visit(value)

        visit(feedback)
        result = {}
        with Store(self.path) as store:
            for identity in sorted(identities):
                row = store.db.execute("SELECT * FROM runs WHERE id=?", (identity,)).fetchone()
                if row is None:
                    continue
                outcome = json.loads(row["result"]) if row["result"] else {}
                inputs = outcome.get("inputs", {})
                archive = self.path.parent / "runs" / identity / "source.zip"
                result[identity] = {
                    "capability": row["capability"],
                    "state": row["state"],
                    "source_archive_sha256": outcome.get("source_archive_sha256"),
                    "archive_verified": archive.is_file()
                    and digest(archive) == outcome.get("source_archive_sha256"),
                    "inputs_sha256": hashlib.sha256(
                        json.dumps(inputs, sort_keys=True).encode()
                    ).hexdigest(),
                    "outputs": outcome.get("outputs", {}),
                }
        return result

    def record(
        self,
        action: ResearchAction,
        feedback: dict,
        *,
        elapsed_s: float,
        cumulative_s: float,
        policy: RewardPolicy,
        versions: dict,
        component_metrics=None,
        minimum_gain=0,
    ) -> dict:
        if action.iteration is None:
            raise ValueError(
                "an evaluated recursion needs a defect, hypotheses and concrete change"
            )
        rows = self.rows()
        baseline = versions.get("baseline_candidate")
        parent = action.iteration.parent_candidate or next(
            (
                r["candidate"]
                for r in reversed(rows)
                if r["decision"] in {"retain", "advance", "progress", "baseline"}
            ),
            baseline,
        )
        if parent is not None and parent not in {baseline, *(r["candidate"] for r in rows)}:
            raise ValueError("iteration parent is outside this experiment's candidate lineage")
        candidate = candidate_fingerprint(action.scene)
        stage = feedback.get("assessed_stage", feedback.get("stage", "acceptance"))
        metrics, hard = summarize_metrics(feedback, cumulative_s)
        metrics.update(feedback.get("component_metrics", {}))
        baseline_record = next((r for r in rows if r["candidate"] == baseline), None)
        if baseline_record is None:
            with Store(self.path) as store:
                measured = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='baseline_assessment' "
                    "ORDER BY id DESC LIMIT 1",
                    (self.experiment,),
                ).fetchone()
            if measured:
                record = json.loads(measured[0])
                if record["candidate"] == baseline:
                    baseline_record = record
        parent_record = next(
            (r for r in reversed(rows) if r["candidate"] == parent), baseline_record
        )
        comparison = compare_progress(
            parent_record,
            {"metrics": metrics, "hard_constraints": hard},
            component_metrics=component_metrics,
            minimum_gain=minimum_gain,
        )
        # Same effective world is revalidation, even when metadata or stage changed.
        evidence = self.run_evidence(feedback)
        native_validation = any(
            e["capability"] == "isaac" and e["state"] == "completed" and e["archive_verified"]
            for e in evidence.values()
        )
        effective = (
            (
                feedback.get("reconstruction_valid") is True
                or feedback.get("measurement_valid") is True
            )
            and bool(native_validation)
            and candidate != baseline
            and not any(r["candidate"] == candidate for r in rows)
        )
        record = {
            "round": len(rows) + 1,
            "candidate": candidate,
            "parent": parent,
            "scene": str(action.scene),
            "initial_state": str(action.initial_state) if action.initial_state else None,
            "scene_sha256": digest(action.scene),
            "stage": stage,
            "intent": action.iteration.model_dump(mode="json"),
            "elapsed_s": elapsed_s,
            "cumulative_s": cumulative_s,
            "metrics": metrics,
            "hard_constraints": hard,
            "reward": evaluate_reward(metrics, hard, policy),
            "research_progress": comparison["progress"],
            "progress_comparison": comparison,
            "stage_reward": {
                **evaluate_reward(metrics, hard, policy.stage_profiles[stage]),
                "scope": "stage progress only; never substitutes for final gated quality",
            }
            if stage in policy.stage_profiles
            else None,
            "delta_baseline": deltas(baseline_record["metrics"], metrics)
            if baseline_record
            else {},
            "delta_previous": deltas(rows[-1]["metrics"], metrics) if rows else {},
            "stage_passed": feedback.get("stage_passed"),
            "quality_improved": feedback.get("quality_improved", feedback.get("improved")),
            "decision": (
                "reject"
                if not comparison["allowed"]
                or feedback.get("measurement_valid", feedback.get("reconstruction_valid")) is False
                else "progress"
                if comparison["improved"]
                and feedback.get("measurement_valid", feedback.get("reconstruction_valid")) is True
                else "retain"
                if feedback.get("quality_improved", feedback.get("improved")) is True
                else "advance"
                if feedback.get("stage_passed") is True
                else "progress"
                if feedback.get("improved") is True
                else "baseline"
                if feedback.get("baseline") is True
                else "reject"
            ),
            "reason": feedback.get(
                "reason",
                feedback.get("fit_feedback", {}).get("failures", "host assessment recorded"),
            ),
            "effective": effective,
            "reconstruction_valid": feedback.get("reconstruction_valid") is True,
            "measurement_valid": feedback.get(
                "measurement_valid", feedback.get("reconstruction_valid")
            )
            is True,
            "versions": versions,
            "run_evidence": evidence,
            "evidence": {
                k: feedback[k]
                for k in ("run", "scene_sha256", "initial_state_sha256")
                if k in feedback
            },
        }
        with Store(self.path) as store:
            store.event(self.experiment, "recursion", record)
        return record
