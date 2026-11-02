"""One compact ledger row per evaluated candidate; tool turns do not count as recursion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from arise.rsi.progress import compare_progress
from arise.rsi.protocol import ResearchAction
from arise.rsi.reward import RewardPolicy, evaluate_reward, flatten_metrics, summarize_metrics
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def candidate_fingerprint(path: Path) -> str:
    value = yaml.safe_load(path.read_text())
    resources = {}

    def semantic(node):
        if isinstance(node, dict):
            if {"asset", "sha256", "world_frame"} <= node.keys():
                for name in ("asset", "render_recipe"):
                    if node.get(name):
                        resource = Path(node[name]).resolve()
                        resources[str(resource)] = digest(resource)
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
            for name in node.get("collision_sources", ()):
                resource = Path(name).resolve()
                resources[str(resource)] = digest(resource)
            return {k: semantic(v) for k, v in node.items() if k not in {"version", "provenance"}}
        if isinstance(node, list):
            return [semantic(v) for v in node]
        return node

    content = semantic(value)
    return hashlib.sha256(json.dumps([content, resources], sort_keys=True).encode()).hexdigest()


def deltas(old: dict, new: dict) -> dict:
    before, after = flatten_metrics(old), flatten_metrics(new)
    return {
        k: after[k] - before[k] if before.get(k) is not None and after.get(k) is not None else None
        for k in before.keys() | after.keys()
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
        comparison = compare_progress(parent_record, {"metrics": metrics, "hard_constraints": hard})
        # Same effective world is revalidation, even when metadata or stage changed.
        evidence = self.run_evidence(feedback)
        native_validation = any(
            e["capability"] == "isaac" and e["state"] == "completed" and e["archive_verified"]
            for e in evidence.values()
        )
        effective = (
            feedback.get("reconstruction_valid") is True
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
                if not comparison["allowed"] or feedback.get("reconstruction_valid") is False
                else "progress"
                if comparison["improved"] and feedback.get("reconstruction_valid") is True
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
