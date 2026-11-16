"""Independent whole-agent comparison through the existing scene controller."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Literal

from arise.domain.contracts import Contract, read_contract
from arise.rsi.methods.config import MethodPin
from arise.runtime.provenance import digest
from arise.runtime.store import Store


class SceneCheck(Contract):
    harness: Path
    group: str
    workbench: Path
    agent: Path
    policy: Path
    experiment_prefix: str
    baseline: MethodPin
    target_stage: Literal["complete", "research-progress"] = "complete"
    baseline_archive_sha: str
    images: tuple[Path, ...] = ()
    baseline_from_study: bool = False
    resume_search_from: str | None = None


def scene_experiment(check: SceneCheck, definition: dict, identity: str) -> str:
    if definition["archive_sha"] == check.baseline_archive_sha:
        return f"{check.experiment_prefix}-v0-{check.group}"
    # A suite adoption is a comparison alias for the same published archive.
    canonical = definition.get("adopted_release", {}).get("version", identity)
    return f"{check.experiment_prefix}-trial-{canonical[:10]}-{check.group}"


def completed_study_baseline(check: SceneCheck, experiment: str) -> bool:
    """Reuse a completed baseline by reference instead of reopening its frozen scope."""
    if not check.baseline_from_study:
        return False
    with Store(check.workbench / "ledger.sqlite") as store:
        row = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='scene_final_evaluation' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
        if row is None:
            return False
        evaluation = json.loads(row[0])
        job = store.db.execute(
            "SELECT state,result FROM runs WHERE id=?", (evaluation.get("run"),)
        ).fetchone()
        if job is None or job["state"] != "completed":
            return False
        for path, sha in json.loads(job["result"]).get("outputs", {}).items():
            if not Path(path).is_file() or digest(Path(path)) != sha:
                raise ValueError("completed study baseline evidence changed")
    return True


def summarize_session(
    workbench: Path,
    experiment: str,
    target_stage: str = "complete",
    *,
    component_metrics=None,
    minimum_gain=0,
) -> dict:
    """Report operational failure separately from unmeasured physical quantities."""
    from arise.rsi.progress import compare_progress, research_progress
    from arise.rsi.records import RecursionLedger
    from arise.rsi.reward import flatten_metrics

    rows = RecursionLedger(workbench / "ledger.sqlite", experiment).rows()
    with Store(workbench / "ledger.sqlite") as store:
        outcome = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='research_result' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
        delivery = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='scene_final_evaluation' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
        baseline = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='baseline_assessment' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
    if baseline:
        rows = [json.loads(baseline[0]), *rows]
    result = json.loads(outcome[0]) if outcome else {}
    final = json.loads(delivery[0]) if delivery else {}
    eligible = [
        r
        for r in rows
        if r.get("reward", {}).get("eligible") and r["reward"].get("reward") is not None
    ]
    best = max(eligible, key=lambda r: r["reward"]["reward"], default=None)
    if target_stage == "research-progress":
        best = None
        for row in rows:
            current = {
                "metrics": row.get("metrics", {}),
                "hard_constraints": row.get("hard_constraints", {}),
            }
            previous = (
                {
                    "metrics": best.get("metrics", {}),
                    "hard_constraints": best.get("hard_constraints", {}),
                }
                if best
                else None
            )
            verdict = compare_progress(
                previous, current, component_metrics=component_metrics, minimum_gain=minimum_gain
            )
            if verdict["allowed"] and (best is None or verdict["improved"]):
                best = row
    hard = final.get("hard_constraints", best.get("hard_constraints", {}) if best else {})
    reward = final.get("reward", best.get("reward", {}) if best else {})
    measured = final.get("metrics", best.get("metrics", {}) if best else {})
    if target_stage == "research-progress" and best and not final:
        hard = best.get("hard_constraints", {})
        measured = best.get("metrics", {})
    valid_trials = [r for r in rows if r.get("reconstruction_valid")]
    infrastructure = result.get("state") in {
        "needs_input",
        "protocol_failed",
        "interrupted",
        "yielded",
    } or (
        result.get("state") == "agent_failed"
        and result.get("error") != "experiment_budget_exhausted"
    )
    known = bool(valid_trials or final or baseline) and not infrastructure
    accepted = known and reward.get("eligible") is True and reward.get("reward") is not None
    # Zero means no proved acceptable reconstruction within the budget. A physical
    # task that was never run remains None in hard_constraints, never "failed".
    metrics = {
        "proved_reconstruction": int(accepted),
        "task_success": int(hard["task_success"]) if hard.get("task_success") is not None else None,
        "effective_candidates": sum(r.get("effective") is True for r in rows),
        "charged_wall_s": result.get("budget", {}).get("elapsed_s"),
        "ssim_worst": measured.get("visual", {}).get("ssim_worst"),
        "lpips_worst": measured.get("visual", {}).get("lpips_worst"),
        "foreground_lpips_mean": measured.get("visual", {}).get("foreground_lpips_mean"),
        "background_lpips_mean": measured.get("visual", {}).get("background_lpips_mean"),
    }
    progress = research_progress(measured, hard)
    if target_stage == "research-progress":
        metrics.update(flatten_metrics(measured))
        accepted = known and progress["promotion_allowed"]
    return {
        "research_progress": progress if target_stage == "research-progress" else {},
        "evidence": {"raw_metrics": measured},
        "known": known,
        "accepted": accepted,
        "score": (
            progress["utility"]
            if target_stage == "research-progress"
            else reward["reward"]
            if accepted
            else 0.0
        )
        if known
        else None,
        "metrics": metrics,
        "hard_constraints": hard,
        "scope": "whole scene-agent execution under the frozen case budget; observable "
        "source quality only, independent 3D geometry remains unknown; session " + experiment,
    }


def verify(preparation: Path, reference: Path, evidence: Path, output: Path):
    from arise.rsi.controller import run_scene
    from arise.rsi.methods.pipeline import PipelineReport

    check = read_contract(reference, SceneCheck)
    selected = json.loads(os.environ["ARISE_EVALUATED_METHOD"])
    if (check.target_stage == "research-progress") != (
        selected.get("target_stage") == "research-progress"
    ):
        raise ValueError("scene check and method suite differ in research-progress scope")
    pin = MethodPin(name=selected["name"], version=selected["version"])
    with Store(check.workbench / "ledger.sqlite") as store:
        row = store.db.execute(
            "SELECT definition FROM candidates WHERE id=?", (pin.version,)
        ).fetchone()
    if row is None:
        raise ValueError("missing host-selected method archive")
    definition = json.loads(row[0])
    if definition.get("method_suite") != selected["suite"]:
        raise ValueError("whole-agent evaluator received another method suite")
    experiment = scene_experiment(check, definition, pin.version)
    baseline = definition["archive_sha"] == check.baseline_archive_sha
    adopted = (
        MethodPin.model_validate(definition["adopted_release"])
        if definition.get("adopted_release")
        else None
    )
    if not (baseline and completed_study_baseline(check, experiment)):
        run_scene(
            workbench=check.workbench,
            harness=check.harness,
            group=check.group,
            experiment=experiment,
            **(
                {"resume_search_from": check.resume_search_from}
                if baseline and check.resume_search_from
                else {}
            ),
            agent_config=check.agent,
            policy_path=check.policy,
            method=check.baseline if baseline else adopted or pin,
            final_test=False,
            evaluation_suite=None if baseline or adopted else selected["suite"],
            images=check.images,
            learn_experience=None if baseline and check.baseline_from_study else False,
        )
    from arise.rsi.config import ResearchPolicy

    policy = read_contract(check.policy, ResearchPolicy)
    report = PipelineReport.model_validate(
        summarize_session(
            check.workbench,
            experiment,
            check.target_stage,
            component_metrics=policy.progress_components,
            minimum_gain=policy.progress_minimum_gain,
        )
    )
    output.write_text(report.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preparation", "reference", "evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    verify(args.preparation, args.reference, args.evidence, args.output)


if __name__ == "__main__":
    main()


def host_bootstrap(repository: Path) -> str:
    """For validator argv -c: canonical controller identity, frozen native/model workers."""
    return (
        "import sys; sys.path.insert(0, " + repr(str(repository.resolve())) + "); "
        "from arise.rsi.methods.scene import main; main()"
    )
