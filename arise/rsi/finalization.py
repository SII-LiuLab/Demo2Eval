"""Shared full fitting capture and grading; no optimizer or independent-test access."""

from __future__ import annotations

import json
from pathlib import Path

from arise.domain.contracts import SceneSpec, read_contract
from arise.runtime.provenance import digest


def verify_records(records):
    for record in records.values():
        for path, sha in record.get("artifacts", {}).items():
            if not Path(path).is_file() or digest(Path(path)) != sha:
                raise ValueError("checkpoint native evidence changed or disappeared")


def finalize_fitting(
    self,
    source: Path,
    directory: Path,
    *,
    initial_state: Path | None = None,
    candidate_identity: str,
    completion_check,
    visual_check,
):
    """Full fitting capture only; the study owns independent selection/final sources."""
    from arise.rsi.reward import evaluate_reward, summarize_metrics
    from arise.runtime.store import Store

    self.prepare(source, initial_state=initial_state)
    saved = getattr(self, "candidate_evidence", {}).get(
        candidate_identity, getattr(self, "records", {})
    )
    verify_records(saved)
    episode = self.episodes[self.template.case]
    scene = read_contract(source, SceneSpec)
    directory.mkdir(parents=True, exist_ok=True)
    capture = directory / "capture.json"
    identity = {
        "scene": digest(source),
        "initial_state": digest(initial_state) if initial_state else None,
        "frozen": self.frozen.identity,
    }
    if capture.is_file():
        cached = json.loads(capture.read_text())
        if cached["identity"] != identity:
            raise ValueError("reserved capture inputs changed")
        result = cached["result"]
        verify_records({"capture": result})
    else:
        result = self.frozen.evaluate.phase(
            scene, episode, directory, "appearance", frames=None, capture_buffers=True
        )
        if result["valid"]:
            capture.write_text(json.dumps({"identity": identity, "result": result}, indent=2))
    if not result["valid"]:
        return {"complete": False, "research_complete": False, "failure": result}
    visual = self.frozen.evaluate.score(
        episode,
        directory,
        diagnostic=False,
        views=tuple(s.name for s in scene.sensors),
        identity=scene.case,
    )
    feedback = {
        "physical": result["report"],
        "visual": visual,
        "fit_feedback": saved.get("calibration", {}).get("source_evidence", {}),
        "repeatability_verified": saved.get("physics", {}).get("passed") is True,
    }
    import time

    elapsed = time.time() - self.study_started_unix_s
    metrics, hard = summarize_metrics(feedback, elapsed)
    full = {
        "valid": True,
        "complete_task_success": hard["task_success"] is True,
        "physical": result["report"],
        "visual": visual,
    }
    failures = completion_check(full, self.frozen.policy, self.physical_limits(scene))
    hard["all_views"] = visual.get("all_views") is True and set(visual.get("views", {})) == {
        s.name for s in scene.sensors
    }
    hard["visual_pass"] = (
        not visual_check(visual, self.frozen.policy, self.physical_limits(scene))
        if hard["all_views"]
        else None
    )
    reward = evaluate_reward(metrics, hard, self.study_reward_policy)
    for fact in ("source_supported", "repeatability_verified", "all_views"):
        if hard.get(fact) is not True:
            failures.append(fact + " missing or failed")
    from arise.rsi.progress import observable_reward, research_progress

    observable = observable_reward(metrics, hard, self.study_reward_policy)
    observable_failures = list(failures)
    if not observable["eligible"] or observable["reward"] is None:
        observable_failures.append("observable gated quality missing or failed")
    if hard.get("geometry_verified") is not True:
        failures.append("geometry_verified missing or failed")
    if not reward["eligible"] or reward["reward"] is None:
        failures.append("final gated quality missing or failed")

    evaluation = {
        "complete": not failures,
        "observable_reconstruction_complete": not observable_failures,
        "observable_reward": observable,
        "observable_scope": observable["scope"],
        "observable_failures": observable_failures,
        "geometry_verified": hard.get("geometry_verified"),
        "research_progress": research_progress(metrics, hard),
        "physical_task_success": hard["task_success"],
        "visual_pass": hard["visual_pass"],
        "policy_ready": None,
        "research_complete": not failures,
        "attempt_closed": True,
        "scene": str(source),
        "candidate": candidate_identity,
        "scene_sha256": digest(source),
        "target_sources": result["report"].get("target_sources"),
        "initial_state": str(initial_state) if initial_state else None,
        "run": result["run"],
        "metrics": metrics,
        "hard_constraints": hard,
        "reward": reward,
        "target_failures": failures,
        "directory": str(directory),
        "native_videos": [str(p) for p in sorted(directory.glob("*.mp4"))],
        "scope": "complete fitting capture; independent sources remain study-owned",
    }
    if getattr(self, "review_cameras", ()):
        from arise.rendering.media import paired_review

        try:
            bundle = self.frozen.evaluate.recording(episode, scene.case)
            evaluation["review_images"] = paired_review(
                bundle, directory, self.review_cameras, directory / "review"
            ).get("images", [])
        except (ValueError, OSError, KeyError) as error:
            evaluation["visual_evidence_error"] = str(error)
    with Store(self.frozen.root / "ledger.sqlite") as store:
        store.event(self.study_experiment, "scene_final_evaluation", evaluation)
    return evaluation
