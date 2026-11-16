"""Small evidence-backed recovery decisions for the existing scene loop."""

from __future__ import annotations

from arise.rsi.protocol import ResearchAction


def recover_stall(loop, reason, feedback, experiment, directory, closed):
    search = loop.search
    if len(search.state.get("evidence_scopes", [])) >= search.limits.max_evidence_branches:
        return None
    latest = search.state.get("latest_full_replay")
    if not latest or latest.get("task_success") is True:
        return None
    intervention = search.state.get("current_intervention")
    if not intervention and loop.policy and loop.policy.reviewer:
        loop._expert(
            ResearchAction(
                kind="review",
                route="stalled-physical-recovery",
                rationale="Choose one executable structural repair or discriminating offline "
                "measurement for this first physical divergence. Preserve the working prefix "
                "and best runnable parent; deliver a decision checkpoint "
                "before optional deep work.",
            ),
            feedback,
            experiment,
            directory,
            closed,
        )
        intervention = search.state.get("current_intervention")
    used = {row["identity"] for row in search.state.get("evidence_scopes", [])}
    review_id = "review:" + intervention["review_id"] if intervention else None
    identity = review_id if review_id and review_id not in used else "native:" + str(latest["run"])
    plan = {
        "trigger": reason,
        "evidence": identity,
        "latest_full_replay": latest,
        "best_runnable_parent": search.state.get("best_successful_replay") or latest,
        "last_hypothesis": search.state.get("last_iteration_intent"),
        "closed_hypotheses": closed.copy(),
        "intervention": intervention,
        "next_action": "Use the cited new evidence to submit one changed executable "
        "candidate or discriminating measurement with an iteration intent. Keep the working "
        "prefix, state the expected observation and falsifier, then verify full R. "
        "A route rename or unchanged input cannot renew this bounded opportunity.",
        "scope": "Finite recovery under the original deadline, costs and route history; "
        "not a measured gain or a new experiment budget",
    }
    if not search.evidence_branch(identity, plan):
        return None
    loop.reviews.event("scientific_recovery_started", plan)
    return {"state": "recovery_ready", "recovery": plan}
