"""Replay recovery bookkeeping, independent of quality targets and CLI lifetime."""

from __future__ import annotations

import json
import time

from arise.rsi.evidence import physical_constraints, replay_status


def record_failure(state, feedback, interval):
    """One native execution counts once; partial probes and plant runs are different evidence."""
    report = feedback.get("fit_feedback", {}).get("physical", {})
    if report.get("execution_profile") in {"plant", "policy"}:
        return False
    facts = physical_constraints(report)
    if facts.get("full_replay") is not True:
        return False
    identity = (
        feedback.get("run")
        or feedback.get("fit_feedback", {}).get("run")
        or feedback.get("candidate")
        or report.get("scene_sha256")
    )
    if identity is None:
        return False
    seen = state.setdefault("observed_replay_runs", list(state.get("failure_runs", [])))
    if identity in seen or feedback.get("cached") or feedback.get("reused_physics"):
        return False
    seen.append(identity)
    state["full_replay_attempts"] = state.get("full_replay_attempts", 0) + 1
    # A measured native failure is an evaluation, never a quality improvement.
    state["last_native_replay_unix_s"] = time.time()
    state["unassessed_turns"] = 0
    if state.get("method_scope"):
        state["method_scope"]["unassessed_anchor"] = 0
    if state.get("evidence_scope"):
        state["evidence_scope"]["unassessed_anchor"] = 0
    components = feedback.get("fit_feedback", {}).get("diagnosis", {}).get("task_components", {})
    latest = {
        "run": identity,
        "scene": feedback.get("scene"),
        "initial_state": feedback.get("initial_state"),
        "report_path": feedback.get("report_path"),
        "execution_profile": report.get("execution_profile"),
        "target_sources": report.get("target_sources"),
        "source_duration_s": report.get("source_duration_s"),
        "duration_s": report.get("duration_s"),
        "task_success": facts.get("task_success"),
        "status": replay_status(report),
        "integrity": {
            k: facts.get(k)
            for k in (
                "legal_control",
                "no_state_injection",
                "no_hidden_binding",
                "collision_verified",
            )
        },
        "failure_components": components.get("failure_components"),
        "task_components": components,
        "repair_intent": state.get("last_iteration_intent"),
        "first_divergence": (state.get("last_iteration_intent") or {}).get("first_divergence"),
        "working_prefix": (state.get("last_iteration_intent") or {}).get("working_prefix", []),
        "ruled_out": (state.get("last_iteration_intent") or {}).get("ruled_out", []),
        "next_experiment": (state.get("last_iteration_intent") or {}).get("next_step"),
        "localization": "Read matched source frames, native contact times and trajectory; "
        "a failed terminal predicate alone does not identify the first divergence.",
    }
    state["latest_full_replay"] = latest
    if state.get("first_full_replay_unix_s") is None:
        state["first_full_replay_unix_s"] = state["last_native_replay_unix_s"]
    if facts.get("task_success") is True:
        state["observed_successful_replay"] = latest.copy()
        if latest["status"]["replay_accepted"] is True:
            state["best_successful_replay"] = latest.copy()
            state.setdefault("first_accepted_replay_unix_s", state["last_native_replay_unix_s"])
        state["failed_full_replays"] = 0
        return False
    if facts.get("task_success") is not False:
        return False
    state.setdefault("first_physical_failure", latest.copy())
    state.setdefault("failure_runs", []).append(identity)
    count = state.get("failed_full_replays", 0) + 1
    state["failed_full_replays"] = count
    return bool(interval and count % interval == 0)


def replay_objective(state):
    """One fitting-only task reminder survives errors, review and session rollover."""
    return {
        "primary_goal": "Complete source-grounded physical task replay; faithfully reproduce "
        "a failed source and retain uncertainty when its outcome is unknown.",
        "latest_full_replay": state.get("latest_full_replay"),
        "best_successful_replay": state.get("best_successful_replay"),
        "observed_successful_replay": state.get("observed_successful_replay"),
        "recovery_plan": state.get("recovery_plan"),
        "first_full_replay_unix_s": state.get("first_full_replay_unix_s"),
        "first_accepted_replay_unix_s": state.get("first_accepted_replay_unix_s"),
        "full_replay_attempts": state.get("full_replay_attempts", 0),
        "next_action": "Use the first physical divergence to choose an executable repair or "
        "discriminating measurement, then rerun the full source clock. Review, method "
        "publication, local contact and lifecycle completion do not replace task success.",
        "scope": "Historical fitting observations bound to each run, scene and reference; "
        "not acceptance of the current changed candidate or policy/held-out evidence.",
    }


def recovery_signature(tools, method=None):
    return json.dumps(
        {
            "method": method.pin.model_dump() if method else None,
            "capabilities": {name: m.pin.model_dump() for name, m in tools.capabilities.items()},
        },
        sort_keys=True,
    )
