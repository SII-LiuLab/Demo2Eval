"""Persistent, host-owned limits on unproductive search; not a tool-order planner."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from arise.rsi.config import SearchLimits
from arise.rsi.protocol import ResearchAction
from arise.rsi.records import candidate_fingerprint
from arise.rsi.tools import ARGUMENTS
from arise.runtime.provenance import digest


def action_identity(action: ResearchAction) -> str:
    """Ignore route prose/output names; changed input bytes count as a new experiment.

    Large files/directories use stat identities to avoid recursively scanning model/data
    trees in the supervisor. These are liveness heuristics, not evidence/certification
    hashes; the runner and assessor still own their complete provenance checks.
    """

    def source(value):
        if isinstance(value, Path):
            path = value.resolve()
            if path.is_file():
                stat = path.stat()
                if stat.st_size <= 2**20:
                    return {"bytes": digest(path)}
                return {"path": str(path), "size": stat.st_size, "mtime": stat.st_mtime_ns}
            return str(path)
        if isinstance(value, dict):
            return {k: source(v) for k, v in value.items() if k != "destination"}
        if isinstance(value, (list, tuple)):
            return [source(v) for v in value]
        return value

    if action.kind == "tool":
        if action.tool.name not in ARGUMENTS:
            raise ValueError("unregistered high-level tool: " + action.tool.name)
        arguments = ARGUMENTS[action.tool.name].model_validate(action.tool.arguments)
        payload = ["tool", action.tool.name, source(vars(arguments))]
    elif action.kind in {"assess", "finish", "return"}:
        payload = [
            action.kind,
            candidate_fingerprint(action.scene),
            source(action.initial_state),
        ]
    elif action.kind == "job":
        payload = ["job", action.job.capability, source(action.job.inputs), action.job.argv]
    else:
        payload = [action.kind, action.target_stage]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class SearchWatchdog:
    def __init__(self, limits: SearchLimits, state: dict | None = None):
        self.limits = limits
        self.state = state or {
            "unassessed_turns": 0,
            "unimproved_assessments": 0,
            "actions": {},
            "last_assessment_unix_s": time.time(),
        }

    def begin_turn(self):
        self.state["unassessed_turns"] += 1

    def stop_reason(self) -> str | None:
        if self.state["unassessed_turns"] >= self.limits.max_unassessed_turns:
            return "assessment_overdue"
        if time.time() - self.state["last_assessment_unix_s"] >= self.limits.max_unassessed_seconds:
            return "assessment_overdue_time"
        if self.state["unimproved_assessments"] >= self.limits.max_unimproved_assessments:
            return "no_measured_improvement"
        return None

    def admit(
        self, action: ResearchAction, receipt: Path, *, stage: str = "acceptance"
    ) -> dict | None:
        if action.kind in {"handoff", "finish"}:
            return None
        key = action_identity(action)
        if action.kind == "assess":
            # The host may advance the same world through distinct staged checks.
            key = hashlib.sha256(json.dumps([key, stage]).encode()).hexdigest()
        row = self.state["actions"].setdefault(key, {"count": 0, "receipt": str(receipt)})
        if row["count"] >= self.limits.max_repeated_actions:
            return {
                "state": "repeated_action",
                "reason": "unchanged action/input already attempted; relabeling is no progress",
                "previous_feedback": row["receipt"],
                "next_action": "change inputs, assess, try another hypothesis or hand off",
            }
        row.update(count=row["count"] + 1, receipt=str(receipt))
        return None

    def assessed(self, feedback: dict, *, kind: str = "assess"):
        # Only called after the host has a measured assessment, never on transport,
        # malformed candidate or tool success. All improvement flags are host-owned.
        if kind not in {"assess", "finish"}:
            return
        self.state["unassessed_turns"] = 0
        self.state["last_assessment_unix_s"] = time.time()
        comparison = feedback.get("recursion", {}).get("progress_comparison")
        improved = (
            comparison.get("allowed") is True and comparison.get("improved") is True
            if comparison is not None
            else feedback.get("quality_improved", feedback.get("improved")) is True
        )
        if improved:
            self.state["unimproved_assessments"] = 0
            self.state["actions"] = {}
        else:
            self.state["unimproved_assessments"] += 1

    def deferred(self, action, *, stage="acceptance"):
        # A job which never executed tested no hypothesis. Time/turn limits still apply.
        key = action_identity(action)
        if action.kind == "assess":
            key = hashlib.sha256(json.dumps([key, stage]).encode()).hexdigest()
        row = self.state["actions"].get(key)
        if row:
            row["count"] = max(0, row["count"] - 1)

    def brief(self) -> dict:
        return {
            "unassessed_turns": self.state["unassessed_turns"],
            "unimproved_assessments": self.state["unimproved_assessments"],
            "assessment_time_left_s": max(
                0,
                self.limits.max_unassessed_seconds
                - (time.time() - self.state["last_assessment_unix_s"]),
            ),
            "limits": self.limits.model_dump(),
            "scope": "process success and heartbeat do not imply measured search progress",
        }
