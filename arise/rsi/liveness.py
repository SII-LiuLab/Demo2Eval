"""Persistent, host-owned limits on unproductive search; not a tool-order planner."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from arise.rsi.config import SearchLimits
from arise.rsi.protocol import ResearchAction
from arise.rsi.records import candidate_fingerprint
from arise.rsi.tools import ARGUMENTS
from arise.runtime.provenance import digest


def unassessed_seconds(state, now=None, *, active_wait=None):
    """Share interval accounting between the controller and its read-only report."""
    now = time.time() if now is None else now
    start = max(
        state["last_assessment_unix_s"],
        state.get("last_native_replay_unix_s", 0),
        state.get("method_scope", {}).get("started", 0),
    )
    waits = list(state.get("managed_waits", {}).values())
    if active_wait:
        waits.append({"started": active_wait, "ended": now})
    intervals = sorted(
        (max(start, row["started"]), min(now, row["ended"]))
        for row in waits
        if row["ended"] > start and row["started"] < now
    )
    excluded, right = 0.0, start
    for left, end in intervals:
        excluded += max(0.0, end - max(left, right))
        right = max(right, end)
    return max(0.0, now - start - excluded)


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
        values = vars(arguments)
        if action.tool.name in {"native.physics", "native.response", "control.fit"}:
            values = {k: v for k, v in values.items() if k != "basis"}
        payload = ["tool", action.tool.name, source(values)]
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
        branch = self.state.get("evidence_scope")
        if branch and (
            self.state["unassessed_turns"] - branch["unassessed_anchor"]
            < self.limits.evidence_branch_turns
            and self.state["unimproved_assessments"] - branch["unimproved_anchor"]
            < self.limits.evidence_branch_assessments
            and time.time() - branch["started"] < min(1800, self.limits.max_unassessed_seconds)
        ):
            return None
        scope = self.state.get("method_scope", {})
        if (
            self.state["unassessed_turns"] - scope.get("unassessed_anchor", 0)
            >= self.limits.max_unassessed_turns
        ):
            return "assessment_overdue"
        if self.active_unassessed_seconds() >= self.limits.max_unassessed_seconds:
            return "assessment_overdue_time"
        if (
            self.state["unimproved_assessments"] - scope.get("unimproved_anchor", 0)
            >= self.limits.max_unimproved_assessments
        ):
            return "no_measured_improvement"
        return None

    def evidence_branch(self, identity: str, plan: dict):
        """New native/source/expert evidence gets a finite test, with history intact."""
        history = self.state.setdefault("evidence_scopes", [])
        if len(history) >= self.limits.max_evidence_branches or any(
            row["identity"] == identity for row in history
        ):
            return False
        scope = {
            "identity": identity,
            "started": time.time(),
            "plan": plan,
            "unassessed_anchor": self.state["unassessed_turns"],
            "unimproved_anchor": self.state["unimproved_assessments"],
            "first_action_pending": True,
        }
        history.append(scope.copy())
        self.state["evidence_scope"] = scope
        self.state["recovery_plan"] = plan
        return True

    def method_branch(self, version: str):
        """A compared new program gets a test scope, never a new clock/cost or invented gain."""
        history = self.state.setdefault("method_scopes", [])
        if any(row["version"] == version for row in history):
            return False
        scope = {
            "version": version,
            "started": time.time(),
            "unassessed_anchor": self.state["unassessed_turns"],
            "unimproved_anchor": self.state["unimproved_assessments"],
        }
        history.append(scope.copy())
        self.state["method_scope"] = scope
        return True

    def credit_wait(self, identity: str, started: float, ended: float, *, reason: str):
        """Exclude attested managed waits from search, never from the experiment clock."""
        if not identity or not all(math.isfinite(v) for v in (started, ended)) or ended < started:
            raise ValueError("managed wait requires an identity and finite ordered timestamps")
        waits = self.state.setdefault("managed_waits", {})
        waits.setdefault(identity, {"started": started, "ended": ended, "reason": reason})

    def active_unassessed_seconds(self):
        return unassessed_seconds(self.state)

    def admit(
        self, action: ResearchAction, receipt: Path, *, stage: str = "acceptance"
    ) -> dict | None:
        if action.kind in {"handoff", "finish"}:
            return None
        key = action_identity(action)
        if action.kind == "assess":
            # The host may advance the same world through distinct staged checks.
            key = hashlib.sha256(json.dumps([key, stage]).encode()).hexdigest()
        branch = self.state.get("evidence_scope", {})
        if branch.get("first_action_pending") and action.kind not in {
            "review",
            "handoff",
            "finish",
        }:
            if action.iteration is None or key in self.state["actions"]:
                return {
                    "state": "recovery_needs_experiment",
                    "reason": "Recovery requires a concrete iteration intent "
                    "and changed executable inputs",
                    "plan": branch["plan"],
                    "next_action": "State the parent, competing causes, change, "
                    "prediction and next test; "
                    "submit a new owned candidate or discriminating measurement, or hand off.",
                }
            branch["first_action_pending"] = False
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
        if kind == "finish" and feedback.get("workflow_complete") is True:
            # Exporting a bounded owner checkpoint may carry old or stale feedback.
            # It is lifecycle completion, not another scientific measurement.
            return
        self.state["unassessed_turns"] = 0
        if self.state.get("method_scope"):
            self.state["method_scope"]["unassessed_anchor"] = 0
        if self.state.get("evidence_scope"):
            self.state["evidence_scope"]["unassessed_anchor"] = 0
        self.state["last_assessment_unix_s"] = time.time()
        self.state["managed_waits"] = {}
        comparison = feedback.get("recursion", {}).get("progress_comparison")
        improved = (
            comparison.get("allowed") is True and comparison.get("improved") is True
            if comparison is not None
            else feedback.get("quality_improved", feedback.get("improved")) is True
        )
        if improved:
            self.state["unimproved_assessments"] = 0
            if self.state.get("method_scope"):
                self.state["method_scope"]["unimproved_anchor"] = 0
            self.state.pop("evidence_scope", None)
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
        since = max(
            self.state["last_assessment_unix_s"],
            self.state.get("last_native_replay_unix_s", 0),
            self.state.get("method_scope", {}).get("started", 0),
        )
        return {
            "unassessed_turns": self.state["unassessed_turns"],
            "unimproved_assessments": self.state["unimproved_assessments"],
            "assessment_time_left_s": max(
                0,
                self.limits.max_unassessed_seconds - self.active_unassessed_seconds(),
            ),
            "managed_wait_excluded_s": max(
                0.0,
                time.time() - since - self.active_unassessed_seconds(),
            ),
            "last_assessment_unix_s": self.state["last_assessment_unix_s"],
            "last_native_replay_unix_s": self.state.get("last_native_replay_unix_s"),
            "raw_assessment_age_s": time.time() - self.state["last_assessment_unix_s"],
            "method_scope": self.state.get("method_scope"),
            "evidence_scope": self.state.get("evidence_scope"),
            "limits": self.limits.model_dump(),
            "scope": "managed execution/review waits are excluded from search inactivity only; "
            "original experiment wall and costs remain charged; waits are not measured progress",
        }
