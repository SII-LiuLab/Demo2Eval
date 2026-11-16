"""Evaluation-grade SimReady: fixed policy, condition distribution, deployment and task."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictBool, model_validator

from arise.domain.contracts import Contract, Finite

MAX_REVIEW_IMAGES = 24


class ResourcePin(Contract):
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PolicyIdentity(Contract):
    name: str = Field(min_length=1)
    checkpoint: ResourcePin
    normalization: ResourcePin
    preprocessing: ResourcePin
    inference: ResourcePin


class EvaluationCondition(Contract):
    id: str = Field(min_length=1)
    episode: str = Field(min_length=1)
    layout: ResourcePin
    weight: Finite = Field(gt=0, le=1)
    split: Literal["fit", "validation", "test"]
    group: str = "nominal"


class EvaluationScope(Contract):
    version: Literal["simready-scope-1"] = "simready-scope-1"
    name: str = Field(min_length=1)
    task: str = Field(min_length=1)
    policies: tuple[PolicyIdentity, ...] = Field(min_length=1)
    conditions: tuple[EvaluationCondition, ...] = Field(min_length=1)
    embodiment: ResourcePin
    deployment: ResourcePin
    predicate: ResourcePin
    sr_tolerance: Finite = Field(gt=0, lt=1)
    confidence: Finite = Field(default=0.95, gt=0.5, lt=1)
    policy_rollout_limit: int = Field(default=2, ge=0)
    policy_evaluation_limit: int = Field(default=2, ge=0)
    policy_batch_limit: int = Field(default=1, ge=1)
    sampling: Literal["independent-conditional-trials", "unverified"] = "unverified"

    @model_validator(mode="after")
    def fixed_distribution(self):
        if len({p.name for p in self.policies}) != len(self.policies):
            raise ValueError("policy identities must be unique")
        if len({c.id for c in self.conditions}) != len(self.conditions):
            raise ValueError("condition identities must be unique")
        splits: dict[str, set[str]] = {}
        for condition in self.conditions:
            splits.setdefault(condition.episode, set()).add(condition.split)
        if any(len(s) != 1 for s in splits.values()):
            raise ValueError("an episode cannot cross fitting and held-out boundaries")
        for split in {c.split for c in self.conditions}:
            if abs(sum(c.weight for c in self.conditions if c.split == split) - 1) > 1e-8:
                raise ValueError("condition weights must sum to one within each split")
        return self

    @property
    def identity(self) -> str:
        def portable(value):
            if isinstance(value, dict):
                return {k: portable(v) for k, v in value.items() if k != "path"}
            if isinstance(value, list):
                return [portable(v) for v in value]
            return value

        value = self.model_dump(mode="json")
        # Preserve v1 identities: the original contract admitted single-rollout
        # requests and at most two evaluations. Explicit batch expansion changes ID.
        if self.policy_evaluation_limit == 2:
            value.pop("policy_evaluation_limit")
        if self.policy_batch_limit == 1:
            value.pop("policy_batch_limit")
        encoded = json.dumps(portable(value), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()


class ClosureEvidence(Contract):
    geometry: bool | None = None
    observation: bool | None = None
    execution: bool | None = None
    timing: bool | None = None
    contact: bool | None = None
    legal_control: bool | None = None
    no_state_injection: bool | None = None
    native_readback: bool | None = None


class EvaluationTrial(Contract):
    id: str
    condition: str
    policy: str
    repeat: int = Field(ge=0)
    mode: Literal["state-replay", "command-replay", "policy"]
    state: Literal["completed", "infrastructure-failed"]
    success: bool | None = None
    scope: str = Field(pattern=r"^[0-9a-f]{64}$")
    behavior: dict[str, Finite] = Field(default_factory=dict)

    @model_validator(mode="after")
    def outcome_scope(self):
        if (self.state == "completed") != (self.success is not None):
            raise ValueError("only complete valid episodes have success or failure outcomes")
        return self


class ReviewToolStep(Contract):
    name: str = Field(min_length=1)
    arguments_json: str = Field(min_length=2, max_length=16000)
    expected_observation: str = Field(min_length=8, max_length=2000)


class ReviewIntervention(Contract):
    """A lead engineer's executable handoff, separate from a success judgment."""

    route: Literal["scene", "method", "host", "appearance", "source"]
    objective: str = Field(min_length=8, max_length=2500)
    preserve: tuple[str, ...] = Field(min_length=1, max_length=8)
    next_test: str = Field(min_length=8, max_length=2000)
    capability: str | None
    proposal: str | None
    tool_plan: tuple[ReviewToolStep, ...] = Field(default=(), max_length=4)
    falsifier: str | None = Field(default=None, max_length=2000)


class AgentReview(Contract):
    version: Literal["agent-review-1"] = "agent-review-1"
    verdict: Literal["improved", "regressed", "mixed", "insufficient-evidence"]
    defects: tuple[str, ...]
    hypotheses: tuple[str, ...]
    next_test: str
    scope: str
    evidence: tuple[str, ...] = Field(default=(), max_length=24)
    root_causes: tuple[str, ...] = Field(default=(), max_length=6)
    expected_impact: str | None = Field(default=None, max_length=2000)
    method_question: str | None = Field(default=None, max_length=2000)
    component: str = Field(default="cross-layer", min_length=3, max_length=120)
    applicability: tuple[str, ...] = Field(default=(), max_length=8)
    unknowns: tuple[str, ...] = Field(default=(), max_length=12)
    assessment: str | None = Field(default=None, max_length=3000)
    repair_plan: tuple[str, ...] = Field(default=(), max_length=8)
    verification: str | None = Field(default=None, max_length=2000)
    intervention: ReviewIntervention | None = None
    # An agent's judgment never supplies native physical or SR equivalence evidence.


class ReviewPolicy(Contract):
    max_calls: int = Field(default=2, ge=0, le=16)
    timeout_s: float = Field(default=7200, gt=0, le=7200, allow_inf_nan=False)


class FeedbackRequest(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    task: str
    scope: str = Field(pattern=r"^[0-9a-f]{64}$")
    method: str
    scene: str
    kind: Literal["diagnostic", "agent-review", "layout-replay", "policy"]
    split: Literal["fit", "validation", "test"]
    conditions: tuple[str, ...] = Field(min_length=1)
    purpose: str = Field(min_length=8)


class RolloutEvidence(Contract):
    trial: EvaluationTrial
    layout: ResourcePin
    deployment: ResourcePin
    trajectory: ResourcePin
    horizon_s: Finite = Field(gt=0)
    physical_time_s: Finite = Field(ge=0)
    termination: Literal["task-terminal", "time-limit", "diagnostic", "infrastructure"]
    diagnostic: StrictBool
    closure: ClosureEvidence

    @model_validator(mode="after")
    def complete_outcome(self):
        if self.trial.state == "completed":
            if self.diagnostic or self.termination in {"diagnostic", "infrastructure"}:
                raise ValueError("diagnostic/partial rollouts cannot provide complete outcomes")
            if self.termination == "time-limit" and self.physical_time_s < self.horizon_s - 1e-6:
                raise ValueError("time-limit rollout stopped before its fixed horizon")
            if not all(
                getattr(self.closure, key) is True
                for key in ("legal_control", "no_state_injection", "native_readback")
            ):
                raise ValueError("complete rollout needs native legal-control execution evidence")
        return self


class FeedbackReport(Contract):
    version: Literal["simready-feedback-1"] = "simready-feedback-1"
    request: str
    scope: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: Literal["diagnostic", "agent-review", "layout-replay", "policy"]
    metrics: dict[str, Finite] = Field(default_factory=dict)
    rollouts: tuple[RolloutEvidence, ...] = ()
    review: AgentReview | None = None
    limitations: tuple[str, ...] = ()
