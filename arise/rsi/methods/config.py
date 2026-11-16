"""Explicit method packages, published pins and host comparison configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import AliasChoices, Field, field_validator, model_validator

from arise.domain.contracts import Contract
from arise.domain.evaluation import MAX_REVIEW_IMAGES

from .pipeline import PipelineValidator
from .validation import EVALUATORS


class Experience(Contract):
    version: str = Field(default="experience-1", min_length=1)
    key: str | None = None
    status: Literal["active", "retired"] = "active"
    applicability: tuple[str, ...] = ()
    conditions: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    context: str = Field(min_length=8)
    procedure: str = Field(min_length=8)
    evidence: tuple[str, ...] = Field(min_length=1)
    limits: str = Field(min_length=8)
    counterexamples: tuple[str, ...] = ()
    program: str | None = None
    outcome: Literal["unmeasured", "supported", "counterexample", "neutral"] = "unmeasured"


class MethodPackage(Contract):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    root: Path
    entrypoint: str
    plan_entrypoint: str | None = Field(default=None, min_length=1)
    files: tuple[Path, ...] = Field(min_length=1)
    context_files: tuple[str, ...] = ()
    basis: str = Field(min_length=8)
    scope: str = Field(min_length=8)
    dependencies: dict[str, str] = Field(min_length=1)
    input_contract: str | None = Field(default=None, min_length=1)
    output_contract: str | None = Field(default=None, min_length=1)
    experience: tuple[Experience, ...] = ()
    hypothesis_family: str | None = Field(default=None, min_length=3)
    experience_delta: tuple[Experience, ...] = ()

    @field_validator("hypothesis_family")
    @classmethod
    def stable_family(cls, value):
        return value.strip().casefold() if value is not None else None

    @model_validator(mode="after")
    def prepared_plan(self):
        from .geometry import INPUT_CONTRACT, PREPARED_CONTRACT

        keys = [entry.key for entry in self.experience_delta]
        if len(keys) != len(set(keys)):
            raise ValueError("experience delta keys must be distinct")
        if self.plan_entrypoint is not None and (
            self.input_contract != INPUT_CONTRACT or self.output_contract != PREPARED_CONTRACT
        ):
            raise ValueError(
                "plan_entrypoint requires geometric input and prepared-geometry output"
            )
        return self


class Case(Contract):
    name: str
    split: Literal["regression", "validation"]
    source_identity: str = Field(min_length=1)
    evidence: Path
    reference: Path | None = None
    evidence_run: str | None = None
    source_files: tuple[Path, ...] = Field(
        default=(),
        description="Public fitting/asset dependencies; host-only references "
        "belong in the independent validator's resources.",
    )


class MetricGuard(Contract):
    direction: Literal["higher", "lower"]
    tolerance: float = Field(ge=0, allow_inf_nan=False)
    when_parent_known: bool = False


class MethodSuite(Contract):
    version: Literal["method-suite-1"] = "method-suite-1"
    benchmark: str
    objective: Literal["diagnostic", "reconstruction"] = "diagnostic"
    target_stage: Literal[
        "calibration", "physics", "appearance", "complete", "research-progress"
    ] = "complete"
    minimum_gain: float = Field(default=0, ge=0, allow_inf_nan=False)
    case_parallelism: int = Field(default=1, ge=1, le=3)
    guardrails: dict[str, MetricGuard] = Field(default_factory=dict)
    timeout_s: float = Field(gt=0, allow_inf_nan=False)
    memory_gib: float = Field(gt=0, allow_inf_nan=False)
    cases: tuple[Case, ...] = Field(min_length=2)
    pipeline_validator: PipelineValidator | None = None
    comparison_scope: Literal["stage", "component"] = "stage"

    @model_validator(mode="after")
    def independent_cases(self):
        if self.comparison_scope == "component" and (
            self.target_stage != "research-progress" or not self.guardrails
        ):
            raise ValueError(
                "component comparison requires research-progress and explicit metric guards"
            )
        if self.objective != "reconstruction" and self.target_stage != "complete":
            raise ValueError("a reconstruction stage requires a reconstruction objective")
        if (self.benchmark == "native-pipeline-v1") != (self.pipeline_validator is not None):
            raise ValueError("only native-pipeline-v1 requires a host pipeline_validator")
        if self.objective == "reconstruction" and self.pipeline_validator is None:
            raise ValueError("reconstruction method gains require an independent native validator")
        if (
            self.objective == "reconstruction"
            and self.target_stage != "research-progress"
            and not self.guardrails
        ):
            raise ValueError(
                "reconstruction release needs explicit component regression guardrails"
            )
        if self.benchmark not in EVALUATORS and self.benchmark != "native-pipeline-v1":
            raise ValueError("unknown trusted builtin benchmark: " + self.benchmark)
        if {c.split for c in self.cases} != {"regression", "validation"}:
            raise ValueError("suite requires old regression and new source cases")
        if len({c.name for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate case names")
        if len({c.source_identity for c in self.cases}) != len(self.cases):
            raise ValueError("old/new cases require distinct source identities")
        return self


class MethodPin(Contract):
    name: str
    version: str  # Exact content identity, not a mutable latest alias.


class DevelopConfig(Contract):
    suite: Path
    baseline: Path | None = None
    baseline_release: MethodPin | None = None
    prompt: Path
    fitting_inputs: tuple[Path, ...] = ()
    fitting_manifests: tuple[Path, ...] = ()
    review_images: tuple[Path, ...] = Field(default=(), max_length=MAX_REVIEW_IMAGES)
    max_attempts: int = Field(
        default=6,
        ge=1,
        le=32,
        validation_alias=AliasChoices("max_attempts", "max_generations"),
    )
    wall_seconds: float = Field(default=43200, gt=0, allow_inf_nan=False)
    rejected_route_behavior: Literal["stop", "change-hypothesis"] = "stop"
    deadline_unix_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    resume_from: str | None = None

    @model_validator(mode="after")
    def one_parent(self):
        if (self.baseline is None) == (self.baseline_release is None):
            raise ValueError("choose one baseline package or published baseline_release")
        return self


def load_develop_config(path: Path) -> DevelopConfig:
    data = yaml.safe_load(path.read_text())
    for key in ("suite", "baseline", "prompt"):
        if data.get(key) is not None:
            data[key] = (path.resolve().parent / data[key]).resolve()
    for key in ("fitting_inputs", "fitting_manifests", "review_images"):
        data[key] = [(path.resolve().parent / p).resolve() for p in data.get(key, [])]
    return DevelopConfig.model_validate(data)


def load_package(path: Path) -> MethodPackage:
    data = yaml.safe_load(path.read_text())
    data["root"] = (path.resolve().parent / data["root"]).resolve()
    data["files"] = [(data["root"] / p).resolve() for p in data["files"]]
    return MethodPackage.model_validate(data)
