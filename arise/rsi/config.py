"""Bounded reconstruction search and separately gated reusable-method publication."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from arise.domain.contracts import Contract
from arise.domain.evaluation import ReviewPolicy
from arise.rsi.methods.config import MethodPin, MetricGuard
from arise.runtime.config import resolve_document


class Parameter(Contract):
    """A path is a JSON pointer into a resolved scene, with SI/px units declared."""

    path: str
    lower: float = Field(allow_inf_nan=False)
    upper: float = Field(allow_inf_nan=False)
    unit: str
    basis: str


class Method(Contract):
    name: str
    version: str
    entrypoint: str
    applicability: tuple[str, ...]
    parameters: tuple[Parameter, ...]
    max_trials: int = Field(default=4, ge=1, le=32)
    capability: str = "python"
    gpu: bool = False


class SearchLimits(Contract):
    """Bound scientific nonprogress independently of process/transport liveness."""

    max_unassessed_turns: int = Field(default=32, ge=2, le=128)
    max_unassessed_seconds: float = Field(default=10800, gt=0, allow_inf_nan=False)
    max_unimproved_assessments: int = Field(default=12, ge=2, le=32)
    max_repeated_actions: int = Field(default=2, ge=1, le=8)
    max_evidence_branches: int = Field(default=2, ge=0, le=4)
    evidence_branch_turns: int = Field(default=8, ge=2, le=16)
    evidence_branch_assessments: int = Field(default=2, ge=1, le=4)


class ResearchPolicy(Contract):
    version: Literal["research-policy-1"] = "research-policy-1"
    role: Literal["runtime", "development"] = "runtime"
    wall_seconds: float = Field(default=43200, gt=0, allow_inf_nan=False)
    session_mode: Literal["persistent", "action"] = "persistent"
    protocol_error_limit: int = Field(default=2, ge=2, le=32)
    minimum_effective_iterations: int = Field(default=6, ge=1)
    require_iteration_intent: bool = True
    reward: Path = Path("configs/protocols/reward.yaml")
    method: MethodPin | None = None
    capability_pins: dict[str, MethodPin] = Field(default_factory=dict)
    final_test: bool = True
    review_images: bool = False
    review_cameras: tuple[str, ...] = ()
    reviewer: ReviewPolicy | None = None
    review_mode: Literal["blocking", "async"] = "blocking"
    learn_experience: bool = True
    closed_route_behavior: Literal["stop", "change-hypothesis"] = "stop"
    final_capture_reserve_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    captured_result_recovery_s: float = Field(default=900, gt=0, allow_inf_nan=False)
    search_limits: SearchLimits = Field(default_factory=SearchLimits)
    continuous: bool = True
    progress_components: dict[str, MetricGuard] | None = None
    progress_minimum_gain: float = Field(default=0, ge=0, allow_inf_nan=False)
    review_after_failed_assessments: int = Field(default=2, ge=0, le=8)

    @model_validator(mode="after")
    def explicit_review_scope(self):
        if self.final_capture_reserve_s >= self.wall_seconds:
            raise ValueError("final capture reserve must leave a scene-search budget")
        if self.review_images and (
            not self.review_cameras or len(set(self.review_cameras)) != len(self.review_cameras)
        ):
            raise ValueError("image review requires explicit distinct permitted cameras")
        return self


Gain = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ActuatorSearch(Contract):
    """Host-admitted gain intervals in the named actuator's existing drive units."""

    robot: str = Field(min_length=1)
    actuator: str = Field(min_length=1)
    stiffness: tuple[Gain, Gain] | None = None
    damping: tuple[Gain, Gain] | None = None
    basis: str = Field(min_length=1)

    @model_validator(mode="after")
    def bounded_gains(self):
        if not all(v.strip() for v in (self.robot, self.actuator, self.basis)):
            raise ValueError("actuator search needs explicit identities and evidence basis")
        if self.stiffness is None and self.damping is None:
            raise ValueError("actuator search requires a stiffness or damping interval")
        if any(v is not None and v[0] >= v[1] for v in (self.stiffness, self.damping)):
            raise ValueError("actuator search intervals must be strictly increasing")
        return self


class BackgroundAdmission(Contract):
    """Host-selected representation; a scene candidate may replace its appearance asset."""

    backend: Literal["native", "isolated-official", "isolated-gsplat"]
    additional_backends: tuple[Literal["native", "isolated-official", "isolated-gsplat"], ...] = ()
    superseded_static_instances: tuple[str, ...] = ()
    background_classes: tuple[str, ...] = ()


class NumericalSearch(Contract):
    """Host-admitted convergence study; never coarsen the starting replay profile."""

    minimum_dt_s: float = Field(gt=0, allow_inf_nan=False)
    maximum_position_iterations: int = Field(ge=1, le=255, strict=True)
    maximum_velocity_iterations: int = Field(ge=0, le=255, strict=True)
    basis: str = Field(min_length=8)


class LoopConfig(Contract):
    group: str
    scene: Path
    batch: Path
    policy: Path
    scoring: Path = Path("configs/protocols/scoring.yaml")
    tools: Path
    robodojo: Path
    robot_asset: Path
    models: Path
    masks: Path | None = None
    regions: dict[str, str] = Field(default_factory=dict)
    region_roles: dict[str, Literal["foreground", "background"]] = Field(default_factory=dict)
    resources: dict[str, Path] = Field(default_factory=dict)
    capability_development: dict[str, Path] = Field(default_factory=dict)
    method_inputs: tuple[Path, ...] = ()
    appearance_audits: dict[str, Path] = Field(default_factory=dict)
    catalogs: dict[str, Path] = Field(default_factory=dict)
    initial_states: dict[str, Path] = Field(default_factory=dict)
    recordings: dict[str, Path] = Field(default_factory=dict)
    recording_bindings: dict[str, Path] = Field(default_factory=dict)
    view_protocol: Path | None = None
    development_access: Path | None = None
    workflow: Path | None = None
    selection_mode: Literal["independent-episodes", "fitting-only"] = "independent-episodes"
    initialization_recipes: dict[str, Path] = Field(default_factory=dict)
    unavailable_initializations: dict[str, str] = Field(default_factory=dict)
    methods: tuple[Method, ...] = ()
    max_trials: int = Field(default=12, ge=1, le=64)
    initializer: str = "arise.rsi.evaluation:recorded_initial_state"
    replay_source: Literal["wire", "state", "state-trajectory", "action"]
    gripper_source: Literal["wire", "state", "action"] | None = None
    contact_subjects: tuple[str, ...] = ()
    actuator_search: tuple[ActuatorSearch, ...] = ()
    numerical_search: NumericalSearch | None = None
    background_admission: BackgroundAdmission | None = None
    visual_metrics: bool = False
    remote_source_uploads: tuple[str, ...] = ()
    initialization_run: str | None = None
    preparation_runs: tuple[str, ...] = ()
    preparation_agents: tuple[str, ...] = ()
    source_owner: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    source_preparation_event: int | None = None
    execution_profiles: Path | None = None
    initial_joint_tolerance_rad: float = Field(default=1e-6, ge=0, le=0.02, allow_inf_nan=False)

    @model_validator(mode="after")
    def distinct_actuator_search(self):
        names = [(s.robot, s.actuator) for s in self.actuator_search]
        if len(set(names)) != len(names):
            raise ValueError("duplicate actuator search identity")
        return self

    def validate_region_binding(self):
        if self.masks:
            import numpy as np

            with np.load(self.masks, allow_pickle=False) as packet:
                missing = set(self.regions) - set(map(str, packet["prompts"]))
            if missing:
                raise ValueError("source-mask prompts missing: " + ", ".join(sorted(missing)))


def load_loop_config(path: Path, group: str) -> LoopConfig:
    path = path.resolve()
    data, _ = resolve_document(path)
    root = (
        Path(data["project_root"]).resolve()
        if data.get("project_root")
        else next((p for p in path.parents if (p / "pyproject.toml").is_file()), None)
    )
    if root is None or not (root / "pyproject.toml").is_file():
        raise ValueError("declare a source checkout project_root containing pyproject.toml")
    if group not in data["groups"]:
        raise ValueError("requested group is absent from the harness")
    resolved = {**data["runtime"], **data["groups"][group], "group": group}
    resolved.setdefault("scoring", "configs/protocols/scoring.yaml")
    for name in (
        "scene",
        "batch",
        "policy",
        "scoring",
        "tools",
        "robodojo",
        "robot_asset",
        "models",
        "masks",
        "view_protocol",
        "development_access",
        "workflow",
        "execution_profiles",
    ):
        if resolved.get(name) is not None:
            resolved[name] = (root / resolved[name]).resolve()
    for name in (
        "resources",
        "capability_development",
        "appearance_audits",
        "catalogs",
        "initial_states",
        "recordings",
        "recording_bindings",
        "initialization_recipes",
    ):
        resolved[name] = {
            key: (root / value).resolve() for key, value in resolved.get(name, {}).items()
        }
    resolved["method_inputs"] = [
        (root / value).resolve() for value in resolved.get("method_inputs", ())
    ]
    return LoopConfig.model_validate(resolved)


def entrypoint(name: str):
    module, symbol = name.split(":", 1)
    return getattr(importlib.import_module(module), symbol)
