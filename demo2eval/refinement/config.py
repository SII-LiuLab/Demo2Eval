from pathlib import Path
from typing import Literal

import yaml
from pydantic import AliasChoices, Field

from demo2eval.domain.contracts import Contract
from demo2eval.runtime.config import resolve_document


class EarlyStop(Contract):
    patience: int = Field(default=3, ge=2)
    min_ssim: float = Field(default=0.002, gt=0, le=1)
    min_joint_rmse_rad: float = Field(default=0.0005, gt=0, allow_inf_nan=False)
    min_penetration_m: float = Field(default=0.0001, gt=0, allow_inf_nan=False)


class Agents(Contract):
    executable: Path | None = None
    transport: Literal["cli", "responses"] = "cli"
    model: str = Field(default="gpt-6.2-sol", min_length=1)
    architect_effort: Literal["low", "medium", "high", "max"] = Field(
        default="high", validation_alias=AliasChoices("architect_effort", "owner_effort")
    )
    reviewer_effort: Literal["low", "medium", "high", "max"] = "medium"
    timeout_s: int = Field(default=240, ge=10, le=1800)
    event_first: bool = False


class VisualEvidence(Contract):
    executable: Path | None = None
    masks: Path | None = None
    regions: dict[str, str] = Field(default_factory=dict)
    roles: dict[str, Literal["background", "foreground"]] = Field(default_factory=dict)
    lpips_weights: tuple[Path, Path] | None = None

    def inputs(self) -> tuple[Path, ...]:
        return tuple(p for p in (self.executable, self.masks, *(self.lpips_weights or ())) if p)


class ReviewReference(Contract):
    images: tuple[Path, ...] = Field(min_length=1, max_length=3)
    note: str = Field(min_length=1, max_length=1600)


class SourceStart(Contract):
    """The direct inputs and authored scene for a declared source-only baseline."""

    episode: str
    scene_sha256: str
    inputs: dict[Path, str] = Field(min_length=1)


class MethodDraft(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    version: int = Field(gt=0)
    operation: str
    embodiments: tuple[str, ...] = ()
    trigger: Literal["failure", "unverified", "success"]
    instruction: str = Field(min_length=1, max_length=480)
    counterexample: str = Field(min_length=1, max_length=300)


class Method(MethodDraft):
    comparisons: tuple[str, ...] = Field(min_length=2)

    def verified(self):
        if len(set(self.comparisons)) < 2 or any(
            len(x) != 64 or not all(c in "0123456789abcdef" for c in x) for x in self.comparisons
        ):
            raise ValueError("method needs two distinct fit comparison SHA256 references")
        return self


class Case(Contract):
    scene: Path
    recording: Path
    seed_run: Path | None = None
    seed_round: int | None = Field(default=None, ge=1)
    engineering: bool = False
    source_start: Path | None = None
    bindings: Path | None = None
    source_outcome: Literal["success", "failure", "unknown"] = "unknown"
    isaac_python: Path
    robodojo: Path
    robot_asset: Path
    budget: Path
    replay_source: Literal["wire", "action", "state", "state-trajectory"]
    gripper_source: Literal["wire", "action", "state"] | None = None
    execution_profiles: Path | None = None
    contact_subjects: tuple[str, ...] = ()
    initial_joint_tolerance_rad: float = Field(default=1e-6, ge=0, le=0.02)
    assets: tuple[Path, ...] = ()
    tool_profile: Path | None = None
    methods: tuple[Path, ...] = ()
    visual_evidence: VisualEvidence | None = None
    review_reference: ReviewReference | None = None
    raster_cache: Path | None = None
    diagnostic: bool = False
    diagnostic_until_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    capture_contacts: bool = False
    support_instance: str | None = None
    max_rounds: int | None = Field(default=5, ge=1, strict=True)
    recording_max_starts: int | None = Field(default=None, ge=1, strict=True)
    historical_ledgers: tuple[Path, ...] | None = None
    stop_on_success: Literal[True] | None = None
    early_stop: EarlyStop | None = EarlyStop()
    replay_timeout_s: int = Field(default=900, ge=30, le=3600)
    agents: Agents | None = None


def write_case(path: Path, case: Case) -> None:
    verified = Case.model_validate(case.model_dump(mode="python"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(verified.model_dump(mode="json", exclude_defaults=True), sort_keys=False)
    )


def load_case(path: Path) -> Case:
    path = path.resolve()
    case = Case.model_validate(resolve_document(path)[0])

    def bind(value):
        # Preserve interpreter symlinks. Resolving them changes the selected environment.
        if isinstance(value, Path):
            return (path.parent / value).absolute()
        if isinstance(value, tuple):
            return tuple(map(bind, value))
        if isinstance(value, Contract):
            return value.model_copy(update={k: bind(v) for k, v in value if v is not None})
        return value

    return bind(case)
