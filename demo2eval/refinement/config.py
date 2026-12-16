"""A fitting episode, its execution contract, and a replay budget."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from demo2eval.domain.contracts import Contract
from demo2eval.runtime.config import resolve_document


class EarlyStop(Contract):
    patience: int = Field(default=3, ge=2)
    min_ssim: float = Field(default=0.002, gt=0, le=1)
    min_joint_rmse_rad: float = Field(default=0.0005, gt=0, allow_inf_nan=False)
    min_penetration_m: float = Field(default=0.0001, gt=0, allow_inf_nan=False)


class Agents(Contract):
    executable: Path
    model: str = Field(default="gpt-6.2-sol", min_length=1)
    owner_effort: Literal["low", "medium", "high", "max"] = "high"
    reviewer_effort: Literal["low", "medium", "high", "max"] = "medium"
    timeout_s: int = Field(default=240, ge=10, le=1800)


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


class Case(Contract):
    scene: Path
    recording: Path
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
    visual_evidence: VisualEvidence | None = None
    review_reference: ReviewReference | None = None
    max_rounds: int = Field(default=10, ge=1, le=100, strict=True)
    early_stop: EarlyStop | None = EarlyStop()
    replay_timeout_s: int = Field(default=900, ge=30, le=3600)
    agents: Agents | None = None


def load_case(path: Path) -> Case:
    path = path.resolve()
    case = Case.model_validate(resolve_document(path)[0])

    def absolute(p: Path) -> Path:
        # Keep the venv entry point instead of dereferencing its Python symlink.
        return (path.parent / p).absolute()

    values = {
        name: absolute(getattr(case, name))
        for name in type(case).model_fields
        if isinstance(getattr(case, name), Path)
    }
    visual = case.visual_evidence
    if visual:
        visual = visual.model_copy(
            update={
                "executable": absolute(visual.executable) if visual.executable else None,
                "masks": absolute(visual.masks) if visual.masks else None,
                "lpips_weights": tuple(absolute(p) for p in visual.lpips_weights)
                if visual.lpips_weights
                else None,
            }
        )
    return case.model_copy(
        update={
            **values,
            "assets": tuple(absolute(p) for p in case.assets),
            "visual_evidence": visual,
            "review_reference": case.review_reference.model_copy(
                update={"images": tuple(absolute(image) for image in case.review_reference.images)}
            )
            if case.review_reference
            else None,
            "agents": case.agents.model_copy(
                update={"executable": absolute(case.agents.executable)}
            )
            if case.agents
            else None,
        }
    )
