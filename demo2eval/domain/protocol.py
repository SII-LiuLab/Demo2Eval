from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite, Pose


class ImageFitPlan(Contract):
    """Within-episode observation roles, separate from benchmark episode splits."""

    version: Literal["image-fit-plan-1"] = "image-fit-plan-1"
    fitting: tuple[str, ...] = Field(min_length=1)
    context: tuple[str, ...] = ()
    held: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_roles(self):
        names = (*self.fitting, *self.context, *self.held)
        if len(names) != len(set(names)) or any(not name.strip() for name in names):
            raise ValueError("image roles must be nonempty, unique and disjoint")
        return self

    def rows(self, names, purpose: Literal["inference", "fitting", "evaluation"]):
        names = list(map(str, names))
        expected = {*self.fitting, *self.context, *self.held}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("packet identities must exactly match the declared image plan")
        if purpose not in {"inference", "fitting", "evaluation"}:
            raise ValueError("unknown image selection purpose")
        selected = {
            "inference": (*self.fitting, *self.context),
            "fitting": self.fitting,
            "evaluation": self.held,
        }[purpose]
        return [names.index(name) for name in selected]

    def fitting_rows(self, names, masks: np.ndarray, *, min_pixels: int = 1):
        rows = self.rows(names, "fitting")
        if (
            masks.ndim != 3
            or masks.dtype != np.bool_
            or len(masks) != len(names)
            or isinstance(min_pixels, bool)
            or not isinstance(min_pixels, int)
            or min_pixels < 1
        ):
            raise ValueError(
                "fitting support needs aligned boolean NHW masks and a positive minimum"
            )
        missing = [str(names[i]) for i in rows if masks[i].sum() < min_pixels]
        if missing:
            raise ValueError(
                "insufficient fitting support; declare context separately: " + ", ".join(missing)
            )
        return rows

    def model_rows(
        self,
        names,
        generated_masks: np.ndarray,
        *,
        max_generated_fraction: float,
        include_context: bool = False,
    ):
        """Explicitly opt into context; reject model input dominated by completion priors."""
        rows = self.rows(names, "inference" if include_context else "fitting")
        if (
            generated_masks.ndim != 3
            or generated_masks.dtype != np.bool_
            or len(generated_masks) != len(names)
            or not np.isfinite(max_generated_fraction)
            or not 0 <= max_generated_fraction <= 1
        ):
            raise ValueError("model context needs aligned generated-pixel masks and a valid limit")
        excessive = [
            str(names[i]) for i in rows if generated_masks[i].mean() > max_generated_fraction
        ]
        if excessive:
            raise ValueError(
                "model input exceeds its generated-pixel budget: " + ", ".join(excessive)
            )
        return rows


class CameraPoint(Contract):
    sensor: str
    frame: int = Field(ge=0)
    point: str
    point_frame: str  # world, or an explicitly named robot/link
    point_m: tuple[Finite, Finite, Finite]
    pixel_xy: tuple[Finite, Finite]
    split: Literal["fit", "check"]
    provenance: Claim


class CameraReference(Contract):
    """Source-image correspondences; estimated 3D anchors stay conditional priors."""

    version: Literal["camera-reference-1"] = "camera-reference-1"
    episode: str
    world_frame: str
    source_sha256: dict[str, str]
    observations: tuple[CameraPoint, ...] = Field(min_length=1)
    provenance: Claim

    @model_validator(mode="after")
    def independent_frames(self):
        identities = [(p.sensor, p.frame, p.point) for p in self.observations]
        if len(set(identities)) != len(identities):
            raise ValueError("camera correspondences need unique sensor/frame/point identities")
        roles = {}
        for point in self.observations:
            key = (point.sensor, point.frame)
            if key in roles and roles[key] != point.split:
                raise ValueError("camera fit/check source frames must be disjoint")
            roles[key] = point.split
        return self


class CameraMaskObservation(Contract):
    sensor: str
    frame: int = Field(ge=0)
    prompt: str
    class_label: str
    split: Literal["fit", "check"]
    # Host-owned exact body identities, e.g. ("arm/finger_a", "arm/finger_b").
    # Empty retains the full semantic-class silhouette.
    robot_parts: tuple[str, ...] = ()

    @model_validator(mode="after")
    def qualified_robot_parts(self):
        if self.robot_parts and self.class_label != "robot":
            raise ValueError("robot part targets require the robot class")
        if len(set(self.robot_parts)) != len(self.robot_parts):
            raise ValueError("robot parts need unique qualified robot/link identities")
        for part in self.robot_parts:
            robot, separator, body = part.partition("/")
            if (
                not separator
                or not robot
                or not body
                or robot != robot.strip()
                or body != body.strip()
            ):
                raise ValueError("robot parts need qualified robot/link identities")
        return self


class CameraMaskReference(Contract):
    """Frozen source silhouettes constrain nominal CAD, without pretending to be depth truth."""

    version: Literal["camera-mask-reference-1", "camera-mask-reference-2"] = (
        "camera-mask-reference-1"
    )
    episode: str
    world_frame: str
    masks: Path
    source_sha256: dict[str, str]
    observations: tuple[CameraMaskObservation, ...] = Field(min_length=1)
    occluding_prompts: tuple[str, ...] = ()
    provenance: Claim

    @model_validator(mode="after")
    def disjoint_frames(self):
        if self.version == "camera-mask-reference-1" and any(
            o.robot_parts for o in self.observations
        ):
            raise ValueError("robot part targets require camera-mask-reference-2")
        keys = [(p.sensor, p.frame, p.prompt) for p in self.observations]
        if len(set(keys)) != len(keys):
            raise ValueError("camera mask observations must be unique")
        roles = {}
        for point in self.observations:
            key = (point.sensor, point.frame)
            if key in roles and roles[key] != point.split:
                raise ValueError("camera fitting/check frames must be disjoint")
            roles[key] = point.split
        return self


class ObjectObservation(Contract):
    sensor: str
    frame: int = Field(ge=0)
    visibility: Literal["visible", "partial", "occluded"]
    bbox_xyxy: tuple[int, int, int, int] | None = None


class ObjectIdentity(Contract):
    name: str
    semantic_class: str
    observations: tuple[ObjectObservation, ...] = Field(min_length=1)


class ObjectCatalog(Contract):
    version: str
    episode: str
    source_sha256: dict[str, str]
    provenance: Claim
    task_objects: tuple[ObjectIdentity, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_objects(self):
        if len({o.name for o in self.task_objects}) != len(self.task_objects):
            raise ValueError("catalog object identities must be unique")
        if any(
            not any(o.visibility != "occluded" for o in item.observations)
            for item in self.task_objects
        ):
            raise ValueError("an entirely unobserved task object needs additional evidence")
        for item in self.task_objects:
            for observation in item.observations:
                value = self.source_sha256.get(observation.sensor, "")
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError("each observed stream needs its source SHA256")
        return self


class RobotInitialState(Contract):
    joints_rad: dict[str, Finite]
    gripper: dict[str, Finite]
    provenance: Claim


class EpisodeState(Contract):
    """Episode initialization has named channels and no station or task overrides."""

    version: Literal["episode-state-1", "episode-state-2"] = "episode-state-1"
    episode: str
    world_frame: str
    robots: dict[str, RobotInitialState]
    object_poses: dict[str, Pose]
    provenance: Claim
    context_instances: tuple[str, ...] = ()
    station_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    reference_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def bound_initialization(self):
        if len(set(self.context_instances)) != len(self.context_instances):
            raise ValueError("episode context identities must be unique")
        if self.version == "episode-state-2" and (
            self.station_sha256 is None or self.reference_sha256 is None
        ):
            raise ValueError("bound initialization needs station and observation reference hashes")
        return self


class DevelopmentUse(Contract):
    episode: str
    experiment: str
    reason: str = Field(min_length=1)


class DevelopmentAccess(Contract):
    version: Literal["development-access-1"] = "development-access-1"
    protected_batch: Path
    protected_batch_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    consumed: tuple[DevelopmentUse, ...]


class IndependenceError(ValueError):
    """An episode consumed by development is no longer an independent holdout."""


class ViewProtocol(Contract):
    version: str
    group: str
    batch_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    camera_access: Literal["all_declared", "batch_declared"]
    unseen_view_generalization: bool
    data_splits: Literal["unchanged"]
    acceptance_thresholds: Literal["unchanged"]
    reason: str
    claims: str

    @model_validator(mode="after")
    def honest_scope(self):
        if self.camera_access == "all_declared" and self.unseen_view_generalization:
            raise ValueError("calibrated views cannot claim unseen-view generalization")
        return self


class ImageTrack(Contract):
    sensor: str
    object: str
    prompt: str
    knots: tuple[tuple[int, Finite, Finite], ...] = Field(min_length=2)
    radius_px: Finite = Field(gt=0)
    ambiguity_px: Finite = Field(ge=0)

    @model_validator(mode="after")
    def ordered_knots(self):
        frames = [k[0] for k in self.knots]
        if frames[0] < 0 or any(b <= a for a, b in zip(frames[:-1], frames[1:], strict=True)):
            raise ValueError("image identity knots need distinct increasing source frames")
        return self


class InstanceReferencePlan(Contract):
    version: Literal["sam-instance-association-1"]
    episode: str
    initial_masks: dict[str, Path]
    tracks: tuple[ImageTrack, ...]
    provenance: Claim

    @model_validator(mode="after")
    def independent_identity(self):
        pairs = [(t.sensor, t.object) for t in self.tracks]
        if len(set(pairs)) != len(pairs) or self.provenance.kind != "estimated":
            raise ValueError("SAM associations need distinct tracks and estimated provenance")
        return self


class InitialObservation(Contract):
    sensor: str
    instance: str
    mask: str
    visibility: Literal["silhouette", "positive"]
    uncertainty_px: float = Field(default=0, ge=0, allow_inf_nan=False)


class LocalizationReference(Contract):
    """Local first-frame masks; partial visibility supplies positive pixels only."""

    version: Literal["localization-reference-1", "localization-reference-2"] = (
        "localization-reference-1"
    )
    episode: str
    masks: Path
    masks_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_sha256: dict[str, str]
    context_instances: tuple[str, ...] = ()
    observations: tuple[InitialObservation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_observations(self):
        if self.version == "localization-reference-1" and any(
            observation.uncertainty_px for observation in self.observations
        ):
            raise ValueError("source boundary uncertainty requires localization-reference-2")
        pairs = [(o.sensor, o.instance) for o in self.observations]
        if len(set(pairs)) != len(pairs):
            raise ValueError("initial observation identities must be unique")
        return self
