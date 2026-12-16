from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite, Pose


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
