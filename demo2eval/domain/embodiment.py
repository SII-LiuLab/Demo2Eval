from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import AliasChoices, Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite, Vec3


class FingerTransmission(Contract):
    joint: str
    unit: Literal["m", "rad"] = "m"
    closed: Finite = Field(validation_alias=AliasChoices("closed", "closed_m"))
    open: Finite = Field(validation_alias=AliasChoices("open", "open_m"))
    # Optional (normalized opening, SI coordinate) samples of a linkage's geometry.
    curve: tuple[tuple[Finite, Finite], ...] = ()

    @property
    def scale(self) -> float:
        return self.open - self.closed

    @model_validator(mode="after")
    def movable(self):
        if self.scale == 0:
            raise ValueError("a gripper transmission needs distinct closed/open coordinates")
        if self.curve:
            points = np.asarray(self.curve)
            if (
                len(points) < 2
                or tuple(points[0]) != (0, self.closed)
                or tuple(points[-1]) != (1, self.open)
                or np.any(np.diff(points[:, 0]) <= 0)
                or np.any(np.diff(points[:, 1]) * self.scale <= 0)
            ):
                raise ValueError(
                    "transmission curve must be strictly monotone between its endpoints"
                )
        return self

    def target(self, opening: float, velocity: float) -> tuple[float, float]:
        if not self.curve:
            return self.closed + opening * self.scale, velocity * self.scale
        points = np.asarray(self.curve)
        i = np.clip(np.searchsorted(points[:, 0], opening, side="right") - 1, 0, len(points) - 2)
        slope = np.diff(points[i : i + 2, 1])[0] / np.diff(points[i : i + 2, 0])[0]
        return float(points[i, 1] + (opening - points[i, 0]) * slope), float(velocity * slope)

    def opening(self, coordinates: np.ndarray) -> np.ndarray:
        if not self.curve:
            return (coordinates - self.closed) / self.scale
        points = np.asarray(self.curve)
        if self.scale < 0:
            points = points[::-1]
        return np.interp(coordinates, points[:, 1], points[:, 0])


class Embodiment(Contract):
    family: str
    urdf: Path
    usd: Path
    base_link: str
    tool_link: str
    arm_joints: tuple[str, ...]
    fingers: tuple[FingerTransmission, ...]
    tool_offset_m: Vec3
    opening_command_range: tuple[Finite, Finite] = (0, 1)
    non_colliding_links: tuple[str, ...] = ()
    contact_links: tuple[str, str] | None = None
    provenance: Claim

    @model_validator(mode="after")
    def channels(self):
        names = [*self.arm_joints, *(f.joint for f in self.fingers)]
        if not self.arm_joints or not self.fingers or len(names) != len(set(names)):
            raise ValueError("arm and parallel-gripper joints need distinct explicit names")
        if self.contact_links and len(set(self.contact_links)) != 2:
            raise ValueError("contact_links must identify two distinct pads")
        if self.opening_command_range[0] >= self.opening_command_range[1]:
            raise ValueError("gripper setpoint range must be explicitly ordered")
        return self

    def targets(self, opening: float, velocity: float = 0) -> tuple[dict, dict]:
        low, high = self.opening_command_range
        if not np.isfinite([opening, velocity]).all() or not low <= opening <= high:
            raise ValueError(f"gripper needs a finite normalized setpoint in [{low}, {high}]")
        pairs = {f.joint: f.target(opening, velocity) for f in self.fingers}
        return (
            {name: value[0] for name, value in pairs.items()},
            {name: value[1] for name, value in pairs.items()},
        )

    def opening(self, names: list[str], positions: np.ndarray) -> np.ndarray:
        by_name = {f.joint: f for f in self.fingers}
        if set(names) != set(by_name) or positions.shape[-1] != len(names):
            raise ValueError("measured gripper channels disagree with the embodiment")
        return np.mean(
            np.stack(
                [by_name[n].opening(positions[..., i]) for i, n in enumerate(names)],
                axis=-1,
            ),
            axis=-1,
        )
