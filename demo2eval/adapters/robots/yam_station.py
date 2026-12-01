"""Resolve a site profile into the existing native robot and drive contracts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ArmVector = tuple[float, float, float, float, float, float]


def mit_decode(value, bound, bits):
    """The signed-field clip, pack and decode used by i2rt."""
    counts = (1 << bits) - 1
    clipped = np.clip(value, -bound, bound)
    encoded = ((clipped + bound) * counts / (2 * bound)).astype(np.int64)
    return encoded * (2 * bound) / counts - bound


def gain_decode(value, bound):
    return (np.clip(value, 0, bound) * 4095 / bound).astype(np.int64) * bound / 4095


class ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Passive(ProfileModel):
    left_friction_nm: ArmVector
    right_friction_nm: ArmVector
    armature_kg_m2: ArmVector


class GravityScale(ProfileModel):
    left: ArmVector
    right: ArmVector


class Arm(ProfileModel):
    kp: ArmVector
    kd: ArmVector
    firmware_velocity_rad_s: ArmVector
    firmware_effort_nm: ArmVector
    drive_effort_nm: ArmVector
    joint_velocity_rad_s: float = Field(gt=0)
    gravity_scale: GravityScale
    command_limits_rad: tuple[tuple[float, float], ...] = Field(min_length=6, max_length=6)
    passive: Passive

    @model_validator(mode="after")
    def physical_ranges(self):
        if (
            min(
                *self.kp,
                *self.firmware_effort_nm,
                *self.firmware_velocity_rad_s,
                *self.drive_effort_nm,
                *self.gravity_scale.left,
                *self.gravity_scale.right,
            )
            <= 0
        ):
            raise ValueError("YAM drive and MIT ranges must be positive")
        if (
            min(
                *self.kd,
                *self.passive.left_friction_nm,
                *self.passive.right_friction_nm,
                *self.passive.armature_kg_m2,
            )
            < 0
        ):
            raise ValueError("YAM damping, friction and inertia must be nonnegative")
        if any(low >= high for low, high in self.command_limits_rad):
            raise ValueError("YAM position bounds are not increasing")
        if np.any(gain_decode(np.asarray(self.kp), 500) <= 0):
            raise ValueError("Position gain is zero after MIT encoding")
        return self


class GripperSide(ProfileModel):
    closed_rad: float
    open_rad: float
    hold_torque_nm: float = Field(ge=0)

    @model_validator(mode="after")
    def valid_endpoints(self):
        if not (-12.5 <= self.open_rad < self.closed_rad <= 12.5):
            raise ValueError("Expected a reversed linear_4310 mapping inside the MIT range")
        return self


class Gripper(ProfileModel):
    kp: float = Field(gt=0)
    kd: float = Field(ge=0)
    motor_effort_limit_nm: float = Field(gt=0, le=10)
    finger_velocity_m_s: float = Field(gt=0)
    rotor_armature_kg_m2: float = Field(ge=0, default=0)
    left: GripperSide
    right: GripperSide


class Station(ProfileModel):
    name: str
    sdk_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    update_hz: float = Field(gt=0)
    arm: Arm
    gripper: Gripper
    provenance: dict[str, str]

    def load_groups(self, robot, description):
        """Keep existing geometry, names and authored actuation-group contracts."""
        if robot.name not in ("left", "right") or description.family != "yam":
            raise ValueError(f"Site profile cannot bind to {robot.name}/{description.family}")
        if tuple(description.arm_joints) != tuple(robot.joints) or len(robot.joints) != 6:
            raise ValueError("Unexpected YAM arm binding")
        finger_model = finger_transmission(self, robot.name, description)
        claim = {
            "kind": "estimated",
            "source": self.name,
            "note": "Unified policy-only station reference. See the pinned profile provenance.",
        }
        p = self.arm
        kp = gain_decode(np.asarray(p.kp), 500)
        kd = gain_decode(np.asarray(p.kd), 5)
        passive = (
            p.passive.left_friction_nm if robot.name == "left" else p.passive.right_friction_nm
        )
        drives = [
            {
                "name": joint,
                "joints": [joint],
                "joint_type": "revolute",
                "drive_type": "force",
                "stiffness": float(kp[i]),
                "damping": float(kd[i]),
                "effort_limit": p.drive_effort_nm[i],
                "velocity_limit": p.joint_velocity_rad_s,
                "armature": p.passive.armature_kg_m2[i],
                "static_friction_effort": passive[i],
                "dynamic_friction_effort": passive[i],
                "provenance": claim,
            }
            for i, joint in enumerate(robot.joints)
        ]
        drives.extend(
            {
                "name": name,
                "joints": [name],
                "joint_type": "prismatic",
                "drive_type": "force",
                "stiffness": float(finger_model.kp[i]),
                "damping": float(finger_model.kd[i]),
                "effort_limit": float(finger_model.effort[i]),
                "velocity_limit": self.gripper.finger_velocity_m_s,
                "armature": float(finger_model.armature[i])
                if finger_model.armature is not None
                else None,
                "provenance": claim,
            }
            for i, name in enumerate(finger_model.names)
        )
        values = robot.model_dump(mode="python")
        values.update(
            actuators=drives,
            gravity_compensation=True,
            gravity_compensation_mode="drive_bias",
            gravity_compensation_scale=getattr(p.gravity_scale, robot.name),
            gripper_limiter=None,
        )
        return type(robot).model_validate(values)


@dataclass(frozen=True)
class Transmission:
    names: tuple[str, str]
    closed: np.ndarray
    travel: np.ndarray
    motor_span: float
    slope: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort: np.ndarray
    armature: np.ndarray | None

    def opening(self, finger_positions):
        return float(np.mean((finger_positions - self.closed) / self.travel))

    def opening_velocity(self, finger_velocities):
        return float(np.mean(finger_velocities / self.travel))

    def motor_effort(self, finger_effort):
        return float(np.dot(self.slope, finger_effort))


def finger_transmission(station, side: Literal["left", "right"], description):
    gripper = station.gripper
    reference = getattr(gripper, side)
    fingers = description.fingers
    if len(fingers) != 2 or any(f.curve or f.unit != "m" for f in fingers):
        raise ValueError("The shared linear_4310 controller requires two affine fingers")
    closed = np.asarray([f.closed for f in fingers])
    travel = np.asarray([f.open - f.closed for f in fingers])
    span = reference.open_rad - reference.closed_rad
    slope = travel / span
    if not np.isfinite(slope).all() or np.any(slope == 0):
        raise ValueError("Invalid motor to slide transmission")
    kp = gain_decode(np.asarray(gripper.kp), 500) / (2 * slope**2)
    kd = gain_decode(np.asarray(gripper.kd), 5) / (2 * slope**2)
    reflected_armature = (
        gripper.rotor_armature_kg_m2 / (2 * slope**2) if gripper.rotor_armature_kg_m2 > 0 else None
    )
    return Transmission(
        tuple(f.joint for f in fingers),
        closed,
        travel,
        span,
        slope,
        kp,
        kd,
        gripper.motor_effort_limit_nm / (2 * np.abs(slope)),
        reflected_armature,
    )


def read_profile(path: Path):
    data = path.read_bytes()
    return Station.model_validate(yaml.safe_load(data)), sha256(data).hexdigest()


def bind_profile(spec, station, describe):
    if station.update_hz * spec.physics_dt_s >= 1:
        raise ValueError("Physics steps cannot resolve the configured motor clock")
    if {r.name for r in spec.robots} != {"left", "right"} or len(spec.robots) != 2:
        raise ValueError("The station profile requires the bound dual YAM")
    return spec.model_copy(
        update={"robots": tuple(station.load_groups(r, describe(r)) for r in spec.robots)}
    )
