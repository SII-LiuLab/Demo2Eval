from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

Finite = Annotated[float, Field(allow_inf_nan=False)]
Vec3 = tuple[Finite, Finite, Finite]
Quat = tuple[Finite, Finite, Finite, Finite]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CompactContract(Contract):
    """Keep hashes stable across runtimes without dropping explicit zero-valued settings."""

    omit_defaults: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        values = handler(self)
        for key in self.omit_defaults:
            field = type(self).model_fields[key]
            if getattr(self, key) == field.get_default(call_default_factory=True):
                values.pop(key, None)
        return values


class EvidenceKind(StrEnum):
    MEASURED = "measured"
    DERIVED = "derived"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class Claim(Contract):
    kind: EvidenceKind
    source: str
    note: str = ""
    interval: tuple[Finite, Finite] | None = None

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.interval and self.interval[0] > self.interval[1]:
            raise ValueError("evidence interval is reversed")
        return self


class Pose(Contract):
    """T_parent_child maps child coordinates into parent; quaternion is xyzw."""

    position_m: Vec3 = (0, 0, 0)
    quaternion_xyzw: Quat = (0, 0, 0, 1)

    @model_validator(mode="after")
    def unit_rotation(self):
        if not np.isclose(np.linalg.norm(self.quaternion_xyzw), 1, atol=1e-5):
            raise ValueError("quaternion must be normalized, in xyzw order")
        return self


class ClockSpec(Contract):
    name: str
    unit: Literal["unix_ms", "unix_ns", "monotonic_ns", "relative_s"]
    scale_to_world: Finite = 1
    offset_s: Finite = 0
    frequency_hz: Finite | None = Field(default=None, gt=0)
    provenance: Claim


class StreamSpec(CompactContract):
    name: str
    kind: Literal["rgb", "depth", "state", "action", "force", "audio", "other"]
    resource: Path
    samples: int = Field(ge=0)
    unit: str
    frame: str | None = None
    clock: ClockSpec | None = None
    timestamps: Path | None = None
    channels: tuple[str, ...] = ()
    provenance: Claim
    dataset_key: str | None = None
    decoded_color_order: Literal["BGR"] | None = None

    omit_defaults = ("decoded_color_order",)


class SensorSpec(Contract):
    name: str
    kind: str
    resolution: tuple[int, int] | None = None
    model: Literal["unknown", "pinhole", "opencv", "other"] = "unknown"
    intrinsics: tuple[Finite, Finite, Finite, Finite] | None = None
    distortion: tuple[Finite, ...] = ()
    clipping_range_m: tuple[Finite, Finite] = (0.005, 10.0)
    motion: Literal["unknown", "fixed", "mounted", "trajectory"] = "unknown"
    mount: str | None = None
    pose: Pose | None = None
    provenance: Claim

    @model_validator(mode="after")
    def valid_projection(self):
        if self.resolution and min(self.resolution) <= 0:
            raise ValueError("sensor resolution must be positive")
        if self.intrinsics and min(self.intrinsics[:2]) <= 0:
            raise ValueError("focal lengths must be positive")
        if not 0 < self.clipping_range_m[0] < self.clipping_range_m[1]:
            raise ValueError("camera clipping needs ordered positive distances in metres")
        if self.motion == "mounted" and not self.mount:
            raise ValueError("mounted sensor requires a named link")
        return self


class ActuatorSpec(Contract):
    """Force gains use N·m/rad or N/m; acceleration gains use s^-2 and s^-1."""

    name: str
    joints: tuple[str, ...]
    joint_type: Literal["revolute", "prismatic"]
    drive_type: Literal["force", "acceleration"] = "force"
    stiffness: Finite = Field(ge=0)
    damping: Finite = Field(ge=0)
    effort_limit: Finite = Field(gt=0)
    velocity_limit: Finite = Field(gt=0)
    command_delay_s: Finite = Field(default=0, ge=0, le=0.5)
    armature: Finite | None = Field(default=None, ge=0)
    # Isaac 5+ joint friction is an effort: N m for revolute joints, N for slides.
    # None retains the imported joint's existing mechanics.
    static_friction_effort: Finite | None = Field(default=None, ge=0)
    dynamic_friction_effort: Finite | None = Field(default=None, ge=0)
    provenance: Claim

    @model_validator(mode="after")
    def friction_order(self):
        if (
            self.static_friction_effort is not None
            and self.dynamic_friction_effort is not None
            and self.dynamic_friction_effort > self.static_friction_effort
        ):
            raise ValueError("dynamic joint friction cannot exceed the static effort")
        return self


class GripperLimiterSpec(Contract):
    """Opt-in i2rt linear-motor target rule; force/clock identification is separate."""

    method: Literal["i2rt-linear-1"] = "i2rt-linear-1"
    motor_closed_rad: Finite
    motor_open_rad: Finite
    motor_kp: Finite = Field(gt=0)
    hold_torque_nm: Finite = Field(ge=0)
    clog_effort_nm: Finite = Field(default=0.5, gt=0)
    clog_speed_normalized_s: Finite = Field(default=0.3, gt=0)
    friction_allowance_nm: Finite = Field(default=0.3, ge=0)
    effort_window_s: Finite = Field(default=0.1, gt=0)
    unclog_effort_nm: Finite = Field(default=0.2, ge=0)
    filter_alpha: Finite = Field(default=0.1, gt=0, le=1)
    sign: Literal[-1, 1] = 1
    provenance: Claim

    @model_validator(mode="after")
    def nonzero_stroke(self):
        if self.motor_open_rad == self.motor_closed_rad:
            raise ValueError("motor gripper endpoints must differ")
        return self


class RobotSpec(CompactContract):
    name: str
    model: str
    description: Path | None = None
    joints: tuple[str, ...]
    gripper_channels: tuple[str, ...] = ()
    pose: Pose = Pose()
    initial_joint_rad: tuple[Finite, ...]
    initial_gripper: tuple[Finite, ...] = ()
    control: Literal["joint_position", "joint_velocity", "torque", "other"]
    provenance: Claim
    actuators: tuple[ActuatorSpec, ...] = ()
    gravity_compensation: bool = False
    gravity_compensation_scale: tuple[Finite, ...] = ()
    gravity_compensation_mode: Literal["external", "drive_bias"] = "external"
    gripper_limiter: GripperLimiterSpec | None = None

    omit_defaults = ("gripper_limiter",)

    @model_validator(mode="after")
    def channel_dimensions(self):
        if len(self.joints) != len(self.initial_joint_rad):
            raise ValueError("initial joint state must match named joints")
        if len(self.gripper_channels) != len(self.initial_gripper):
            raise ValueError("initial gripper state must match named channels")
        if self.gripper_limiter and (
            len(self.gripper_channels) != 1 or self.control != "joint_position"
        ):
            raise ValueError("motor limiter needs one normalized position-controlled gripper")
        if len(set(self.joints)) != len(self.joints):
            raise ValueError("joint names must be unique")
        if self.gravity_compensation_scale and len(self.gravity_compensation_scale) != len(
            self.joints
        ):
            raise ValueError("gravity compensation scales must follow the declared arm joints")
        if self.gravity_compensation_mode == "drive_bias" and (
            not self.gravity_compensation
            or not set(self.joints).issubset(
                joint
                for group in self.actuators
                if group.drive_type == "force" and group.stiffness > 0
                for joint in group.joints
            )
        ):
            raise ValueError("gravity drive bias requires enabled force PD with positive arm gains")
        return self


class PhysicsSpec(CompactContract):
    mass_kg: Finite = Field(gt=0)
    friction_static: Finite = Field(ge=0)
    friction_dynamic: Finite = Field(ge=0)
    restitution: Finite = Field(ge=0, le=1)
    friction_combine_mode: Literal["average", "min", "multiply", "max"] | None = None
    contact_offset_m: Finite | None = Field(default=None, gt=0)
    max_depenetration_velocity_m_s: Finite | None = Field(default=None, gt=0)
    linear_damping: Finite | None = Field(default=None, ge=0)
    angular_damping: Finite | None = Field(default=None, ge=0)
    stabilization_threshold_m2_s2: Finite | None = Field(default=None, ge=0)
    inertia_kg_m2: Vec3 | None = None
    center_of_mass_m: Vec3 | None = None
    principal_axes_xyzw: Quat | None = None
    mass_distribution: Literal["uniform_volume", "uniform_shell"] = "uniform_volume"
    contact_stiffness_n_m: Finite | None = Field(default=None, gt=0)
    contact_damping_n_s_m: Finite | None = Field(default=None, ge=0)
    provenance: Claim

    omit_defaults = (
        "contact_stiffness_n_m",
        "contact_damping_n_s_m",
        "friction_combine_mode",
        "contact_offset_m",
        "max_depenetration_velocity_m_s",
        "linear_damping",
        "angular_damping",
        "stabilization_threshold_m2_s2",
    )

    @model_validator(mode="after")
    def realizable_inertia(self):
        if (self.contact_stiffness_n_m is None) != (self.contact_damping_n_s_m is None):
            raise ValueError("compliant contact needs explicit stiffness and damping together")
        if self.contact_stiffness_n_m is not None and self.restitution != 0:
            raise ValueError(
                "compliant spring contact replaces restitution; declare zero restitution"
            )
        if (
            self.center_of_mass_m is not None or self.principal_axes_xyzw is not None
        ) and self.inertia_kg_m2 is None:
            raise ValueError("explicit mass centre/axes need an explicit inertia tensor")
        if self.principal_axes_xyzw is not None and not np.isclose(
            np.linalg.norm(self.principal_axes_xyzw), 1, atol=1e-5
        ):
            raise ValueError("principal inertia axes must be a normalized xyzw quaternion")
        if self.inertia_kg_m2:
            a = np.asarray(self.inertia_kg_m2)
            if np.any(a <= 0) or np.max(a) > (np.sum(a) - np.max(a)) * (1 + 1e-6):
                raise ValueError("principal inertia must be positive and realizable")
        return self


class MaterialSpec(CompactContract):
    roughness: Finite = Field(default=0.45, ge=0, le=1)
    metallic: Finite = Field(default=0, ge=0, le=1)
    transmission: Finite = Field(default=0, ge=0, le=1)
    ior: Finite = Field(default=1.5, ge=1, le=3)
    thin_walled: bool = True
    albedo_scale: Finite = Field(default=1, ge=0, le=1)
    texture: Path | None = None
    transmission_texture: Path | None = Field(
        default=None, description="Linear red-channel multiplier of the uniform transmission weight"
    )
    uv_axes: tuple[Literal[0, 1, 2], Literal[0, 1, 2]] = (0, 1)
    uv_extent_m: tuple[Finite, Finite] | None = None
    uv_projection: Literal["planar", "cylindrical_z", "imported"] = "planar"
    uv_height_m: Finite | None = Field(default=None, gt=0)
    uv_origin_m: Vec3 = (0, 0, 0)
    provenance: Claim

    omit_defaults = ("thin_walled",)

    @model_validator(mode="after")
    def spatial_texture(self):
        if self.uv_projection == "planar":
            if (self.texture or self.transmission_texture) and (
                not self.uv_extent_m or min(self.uv_extent_m) <= 0
            ):
                raise ValueError("textures need a metric, object-fixed UV extent")
            if self.uv_height_m is not None:
                raise ValueError("planar textures use an extent rather than cylindrical height")
        elif self.uv_projection == "imported":
            if self.uv_extent_m is not None or self.uv_height_m is not None:
                raise ValueError("imported textures use existing mesh UVs, without metric extents")
        elif self.uv_height_m is None or self.uv_extent_m is not None or self.uv_axes != (0, 1):
            raise ValueError("cylindrical textures need a metric height and the local z axis")
        if self.uv_axes[0] == self.uv_axes[1]:
            raise ValueError("UV axes must be distinct")
        if self.transmission_texture and self.transmission <= 0:
            raise ValueError("a transmission texture requires a transmitting material")
        return self


class MaterialBand(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    axis: Literal[0, 1, 2] = 2
    interval_m: tuple[Finite, Finite]
    color_rgb: Vec3
    material: MaterialSpec

    @model_validator(mode="after")
    def valid_region(self):
        if self.name == "body":
            raise ValueError("body is reserved for the asset's base material")
        if self.interval_m[0] >= self.interval_m[1]:
            raise ValueError("material bands need ordered local metric bounds")
        if any(v < 0 or v > 1 for v in self.color_rgb):
            raise ValueError("surface colors must be in [0, 1]")
        return self


CYLINDER_SECTORS = (1, 2, 4, 8, 16, 32, 64)


class ConvexCookingSpec(CompactContract):
    """Equivalent local mesh coordinates and exact cylindrical partitioning for PhysX."""

    coordinate_scale: Finite = Field(default=1, ge=1, le=1e6)
    cylinder_sectors: int = Field(default=1, strict=True)
    tetrahedra: bool = Field(default=False, strict=True)
    provenance: Claim

    omit_defaults = ("tetrahedra",)

    @model_validator(mode="after")
    def supported_partition(self):
        if self.cylinder_sectors not in CYLINDER_SECTORS:
            raise ValueError("cylinder collision sectors must divide its 64-segment surface")
        return self


class AssetSpec(CompactContract):
    name: str
    semantic_class: str | None = None
    shape: Literal[
        "box", "cylinder", "bottle", "bucket", "coin_bin", "coin_holder", "mesh", "curtain"
    ]
    dimensions_m: Vec3
    parameters: dict[str, Finite] = Field(default_factory=dict)
    color_rgb: Vec3
    dynamic: bool
    kinematic: bool = False
    enable_ccd: bool = Field(
        default=False,
        strict=True,
        description="Per-actor sweep CCD; solver.ccd enables scene support.",
    )
    collision: Literal["convex_parts", "primitive", "triangle_mesh"] = "convex_parts"
    collision_dimensions_m: Vec3 | None = None
    collision_cooking: ConvexCookingSpec | None = None
    physics: PhysicsSpec | None = None
    visual_source: Path | None = None
    visual_asset: Path | None = None
    visual_materials: dict[str, MaterialSpec] = Field(default_factory=dict)
    collision_source: Path | None = None
    collision_sources: tuple[Path, ...] = ()
    material: MaterialSpec | None = None
    surface_bands: tuple[MaterialBand, ...] = ()
    provenance: Claim

    omit_defaults = ("visual_asset", "visual_materials", "collision_dimensions_m")

    @property
    def class_label(self) -> str:
        return self.semantic_class or self.name

    @property
    def contact_coefficients(self) -> tuple[float, float, float]:
        """Declared contact coefficients, or the common unmeasured support prior."""
        if self.physics is not None:
            return (
                self.physics.friction_static,
                self.physics.friction_dynamic,
                self.physics.restitution,
            )
        return (0.6, 0.5, 0.0)

    @property
    def radial_dimensions_tied(self) -> bool:
        """The declared geometry family shares one x/y diameter."""
        return self.shape in {"cylinder", "bucket"} or (
            self.shape == "bottle" and "body_exponent" not in self.parameters
        )

    @model_validator(mode="after")
    def physical_asset(self):
        if not self.name.strip() or (
            self.semantic_class is not None and not self.semantic_class.strip()
        ):
            raise ValueError("asset and semantic identities cannot be empty")
        if self.visual_asset is not None and self.visual_asset.suffix.lower() != ".glb":
            raise ValueError("visual_asset must be a prepared self-contained metric GLB")
        if self.visual_materials and self.visual_asset is None:
            raise ValueError("visual_materials requires visual_asset")
        if any(not name for name in self.visual_materials):
            raise ValueError("visual_materials keys must be exact nonempty imported material names")
        if self.material and self.material.uv_projection == "imported":
            raise ValueError("imported UVs require visual_materials")
        if any(b.material.uv_projection == "imported" for b in self.surface_bands):
            raise ValueError("imported UVs require visual_materials")
        if min(self.dimensions_m) <= 0:
            raise ValueError("dimensions must be positive in meters")
        if self.collision_dimensions_m is not None:
            if self.shape != "box" or self.collision != "primitive":
                raise ValueError("separate collision dimensions require an analytic box")
            if min(self.collision_dimensions_m) <= 0:
                raise ValueError("collision dimensions must be positive in meters")
            if self.collision_source or self.collision_sources:
                raise ValueError("box collision dimensions cannot override collision sources")
        if any(x < 0 or x > 1 for x in self.color_rgb):
            raise ValueError("color channels must be in [0, 1]")
        if self.dynamic and self.physics is None:
            raise ValueError("dynamic asset requires explicit physical parameters")
        if self.kinematic and not self.dynamic:
            raise ValueError("externally driven surfaces require a rigid contact body")
        if self.enable_ccd and not self.dynamic:
            raise ValueError("actor CCD requires a dynamic asset")
        if self.collision_cooking:
            if self.collision != "convex_parts":
                raise ValueError("convex cooking requires convex mesh collision parts")
            if self.collision_cooking.cylinder_sectors != 1 and self.shape not in {
                "cylinder",
                "bucket",
                "bottle",
            }:
                raise ValueError("radial collision sectors require a cylinder, bottle or bucket")
        if self.surface_bands:
            if len({b.name for b in self.surface_bands}) != len(self.surface_bands):
                raise ValueError("asset material bands need unique identities")
            if len({b.axis for b in self.surface_bands}) != 1:
                raise ValueError("this surface partition requires one shared local axis")
            ordered = sorted(self.surface_bands, key=lambda b: b.interval_m)
            half = self.dimensions_m[ordered[0].axis] / 2
            if any(
                b.interval_m[0] < -half - 1e-9 or b.interval_m[1] > half + 1e-9 for b in ordered
            ):
                raise ValueError("asset material bands must fit its local metric bounds")
            if any(
                a.interval_m[1] > b.interval_m[0]
                for a, b in zip(ordered[:-1], ordered[1:], strict=True)
            ):
                raise ValueError("asset material bands cannot overlap")
        x, y, height = self.dimensions_m
        required = {
            "bucket": {"wall_m", "bottom_radius_m"},
            "coin_bin": {"wall_m", "slot_width_m", "slot_length_m"},
            "coin_holder": {"slot_width_m", "slot_depth_m"},
        }.get(self.shape, set())
        if not required <= self.parameters.keys():
            raise ValueError(
                f"{self.shape} needs explicit physical cavity parameters: {sorted(required)}"
            )
        if any(self.parameters[name] <= 0 for name in required):
            raise ValueError("cavity dimensions must be positive metres")
        if self.shape == "bucket" and {"floor_m", "inner_bottom_radius_m"} & self.parameters.keys():
            wall, rb = self.parameters["wall_m"], self.parameters["bottom_radius_m"]
            floor = self.parameters.get("floor_m", wall)
            ri = self.parameters.get("inner_bottom_radius_m", rb - wall)
            if not 0 < floor < height or not 0 < ri < x / 2 - wall or ri > rb:
                raise ValueError("bucket floor and interior radius must fit its physical shell")
        if self.shape == "coin_bin" and (
            self.parameters["wall_m"] * 2 >= min(x, y, height)
            or self.parameters["slot_length_m"] >= x
            or self.parameters["slot_width_m"] >= y
        ):
            raise ValueError("container walls and slot must fit its metric bounds")
        studs = {"stud_radius_m", "stud_height_m", "stud_pitch_x_m", "stud_pitch_y_m"}
        if self.shape == "coin_bin" and studs & self.parameters.keys():
            if not studs <= self.parameters.keys() or any(self.parameters[k] <= 0 for k in studs):
                raise ValueError("container studs require positive radius, height and two pitches")
            radius = self.parameters["stud_radius_m"]
            pitch_x, pitch_y = (self.parameters[f"stud_pitch_{axis}_m"] for axis in ("x", "y"))
            if (
                pitch_x + 2 * radius > x
                or pitch_y + 2 * radius > y
                or pitch_x <= 2 * radius
                or pitch_y - 2 * radius <= self.parameters["slot_width_m"]
            ):
                raise ValueError("container studs must fit the roof and leave the slot clear")
        if self.shape == "coin_holder" and (
            self.parameters["slot_width_m"] >= x or self.parameters["slot_depth_m"] >= height
        ):
            raise ValueError("holder slot must fit its metric bounds")
        if self.shape == "bottle" and not 2 <= self.parameters.get("body_exponent", 2) <= 8:
            raise ValueError("bottle body exponent must lie in [2, 8]")
        if self.shape == "bottle" and "neck_diameter_m" in self.parameters:
            if "body_exponent" not in self.parameters or not (
                0 < self.parameters["neck_diameter_m"] <= min(x, y)
            ):
                raise ValueError("profiled bottle neck must fit its explicit body cross-section")
        if self.shape == "bottle" and "base_bevel_m" in self.parameters:
            if not 0 < self.parameters["base_bevel_m"] < height / 4:
                raise ValueError("bottle base bevel must be positive and below a quarter height")
        if self.radial_dimensions_tied and not np.isclose(x, y, rtol=1e-8, atol=1e-10):
            raise ValueError(
                "rotational geometry needs equal x/y diameter; use a mesh for other cross-sections"
            )
        if self.shape == "bucket":
            bottom = self.parameters.get("bottom_radius_m", x * 0.4)
            wall = self.parameters.get("wall_m", 0.004)
            if not 0 < wall < min(bottom, height) or not bottom <= x / 2:
                raise ValueError(
                    "bucket walls and bottom radius must fit its declared metric bounds"
                )
        if self.shape == "mesh" and self.visual_source is None:
            raise ValueError("mesh asset needs its source")
        if self.collision_source is not None and self.shape != "mesh":
            raise ValueError("an external collision source requires an explicit mesh asset")
        if self.collision_sources:
            if self.shape != "mesh" or self.collision != "convex_parts":
                raise ValueError("compound collision sources require a mesh with convex parts")
            if self.collision_source is not None:
                raise ValueError("choose one collision source or explicit compound sources")
            if len({p.resolve() for p in self.collision_sources}) != len(self.collision_sources):
                raise ValueError("compound collision sources must identify distinct files")
        if self.dynamic and self.collision == "triangle_mesh":
            raise ValueError("this triangle collision adapter supports static assets only")
        if self.collision == "primitive" and self.shape != "box":
            raise ValueError("this analytic collision adapter supports declared box geometry")
        return self


class ExternalMotion(Contract):
    driver: Literal["linear_velocity", "angular_velocity", "surface_velocity"]
    velocity: Vec3
    start_s: Finite = Field(default=0, ge=0)
    end_s: Finite | None = Field(default=None, gt=0)
    provenance: Claim

    @model_validator(mode="after")
    def interval(self):
        if self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("external-motion interval must be ordered")
        return self


class InstanceSpec(Contract):
    name: str
    asset: str
    pose: Pose
    motion: ExternalMotion | None = None


class PrismaticJointSpec(Contract):
    """Declared internal mechanism; never a robot-to-task attachment."""

    name: str = Field(pattern=r"^[a-zA-Z0-9_]+$")
    parent: str
    child: str
    parent_frame: Pose
    axis: Literal["X", "Y", "Z"] = "Z"
    locked: bool = False
    limits_m: tuple[Finite, Finite]
    stiffness: Finite = Field(gt=0)
    damping: Finite = Field(ge=0)
    max_force_n: Finite = Field(gt=0)
    provenance: Claim

    @model_validator(mode="after")
    def ordered_limits(self):
        if not self.limits_m[0] < self.limits_m[1] or self.parent == self.child:
            raise ValueError("mechanism needs distinct bodies and ordered slide limits")
        return self


OPEN_BUCKET_PROTOCOLS = frozenset({"open-bucket-3", "released-bucket-1"})


class PlacementTarget(Contract):
    """A fixed, source-observed support region in the scene's metric frame."""

    center_xy_m: tuple[Finite, Finite]
    radius_m: Finite = Field(gt=0)
    minimum_displacement_m: Finite = Field(gt=0)
    support_top_m: Finite
    support_tolerance_m: Finite = Field(default=0.003, gt=0, le=0.01)


class Seating(Contract):
    """Metric support plane or measured rack seats. Slot coordinates are rack-local."""

    support_z_m: Finite
    tilt_deg: Finite = Field(gt=0, le=30)
    slots_xy_m: tuple[tuple[Finite, Finite], ...] = ()
    rim_z_m: Finite | None = None
    clearance_m: Finite = Field(gt=0, le=0.01)
    insertion_m: Finite | None = Field(default=None, gt=0)


class LoopAperture(CompactContract):
    """The positive Y face defaults to the same outline as the negative face."""

    xz_m: tuple[tuple[Finite, Finite], ...] = Field(min_length=3)
    half_width_m: Finite = Field(gt=0)
    positive_xz_m: tuple[tuple[Finite, Finite], ...] | None = Field(default=None, min_length=3)

    omit_defaults = ("positive_xz_m",)


class Hanging(Contract):
    support: str
    support_z_m: Finite
    pegs_m: tuple[tuple[Vec3, Vec3], ...] = Field(min_length=1)
    apertures: dict[str, LoopAperture]


class TemporalRelation(Contract):
    kind: Literal["support", "cover"]
    subject: str
    targets: tuple[str, ...] = Field(min_length=1)
    opening_axis: Literal["X", "Y", "Z", "-X", "-Y", "-Z"] | None = None

    @model_validator(mode="after")
    def physical_roles(self):
        if self.subject in self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("relation targets must be distinct from each other and the subject")
        if (self.kind == "cover") != (self.opening_axis is not None):
            raise ValueError("only a cover relation needs its local opening axis")
        return self


class TaskPhase(Contract):
    name: str
    present: tuple[str, ...] = ()
    absent: tuple[str, ...] = ()


class TaskSequence(Contract):
    instruction: str = Field(min_length=1)
    relations: dict[str, TemporalRelation] = Field(min_length=1)
    phases: tuple[TaskPhase, ...] = Field(min_length=2)
    distinct_covers: bool = False

    @model_validator(mode="after")
    def ordered_phases(self):
        previous, used = None, set()
        if len({phase.name for phase in self.phases}) != len(self.phases):
            raise ValueError("phase names must be distinct")
        for phase in self.phases:
            present, absent = frozenset(phase.present), frozenset(phase.absent)
            if (
                not phase.name.strip()
                or present & absent
                or not (present | absent)
                or previous is not None
                and not (present & previous[1] or absent & previous[0])
            ):
                raise ValueError("each phase must declare a consistent relation change")
            used.update(present | absent)
            previous = (present, absent)
        if used != self.relations.keys():
            raise ValueError("phase relations must match the declared inventory")
        return self


class TaskSpec(CompactContract):
    name: str
    kind: Literal[
        "stack",
        "contain",
        "extract",
        "nest",
        "diagnostic",
        "pickup",
        "press",
        "place",
        "upright",
        "insert",
        "sort",
        "hang",
        "sequence",
    ]
    objects: tuple[str, ...]
    container: str | None = None
    destinations: dict[str, str] = Field(default_factory=dict)

    @property
    def containers(self) -> tuple[str, ...]:
        return (
            (self.container,)
            if self.container
            else tuple(dict.fromkeys(self.destinations.values()))
        )

    @property
    def settling_bodies(self) -> tuple[str, ...]:
        """Include supports whose velocity is part of the task's stillness check."""
        return (
            self.objects + self.containers
            if self.kind in {"insert", "hang", "sort"}
            else self.objects
        )

    stable_s: Finite = Field(default=0.5, gt=0)
    timeout_s: Finite = Field(gt=0)
    observation: tuple[str, ...] = ("rgb", "joint_state", "gripper_state", "instruction")
    velocity_limit_m_s: Finite = Field(default=0.02, gt=0)
    angular_limit_rad_s: Finite = Field(default=0.1, gt=0)
    predicate_version: Literal[
        "upright-1",
        "sorted-baskets-1",
        "threaded-loops-1",
        "seated-inserts-1",
        "geometry-1",
        "geometry-float32-2",
        "open-bucket-3",
        "released-bucket-1",
        "model-admission-1",
        "nested-bowls-1",
        "extraction-1",
        "moving-pickup-1",
        "moving-pickup-2",
        "rotating-press-1",
        "rotating-press-2",
        "released-stack-1",
        "place-on-support-1",
        "ordered-relations-1",
    ] = "geometry-1"
    boundary_tolerance_m: Finite | None = Field(default=None, ge=0)
    active_robot: str | None = None
    lift_height_m: Finite = Field(default=0.04, gt=0)
    minimum_motion_m: Finite = Field(default=0.01, gt=0)
    minimum_rotation_rad: Finite = Field(default=0.05, gt=0)
    contact_force_min_n: Finite = Field(default=0.1, gt=0)
    target_point_m: Vec3 = (0, 0, 0)
    target_radius_m: Finite = Field(default=0.035, gt=0)
    press_travel_m: Finite = Field(default=0.002, gt=0)
    press_joints: tuple[str, ...] = ()
    placement: PlacementTarget | None = None
    seating: Seating | None = None
    hanging: Hanging | None = None
    sequence: TaskSequence | None = None

    omit_defaults = ("destinations", "hanging", "seating", "placement", "sequence")

    @model_validator(mode="after")
    def containment_target(self):
        has_sequence = self.kind == "sequence"
        if (self.sequence is not None) != has_sequence or (
            self.predicate_version == "ordered-relations-1"
        ) != has_sequence:
            raise ValueError("a sequence requires its explicit frozen protocol")
        if self.sequence and (self.container or self.destinations):
            raise ValueError("sequence containers are named by their relations")
        if self.kind == "sort" or self.destinations or self.predicate_version == "sorted-baskets-1":
            if (
                self.kind != "sort"
                or self.predicate_version != "sorted-baskets-1"
                or self.container
                or set(self.destinations) != set(self.objects)
                or len(self.containers) < 2
                or set(self.objects) & set(self.containers)
            ):
                raise ValueError("sorting requires one destination per item and distinct baskets")
        if self.hanging or self.kind == "hang" or self.predicate_version == "threaded-loops-1":
            if (
                not self.hanging
                or self.kind != "hang"
                or self.predicate_version != "threaded-loops-1"
                or not self.container
                or set(self.objects) != set(self.hanging.apertures)
                or len(set(self.hanging.pegs_m)) < len(self.objects)
                or any(a == b for a, b in self.hanging.pegs_m)
            ):
                raise ValueError("hanging requires a rack, one loop per object and distinct pegs")
        versions = {"insert": "seated-inserts-1", "upright": "upright-1"}
        if len(set(self.objects)) != len(self.objects) or self.container in self.objects:
            raise ValueError("task instances must be distinct")
        if self.kind in versions or self.seating or self.predicate_version in versions.values():
            spec = self.seating
            if not spec or versions.get(self.kind) != self.predicate_version:
                raise ValueError("seating requires its matching frozen task protocol")
            if self.kind == "insert":
                if (
                    not self.container
                    or len(set(spec.slots_xy_m)) < len(self.objects)
                    or not spec.insertion_m
                    or spec.rim_z_m is None
                    or spec.rim_z_m - spec.support_z_m < spec.insertion_m
                ):
                    raise ValueError("insertion requires distinct slots and sufficient rack depth")
            elif self.container or spec.slots_xy_m or spec.rim_z_m is not None or spec.insertion_m:
                raise ValueError("upright targets use world support only")
        is_placement = self.placement is not None
        if (self.kind == "place") != is_placement or (
            self.predicate_version == "place-on-support-1"
        ) != is_placement:
            raise ValueError("placement needs its explicit frozen support protocol")
        if is_placement and (len(self.objects) != 1 or self.container is not None):
            raise ValueError("placement needs one task object and a support, without a container")
        if self.kind == "diagnostic":
            if self.predicate_version != "model-admission-1" or self.objects or self.container:
                raise ValueError(
                    "model admission has no reconstructed task or task success predicate"
                )
            return self
        if self.predicate_version == "model-admission-1":
            raise ValueError("a diagnostic protocol cannot certify a reconstructed task")
        if (self.kind == "pickup") != self.predicate_version.startswith("moving-pickup-"):
            raise ValueError("pickup requires its explicit frozen protocol")
        if (self.kind == "press") != self.predicate_version.startswith("rotating-press-"):
            raise ValueError("press requires its explicit frozen protocol")
        if (self.predicate_version == "rotating-press-2") != bool(self.press_joints):
            raise ValueError("physical press protocol requires declared actuation joints")
        if self.kind in {"pickup", "press"} and (
            len(self.objects) != 1 or self.active_robot is None
        ):
            raise ValueError("dynamic task requires one target and an explicit acting robot")
        if self.predicate_version == "released-stack-1" and self.kind != "stack":
            raise ValueError("released-stack protocol requires a stack task")
        if (self.kind == "nest") != (self.predicate_version == "nested-bowls-1"):
            raise ValueError("nested bowls require their explicit frozen task protocol")
        if (self.kind == "extract") != (self.predicate_version == "extraction-1"):
            raise ValueError("extraction requires its explicit frozen task protocol")
        if self.kind in {"contain", "extract"} and self.container is None:
            raise ValueError("containment task needs a container")
        if len(self.objects) < (2 if self.kind in {"stack", "nest"} else 1):
            raise ValueError("task has too few objects")
        if self.predicate_version in OPEN_BUCKET_PROTOCOLS:
            if self.kind != "contain" or not self.boundary_tolerance_m:
                raise ValueError(
                    "open-bucket predicate needs containment and an explicit contact skin"
                )
        elif self.boundary_tolerance_m is not None:
            raise ValueError("historical predicate versions cannot change boundary tolerance")
        return self


class PhysxSolverSpec(CompactContract):
    """Native solver choices are frozen with a scene, independently of task predicates."""

    position_iterations: int = Field(default=16, ge=1, le=255)
    velocity_iterations: int = Field(default=4, ge=0, le=255)
    algorithm: Literal["tgs", "pgs"] = "tgs"
    external_forces_every_iteration: bool = False
    # Low-energy contact stabilization can freeze poses while velocities remain nonzero.
    stabilization: bool = False
    ccd: bool = True
    friction_correlation_distance_m: Finite | None = Field(default=None, ge=0)

    omit_defaults = ("friction_correlation_distance_m",)


class NeuralBackgroundSpec(Contract):
    """Metric radiance for named static classes. Native contacts remain authoritative."""

    asset: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    world_frame: str = Field(min_length=1)
    backend: Literal["isolated-gsplat"]
    render_recipe: Path
    background_classes: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def registered(self):
        if (
            not self.asset.is_absolute()
            or self.asset.suffix.lower() != ".npz"
            or not self.render_recipe.is_absolute()
        ):
            raise ValueError("bind absolute paths to the metric NPZ and gsplat recipe")
        if any(not name.strip() for name in self.background_classes):
            raise ValueError("background class names cannot be empty")
        return self


class EnvironmentLightSpec(Contract):
    texture: Path | None = None
    intensity: Finite = Field(gt=0)
    rotation_xyz_deg: Vec3 = (90, 0, 0)
    provenance: Claim


class AreaLightSpec(Contract):
    pose: Pose
    width_m: Finite = Field(gt=0)
    height_m: Finite = Field(gt=0)
    intensity: Finite = Field(gt=0)
    provenance: Claim


class RobotAppearance(Contract):
    """Visual finish for the existing authored robot meshes in the metric scene."""

    dark_linear_rgb: tuple[Finite, Finite, Finite]
    dark_max_source: Finite = Field(default=0.08, ge=0, le=0.25)
    dark_roughness: Finite = Field(default=0.42, ge=0, le=1)
    light_roughness: Finite = Field(default=0.55, ge=0, le=1)
    light_albedo_scale: Finite = Field(default=1, gt=0, le=1)
    provenance: Claim

    @model_validator(mode="after")
    def valid_color(self):
        if any(not 0 <= value <= 1 for value in self.dark_linear_rgb):
            raise ValueError("robot paint needs linear RGB channels in [0,1]")
        return self


class RenderSpec(CompactContract):
    renderer: Literal["RayTracedLighting", "PathTracing"]
    samples_per_pixel: int = Field(default=16, ge=1, le=32)
    accumulation_samples: int = Field(default=256, ge=1, le=4096)
    passes_per_frame: int = Field(default=1, ge=1, le=32)
    warmup_frames: int = Field(default=16, ge=0, le=128)
    neural_background: NeuralBackgroundSpec | None = None
    tonemap_operator: Literal[2, 6] | None = None
    path_max_bounces: int | None = Field(default=None, ge=1, le=64)
    path_transmission_bounces: int | None = Field(default=None, ge=1, le=64)
    environment_light: EnvironmentLightSpec | None = None
    area_lights: tuple[AreaLightSpec, ...] = ()
    robot_appearance: RobotAppearance | None = None

    omit_defaults = (
        "environment_light",
        "area_lights",
        "robot_appearance",
        "path_max_bounces",
        "path_transmission_bounces",
    )


class ReplayDrive(Contract):
    stiffness: Finite = Field(gt=0)
    damping: Finite = Field(ge=0)
    command_delay_s: Finite = Field(default=0, ge=0, le=0.5)


class ReplayResponse(Contract):
    """An explicit source-supported R revision; C and policy drives stay separate."""

    version: Literal["replay-response-1"] = "replay-response-1"
    drives: dict[str, dict[str, ReplayDrive]] = Field(min_length=1)
    basis: Claim


class SceneSpec(CompactContract):
    version: str
    case: str
    world_frame: str
    robots: tuple[RobotSpec, ...]
    sensors: tuple[SensorSpec, ...]
    assets: tuple[AssetSpec, ...]
    instances: tuple[InstanceSpec, ...]
    task: TaskSpec
    physics_dt_s: Finite = Field(default=0.004, gt=0)
    solver: PhysxSolverSpec = PhysxSolverSpec()
    render: RenderSpec | None = None
    execution_profile: Literal["plant", "replay", "policy"] = "plant"
    replay_response: ReplayResponse | None = None
    joints: tuple[PrismaticJointSpec, ...] = ()

    @classmethod
    def from_document(cls, data):
        """Older scene files omitted the default stabilization=True."""
        if isinstance(data, dict) and isinstance(solver := data.get("solver", {}), dict):
            data = {**data, "solver": {"stabilization": True, **solver}}
        return cls.model_validate(data)

    omit_defaults = ("replay_response",)

    @property
    def semantic_classes(self) -> tuple[str, ...]:
        return ("robot", *dict.fromkeys(asset.class_label for asset in self.assets))

    @model_validator(mode="after")
    def references(self):
        if self.replay_response:
            groups = {r.name: {g.name for g in r.actuators} for r in self.robots}
            if set(self.replay_response.drives) - set(groups) or any(
                set(value) - groups[name] for name, value in self.replay_response.drives.items()
            ):
                raise ValueError("R revision references unknown robots or actuator groups")
        if len({r.name for r in self.robots}) != len(self.robots) or len(
            {s.name for s in self.sensors}
        ) != len(self.sensors):
            raise ValueError("robot and sensor identities must be unique")
        if any(asset.class_label == "robot" for asset in self.assets):
            raise ValueError("robot semantics are reserved for declared articulations")
        if not self.solver.ccd and any(asset.enable_ccd for asset in self.assets):
            raise ValueError("actor CCD requires enabled scene CCD support")
        assets = {x.name for x in self.assets}
        names = {x.name for x in self.instances}
        if len(assets) != len(self.assets) or len(names) != len(self.instances):
            raise ValueError("asset and instance identities must be unique")
        if any(x.asset not in assets for x in self.instances):
            raise ValueError("instance references an unknown asset")
        if not set(self.task.objects).issubset(names):
            raise ValueError("task references an unknown object")
        if not set(self.task.containers) <= names:
            raise ValueError("task references an unknown container")
        definitions = {a.name: a for a in self.assets}
        if len({j.name for j in self.joints}) != len(self.joints):
            raise ValueError("mechanism joint names must be unique")
        child_names = [j.child for j in self.joints]
        if len(set(child_names)) != len(child_names):
            raise ValueError("a mechanism child has one declared parent")
        instance_map = {i.name: i for i in self.instances}
        for joint in self.joints:
            if not {joint.parent, joint.child} <= names:
                raise ValueError("mechanisms bind declared scene bodies, never robot links")
            if not definitions[instance_map[joint.child].asset].dynamic:
                raise ValueError("a sliding child must be a dynamic physical body")
        parents = {j.child: j.parent for j in self.joints}
        for child in parents:
            visited = set()
            while child in parents:
                if child in visited:
                    raise ValueError("intrinsic mechanisms must form an acyclic assembly")
                visited.add(child)
                child = parents[child]
        by_joint = {j.name: j for j in self.joints}
        for name in self.task.press_joints:
            if name not in by_joint or by_joint[name].parent not in self.task.objects:
                raise ValueError("press actuation must belong to its declared task body")
        if self.task.active_robot and self.task.active_robot not in {r.name for r in self.robots}:
            raise ValueError("task acting robot is absent from scene")
        for instance in self.instances:
            driven = definitions[instance.asset].kinematic
            if driven != (instance.motion is not None):
                raise ValueError("kinematic surfaces and declared external drivers must agree")
            if driven and instance.name in self.task.objects and self.task.kind != "press":
                raise ValueError("manipulated task objects must move through contact physics")
        if self.task.sequence:
            moving = set(self.task.objects)
            if any(not definitions[instance_map[name].asset].dynamic for name in moving):
                raise ValueError("sequence objects must be passive dynamic bodies")
            static = {n for n, i in instance_map.items() if not definitions[i.asset].dynamic}
            for relation in self.task.sequence.relations.values():
                allowed = moving if relation.kind == "cover" else moving | static
                if relation.subject not in moving or not set(relation.targets) <= allowed:
                    raise ValueError("sequence relations must bind their scene bodies")
        background = self.render.neural_background if self.render else None
        if background:
            if background.world_frame != self.world_frame:
                raise ValueError("neural background world_frame differs from scene.world_frame")
            definitions = {a.name: a for a in self.assets}
            protected = (
                set(self.task.objects) | set(self.task.containers) | {r.name for r in self.robots}
            )
            protected_classes = {"robot"} | {
                definitions[i.asset].class_label
                for i in self.instances
                if i.name in protected or definitions[i.asset].dynamic
            }
            if protected_classes & set(background.background_classes):
                raise ValueError("background raster cannot replace robot or task classes")
        if spec := self.task.hanging:
            roles = {i.name: definitions[i.asset] for i in self.instances}
            moving = (*self.task.objects, self.task.container)
            if (
                spec.support not in roles
                or roles[spec.support].dynamic
                or any(not roles[k].dynamic or roles[k].kinematic for k in moving)
            ):
                raise ValueError("hanging requires passive bodies and a static rack support")
        if self.task.predicate_version in OPEN_BUCKET_PROTOCOLS:
            container = next(i for i in self.instances if i.name == self.task.container)
            asset = next(a for a in self.assets if a.name == container.asset)
            if asset.shape != "bucket":
                raise ValueError("open-bucket predicate requires an open bucket cavity")
            if self.task.boundary_tolerance_m > asset.parameters["wall_m"] * 0.1 + 1e-12:
                raise ValueError(
                    "open-bucket contact skin exceeds 10 percent of solid wall thickness"
                )
        return self


class ExecutionProfile(Contract):
    name: Literal["replay", "plant", "policy"]
    replay_source: Literal["wire", "state", "state-trajectory", "action"] | None = None
    drives: dict[str, dict[str, ReplayDrive]] = Field(default_factory=dict)
    provenance: Claim

    @model_validator(mode="after")
    def isolate_replay(self):
        if self.name in {"plant", "policy"} and (self.replay_source is not None or self.drives):
            raise ValueError("policy uses the declared plant; replay servo overrides are forbidden")
        if self.name == "replay" and self.replay_source is None:
            raise ValueError("replay must distinguish commands from measured-state diagnostics")
        return self


class ExecutionProfiles(Contract):
    version: Literal["execution-profiles-1"] = "execution-profiles-1"
    profiles: tuple[ExecutionProfile, ...]

    @model_validator(mode="after")
    def complete_names(self):
        if sorted(p.name for p in self.profiles) not in (
            ["policy", "replay"],
            ["plant", "policy", "replay"],
        ):
            raise ValueError("declare replay/policy and optionally a distinct plant profile")
        return self


def bind_replay_profile(baseline: SceneSpec, profile: ExecutionProfile) -> ExecutionProfile:
    """Materialize missing R drives from an admitted baseline, never the mutable C proposal."""
    if profile.name != "replay":
        return profile
    drives = {
        robot.name: {
            group.name: profile.drives[robot.name][group.name]
            if group.name in profile.drives.get(robot.name, {})
            else ReplayDrive(
                stiffness=group.stiffness,
                damping=group.damping,
                command_delay_s=group.command_delay_s,
            )
            for group in robot.actuators
        }
        for robot in baseline.robots
    }
    if set(profile.drives) - set(drives) or any(
        set(groups) - set(drives[name]) for name, groups in profile.drives.items()
    ):
        raise ValueError("replay profile references unknown baseline robots or actuator groups")
    return profile.model_copy(update={"drives": drives})


def apply_execution_profile(scene: SceneSpec, profile: ExecutionProfile) -> SceneSpec:
    if scene.execution_profile == "replay":
        raise ValueError("select profiles from the shared plant, never a derived replay scene")
    if profile.name == "replay" and scene.replay_response:
        profile = profile.model_copy(
            update={
                "drives": {
                    name: {
                        **profile.drives.get(name, {}),
                        **scene.replay_response.drives.get(name, {}),
                    }
                    for name in set(profile.drives) | set(scene.replay_response.drives)
                },
                "provenance": scene.replay_response.basis,
            }
        )
    if set(profile.drives) - {r.name for r in scene.robots}:
        raise ValueError("execution profile references unknown robots")
    robots = []
    for robot in scene.robots:
        overrides = profile.drives.get(robot.name, {})
        if set(overrides) - {g.name for g in robot.actuators}:
            raise ValueError("execution profile references unknown actuator groups")
        groups = tuple(
            group.model_copy(
                update={**overrides[group.name].model_dump(), "provenance": profile.provenance}
            )
            if group.name in overrides
            else group
            for group in robot.actuators
        )
        robots.append(robot.model_copy(update={"actuators": groups}))
    return SceneSpec.model_validate(
        scene.model_copy(
            update={"robots": tuple(robots), "execution_profile": profile.name}
        ).model_dump()
    )


class EvidenceBundle(Contract):
    episode: str
    root: Path
    task_description: str
    arms: tuple[str, ...]
    joints_per_arm: dict[str, tuple[str, ...]]
    streams: tuple[StreamSpec, ...]
    sensors: tuple[SensorSpec, ...]
    missing: tuple[str, ...]
    source_files: tuple[Path, ...] = ()
    adapter: str = "npy-mp4-v1"
    source_relations: dict[str, Claim] = Field(default_factory=dict)

    @property
    def input_files(self) -> tuple[Path, ...]:
        paths = [*self.source_files]
        for stream in self.streams:
            paths.append(stream.resource)
            if stream.timestamps:
                paths.append(stream.timestamps)
        return tuple(dict.fromkeys(p.resolve() for p in paths))


def read_contract(path: Path, kind: type[Contract]):
    data = yaml.safe_load(path.read_text())
    return SceneSpec.from_document(data) if kind is SceneSpec else kind.model_validate(data)


class _ContractDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        compact = len(sequence) <= 8 and all(
            isinstance(v, (str, int, float, bool)) for v in sequence
        )
        return super().represent_sequence(tag, sequence, flow_style=compact)


def write_contract(path: Path, value: Contract) -> None:
    # Pydantic model_copy(update=...) intentionally bypasses validation. Never persist
    # such a proposal as a valid scene/job before checking its complete nested contract.
    value = type(value).model_validate(value.model_dump(mode="python"))
    data = value.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
    if isinstance(value, SceneSpec):
        data.setdefault("solver", {})["stabilization"] = value.solver.stabilization
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.dump(
            data,
            Dumper=_ContractDumper,
            sort_keys=False,
            width=100,
        )
    )
