"""Compose the cited i2rt arm/tool assets; expose FK and a portable URDF source."""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, model_validator

from demo2eval.adapters.robots.model import GeometryModel, numbers, rotation, transform, vector
from demo2eval.domain.contracts import Claim, Contract, Finite, Vec3

if TYPE_CHECKING:
    from demo2eval.reconstruction.geometry import Mesh


class SurfaceBand(Contract):
    """A body-fixed paint region, independent of cameras and physical collision geometry."""

    axis: Literal[0, 1, 2]
    interval_m: tuple[Finite, Finite]
    color_rgb: Vec3

    @model_validator(mode="after")
    def valid_band(self):
        if self.interval_m[0] >= self.interval_m[1] or any(c < 0 or c > 1 for c in self.color_rgb):
            raise ValueError("paint needs an ordered metric interval and bounded linear RGB")
        return self


def painted_surfaces(
    source: Mesh, geometry_pose: np.ndarray, band: SurfaceBand
) -> tuple[Mesh, Mesh]:
    from demo2eval.reconstruction.geometry import Mesh, clip_surface, merge

    mesh = Mesh(source.vertices @ geometry_pose[:3, :3].T + geometry_pose[:3, 3], source.faces)
    low, high = band.interval_m
    inside = clip_surface(
        clip_surface(mesh, band.axis, low, above=True), band.axis, high, above=False
    )
    outside = [
        clip_surface(mesh, band.axis, low, above=False),
        clip_surface(mesh, band.axis, high, above=True),
    ]
    outside = [part for part in outside if len(part.faces)]
    if not len(inside.faces) or not outside:
        raise ValueError("robot paint band must intersect its declared source surface")
    return merge(outside), inside


class RobotAppearance(Contract):
    family: str
    colors: dict[str, Vec3]
    bands: dict[str, SurfaceBand] = Field(default_factory=dict)
    provenance: Claim


def reflect_parallel_motor_pd(
    kp_nm_rad: float,
    kd_nm_s_rad: float,
    motor_span_rad: float,
    finger_span_m: float,
    driven_fingers: int,
) -> tuple[float, float]:
    """Reflect a motor servo through equal, coupled prismatic fingers by virtual work."""
    values = np.asarray([kp_nm_rad, kd_nm_s_rad, motor_span_rad, finger_span_m])
    if (
        not np.isfinite(values).all()
        or np.any(values[:2] < 0)
        or np.any(values[2:] <= 0)
        or not isinstance(driven_fingers, int)
        or driven_fingers < 1
    ):
        raise ValueError("motor reflection needs finite SI gains and positive transmission spans")
    # Both spring energy and damping power must be shared by the coupled fingers.
    factor = (motor_span_rad / finger_span_m) ** 2 / driven_fingers
    return float(kp_nm_rad * factor), float(kd_nm_s_rad * factor)


class RobotCollision(Contract):
    family: str
    links: tuple[str, ...]
    approximation: Literal["convex_decomposition", "sdf"]
    sdf_resolution: int = Field(default=512, ge=32, le=1024)
    exclude_pairs: tuple[tuple[str, str], ...] = ()
    provenance: Claim


def native_description(asset: Path):
    from demo2eval.domain.embodiment import Embodiment, FingerTransmission

    return Embodiment(
        family="yam",
        urdf=asset.with_suffix(".urdf"),
        usd=asset,
        base_link="base",
        tool_link="gripper",
        arm_joints=tuple(f"joint{i}" for i in range(1, 7)),
        fingers=tuple(
            FingerTransmission(joint=f"joint{i}", closed_m=0, open_m=0.0475) for i in (7, 8)
        ),
        tool_offset_m=(0, 0, -0.1347),
        provenance=Claim(kind="derived", source="i2rt linear_4310 + pinned native YAM URDF"),
    )


class RobotModel(GeometryModel):
    def visual_color(self, body: ET.Element, geom: ET.Element) -> tuple[float, ...]:
        # Preserve the legacy preview palette independently of MJCF diagnostic colors.
        return (
            (0.05, 0.05, 0.05)
            if body.attrib["name"] in {"base", "gripper", "tip_left", "tip_right"}
            else (0.85, 0.85, 0.86)
        )

    @classmethod
    def i2rt(cls, root: Path, arm: str = "yam", tool: str = "linear_4310"):
        arm_path = root / "robot_models" / "arm" / arm / f"{arm}.xml"
        tool_path = root / "robot_models" / "gripper" / tool / f"{tool}.xml"
        a, g = ET.parse(arm_path).getroot(), ET.parse(tool_path).getroot()
        body = copy.deepcopy(a.find("worldbody/body"))
        if body is None:
            raise ValueError("robot model has no base body")
        tip = body
        while tip.find("body") is not None:
            tip = tip.find("body")
        tip.append(copy.deepcopy(g.find("worldbody/body")))
        meshes = {}
        for node, path in [(a, arm_path), (g, tool_path)]:
            for mesh in node.findall("asset/mesh"):
                meshes[mesh.attrib["name"]] = path.parent / "assets" / mesh.attrib["file"]
        sites = {
            s.attrib["name"]: b.attrib["name"] for b in body.iter("body") for s in b.findall("site")
        }
        exclusions = tuple(
            (e.attrib["body1"], e.attrib["body2"])
            for node in [a, g]
            for e in node.findall("contact/exclude")
        )
        return cls(body, meshes, sites, exclusions, family=arm, source_files=(arm_path, tool_path))

    def gripper_stroke(self) -> float:
        slides = [j for j in self.joints if j.get("type") == "slide"]
        if not slides:
            raise ValueError("tool has no sliding gripper")
        low, high = vector(slides[0].get("range"), (0, 0))
        return float(high - low)

    def state_map(self, names: tuple[str, ...], arm: np.ndarray, gripper: float) -> dict:
        if not set(names).issubset(self.joint_names) or len(names) != len(arm):
            raise ValueError("recorded joint mapping does not match the selected model")
        values = dict(zip(names, arm, strict=True))
        for joint in self.joints:
            if joint.get("type") == "slide":
                low, high = vector(joint.get("range"), (0, 0))
                values[joint.attrib["name"]] = float(low + gripper * (high - low))
        return values

    def write_urdf(
        self,
        path: Path,
        appearance: RobotAppearance | None = None,
        collision: RobotCollision | None = None,
    ) -> None:
        if appearance:
            if appearance.family != self.family:
                raise ValueError("appearance profile belongs to a different robot family")
            if not (set(appearance.colors) | set(appearance.bands)).issubset(
                b.attrib["name"] for b in self.bodies
            ):
                raise ValueError("appearance references an absent robot body")
            if not set(appearance.bands) <= set(appearance.colors):
                raise ValueError("painted robot bodies need an explicit base color")
            if any(
                np.any((np.asarray(c) < 0) | (np.asarray(c) > 1))
                for c in (
                    *appearance.colors.values(),
                    *(b.color_rgb for b in appearance.bands.values()),
                )
            ):
                raise ValueError("robot reflectance priors must lie in [0, 1]")
            if any(b.interval_m[0] >= b.interval_m[1] for b in appearance.bands.values()):
                raise ValueError("robot paint intervals must have positive metric extent")
        robot = ET.Element("robot", name=self.family or "articulation")
        if collision:
            names = {body.attrib["name"] for body in self.bodies}
            if (
                collision.family != self.family
                or not collision.links
                or len(set(collision.links)) != len(collision.links)
                or not set(collision.links) <= names
            ):
                raise ValueError(
                    "collision profile must identify existing bodies in this robot family"
                )
            if any(a == b or a not in names or b not in names for a, b in collision.exclude_pairs):
                raise ValueError("robot collision exclusions require two distinct source bodies")
            for name in collision.links:
                ET.SubElement(
                    robot,
                    "demo2eval_collision",
                    body=name,
                    approximation=collision.approximation,
                    sdf_resolution=str(collision.sdf_resolution),
                )

        path.parent.mkdir(parents=True, exist_ok=True)
        mesh_dir = path.parent / "meshes"
        mesh_dir.mkdir(exist_ok=True)
        for name, source in self.meshes.items():
            shutil.copyfile(source, mesh_dir / f"{name}.stl")

        def origin(parent, element):
            ET.SubElement(
                parent,
                "origin",
                xyz=numbers(vector(element.get("pos"), (0, 0, 0))),
                rpy=numbers(rotation(element).as_euler("xyz")),
            )

        def visit(body, parent):
            name = body.attrib["name"]
            link = ET.SubElement(robot, "link", name=name)
            inertia = body.find("inertial")
            if inertia is None:
                raise ValueError(f"model has no inertia: {name}")
            inertial = ET.SubElement(link, "inertial")
            origin(inertial, inertia)
            ET.SubElement(inertial, "mass", value=inertia.attrib["mass"])
            i = vector(inertia.get("diaginertia"), ())
            ET.SubElement(
                inertial,
                "inertia",
                ixx=str(i[0]),
                iyy=str(i[1]),
                izz=str(i[2]),
                ixy="0",
                ixz="0",
                iyz="0",
            )
            for index, geom in enumerate(body.findall("geom")):
                for kind in ("visual", "collision"):
                    if (
                        kind == "collision"
                        and geom.get("contype") == "0"
                        and not (collision and name in collision.links)
                    ):
                        continue
                    if kind == "visual" and appearance and name in appearance.bands:
                        from demo2eval.reconstruction.geometry import read_stl, write_stl

                        source = read_stl(self.meshes[geom.attrib["mesh"]])
                        band = appearance.bands[name]
                        outside, inside = painted_surfaces(source, transform(geom), band)
                        for suffix, part, color in (
                            ("base", outside, appearance.colors[name]),
                            ("paint", inside, band.color_rgb),
                        ):
                            stem = f"{name}_{index}_{suffix}"
                            write_stl(mesh_dir / f"{stem}.stl", part)
                            visual = ET.SubElement(link, "visual", name=stem)
                            geo = ET.SubElement(visual, "geometry")
                            ET.SubElement(geo, "mesh", filename=f"meshes/{stem}.stl")
                            material = ET.SubElement(visual, "material", name=f"{stem}_color")
                            ET.SubElement(material, "color", rgba=numbers((*color, 1)))
                        continue
                    shape = ET.SubElement(link, kind, name=f"{name}_{index}_{kind}")
                    origin(shape, geom)
                    geo = ET.SubElement(shape, "geometry")
                    ET.SubElement(geo, "mesh", filename=f"meshes/{geom.attrib['mesh']}.stl")
                    if kind == "visual":
                        material = ET.SubElement(shape, "material", name=f"{name}_color")
                        # MJCF's diagnostic rainbow is replaced by a declared visual prior.
                        rgba = (
                            "0.08 0.08 0.08 1"
                            if name in {"base", "gripper", "tip_left", "tip_right"}
                            else "0.85 0.86 0.86 1"
                        )
                        if appearance and name in appearance.colors:
                            rgba = numbers((*appearance.colors[name], 1))
                        ET.SubElement(material, "color", rgba=rgba)
            if parent:
                joints = body.findall("joint")
                if len(joints) > 1:
                    raise ValueError("this MJCF adapter requires one joint per body")
                j = joints[0] if joints else None
                kind = (
                    "fixed"
                    if j is None
                    else ("prismatic" if j.get("type") == "slide" else "revolute")
                )
                joint = ET.SubElement(
                    robot,
                    "joint",
                    name=f"{parent}_{name}" if j is None else j.attrib["name"],
                    type=kind,
                )
                ET.SubElement(joint, "parent", link=parent)
                ET.SubElement(joint, "child", link=name)
                origin(joint, body)
                if j is not None:
                    if np.linalg.norm(vector(j.get("pos"), (0, 0, 0))) > 1e-10:
                        raise ValueError("nonzero joint anchor needs an intermediate URDF frame")
                    ET.SubElement(joint, "axis", xyz=numbers(vector(j.get("axis"), (0, 0, 1))))
                    low, high = vector(j.get("range"), ())
                    effort = vector(j.get("actuatorfrcrange"), (-10, 10))
                    ET.SubElement(
                        joint,
                        "limit",
                        lower=str(low),
                        upper=str(high),
                        effort=str(max(abs(effort))),
                        velocity="5",
                    )
                    if name == "tip_right":
                        # The documented mechanism couples both fingers, not the object.
                        slides = [x for x in self.joints if x.get("type") == "slide"]
                        ET.SubElement(
                            joint,
                            "mimic",
                            joint=slides[0].attrib["name"],
                            multiplier="1",
                            offset="0",
                        )
            for child in body.findall("body"):
                visit(child, name)

        visit(self.body, None)
        # This adapter extension preserves MJCF filters for the native post-import validator.
        exclusions = (*self.exclusions, *(collision.exclude_pairs if collision else ()))
        for first, second in dict.fromkeys(exclusions):
            ET.SubElement(robot, "demo2eval_contact_exclusion", body1=first, body2=second)
        ET.indent(robot, space="  ")
        ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)


class YamGripper:
    """Preserve the frozen native YAM reset/readback arithmetic in its own adapter."""

    def __init__(self, calibrated=None):
        self.calibrated = calibrated

    def initialize(self, q, indices, names, limits, opening: float):
        if self.calibrated is not None:
            return self.calibrated.initialize(q, indices, names, limits, opening)
        q[:, indices] = limits[..., 0] + opening * (limits[..., 1] - limits[..., 0])

    def measured(self, names, positions: np.ndarray, limits: np.ndarray):
        if self.calibrated is not None:
            return self.calibrated.measured(names, positions, limits)
        return ((positions - limits[..., 0]) / (limits[..., 1] - limits[..., 0])).mean(axis=-1)

    def predicate(self, names, positions: np.ndarray) -> float:
        # Keep the frozen physical release threshold, including for a corrected command range.
        return float(positions[0]) / 0.0475
