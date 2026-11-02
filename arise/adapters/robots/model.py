"""Shared metric body hierarchy and FK; source-specific loading stays in adapters."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation


def vector(text: str | None, default: tuple) -> np.ndarray:
    return np.asarray(default if text is None else [float(x) for x in text.split()], float)


def rotation(element: ET.Element) -> Rotation:
    q = vector(element.get("quat"), (1, 0, 0, 0))
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def transform(element: ET.Element) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation(element).as_matrix()
    out[:3, 3] = vector(element.get("pos"), (0, 0, 0))
    return out


def numbers(values) -> str:
    return " ".join(f"{float(x):.12g}" for x in values)


class RobotKinematics(Protocol):
    """Source geometry and named coordinates consumed by rendering."""

    family: str | None
    bodies: tuple[ET.Element, ...]
    meshes: dict[str, Path]

    def fk(
        self, joints: dict[str, float]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]: ...

    def state_map(
        self, names: tuple[str, ...], arm: np.ndarray, gripper: float
    ) -> dict[str, float]: ...

    def visual_color(self, body: ET.Element, geom: ET.Element) -> tuple[float, ...]: ...


class GeometryModel:
    def __init__(
        self,
        body: ET.Element,
        meshes: dict[str, Path],
        sites: dict[str, str],
        exclusions: tuple[tuple[str, str], ...] = (),
        family: str | None = None,
        source_files: tuple[Path, ...] = (),
    ):
        self.body = body
        self.meshes = meshes
        self.sites = sites
        self.bodies = tuple(body.iter("body"))
        self.joints = tuple(j for b in self.bodies for j in b.findall("joint"))
        self.joint_names = tuple(j.attrib["name"] for j in self.joints)
        self.exclusions = exclusions
        self.family = family
        self.source_files = source_files

    @property
    def input_files(self) -> tuple[Path, ...]:
        return tuple(
            dict.fromkeys(p.resolve() for p in (*self.source_files, *self.meshes.values()))
        )

    def visual_color(self, body: ET.Element, geom: ET.Element) -> tuple[float, ...]:
        rgba = vector(geom.get("rgba"), (0.5, 0.5, 0.5, 1))
        if rgba.shape != (4,) or not np.isfinite(rgba).all() or np.any((rgba < 0) | (rgba > 1)):
            raise ValueError(f"{body.get('name')}: source geom rgba needs four values in [0, 1]")
        return tuple(rgba)

    def fk(self, joints: dict[str, float]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        bodies, sites = {}, {}

        def visit(body, parent):
            pose = parent @ transform(body)
            for joint in body.findall("joint"):
                value = joints.get(joint.attrib["name"], 0)
                axis = vector(joint.get("axis"), (0, 0, 1))
                axis /= np.linalg.norm(axis)
                delta = np.eye(4)
                if joint.get("type", "hinge") == "slide":
                    delta[:3, 3] = axis * value
                else:
                    delta[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                    anchor = vector(joint.get("pos"), (0, 0, 0))
                    delta[:3, 3] = anchor - delta[:3, :3] @ anchor
                pose = pose @ delta
            bodies[body.attrib["name"]] = pose
            for site in body.findall("site"):
                sites[site.attrib["name"]] = pose @ transform(site)
            for child in body.findall("body"):
                visit(child, pose)

        visit(self.body, np.eye(4))
        return bodies, sites
