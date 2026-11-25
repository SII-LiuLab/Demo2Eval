"""Reject newly occluded mounted cameras before spending a native replay."""

from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import SceneSpec, SensorSpec
from demo2eval.reconstruction.geometry import read_stl

_HOUSING_DISTANCE_M = 0.08
_MAX_NEWLY_BLOCKED_FRACTION = 0.25


@lru_cache(maxsize=8)
def _link_triangles(urdf: Path, name: str) -> np.ndarray:
    parts = []
    for visual in ElementTree.parse(urdf).findall(f"./link[@name='{name}']/visual"):
        mesh = visual.find("geometry/mesh")
        if mesh is None:
            continue
        asset = urdf.parent / mesh.attrib["filename"]
        if not asset.resolve().is_relative_to(urdf.parent) or asset.suffix.lower() != ".stl":
            continue
        geometry = read_stl(asset)
        origin = visual.find("origin")
        pose = origin.attrib if origin is not None else {}
        xyz = np.fromstring(pose.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(pose.get("rpy", "0 0 0"), sep=" ")
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        vertices = Rotation.from_euler("xyz", rpy).apply(geometry.vertices * scale) + xyz
        parts.append(vertices[geometry.faces])
    return np.concatenate(parts) if parts else np.empty((0, 3, 3))


def housing_occlusion(sensor: SensorSpec, triangles: np.ndarray) -> float | None:
    """Fraction of a central ray grid hitting the mounting link beyond the near plane."""
    if (
        not len(triangles)
        or not sensor.pose
        or not sensor.intrinsics
        or not sensor.resolution
        or any(sensor.distortion)
    ):
        return None
    fx, fy, cx, cy = sensor.intrinsics
    width, height = sensor.resolution
    u, v = np.meshgrid(np.linspace(0.15, 0.85, 7) * width, np.linspace(0.15, 0.85, 7) * height)
    rays = np.column_stack(((u.ravel() - cx) / fx, (v.ravel() - cy) / fy, np.ones(u.size)))
    directions = Rotation.from_quat(sensor.pose.quaternion_xyzw).apply(rays)
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    from_vertex = np.asarray(sensor.pose.position_m) - triangles[:, 0]
    q = np.cross(from_vertex, edge1)
    near = sensor.clipping_range_m[0]
    blocked = 0
    for direction in directions:
        perpendicular = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, perpendicular)
        valid = abs(det) > 1e-10
        inv = np.divide(1, det, out=np.zeros_like(det), where=valid)
        a = inv * np.einsum("ij,ij->i", from_vertex, perpendicular)
        b = inv * np.einsum("ij,j->i", q, direction)
        z = inv * np.einsum("ij,ij->i", edge2, q)
        distance = z * np.linalg.norm(direction)
        blocked += np.any(
            valid
            & (a >= 0)
            & (b >= 0)
            & (a + b <= 1)
            & (z >= near)
            & (distance < _HOUSING_DISTANCE_M)
        )
    return float(blocked / len(directions))


def check_camera_clearance(parent: SceneSpec, candidate: SceneSpec, robot_asset: Path) -> None:
    """Check changed optical centers/intrinsics where the native asset has a sibling URDF."""
    urdf = robot_asset.with_suffix(".urdf").resolve()
    previous = {sensor.name: sensor for sensor in parent.sensors}
    for sensor in candidate.sensors:
        old = previous.get(sensor.name)
        if sensor == old or sensor.motion != "mounted" or not old or old.mount != sensor.mount:
            continue
        _, _, link = (sensor.mount or "").partition("/")
        if not urdf.is_file() or not link:
            continue
        try:
            triangles = _link_triangles(urdf, link)
        except (KeyError, OSError, ValueError, SyntaxError, ElementTree.ParseError):
            # Other robot formats remain eligible for normal native verification.
            continue
        before = housing_occlusion(old, triangles)
        after = housing_occlusion(sensor, triangles)
        if (
            before is not None
            and after is not None
            and after - before >= _MAX_NEWLY_BLOCKED_FRACTION
        ):
            raise ValueError(
                f"{sensor.name} optical preflight: {link} blocks {after:.0%} of central rays "
                f"past the native near clip (parent {before:.0%}). Keep the visible parent "
                "camera center and test a source-supported rotation or revise the mount."
            )
