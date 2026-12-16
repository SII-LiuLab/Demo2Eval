from __future__ import annotations

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from demo2eval.adapters.datasets import camera_times, command_timeline, recording_origin
from demo2eval.adapters.robots.model import RobotKinematics, transform
from demo2eval.adapters.robots.yam import RobotModel, SurfaceBand, painted_surfaces
from demo2eval.domain.contracts import (
    Claim,
    Contract,
    EvidenceBundle,
    Finite,
    Pose,
    SceneSpec,
    Vec3,
)
from demo2eval.domain.time import MeasuredTrajectory
from demo2eval.reconstruction.geometry import Mesh, read_stl
from demo2eval.reconstruction.handeye import matrix


def look_at(position, target) -> Pose:
    position, target = np.asarray(position, float), np.asarray(target, float)
    z = target - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = Rotation.from_matrix(np.column_stack((x, y, z))).as_quat()
    return Pose(position_m=tuple(position), quaternion_xyzw=tuple(q))


class Landmark(Contract):
    """An uncertain 3D-to-image correspondence, including its evidence strength."""

    point_m: Vec3
    pixel_xy: tuple[Finite, Finite]
    sigma_px: Finite = Field(gt=0)
    sigma_m: Finite = Field(ge=0)
    provenance: Claim


class LineLandmark(Contract):
    """A static world line, without assuming point correspondence along the edge."""

    frame: int = Field(ge=0)
    points_m: tuple[Vec3, Vec3]
    pixels_xy: tuple[tuple[Finite, Finite], tuple[Finite, Finite]]
    sigma_px: Finite = Field(gt=0)
    sigma_m: Finite = Field(ge=0)
    provenance: Claim

    @model_validator(mode="after")
    def distinct_endpoints(self):
        if self.points_m[0] == self.points_m[1] or self.pixels_xy[0] == self.pixels_xy[1]:
            raise ValueError("line constraints need two distinct world and image points")
        return self


def line_reprojection_error(points_m, pixels_xy, pose, intrinsics) -> np.ndarray:
    projected, visible = project(np.asarray(points_m), pose, intrinsics)
    if not visible.all():
        return np.full(2, 1000.0)
    line = np.cross(*np.column_stack((projected, np.ones(2))))
    normal = np.linalg.norm(line[:2])
    if normal < 1e-9:
        return np.full(2, 1000.0)
    return np.abs(np.column_stack((pixels_xy, np.ones(2))) @ line) / normal


class RecordedRig:
    """Camera poses at each source image's own clock, using explicit nominal body FK."""

    def __init__(
        self, scene: SceneSpec, bundle: EvidenceBundle, models: dict[str, RobotKinematics]
    ):
        if scene.case != bundle.episode:
            raise ValueError("camera rig and recording refer to different episodes")
        if any(len(r.gripper_channels) != 1 for r in scene.robots):
            raise ValueError("this nominal FK adapter requires one declared gripper opening")
        if not {r.name for r in scene.robots}.issubset(models):
            raise ValueError("camera rig lacks a robot's explicit kinematic model")
        self.scene, self.models = scene, models
        timelines = {r.name: command_timeline(bundle, r.name, "state") for r in scene.robots}
        self.states = {name: MeasuredTrajectory(value) for name, value in timelines.items()}
        self.origin_ns = recording_origin(bundle, timelines.values()) if timelines else 0
        self.clocks = {
            stream.name: (camera_times(bundle, stream.name, self.origin_ns), "relative_s")
            for stream in bundle.streams
            if stream.kind == "rgb"
        }

    def state_at_image(
        self, robot_name: str, sensor_name: str, frame: int, *, offset_s: float = 0
    ) -> np.ndarray:
        if not np.isfinite(offset_s):
            raise ValueError("image clock hypothesis must be finite")
        stamps, unit = self.clocks[sensor_name]
        if not 0 <= frame < len(stamps):
            raise ValueError("image index lies outside its recorded camera clock")
        robot = next(robot for robot in self.scene.robots if robot.name == robot_name)
        timeline = self.states[robot_name]
        if timeline.clock_kind == "unix_ns" and unit == "relative_s":
            time_s = float(stamps[frame]) + (self.origin_ns - timeline.origin_ns) * 1e-9
        elif timeline.clock_kind == "relative_s" and unit == "relative_s":
            time_s = float(stamps[frame])
        else:
            raise ValueError("camera and robot clocks need an explicit shared reference")
        return timeline.sample(
            time_s + offset_s,
            initial=np.r_[robot.initial_joint_rad, robot.initial_gripper],
        )

    def camera(self, name: str, frame: int, *, offset_s: float = 0) -> Pose:
        sensor = next(s for s in self.scene.sensors if s.name == name)
        if sensor.pose is None:
            raise ValueError("camera calibration is unknown")
        stamps, unit = self.clocks[name]
        if not 0 <= frame < len(stamps):
            raise ValueError("image index lies outside its recorded camera clock")
        if sensor.motion == "fixed":
            return sensor.pose
        if sensor.motion != "mounted":
            raise ValueError("this rig needs a declared fixed or robot-mounted camera")
        robot_name, link = sensor.mount.split("/", 1)
        robot = next(r for r in self.scene.robots if r.name == robot_name)
        values = self.state_at_image(robot_name, name, frame, offset_s=offset_s)
        model = self.models[robot_name]
        poses, _ = model.fk(model.state_map(robot.joints, values[: len(robot.joints)], values[-1]))

        world_camera = matrix(robot.pose) @ poses[link] @ matrix(sensor.pose)
        return Pose(
            position_m=tuple(world_camera[:3, 3]),
            quaternion_xyzw=tuple(Rotation.from_matrix(world_camera[:3, :3]).as_quat()),
        )


def robot_meshes(
    model: RobotModel,
    joints: dict,
    base: Pose,
    body_names: tuple[str, ...] | None = None,
    surface_bands: dict[str, SurfaceBand] | None = None,
) -> list[Mesh]:
    if body_names is not None and not set(body_names) <= {
        body.attrib["name"] for body in model.bodies
    }:
        raise ValueError("calibration selected an unknown model body")
    poses, _ = model.fk(joints)
    rotation = Rotation.from_quat(base.quaternion_xyzw)
    parts = []
    for body in model.bodies:
        if body_names is not None and body.attrib["name"] not in body_names:
            continue
        for geom in body.findall("geom"):
            mesh = read_stl(model.meshes[geom.attrib["mesh"]])
            matrix = poses[body.attrib["name"]] @ transform(geom)
            if surface_bands and body.attrib["name"] in surface_bands:
                _, mesh = painted_surfaces(
                    mesh, transform(geom), surface_bands[body.attrib["name"]]
                )
                matrix = poses[body.attrib["name"]]
            points = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
            parts.append(Mesh(rotation.apply(points) + base.position_m, mesh.faces))
    return parts


def mounted_camera_clearance(sensor, model, joints, *, depth_m=0.08):
    """Check the optical near field against the same arm's nominal visual geometry."""
    parent = model.fk(joints)[0][sensor.mount.split("/", 1)[1]]
    rotation = Rotation.from_matrix(parent[:3, :3]) * Rotation.from_quat(
        sensor.pose.quaternion_xyzw
    )
    origin = parent[:3, :3] @ sensor.pose.position_m + parent[:3, 3]
    triangles, owners = [], []
    base = Pose(position_m=(0.0, 0.0, 0.0))
    for body in model.bodies:
        name = body.attrib["name"]
        for mesh in robot_meshes(model, joints, base, (name,)):
            triangles.append(mesh.vertices[mesh.faces])
            owners.extend([name] * len(mesh.faces))
    if not triangles:
        return {"status": "unavailable", "reason": "no arm visual geometry"}
    a, b, c = np.vstack(triangles).transpose(1, 0, 2)
    edges, sides = b - a, c - a
    fx, fy, cx, cy = sensor.intrinsics
    w, h = sensor.resolution
    u, v = np.meshgrid(np.linspace(0.25 * w, 0.75 * w, 7), np.linspace(0.25 * h, 0.75 * h, 5))
    pixels = np.column_stack((u.ravel(), v.ravel()))
    normalized = (pixels - [cx, cy]) / [fx, fy]
    if any(sensor.distortion):
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        normalized = cv2.undistortPoints(pixels[:, None, :], k, np.asarray(sensor.distortion))[:, 0]
    directions = rotation.apply(np.c_[normalized, np.ones(len(normalized))])
    hits, minimum = {}, None
    for direction in directions:
        q = np.cross(direction, sides)
        determinants = np.einsum("ij,ij->i", edges, q)
        useful = np.abs(determinants) > 1e-12
        inverse = np.divide(1, determinants, out=np.zeros_like(determinants), where=useful)
        delta = origin - a
        cross = np.cross(delta, edges)
        u = np.einsum("ij,ij->i", delta, q) * inverse
        v = (cross @ direction) * inverse
        z = np.einsum("ij,ij->i", sides, cross) * inverse
        valid = (
            useful
            & (u >= 0)
            & (v >= 0)
            & (u + v <= 1)
            & (z >= sensor.clipping_range_m[0])
            & (z <= depth_m)
        )
        candidates = np.flatnonzero(valid)
        if len(candidates):
            first = int(candidates[np.argmin(z[candidates])])
            owner = owners[first]
            hits[owner] = hits.get(owner, 0) + 1
            minimum = float(z[first]) if minimum is None else min(minimum, float(z[first]))
    return {"rays": len(directions), "first_hits": hits, "nearest_depth_m": minimum}


def project(points: np.ndarray, pose: Pose, k: tuple) -> tuple[np.ndarray, np.ndarray]:
    local = (
        Rotation.from_quat(pose.quaternion_xyzw).inv().apply(points - np.asarray(pose.position_m))
    )
    valid = local[:, 2] > 0.005
    fx, fy, cx, cy = k
    uv = np.empty((len(points), 2))
    uv[:] = np.nan
    uv[valid] = local[valid, :2] / local[valid, 2, None] * np.array([fx, fy]) + np.array([cx, cy])
    return uv, valid


def fit_projection(rays: np.ndarray, pixels: np.ndarray) -> dict:
    rays, pixels = np.asarray(rays, float), np.asarray(pixels, float)
    if rays.ndim != 2 or rays.shape[1] != 3 or pixels.shape != (len(rays), 2):
        raise ValueError("projection samples need matching Nx3 rays and Nx2 pixels")
    if (
        len(rays) < 6
        or not np.isfinite([*rays.ravel(), *pixels.ravel()]).all()
        or np.any(rays[:, 2] <= 0)
    ):
        raise ValueError("projection needs at least six finite samples in front of the camera")
    normalized = rays[:, :2] / rays[:, 2, None]
    coefficients, errors = [], []
    for axis in range(2):
        matrix = np.column_stack((normalized[:, axis], np.ones(len(rays))))
        if np.linalg.matrix_rank(matrix) != 2:
            raise ValueError("projection samples do not span both image axes")
        result = np.linalg.lstsq(matrix, pixels[:, axis], rcond=None)[0]
        coefficients.append(result)
        errors.append(matrix @ result - pixels[:, axis])
    return {
        "intrinsics": [
            float(coefficients[0][0]),
            float(coefficients[1][0]),
            float(coefficients[0][1]),
            float(coefficients[1][1]),
        ],
        "residual_max_px": float(np.linalg.norm(np.column_stack(errors), axis=1).max()),
    }


def ray_plane(pixel: np.ndarray, pose: Pose, intrinsics: tuple, plane_z: float) -> np.ndarray:
    fx, fy, cx, cy = intrinsics
    direction = Rotation.from_quat(pose.quaternion_xyzw).apply(
        [(pixel[0] - cx) / fx, (pixel[1] - cy) / fy, 1]
    )
    origin = np.asarray(pose.position_m)
    if abs(direction[2]) < 1e-8:
        raise ValueError("ray parallel to the support plane")
    distance = (plane_z - origin[2]) / direction[2]
    if distance <= 0:
        raise ValueError("support plane lies behind the camera")
    return origin + distance * direction


def transfer_local_pose(pose: Pose, old_base: Pose, new_base: Pose) -> Pose:
    turn = (
        Rotation.from_quat(new_base.quaternion_xyzw)
        * Rotation.from_quat(old_base.quaternion_xyzw).inv()
    )
    offset = np.subtract(pose.position_m, old_base.position_m)
    return Pose(
        position_m=turn.apply(offset) + new_base.position_m,
        quaternion_xyzw=(turn * Rotation.from_quat(pose.quaternion_xyzw)).as_quat(),
    )


def fit_planar_pose(xy_m, pixels, camera: Pose, intrinsics, plane_z_m: float) -> Pose:
    xy, uv = np.asarray(xy_m, float), np.asarray(pixels, float)
    if xy.ndim != 2 or xy.shape != uv.shape or xy.shape[1] != 2 or len(xy) < 3:
        raise ValueError("need at least three matching XY/pixel pairs")
    if not np.isfinite([xy, uv]).all() or not np.isfinite(plane_z_m):
        raise ValueError("non-finite survey")
    world = np.stack([ray_plane(point, camera, intrinsics, plane_z_m)[:2] for point in uv])
    u, s, vt = np.linalg.svd((xy - xy.mean(0)).T @ (world - world.mean(0)))
    if s[-1] <= 1e-9 * s[0] or np.linalg.det(u @ vt) < 0:
        raise ValueError("landmarks are degenerate or reflected")
    rotation = u @ vt
    origin = world.mean(0) - xy.mean(0) @ rotation

    def residual(x):
        points = Rotation.from_euler("z", x[2]).apply(np.c_[xy, np.zeros(len(xy))])
        measured, visible = project(points + [*x[:2], plane_z_m], camera, intrinsics)
        if not visible.all():
            raise ValueError("landmarks behind the camera")
        return (measured - uv).ravel()

    fit = least_squares(residual, [*origin, np.arctan2(*rotation[0, ::-1])], loss="soft_l1")
    if not fit.success:
        raise ValueError("planar pose did not converge")
    return Pose(
        position_m=(*fit.x[:2], plane_z_m),
        quaternion_xyzw=Rotation.from_euler("z", fit.x[2]).as_quat(),
    )


def silhouette(parts: list[np.ndarray], pose: Pose, k: tuple, size: tuple) -> np.ndarray:
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for part in parts:
        pixels, valid = project(part, pose, k)
        pixels = pixels[valid]
        if len(pixels) >= 3:
            pixels = np.clip(pixels, [-width * 4, -height * 4], [width * 5, height * 5]).astype(
                np.int32
            )
            cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
    return mask.astype(bool)


def mesh_silhouette(parts: list[Mesh], pose: Pose, k: tuple, size: tuple) -> np.ndarray:
    """Rasterize triangles rather than filling concave tool parts with their convex hull."""
    width, height = size
    image = np.zeros((height, width), np.uint8)
    rotation = Rotation.from_quat(pose.quaternion_xyzw).inv()
    fx, fy, cx, cy = k
    near = 0.005
    for part in parts:
        local = rotation.apply(part.vertices - np.asarray(pose.position_m))
        polygons = local[part.faces]
        valid = polygons[:, :, 2] >= near
        complete = polygons[valid.all(1)]
        projected = complete[:, :, :2] / complete[:, :, 2, None] * [fx, fy] + [cx, cy]
        visible = (
            (projected[:, :, 0].min(1) < width)
            & (projected[:, :, 0].max(1) >= 0)
            & (projected[:, :, 1].min(1) < height)
            & (projected[:, :, 1].max(1) >= 0)
        )
        for triangle in projected[visible]:
            cv2.fillConvexPoly(image, np.rint(triangle).astype(np.int32), 1)
        for triangle in polygons[valid.any(1) & ~valid.all(1)]:
            clipped = []
            for a, b in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
                if a[2] >= near:
                    clipped.append(a)
                if (a[2] >= near) != (b[2] >= near):
                    clipped.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
            points = np.asarray(clipped)
            pixels = points[:, :2] / points[:, 2, None] * [fx, fy] + [cx, cy]
            cv2.fillConvexPoly(image, np.rint(pixels).astype(np.int32), 1)
    return image.astype(bool)
