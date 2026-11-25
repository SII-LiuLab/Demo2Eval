"""Fit camera hypotheses against CAD silhouettes and actual recorded sample clocks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import differential_evolution, minimize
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
    write_contract,
)
from demo2eval.domain.time import MeasuredTrajectory
from demo2eval.reconstruction.geometry import Mesh, read_stl


def look_at(position, target) -> Pose:
    """A CV optical camera has +z forward and +y down in the Z-up world."""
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
    """Pixel distances to a projected 3D line; visible image segments may be partial."""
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

        def matrix(pose):
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
            transform[:3, 3] = pose.position_m
            return transform

        world_camera = matrix(robot.pose) @ poses[link] @ matrix(sensor.pose)
        return Pose(
            position_m=tuple(world_camera[:3, 3]),
            quaternion_xyzw=tuple(Rotation.from_matrix(world_camera[:3, :3]).as_quat()),
        )


def align_similarity(source: np.ndarray, target: np.ndarray):
    """Fit a positive-scale gauge; anchor residuals are not measurement confidence."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError(
            "similarity alignment needs matching Nx3 centres from at least three views"
        )
    if not np.isfinite([source, target]).all():
        raise ValueError("similarity anchors must be finite")
    a, b = source - source.mean(0), target - target.mean(0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("camera centres do not constrain a three-dimensional similarity gauge")
    u, singular, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float((singular * sign).sum() / np.mean(np.sum(a * a, axis=1)))
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    if scale <= 0:
        raise ValueError("similarity gauge has nonpositive scale")
    return scale, rotation, translation


def camera_prior(
    scene: SceneSpec, rig: RecordedRig, prior: Path, output: Path, *, square_pixels: bool = False
) -> dict:
    """Propose one shared camera rig from network estimates, preserving mounted transforms."""
    from demo2eval.runtime.provenance import digest

    data = np.load(prior, allow_pickle=False)
    names = [str(name).split("/") for name in data["names"]]
    if any(len(name) != 4 or name[1] != scene.case for name in names):
        raise ValueError("camera prior belongs to a different episode")
    ids = [name[2] for name in names]
    if len(set(ids)) != len(ids) or not set(ids) <= {s.name for s in scene.sensors}:
        raise ValueError("camera prior must identify each declared view uniquely")
    extrinsics, intrinsics = data["extrinsics"], data["intrinsics"]
    if extrinsics.shape != (len(ids), 3, 4) or intrinsics.shape != (len(ids), 3, 3):
        raise ValueError("camera prior needs Nx3x4 world-to-camera matrices and Nx3x3 intrinsics")
    rotations = np.swapaxes(extrinsics[:, :, :3], 1, 2)
    if (
        not np.isfinite(extrinsics).all()
        or not np.isfinite(intrinsics).all()
        or not np.allclose(rotations @ np.swapaxes(rotations, 1, 2), np.eye(3), atol=1e-4)
        or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
    ):
        raise ValueError("camera prior contains invalid rotations or nonfinite values")
    centers = -np.einsum("nij,nj->ni", rotations, extrinsics[:, :, 3])
    old = [rig.camera(name[2], int(name[3])) for name in names]
    anchors = np.array([pose.position_m for pose in old])
    scale, rotation, translation = align_similarity(centers, anchors)
    residual = np.linalg.norm(scale * centers @ rotation.T + translation - anchors, axis=1)

    def matrix(pose):
        result = np.eye(4)
        result[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
        result[:3, 3] = pose.position_m
        return result

    fitted = []
    for sensor in scene.sensors:
        if sensor.name not in ids:
            fitted.append(sensor)
            continue
        i = ids.index(sensor.name)
        world = np.eye(4)
        world[:3, :3] = rotation @ rotations[i]
        world[:3, 3] = scale * rotation @ centers[i] + translation
        if sensor.motion == "mounted":
            parent = matrix(old[i]) @ np.linalg.inv(matrix(sensor.pose))
            world = np.linalg.inv(parent) @ world
        elif sensor.motion != "fixed":
            raise ValueError("camera prior needs a fixed or explicitly mounted sensor")
        height, width = data["processed_images"].shape[1:3]
        k = intrinsics[i].copy()
        k[0] *= sensor.resolution[0] / width
        k[1] *= sensor.resolution[1] / height
        fx, fy = float(k[0, 0]), float(k[1, 1])
        if square_pixels:
            fx = fy = (fx + fy) / 2
        fitted.append(
            sensor.model_copy(
                update={
                    "pose": Pose(
                        position_m=tuple(world[:3, 3]),
                        quaternion_xyzw=tuple(Rotation.from_matrix(world[:3, :3]).as_quat()),
                    ),
                    "intrinsics": (fx, fy, float(k[0, 2]), float(k[1, 2])),
                    "provenance": Claim(
                        kind="estimated",
                        source=f"{prior}/{digest(prior)}",
                        note="Joint network camera prior; gauge uses estimated camera centres. "
                        "Independent native reprojection and RGB validation required.",
                    ),
                }
            )
        )
    updated = SceneSpec.model_validate(
        scene.model_copy(
            update={"sensors": tuple(fitted), "version": "joint-camera-prior-1"}
        ).model_dump()
    )
    write_contract(output, updated)
    return {
        "prior_sha256": digest(prior),
        "scale": scale,
        "anchor_residual_m": residual.tolist(),
        "views": ids,
        "untouched_views": [s.name for s in scene.sensors if s.name not in ids],
        "square_pixel_hypothesis": square_pixels,
        "scope": "estimated shared-camera proposal; not validated geometry or metric depth",
    }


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


def robot_appearance_meshes(
    model: RobotModel,
    joints: dict,
    base: Pose,
    white_bodies: tuple[str, ...],
    surface_bands: dict[str, SurfaceBand],
) -> tuple[list[Mesh], tuple[int, ...]]:
    """Keep black housings as occluders when proposing calibration from white shells."""
    if not set(white_bodies) <= set(surface_bands):
        raise ValueError("white bodies require declared paint regions")
    poses, _ = model.fk(joints)
    rotation = Rotation.from_quat(base.quaternion_xyzw)
    parts, labels = [], []
    for body in model.bodies:
        name = body.attrib["name"]
        for geom in body.findall("geom"):
            source = read_stl(model.meshes[geom.attrib["mesh"]])
            frame = transform(geom)
            if name in white_bodies:
                outside, inside = painted_surfaces(source, frame, surface_bands[name])
                surfaces = [(outside, 0), (inside, 1)]
            else:
                surfaces = [
                    (Mesh(source.vertices @ frame[:3, :3].T + frame[:3, 3], source.faces), 0)
                ]
            matrix = poses[name]
            for mesh, label in surfaces:
                if not len(mesh.faces):
                    continue
                points = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
                parts.append(Mesh(rotation.apply(points) + base.position_m, mesh.faces))
                labels.append(label)
    return parts, tuple(labels)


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
    """Estimate delivered pinhole intrinsics from independent 3D fiducial rays."""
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


def silhouette_support_iou(target, predicted, uncertainty_px=0):
    """Ignore an explicitly uncertain boundary, retaining certain positive/negative pixels.

    Empty source cores are unknown. A vanished prediction never explains positive support.
    Zero uncertainty is exactly the legacy binary overlap, not another acceptance protocol.
    """
    if uncertainty_px == 0:
        union = (target | predicted).sum()
        return float((target & predicted).sum() / union) if union else None
    core = cv2.distanceTransform(target.astype("uint8"), cv2.DIST_L2, 5) > uncertainty_px
    outside = cv2.distanceTransform((~target).astype("uint8"), cv2.DIST_L2, 5) > uncertainty_px
    if not core.any():
        return None
    observed_prediction = predicted & (core | outside)
    return float((core & observed_prediction).sum() / (core | observed_prediction).sum())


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
            # Clip straddling triangles; ignoring them can reward cameras inside opaque housings.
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


def fit_static(
    scene: SceneSpec,
    model: RobotModel,
    samples: Path,
    masks: Path,
    raw: Path,
    output: Path,
    iterations: int = 12,
    anchors: dict[str, tuple[Landmark, ...]] | None = None,
    max_evaluations: int = 600,
    mask_sigma_px: float = 2.0,
    optimize: bool = True,
    square_pixels: bool = False,
    body_names: tuple[str, ...] | None = None,
    white_threshold: int | None = None,
    rasterizer_factory: Callable | None = None,
    surface_bands: dict[str, SurfaceBand] | None = None,
    lock_intrinsics: bool = False,
) -> dict:
    if (
        iterations < 0
        or max_evaluations < 1
        or not np.isfinite(mask_sigma_px)
        or mask_sigma_px <= 0
    ):
        raise ValueError("calibration needs finite uncertainty and positive evaluation budgets")
    data = np.load(samples, allow_pickle=False)
    seg = np.load(masks, allow_pickle=False)
    if not np.array_equal(data["names"], seg["names"]):
        raise ValueError("calibration images and masks do not refer to the same frames")
    episode = next(p.parent for p in raw.glob("*/*/metadata.json") if p.parent.name == scene.case)
    robot_prompt = list(seg["prompts"]).index("robot arm")
    if white_threshold is not None and (not body_names or not 0 < white_threshold < 255):
        raise ValueError("white-link fitting needs explicit model bodies and a pixel threshold")
    if white_threshold is not None and (
        surface_bands is None or not set(body_names) <= set(surface_bands)
    ):
        raise ValueError("white-link fitting needs body-fixed paint regions, not entire CAD links")
    images = data["images"] if white_threshold is not None else None
    sensors = []
    results = {}
    for sensor in scene.sensors:
        if sensor.motion != "fixed":
            sensors.append(sensor)
            continue
        if any(sensor.distortion):
            raise ValueError("select a distortion-aware method for nonzero camera distortion")
        scale = min(1.0, 320 / max(sensor.resolution))
        size = tuple(max(1, round(n * scale)) for n in sensor.resolution)
        pixel_scale = np.asarray(size) / sensor.resolution
        intrinsic_scale = np.tile(pixel_scale, 2)
        rows = []
        for index, name in enumerate(data["names"]):
            _, identity, camera, frame = str(name).split("/")
            if identity != scene.case or camera != sensor.name:
                continue
            m = seg[f"m_{index}_{robot_prompt}"]
            if len(m) == 0:
                continue
            target = m.any(axis=0).squeeze()
            if white_threshold is not None:
                rgb = images[index].astype(np.int16)
                target &= (rgb.min(2) > white_threshold) & (np.ptp(rgb, axis=2) < 75)
                if target.sum() < 9:
                    raise ValueError("matched links lack independently visible white pixels")
            target = cv2.resize(target.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            image_ms = float(np.load(episode / f"{camera}-timestamp.npy")[int(frame)])
            parts, appearance_labels = [], []
            for robot in scene.robots:
                stamps = np.load(episode / f"{robot.name}-feedback-timestamp-ns.npy")
                origin = int(stamps[0])
                times = (stamps - origin).astype(float) * 1e-9
                target_time = (image_ms * 1e6 - origin) * 1e-9
                q = np.load(episode / f"{robot.name}-joint_pos.npy")
                g = np.load(episode / f"{robot.name}-gripper_pos.npy")[:, 0]
                state = np.array(
                    [np.interp(target_time, times, q[:, j]) for j in range(q.shape[1])]
                )
                opening = float(np.interp(target_time, times, g))
                if white_threshold is not None and rasterizer_factory is not None:
                    surfaces, labels = robot_appearance_meshes(
                        model,
                        model.state_map(robot.joints, state, opening),
                        robot.pose,
                        body_names,
                        surface_bands,
                    )
                    parts.extend(surfaces)
                    appearance_labels.extend(labels)
                else:
                    parts.extend(
                        robot_meshes(
                            model,
                            model.state_map(robot.joints, state, opening),
                            robot.pose,
                            body_names,
                            surface_bands,
                        )
                    )
            distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
            rasterizer = (
                rasterizer_factory(parts, labels=tuple(appearance_labels))
                if appearance_labels
                else rasterizer_factory(parts)
                if rasterizer_factory
                else None
            )
            rows.append((target, distance, parts, rasterizer))
        if len(rows) < 2:
            sensors.append(sensor)
            results[sensor.name] = {"status": "insufficient independent frames"}
            continue
        base = Rotation.from_quat(sensor.pose.quaternion_xyzw)
        k = np.asarray(sensor.intrinsics) * intrinsic_scale

        focal_count = 0 if lock_intrinsics else 1 if square_pixels else 2
        parameter_count = 6 if lock_intrinsics else 6 + focal_count + 2

        def candidate(
            parameters,
            sensor=sensor,
            base=base,
            k=k,
            focal_count=focal_count,
            pixel_scale=pixel_scale,
        ):
            pose = Pose(
                position_m=tuple(np.asarray(sensor.pose.position_m) + parameters[:3]),
                quaternion_xyzw=tuple((base * Rotation.from_rotvec(parameters[3:6])).as_quat()),
            )
            intrinsics = k.copy()
            if not lock_intrinsics:
                if square_pixels:
                    intrinsics[:2] = (
                        pixel_scale * np.mean(sensor.intrinsics[:2]) * np.exp(parameters[6])
                    )
                else:
                    intrinsics[:2] *= np.exp(parameters[6:8])
                intrinsics[2:] += parameters[6 + focal_count :]
            return pose, tuple(intrinsics)

        observations = (anchors or {}).get(sensor.name, ())

        def objective(
            parameters,
            candidate=candidate,
            rows=rows,
            observations=observations,
            size=size,
            pixel_scale=pixel_scale,
        ):
            pose, intrinsics = candidate(parameters)
            error = 0
            for target, distance, parts, rasterizer in rows:
                rendered = (
                    rasterizer(pose, intrinsics, size)
                    if rasterizer
                    else mesh_silhouette(parts, pose, intrinsics, size)
                )
                if rendered.sum() < 0.002 * size[0] * size[1]:
                    error += 100
                    continue
                inverse = cv2.distanceTransform((~rendered).astype(np.uint8), cv2.DIST_L2, 3)
                error += float(distance[rendered].mean() + inverse[target].mean())
            anchor_errors = []
            for observation in observations:
                point = np.asarray([observation.point_m])
                pixels, valid = project(point, pose, intrinsics)
                if not valid.all():
                    return 1000.0
                depth = (
                    Rotation.from_quat(pose.quaternion_xyzw)
                    .inv()
                    .apply(point - pose.position_m)[0, 2]
                )
                # Project metric uncertainty into image space; inferred contacts
                # must not acquire the weight of measured calibration targets.
                sigma = np.hypot(
                    observation.sigma_px * np.mean(pixel_scale),
                    max(intrinsics[:2]) * observation.sigma_m / depth,
                )
                anchor_errors.append(
                    np.linalg.norm(pixels[0] - np.asarray(observation.pixel_xy) * pixel_scale)
                    / sigma
                )
            return float(
                error / (len(rows) * mask_sigma_px * np.mean(pixel_scale))
                + (float(np.mean(anchor_errors)) if anchor_errors else 0.0)
                + float(np.sum(parameters[:6] ** 2) * 0.02)
            )

        initial = objective(np.zeros(parameter_count))
        if not optimize:
            sensors.append(sensor)
            results[sensor.name] = {
                "status": "evaluated",
                "objective": initial,
                "frames": len(rows),
                "method_version": "triangle-landmarks-2",
                "independent_test": False,
            }
            continue
        bounds = [(-0.3, 0.3)] * 2 + [(-0.3, 0.4)] + [(-0.5, 0.5)] * 3
        if not lock_intrinsics:
            bounds += [(-0.5, 0.5)] * focal_count + [(-20, 20), (-15, 15)]
        search = differential_evolution(
            objective,
            bounds,
            maxiter=iterations,
            popsize=4,
            seed=0,
            polish=False,
            x0=np.zeros(parameter_count),
            tol=0.01,
        )
        refine = minimize(
            objective,
            search.x,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 25, "maxfev": max_evaluations, "xtol": 0.0005, "ftol": 0.001},
        )
        parameters = refine.x if refine.fun < search.fun else search.x
        final = objective(parameters)
        if final >= initial:
            sensors.append(sensor)
            results[sensor.name] = {
                "status": "rejected",
                "initial_objective": initial,
                "fit_objective": initial,
                "candidate_objective": final,
                "method_version": "triangle-landmarks-2",
            }
            continue
        pose, intrinsics = candidate(parameters)
        claim = Claim(
            kind="estimated",
            source=f"{scene.case}/CAD+SAM3/{sensor.name}",
            note="triangle silhouettes and uncertain landmarks; masks and inferred contacts "
            "are not metrology",
        )
        sensors.append(
            sensor.model_copy(
                update={
                    "pose": pose,
                    "intrinsics": tuple(np.asarray(intrinsics) / intrinsic_scale),
                    "provenance": claim,
                }
            )
        )
        results[sensor.name] = {
            "status": "fitted",
            "initial_objective": initial,
            "fit_objective": final,
            "frames": len(rows),
            "landmarks": [point.model_dump(mode="json") for point in observations],
            "method_version": "triangle-landmarks-2",
            "objective": "symmetric mask distance / pixel sigma + normalized landmark distance",
            "mask_sigma_px": mask_sigma_px,
            "square_pixel_hypothesis": square_pixels,
            "intrinsics_locked": lock_intrinsics,
            "model_links": list(body_names) if body_names else "complete_robot",
            "white_threshold_uint8": white_threshold,
            "white_occlusion_depth_ordered": white_threshold is not None
            and rasterizer_factory is not None,
            "surface_bands": {
                name: band.model_dump() for name, band in (surface_bands or {}).items()
            },
            "rasterizer": rasterizer_factory.__name__ if rasterizer_factory else "cpu-triangles",
            "independent_test": False,
        }
    updated = scene.model_copy(update={"sensors": tuple(sensors), "version": "camera-fit-1"})
    write_contract(output, updated)
    return results


def main():
    import argparse

    import yaml

    from demo2eval.domain.contracts import read_contract

    parser = argparse.ArgumentParser(description="Fit fixed cameras to versioned CAD and evidence")
    for name in ["scene", "models", "samples", "masks", "raw", "output"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--max-evaluations", type=int, default=600)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--square-pixels", action="store_true")
    parser.add_argument("--rasterizer", choices=["cpu", "warp"], default="cpu")
    args = parser.parse_args()
    anchors = (
        {
            name: tuple(Landmark.model_validate(point) for point in values)
            for name, values in yaml.safe_load(args.landmarks.read_text()).items()
        }
        if args.landmarks
        else None
    )
    factory = None
    if args.rasterizer == "warp":
        from demo2eval.reconstruction.raster import TriangleProjector

        factory = TriangleProjector
    result = fit_static(
        read_contract(args.scene, SceneSpec),
        RobotModel.i2rt(args.models),
        args.samples,
        args.masks,
        args.raw,
        args.output,
        iterations=args.iterations,
        max_evaluations=args.max_evaluations,
        anchors=anchors,
        optimize=not args.evaluate_only,
        square_pixels=args.square_pixels,
        rasterizer_factory=factory,
    )
    args.output.with_suffix(".fit.yaml").write_text(yaml.safe_dump(result, sort_keys=False))


if __name__ == "__main__":
    main()
