"""Calibrate mounted cameras across observed tool openings, not one convenient frame."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.spatial.transform import Rotation

from demo2eval.adapters.robots.model import transform
from demo2eval.domain.contracts import Claim, Contract, Finite, Pose, SceneSpec, Vec3
from demo2eval.reconstruction.calibration import RecordedRig, mesh_silhouette, project
from demo2eval.reconstruction.geometry import Mesh, read_stl
from demo2eval.runtime.provenance import digest


class FeatureObservation(Contract):
    frame: int = Field(ge=0)
    point: str
    pixel_xy: tuple[Finite, Finite]
    sigma_px: Finite = Field(gt=0)
    split: Literal["fit", "validation"] = "fit"
    provenance: Claim


class FeatureEvidence(Contract):
    version: str
    episode: str
    sensor: str
    sigma_px: Finite = Field(gt=0)
    frames: dict[int, dict[str, tuple[Finite, Finite]]]
    provenance: Claim

    @model_validator(mode="after")
    def identifiable_frames(self):
        if not self.frames or any(frame < 0 or not points for frame, points in self.frames.items()):
            raise ValueError("feature evidence needs named points at nonnegative source frames")
        return self

    def observations(self) -> tuple[FeatureObservation, ...]:
        return tuple(
            FeatureObservation(
                frame=frame,
                point=name,
                pixel_xy=pixel,
                sigma_px=self.sigma_px,
                provenance=self.provenance,
            )
            for frame, points in self.frames.items()
            for name, pixel in points.items()
        )


class PlanarPattern(Contract):
    """A declared stationary horizontal rectangle, not a measured calibration board."""

    points: dict[str, tuple[Finite, Finite]]
    observations: tuple[FeatureObservation, ...]
    center_m: Vec3
    spans_m: tuple[Finite, Finite]
    yaw_rad: Finite
    center_bounds_m: tuple[Vec3, Vec3]
    span_bounds_m: tuple[tuple[Finite, Finite], tuple[Finite, Finite]]


def matrix(pose: Pose) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
    result[:3, 3] = pose.position_m
    return result


def reframe_mount(scene: SceneSpec, rig: RecordedRig, camera: str, parent: str, frame: int = 0):
    """Change a mount hypothesis while preserving its reference-frame world projection."""
    sensor = next(s for s in scene.sensors if s.name == camera)
    if sensor.motion != "mounted":
        raise ValueError("mount hypotheses require an explicitly mounted camera")
    name = sensor.mount.split("/", 1)[0]
    robot = next(r for r in scene.robots if r.name == name)
    model = rig.models[name]
    state = rig.state_at_image(name, camera, frame)
    poses, _ = model.fk(model.state_map(robot.joints, state[:-1], float(state[-1])))
    if parent not in poses:
        raise ValueError("camera parent hypothesis is absent from the source robot")
    relative = np.linalg.inv(matrix(robot.pose) @ poses[parent]) @ matrix(rig.camera(camera, frame))
    pose = Pose(
        position_m=tuple(relative[:3, 3]),
        quaternion_xyzw=tuple(Rotation.from_matrix(relative[:3, :3]).as_quat()),
    )
    updated = sensor.model_copy(update={"mount": f"{name}/{parent}", "pose": pose})
    return SceneSpec.model_validate(
        scene.model_copy(
            update={
                "sensors": tuple(updated if s.name == camera else s for s in scene.sensors),
                "version": "mount-parent-hypothesis-1",
            }
        ).model_dump()
    )


def fit_planar_pattern(
    scene: SceneSpec,
    rig: RecordedRig,
    camera: str,
    pattern: PlanarPattern,
    *,
    translation_bounds_m: Vec3,
    rotation_bounds_rad: Vec3,
    focal_scale_bounds: tuple[float, float],
    max_evaluations: int = 300,
) -> tuple[SceneSpec, dict]:
    """Bundle timed feature correspondences using metric motion and one rigid camera mount."""
    sensor = next(s for s in scene.sensors if s.name == camera)
    if sensor.motion != "mounted" or sensor.pose is None or any(sensor.distortion):
        raise ValueError("pattern fitting requires an explicitly mounted pinhole camera")
    points = np.asarray(list(pattern.points.values()), float)
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(0)) != 2:
        raise ValueError("pattern features must span a plane")
    observations = pattern.observations
    if any(o.point not in pattern.points for o in observations):
        raise ValueError("an observation refers to an unknown pattern feature")
    fitting = np.array([o.split == "fit" for o in observations])
    if len({o.frame for o in observations if o.split == "fit"}) < 3 or fitting.sum() * 2 < 13:
        raise ValueError("pattern fitting requires at least three timed viewpoints")
    delta_bounds = np.r_[translation_bounds_m, rotation_bounds_rad]
    low, high = np.asarray(pattern.center_bounds_m), np.asarray(pattern.span_bounds_m)
    if (
        np.any(delta_bounds <= 0)
        or not 0 < focal_scale_bounds[0] < focal_scale_bounds[1]
        or np.any(low[1] <= low[0])
        or np.any(high[0] <= 0)
        or np.any(high[1] <= high[0])
        or max_evaluations < 1
    ):
        raise ValueError("pattern fitting needs explicit finite positive search bounds")
    if not np.isfinite([*delta_bounds, *focal_scale_bounds, *low.ravel(), *high.ravel()]).all():
        raise ValueError("pattern search bounds must be finite")
    base = matrix(sensor.pose)
    parents = np.array(
        [matrix(rig.camera(camera, o.frame)) @ np.linalg.inv(base) for o in observations]
    )
    xy = np.array([pattern.points[o.point] for o in observations])
    observed = np.array([o.pixel_xy for o in observations])
    sigma = np.array([o.sigma_px for o in observations])
    lower = np.r_[-delta_bounds, np.log(focal_scale_bounds[0]), low[0], -2 * np.pi, high[0]]
    upper = np.r_[delta_bounds, np.log(focal_scale_bounds[1]), low[1], 2 * np.pi, high[1]]
    initial = np.r_[np.zeros(7), pattern.center_m, pattern.yaw_rad, pattern.spans_m]
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("initial pattern or camera lies outside its search bounds")

    def unpack(values):
        mount = base.copy()
        mount[:3, 3] += values[:3]
        mount[:3, :3] = base[:3, :3] @ Rotation.from_rotvec(values[3:6]).as_matrix()
        k = np.array(sensor.intrinsics, float)
        k[:2] *= np.exp(values[6])
        world = (
            Rotation.from_euler("z", values[10]).apply(np.c_[xy * values[11:13], np.zeros(len(xy))])
            + values[7:10]
        )
        cameras = parents @ mount
        local = np.einsum("nji,nj->ni", cameras[:, :3, :3], world - cameras[:, :3, 3])
        pixels = local[:, :2] / np.maximum(local[:, 2:3], 0.001) * k[:2] + k[2:]
        return mount, k, pixels, local[:, 2]

    def residual(values):
        _, _, pixels, depths = unpack(values)
        errors = (pixels - observed) / sigma[:, None]
        # Points behind a camera cannot be explained by an image correspondence.
        errors += np.maximum(0, 0.005 - depths[:, None]) * 1e5
        return errors[fitting].ravel()

    trials = []
    for angle in np.arange(4) * np.pi / 2 + pattern.yaw_rad:
        for scale in (1.0, 0.75, 1.25):
            start = initial.copy()
            start[6] = np.log(scale)
            start[10] = angle if angle <= 2 * np.pi else angle - 2 * np.pi
            start = np.clip(start, lower + 1e-9, upper - 1e-9)
            trials.append(
                least_squares(
                    residual,
                    start,
                    bounds=(lower, upper),
                    x_scale="jac",
                    max_nfev=max_evaluations,
                    loss="soft_l1",
                    f_scale=2,
                )
            )
    best = min(trials, key=lambda r: float(np.mean(residual(r.x) ** 2)))
    mount, k, predicted, depths = unpack(best.x)
    errors = np.linalg.norm(predicted - observed, axis=1)
    singular = np.linalg.svd(best.jac, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * 1e-8))
    at_bound = np.isclose(best.x, lower, atol=1e-5) | np.isclose(best.x, upper, atol=1e-5)
    consistent = bool(rank == 13 and not at_bound.any() and np.all(depths > 0.005))
    consistent &= bool(np.all(errors <= 3 * sigma))
    pose = Pose(
        position_m=tuple(mount[:3, 3]),
        quaternion_xyzw=tuple(Rotation.from_matrix(mount[:3, :3]).as_quat()),
    )
    sensor = sensor.model_copy(
        update={
            "pose": pose,
            "intrinsics": tuple(k),
            "provenance": Claim(
                kind="estimated",
                source="timed planar feature bundle",
                note="Conditional on nominal robot motion, feature identity and planar geometry.",
            ),
        }
    )
    result = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "sensors": tuple(sensor if s.name == camera else s for s in scene.sensors),
                "version": "timed-pattern-camera-1",
            }
        ).model_dump()
    )
    return result, {
        "geometrically_consistent": consistent,
        "jacobian_rank": rank,
        "condition_number": float(singular[0] / max(singular[-1], 1e-30)),
        "parameters_on_bounds": np.flatnonzero(at_bound).tolist(),
        "center_m": best.x[7:10].tolist(),
        "spans_m": best.x[11:13].tolist(),
        "yaw_rad": float(best.x[10]),
        "intrinsics": k.tolist(),
        "reprojection_error_px": errors.tolist(),
        "fit": fitting.tolist(),
        "source_observations": [o.model_dump(mode="json") for o in observations],
        "scope": "geometric proposal; native optics, self-tool and all-view validation required",
    }


def triangulate_timed(rig: RecordedRig, camera: str, observations: tuple[FeatureObservation, ...]):
    """Recover one stationary point; uncertainty remains conditional on the fitted camera."""
    if len(observations) < 2 or len({o.point for o in observations}) != 1:
        raise ValueError("triangulation needs one associated point in multiple timed views")
    sensor = next(s for s in rig.scene.sensors if s.name == camera)
    if any(sensor.distortion):
        raise ValueError("triangulation requires a distortion-aware adapter")
    cameras = [rig.camera(camera, o.frame) for o in observations]
    centers = np.array([p.position_m for p in cameras])
    if np.ptp(centers, axis=0).max() < 0.001:
        raise ValueError("triangulation viewpoints lack a metric baseline")
    fx, fy, cx, cy = sensor.intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    rows = []
    for pose, observation in zip(cameras, observations, strict=True):
        projection = k @ np.linalg.inv(matrix(pose))[:3]
        u, v = observation.pixel_xy
        rows.extend(
            [
                (u * projection[2] - projection[0]) / observation.sigma_px,
                (v * projection[2] - projection[1]) / observation.sigma_px,
            ]
        )
    _, _, vt = np.linalg.svd(rows)
    if abs(vt[-1, 3]) < 1e-10:
        raise ValueError("stationary feature is not triangulable")
    initial = vt[-1, :3] / vt[-1, 3]

    def residual(point):
        result = []
        for pose, observation in zip(cameras, observations, strict=True):
            uv, valid = project(np.array([point]), pose, sensor.intrinsics)
            if not valid[0]:
                return np.full(2 * len(observations), 1e6)
            result.extend((uv[0] - observation.pixel_xy) / observation.sigma_px)
        return np.asarray(result)

    fit = least_squares(residual, initial, max_nfev=100)
    return {
        "point_m": fit.x.tolist(),
        "reprojection_error_px": [
            float(np.linalg.norm(error) * observation.sigma_px)
            for error, observation in zip(fit.fun.reshape(-1, 2), observations, strict=True)
        ],
        "scope": "stationary point estimate conditional on camera and correspondence",
    }


def fit_mounted(
    scene: SceneSpec,
    rig: RecordedRig,
    samples: Path,
    *,
    iterations: int = 10,
    max_evaluations: int = 500,
    rasterizer_factory: Callable | None = None,
    occlusions: Path | None = None,
    tool_roots: dict[str, str] | None = None,
    visible_support: Path | None = None,
    targets: Path | None = None,
    principal_point_bounds_px: tuple[float, float] | None = None,
    focal_scale_bounds: tuple[float, float] = (float(np.exp(-0.4)), float(np.exp(0.4))),
    translation_bounds_m: Vec3 = (0.05, 0.05, 0.05),
    translation_frame: Literal["parent", "camera"] = "parent",
    rotation_bounds_rad: Vec3 = (0.35, 0.35, 0.35),
) -> tuple[SceneSpec, dict]:
    """Fit a mount against source masks; zero bounds freeze individual axes.

    Translations use the declared parent/camera frame. Rotations always use the
    camera's local axes, so pitch can be estimated without changing yaw or roll.
    """
    if iterations < 0 or max_evaluations < 1:
        raise ValueError("mounted-camera fitting needs explicit search budgets")
    source = np.load(samples, allow_pickle=False)
    names, images = source["names"], source["images"]
    masks = np.load(occlusions, allow_pickle=False) if occlusions else None
    regions = np.load(visible_support, allow_pickle=False) if visible_support else None
    source_targets = np.load(targets, allow_pickle=False) if targets is not None else None
    if source_targets is not None and (
        "names" not in source_targets or not np.array_equal(names, source_targets["names"])
    ):
        raise ValueError("self-tool targets and images identify different source frames")
    if masks is not None and not np.array_equal(names, masks["names"]):
        raise ValueError("self-tool visibility masks and images refer to different source frames")
    if regions is not None and not np.array_equal(names, regions["names"]):
        raise ValueError("self-tool support and images identify different source frames")
    if principal_point_bounds_px is not None and (
        len(principal_point_bounds_px) != 2
        or not np.isfinite(principal_point_bounds_px).all()
        or min(principal_point_bounds_px) <= 0
    ):
        raise ValueError("principal-point fitting needs two finite positive pixel bounds")
    if (
        len(focal_scale_bounds) != 2
        or not np.isfinite(focal_scale_bounds).all()
        or not 0 < focal_scale_bounds[0] <= 1 <= focal_scale_bounds[1]
        or len(translation_bounds_m) != 3
        or not np.isfinite(translation_bounds_m).all()
        or min(translation_bounds_m) < 0
        or translation_frame not in {"parent", "camera"}
        or len(rotation_bounds_rad) != 3
        or not np.isfinite(rotation_bounds_rad).all()
        or min(rotation_bounds_rad) < 0
    ):
        raise ValueError("mounted-camera bounds must be finite, nonnegative and include the prior")
    sensors, report = [], {}
    for sensor in scene.sensors:
        if sensor.motion != "mounted":
            sensors.append(sensor)
            continue
        if any(sensor.distortion):
            raise ValueError("select a distortion-aware mounted-camera method")
        rows = [
            i for i, n in enumerate(names) if str(n).split("/")[1:3] == [scene.case, sensor.name]
        ]
        if len(rows) < 2:
            raise ValueError("mounted-camera fitting needs multiple declared source frames")
        robot_name, link = sensor.mount.split("/", 1)
        robot = next(r for r in scene.robots if r.name == robot_name)
        model = rig.models[robot_name]
        tool = (tool_roots or {}).get(robot_name, link)
        root = next(b for b in model.bodies if b.attrib["name"] == tool)
        observations, openings, support = [], [], []
        for row in rows:
            if source_targets is not None:
                key = f"target_{row}"
                if key not in source_targets:
                    raise ValueError(f"self-tool targets missing mounted source row: {key}")
                target = source_targets[key]
                if target.dtype != bool or target.shape != images[row].shape[:2]:
                    raise ValueError(
                        f"{key}: self-tool target must be a native-size boolean HxW mask"
                    )
                if not target.any():
                    raise ValueError(f"{key}: self-tool target is empty")
            frame = int(str(names[row]).split("/")[-1])
            state = rig.state_at_image(robot_name, sensor.name, frame)
            openings.append(float(state[-1]))
            poses, _ = model.fk(model.state_map(robot.joints, state[:-1], float(state[-1])))
            parent = np.linalg.inv(poses[link])
            parts = []
            for body in root.iter("body"):
                for geom in body.findall("geom"):
                    mesh = read_stl(model.meshes[geom.get("mesh")])
                    matrix = parent @ poses[body.attrib["name"]] @ transform(geom)
                    parts.append(Mesh(mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3], mesh.faces))
            if source_targets is None:
                image = images[row].astype(np.int16)
                near = np.arange(image.shape[0])[:, None] >= image.shape[0] * 0.55
                target = (image.max(2) < 100) & (np.ptp(image, axis=2) < 40) & near
            visible = np.ones(target.shape, bool)
            if regions is not None:
                region = regions[f"valid_{row}"]
                if region.dtype != bool or region.shape != target.shape:
                    raise ValueError("self-tool support must be a native-size binary mask")
                visible &= region
            if masks is not None:
                for column in range(len(masks["prompts"])):
                    prediction = masks[f"m_{row}_{column}"]
                    if len(prediction):
                        region = prediction.any((0, 1)).astype(np.uint8)
                        visible &= cv2.dilate(region, np.ones((3, 3), np.uint8)) == 0
            target &= visible
            support.append(int(target.sum()))
            if target.sum() < 100:
                raise ValueError("source frame lacks identifiable self-tool pixels")
            distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
            renderer = rasterizer_factory(parts) if rasterizer_factory else None
            observations.append((parts, target, distance, renderer, visible))
        if np.ptp(openings) < 0.2 and focal_scale_bounds[0] != focal_scale_bounds[1]:
            raise ValueError("free focal fitting requires identifiable tool opening variation")
        rotation = Rotation.from_quat(sensor.pose.quaternion_xyzw)
        width, height = sensor.resolution

        def candidate(values, sensor=sensor, rotation=rotation, width=width, height=height):
            translation = (
                rotation.apply(values[:3]) if translation_frame == "camera" else values[:3]
            )
            pose = Pose(
                position_m=tuple(np.array(sensor.pose.position_m) + translation),
                quaternion_xyzw=tuple((rotation * Rotation.from_rotvec(values[3:6])).as_quat()),
            )
            focal = np.asarray(sensor.intrinsics[:2]) * np.exp(values[6])
            principal = np.array(sensor.intrinsics[2:])
            if len(values) == 9:
                principal = principal + values[7:9]
            return pose, (*focal, *principal)

        def errors(values, candidate=candidate, observations=observations, size=sensor.resolution):
            pose, k = candidate(values)
            losses = []
            for parts, target, distance, renderer, visible in observations:
                rendered = (
                    renderer(pose, k, size) if renderer else mesh_silhouette(parts, pose, k, size)
                )
                rendered &= visible
                if rendered.sum() < 100:
                    losses.append(500.0)
                    continue
                inverse = cv2.distanceTransform((~rendered).astype(np.uint8), cv2.DIST_L2, 3)
                losses.append(float(distance[rendered].mean() + inverse[target].mean()))
            return losses

        def objective(values, errors=errors):
            return float(np.mean(errors(values)))

        count = 9 if principal_point_bounds_px is not None else 7
        initial = errors(np.zeros(count))
        bounds = [(-n, n) for n in translation_bounds_m]
        bounds += [(-n, n) for n in rotation_bounds_rad] + [tuple(np.log(focal_scale_bounds))]
        if principal_point_bounds_px:
            bounds += [(-bound, bound) for bound in principal_point_bounds_px]
        values = np.zeros(count)
        if any(low != high for low, high in bounds):
            search = differential_evolution(
                objective,
                bounds,
                seed=0,
                maxiter=iterations,
                popsize=5,
                polish=False,
                x0=values,
            )
            refined = minimize(
                objective,
                search.x,
                method="Powell",
                bounds=bounds,
                options={"maxfev": max_evaluations, "maxiter": 20, "xtol": 1e-5},
            )
            values = refined.x if refined.fun < search.fun else search.x
        final = errors(values)
        adopted = np.mean(final) < np.mean(initial) and all(
            a <= b + 2 for a, b in zip(final, initial, strict=True)
        )
        if adopted:
            pose, k = candidate(values)
            sensor = sensor.model_copy(
                update={
                    "pose": pose,
                    "intrinsics": k,
                    "provenance": Claim(
                        kind="estimated",
                        source=f"{samples}/{digest(samples)}",
                        note="Multi-opening tool fit; independent rendering validation required.",
                    ),
                }
            )
        sensors.append(sensor)
        report[sensor.name] = {
            "adopted": bool(adopted),
            "source_frames": [str(names[i]) for i in rows],
            "normalized_openings": openings,
            "visible_target_pixels": support,
            "occlusion_reference_sha256": digest(occlusions) if occlusions else None,
            "visible_support_sha256": digest(visible_support) if visible_support else None,
            "principal_point_bounds_px": principal_point_bounds_px,
            "focal_scale_bounds": focal_scale_bounds,
            "translation_bounds_m": translation_bounds_m,
            "translation_frame": translation_frame,
            "rotation_bounds_rad": rotation_bounds_rad,
            "error_metric": "sum of directed mean distances over visible filled masks",
            "initial_error_px": initial,
            "candidate_error_px": final,
            "scope": (
                "Visible-tool region estimate, not contour error or measured hand-eye accuracy; "
                "independent boundary and whole-scene acceptance required."
            ),
        }
        if targets is not None:
            report[sensor.name]["targets_sha256"] = digest(targets)
    return SceneSpec.model_validate(
        scene.model_copy(
            update={
                "sensors": tuple(sensors),
                "version": "visible-tool-fit-2" if occlusions else "multi-opening-camera-fit-1",
            }
        ).model_dump()
    ), report
