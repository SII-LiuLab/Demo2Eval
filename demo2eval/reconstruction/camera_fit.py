"""Constrain cameras with depth-ordered entities and each image's actual clock."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import AssetSpec, Claim, Contract, Finite, Pose, SceneSpec, Vec3
from demo2eval.reconstruction.calibration import (
    Landmark,
    LineLandmark,
    RecordedRig,
    line_reprojection_error,
    project,
    ray_plane,
    robot_meshes,
)
from demo2eval.reconstruction.geometry import Mesh, geometry
from demo2eval.reconstruction.handeye import FeatureObservation, matrix
from demo2eval.runtime.provenance import digest


def silhouette_loss(target: np.ndarray, predicted: np.ndarray, distance=None) -> float:
    """Symmetric source-pixel distance; disappearing cannot beat a visible proposal.

    Each nonempty directed distance is bounded by the image's Manhattan diameter.
    Keep a finite penalty above both distances plus the maximum IoU term so bounded
    optimizers cannot exploit missing geometry. This is a proposal loss, not acceptance.
    """
    if not predicted.any():
        return float(2 * sum(target.shape) + 5)
    if distance is None:
        distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
    overlap = float((predicted & target).sum() / (predicted | target).sum())
    inverse = cv2.distanceTransform((~predicted).astype(np.uint8), cv2.DIST_L2, 3)
    return float(distance[predicted].mean() + inverse[target].mean() + 5 * (1 - overlap))


class SupportAnchor(Contract):
    """A frame-zero cross-view correspondence conditional on an estimated support/rig."""

    source_sensor: str
    source_pixel_xy: tuple[Finite, Finite]
    target_pixel_xy: tuple[Finite, Finite]
    support: str
    height_m: Finite
    sigma_px: Finite = Field(gt=0)
    sigma_m: Finite = Field(gt=0)
    provenance: Claim


def support_landmarks(scene, rig, anchors: tuple[SupportAnchor, ...]) -> tuple[Landmark, ...]:
    instances = {i.name: i for i in scene.instances}
    assets = {a.name: a for a in scene.assets}
    sensors = {s.name: s for s in scene.sensors}
    result = []
    for anchor in anchors:
        support = instances[anchor.support]
        asset = assets[support.asset]
        if (
            asset.dynamic
            or asset.shape != "box"
            or not np.allclose(
                Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
            )
        ):
            raise ValueError("cross-view support anchors require a stationary horizontal box")
        if anchor.provenance.kind != "estimated":
            raise ValueError("source-ray support anchors remain estimated, not measured 3D truth")
        sensor = sensors[anchor.source_sensor]
        point = ray_plane(
            anchor.source_pixel_xy,
            rig.camera(sensor.name, 0),
            sensor.intrinsics,
            support.pose.position_m[2] + asset.dimensions_m[2] / 2 + anchor.height_m,
        )
        result.append(
            Landmark(
                point_m=tuple(point),
                pixel_xy=anchor.target_pixel_xy,
                sigma_px=anchor.sigma_px,
                sigma_m=anchor.sigma_m,
                provenance=anchor.provenance,
            )
        )
    return tuple(result)


class StaticFit(Contract):
    instance: str
    support: str
    translation_xy_bounds_m: tuple[Finite, Finite]
    yaw_bound_rad: Finite = Field(gt=0)
    dimension_bounds_m: tuple[Vec3, Vec3] | None = None

    @model_validator(mode="after")
    def bounded_geometry(self):
        if min(self.translation_xy_bounds_m) <= 0:
            raise ValueError("static translation needs positive SI search bounds")
        if self.dimension_bounds_m:
            low, high = np.array(self.dimension_bounds_m)
            if np.any(low <= 0) or np.any(high < low):
                raise ValueError("static dimensions need ordered positive SI bounds")
        return self


def static_parameterization(scene: SceneSpec, config: StaticFit):
    instances = {i.name: i for i in scene.instances}
    assets = {a.name: a for a in scene.assets}
    instance, support = instances[config.instance], instances[config.support]
    asset, surface = assets[instance.asset], assets[support.asset]
    if (
        asset.dynamic
        or surface.shape != "box"
        or not np.allclose(
            Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
        )
    ):
        raise ValueError("joint camera fitting needs a static object on a horizontal box support")
    if sum(i.asset == asset.name for i in scene.instances) != 1:
        raise ValueError("joint geometry fitting requires an independent asset identity")
    original_rotation = Rotation.from_quat(instance.pose.quaternion_xyzw)
    support_z = support.pose.position_m[2] + surface.dimensions_m[2] / 2
    initial, bounds = [0.0] * 3, [(-b, b) for b in config.translation_xy_bounds_m]
    bounds.append((-config.yaw_bound_rad, config.yaw_bound_rad))
    coordinates = (0, 2) if asset.radial_dimensions_tied else (0, 1, 2)
    if config.dimension_bounds_m:
        low, high = np.array(config.dimension_bounds_m)
        for values in (low, high):
            type(asset).model_validate({**asset.model_dump(), "dimensions_m": tuple(values)})
        initial.extend(asset.dimensions_m[j] for j in coordinates)
        bounds.extend((float(low[j]), float(high[j])) for j in coordinates)
    initial = np.array(initial)
    if any(value < lo or value > hi for value, (lo, hi) in zip(initial, bounds, strict=True)):
        raise ValueError("initial static hypothesis lies outside its declared bounds")

    def proposal(values):
        dimensions = np.array(asset.dimensions_m)
        if config.dimension_bounds_m:
            dimensions[list(coordinates)] = values[3:]
            if asset.radial_dimensions_tied:
                dimensions[1] = dimensions[0]
        identified = asset.model_copy(update={"dimensions_m": tuple(map(float, dimensions))})
        mesh, _ = geometry(identified)
        rotation = Rotation.from_euler("z", values[2]) * original_rotation
        vertices = rotation.apply(mesh.vertices)
        pose = Pose(
            position_m=(
                instance.pose.position_m[0] + values[0],
                instance.pose.position_m[1] + values[1],
                float(support_z - vertices[:, 2].min()),
            ),
            quaternion_xyzw=tuple(rotation.as_quat()),
        )
        return (
            identified,
            instance.model_copy(update={"pose": pose}),
            Mesh(vertices + pose.position_m, mesh.faces),
        )

    _, placed, _ = proposal(initial)
    if not np.allclose(placed.pose.position_m, instance.pose.position_m, atol=1e-5):
        raise ValueError("initial static object does not rest on its declared support")
    return initial, bounds, proposal


def robot_part_labels(
    scene: SceneSpec,
    rig: RecordedRig,
    targets: dict[str, tuple[str, ...]],
    *,
    first_label: int | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Resolve exact host-declared bodies; disjoint or identical groups share one render.

    Temporary IDs follow scene classes (and any caller-reserved instance IDs).
    No body aliases, descendants or embodiment defaults are inferred.
    """
    groups = {}
    for prompt, parts in targets.items():
        if not parts or len(set(parts)) != len(parts):
            raise ValueError("robot part groups must be nonempty and contain unique identities")
        groups[prompt] = tuple(sorted(parts))
    unique = sorted(set(groups.values()))
    for index, group in enumerate(unique):
        if any(set(group).intersection(other) for other in unique[:index]):
            raise ValueError("overlapping robot part groups must be identical or disjoint")
    start = len(scene.semantic_classes) + 1 if first_label is None else first_label
    labels = {group: start + index for index, group in enumerate(unique)}
    bodies = {}
    for group, label in labels.items():
        for part in group:
            robot_name, _, link = part.partition("/")
            if len([r for r in scene.robots if r.name == robot_name]) != 1:
                raise ValueError(f"robot part target lacks a unique declared robot: {part}")
            model = rig.models.get(robot_name)
            if model is None:
                raise ValueError(f"robot part target lacks a kinematic model: {part}")
            names = [body.attrib["name"] for body in model.bodies]
            if len(set(names)) != len(names):
                raise ValueError(f"ambiguous robot body mapping: {robot_name}")
            selected = [body for body in model.bodies if body.attrib["name"] == link]
            if len(selected) != 1:
                raise ValueError(f"unknown robot part target: {part}")
            if not selected[0].findall("geom"):
                raise ValueError(f"robot part target has no render geometry: {part}")
            bodies[part] = label
    return bodies, {prompt: labels[group] for prompt, group in groups.items()}


def initial_world(
    scene: SceneSpec,
    rig: RecordedRig,
    camera: str,
    frame: int = 0,
    *,
    robot_part_targets: dict[str, tuple[str, ...]] | None = None,
    first_robot_label: int | None = None,
) -> tuple[list[Mesh], tuple[int, ...]]:
    """Use each image clock; dynamic initial poses are valid only at frame zero."""
    robot_labels, _ = robot_part_labels(
        scene, rig, robot_part_targets or {}, first_label=first_robot_label
    )
    parts, labels = [], []
    classes = scene.semantic_classes
    assets = {a.name: a for a in scene.assets}
    for instance in scene.instances:
        if frame != 0 and assets[instance.asset].dynamic:
            continue
        mesh, _ = geometry(assets[instance.asset])
        transform = matrix(instance.pose)
        parts.append(Mesh(mesh.vertices @ transform[:3, :3].T + transform[:3, 3], mesh.faces))
        labels.append(classes.index(assets[instance.asset].class_label) + 1)
    for robot in scene.robots:
        model = rig.models[robot.name]
        values = rig.state_at_image(robot.name, camera, frame)
        joints = model.state_map(robot.joints, values[:-1], float(values[-1]))
        if any(part.startswith(robot.name + "/") for part in robot_labels):
            # Keep original body/geom order and every occluder; only semantic tags change.
            for body in model.bodies:
                name = body.attrib["name"]
                bodies = robot_meshes(model, joints, robot.pose, body_names=(name,))
                parts.extend(bodies)
                labels.extend([robot_labels.get(f"{robot.name}/{name}", 1)] * len(bodies))
            continue
        bodies = robot_meshes(model, joints, robot.pose)
        parts.extend(bodies)
        labels.extend([1] * len(bodies))
    return parts, tuple(labels)


def fit_camera(
    scene: SceneSpec,
    rig: RecordedRig,
    samples: Path,
    masks: Path,
    camera_name: str,
    classes: dict[str, str],
    *,
    iterations: int = 16,
    max_evaluations: int = 900,
    translation_bounds_m: tuple[float, float, float] = (0.2, 0.2, 0.2),
    rotation_bound_rad: float = 0.5,
    focal_log_bound: float = 0.5,
    lock_intrinsics: bool = False,
    instance_targets: dict[str, str] | None = None,
    robot_part_targets: dict[str, tuple[str, ...]] | None = None,
    frames: tuple[int, ...] = (0,),
    occluding_prompts: tuple[str, ...] = (),
    rasterizer_factory: Callable | None = None,
    static_fit: StaticFit | None = None,
    features: tuple[FeatureObservation, ...] = (),
    feature_provider: Callable[[AssetSpec], dict[str, Vec3]] | None = None,
    anchors: tuple[Landmark, ...] = (),
    lines: tuple[LineLandmark, ...] = (),
) -> tuple[SceneSpec, dict]:
    if features and (static_fit is None or feature_provider is None):
        raise ValueError("functional feature fitting needs explicit static geometry and a provider")
    if set(classes.values()) - set(scene.semantic_classes):
        raise ValueError("camera reference classes must identify declared scene semantics")
    if set(classes) & set(instance_targets or {}):
        raise ValueError("a camera prompt cannot identify both a class and an instance")
    robot_part_targets = robot_part_targets or {}
    if any(classes.get(prompt) != "robot" for prompt in robot_part_targets):
        raise ValueError("robot part prompts must identify the robot class")
    if robot_part_targets and any(
        name == "robot" and prompt not in robot_part_targets for prompt, name in classes.items()
    ):
        raise ValueError("whole-robot and robot-part targets cannot share a fitting render")
    first_robot_label = (
        len(scene.semantic_classes) + len(set((instance_targets or {}).values())) + 1
    )
    _, part_ids = robot_part_labels(scene, rig, robot_part_targets, first_label=first_robot_label)
    if rasterizer_factory is None:
        from demo2eval.reconstruction.raster import TriangleProjector

        rasterizer_factory = TriangleProjector

    if (
        iterations < 0
        or max_evaluations < 1
        or len(translation_bounds_m) != 3
        or not np.isfinite([*translation_bounds_m, rotation_bound_rad, focal_log_bound]).all()
        or min(*translation_bounds_m, rotation_bound_rad, focal_log_bound) <= 0
    ):
        raise ValueError("camera fitting requires explicit search budgets")
    data = np.load(samples, allow_pickle=False)
    reference = np.load(masks, allow_pickle=False)
    if not np.array_equal(data["names"], reference["names"]):
        raise ValueError("camera images and semantic references identify different frames")
    if not frames or len(set(frames)) != len(frames) or any(n < 0 for n in frames):
        raise ValueError("camera fitting needs unique nonnegative source frames")
    dynamic_classes = {a.class_label for a in scene.assets if a.dynamic}
    if any(frame != 0 for frame in frames) and (
        instance_targets or dynamic_classes.intersection(classes.values())
    ):
        raise ValueError("dynamic initial geometry cannot constrain later camera frames")
    rows = []
    for frame in frames:
        found = [
            i
            for i, name in enumerate(data["names"])
            if str(name).split("/")[1:] == [scene.case, camera_name, str(frame)]
        ]
        if len(found) != 1:
            raise ValueError("camera fitting requires one explicit reference per source frame")
        rows.append((found[0], frame))
    sensor = next(s for s in scene.sensors if s.name == camera_name)
    if sensor.pose is None or sensor.intrinsics is None or sensor.resolution is None:
        raise ValueError("camera optimization needs an explicit, uncertain initial hypothesis")
    if sensor.motion not in {"fixed", "mounted"} or any(sensor.distortion):
        raise ValueError("choose an explicit camera-motion and distortion-aware method")
    factor = min(1.0, 320 / max(sensor.resolution))
    size = tuple(round(v * factor) for v in sensor.resolution)
    pixel_scale = np.tile(np.array(size) / sensor.resolution, 2)
    instance_labels = {}
    for offset, name in enumerate(dict.fromkeys((instance_targets or {}).values())):
        if len([item for item in scene.instances if item.name == name]) != 1:
            raise ValueError("camera instance target lacks an explicit scene identity")
        instance_labels[name] = len(scene.semantic_classes) + offset + 1
    target_ids = {
        prompt: scene.semantic_classes.index(name) + 1
        for prompt, name in classes.items()
        if name in scene.semantic_classes
    }
    target_ids.update(
        {prompt: instance_labels[name] for prompt, name in (instance_targets or {}).items()}
    )
    target_ids.update(part_ids)
    observations, unknown, static_indices = [], [], []
    static = static_parameterization(scene, static_fit) if static_fit else None
    for row, frame in rows:
        parts, identifiers = (
            initial_world(
                scene,
                rig,
                camera_name,
                frame,
                robot_part_targets=robot_part_targets,
                first_robot_label=first_robot_label,
            )
            if robot_part_targets
            else initial_world(scene, rig, camera_name, frame)
        )
        identifiers = list(identifiers)
        for name, identifier in instance_labels.items():
            identifiers[[item.name for item in scene.instances].index(name)] = identifier
        projector = rasterizer_factory(parts, labels=tuple(identifiers))
        if static_fit:
            present = [
                i.name
                for i in scene.instances
                if frame == 0 or not next(a.dynamic for a in scene.assets if a.name == i.asset)
            ]
            static_indices.append(present.index(static_fit.instance))
            if not hasattr(projector, "replace_part"):
                raise ValueError("selected projector lacks explicit 3D part refitting")
        censored = np.zeros(size[::-1], bool)
        for prompt in occluding_prompts:
            if prompt not in reference["prompts"]:
                raise ValueError("declared fitting occlusion lacks its source mask")
            predicted = reference[f"m_{row}_{list(reference['prompts']).index(prompt)}"]
            if len(predicted):
                mask = predicted.any((0, 1)).astype(np.uint8)
                censored |= cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
        parent = matrix(rig.camera(camera_name, frame)) @ np.linalg.inv(matrix(sensor.pose))
        targets = []
        for prompt, identifier in target_ids.items():
            if prompt not in reference["prompts"]:
                unknown.append(f"{frame}/{prompt}")
                continue
            column = list(reference["prompts"]).index(prompt)
            prediction = reference[f"m_{row}_{column}"]
            if not len(prediction):
                unknown.append(f"{frame}/{prompt}")
                continue
            mask = prediction.any((0, 1)).astype(np.uint8)
            target = (cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0) & ~censored
            valid = ~censored
            support_key = f"valid_{row}_{column}"
            if support_key in reference:
                support = reference[support_key]
                if support.dtype != bool or support.shape != mask.shape:
                    raise ValueError("reference support must be a native-size binary mask")
                valid = valid & (
                    cv2.resize(support.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                )
                target &= valid
            if target.sum() < 9:
                unknown.append(f"{frame}/{prompt}")
                continue
            distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
            targets.append((f"{frame}/{prompt}", identifier, target, distance, valid))
        if len(targets) < 2:
            raise ValueError("each camera frame needs at least two visible reference entities")
        observations.append((projector, parent, censored, targets))
    if sum(len(o[3]) for o in observations) < 3:
        raise ValueError("camera proposal needs at least three independent reference entities")
    initial_pose = rig.camera(camera_name, 0)
    rotation = Rotation.from_quat(initial_pose.quaternion_xyzw)
    k0 = np.asarray(sensor.intrinsics)
    parent0 = matrix(initial_pose) @ np.linalg.inv(matrix(sensor.pose))
    line_parents = [
        matrix(rig.camera(camera_name, line.frame)) @ np.linalg.inv(matrix(sensor.pose))
        for line in lines
    ]

    def line_errors(values, *, normalized=False):
        pose, k = candidate(values)
        relative = np.linalg.inv(parent0) @ matrix(pose)
        errors = []
        for line, parent in zip(lines, line_parents, strict=True):
            camera = parent @ relative if sensor.motion == "mounted" else matrix(pose)
            current = Pose(
                position_m=tuple(camera[:3, 3]),
                quaternion_xyzw=tuple(Rotation.from_matrix(camera[:3, :3]).as_quat()),
            )
            error = line_reprojection_error(line.points_m, line.pixels_xy, current, k)
            if normalized:
                depth = np.mean((np.asarray(line.points_m) - camera[:3, 3]) @ camera[:3, 2])
                sigma = np.hypot(line.sigma_px, max(k[:2]) * line.sigma_m / max(depth, 0.005))
                error = error / sigma
            errors.extend(error)
        return np.asarray(errors)

    feature_parents = np.array(
        [
            matrix(rig.camera(camera_name, observation.frame)) @ np.linalg.inv(matrix(sensor.pose))
            for observation in features
        ]
    )
    fitting_features = np.array([o.split == "fit" for o in features], bool)

    def feature_errors(values, static_state):
        asset, instance, _ = static_state
        local = np.array([feature_provider(asset)[o.point] for o in features])
        if local.shape != (len(features), 3) or not np.isfinite(local).all():
            raise ValueError("feature provider must return finite asset-local SI points")
        transform = matrix(instance.pose)
        points = local @ transform[:3, :3].T + transform[:3, 3]
        pose, k = candidate(values)
        cameras = feature_parents @ (np.linalg.inv(parent0) @ matrix(pose))
        rays = np.einsum("nji,nj->ni", cameras[:, :3, :3], points - cameras[:, :3, 3])
        pixels = rays[:, :2] / np.maximum(rays[:, 2:3], 0.005) * k[:2] + k[2:]
        observed = np.array([o.pixel_xy for o in features])
        return np.linalg.norm(pixels - observed, axis=1) + (rays[:, 2] <= 0.005) * 1000

    def candidate(values):
        pose = Pose(
            position_m=tuple(np.array(initial_pose.position_m) + values[:3]),
            quaternion_xyzw=tuple((rotation * Rotation.from_rotvec(values[3:6])).as_quat()),
        )
        k = k0.copy()
        if not lock_intrinsics:
            k[:2] *= np.exp(values[6])
            k[2:] += values[7:9]
        return pose, k

    def evaluate(values, details=False):
        pose, k = candidate(values)
        relative = np.linalg.inv(parent0) @ matrix(pose)
        losses, overlaps = [], []
        static_state = static[2](values[9:]) if static else None
        world_part = static_state[2] if static_state else None
        for row, (projector, parent, _censored, targets) in enumerate(observations):
            if world_part is not None:
                projector.replace_part(static_indices[row], world_part)
            world = parent @ relative if sensor.motion == "mounted" else matrix(pose)
            current_pose = Pose(
                position_m=tuple(world[:3, 3]),
                quaternion_xyzw=tuple(Rotation.from_matrix(world[:3, :3]).as_quat()),
            )
            rendered = projector.render_labels(current_pose, k * pixel_scale, size)
            for _, identifier, target, distance, valid in targets:
                predicted = (rendered == identifier) & valid
                overlap = float((predicted & target).sum() / (predicted | target).sum())
                losses.append(silhouette_loss(target, predicted, distance))
                overlaps.append(overlap)
        if details:
            return losses, overlaps
        objective = float(np.mean(losses) + max(losses))
        if lines:
            error = line_errors(values, normalized=True)
            objective += float(error.mean() + error.max())
        if anchors:
            points = np.asarray([a.point_m for a in anchors])
            pixels, visible = project(points, pose, k)
            if not visible.all():
                return 1e6
            depth = (
                Rotation.from_quat(pose.quaternion_xyzw).inv().apply(points - pose.position_m)[:, 2]
            )
            sigma = np.hypot(
                [a.sigma_px for a in anchors],
                max(k[:2]) * np.asarray([a.sigma_m for a in anchors]) / depth,
            )
            residual = np.linalg.norm(pixels - [a.pixel_xy for a in anchors], axis=1) / sigma
            objective += float(residual.mean() + residual.max())
        if features and fitting_features.any():
            errors = feature_errors(values, static_state)
            normalized = errors / np.array([o.sigma_px for o in features])
            objective += float(
                normalized[fitting_features].mean() + normalized[fitting_features].max()
            )
        return objective

    parameters = np.r_[np.zeros(9), static[0]] if static else np.zeros(9)
    initial = evaluate(parameters, True)
    bounds = [(-bound, bound) for bound in translation_bounds_m]
    bounds += [(-rotation_bound_rad, rotation_bound_rad)] * 3
    bounds += (
        [(0, 0)] * 3
        if lock_intrinsics
        else [(-focal_log_bound, focal_log_bound), (-20, 20), (-15, 15)]
    )
    if static:
        bounds += static[1]
    search = differential_evolution(
        evaluate, bounds, seed=0, maxiter=iterations, popsize=4, polish=False, x0=parameters
    )
    refined = minimize(
        evaluate,
        search.x,
        method="Powell",
        bounds=bounds,
        options={"maxfev": max_evaluations, "maxiter": 20, "xtol": 1e-5},
    )
    best = refined.x if refined.fun < search.fun else search.x
    if evaluate(best) >= evaluate(parameters):
        best = parameters
    pose, k = candidate(best)
    if sensor.motion == "mounted":
        parent = matrix(initial_pose) @ np.linalg.inv(matrix(sensor.pose))
        relative = np.linalg.inv(parent) @ matrix(pose)
        pose = Pose(
            position_m=tuple(relative[:3, 3]),
            quaternion_xyzw=tuple(Rotation.from_matrix(relative[:3, :3]).as_quat()),
        )
    updated = sensor.model_copy(
        update={
            "pose": pose,
            "intrinsics": tuple(k),
            "provenance": Claim(
                kind="estimated",
                source=f"{masks}/{digest(masks)}",
                note="Shared-world semantic estimate; temporal/native validation required.",
            ),
        }
    )
    geometry_result = {}
    if static:
        asset, instance, _ = static[2](best[9:])
        asset = asset.model_copy(
            update={
                "provenance": Claim(
                    kind="estimated",
                    source=f"{masks}/{digest(masks)}",
                    note="Joint geometry/camera estimate; independent all-view replay required.",
                )
            }
        )
        geometry_result = {
            "instance": instance.model_dump(mode="json"),
            "dimensions_m": list(asset.dimensions_m),
            "search": static_fit.model_dump(mode="json"),
        }
        scene = scene.model_copy(
            update={
                "assets": tuple(asset if a.name == asset.name else a for a in scene.assets),
                "instances": tuple(
                    instance if i.name == instance.name else i for i in scene.instances
                ),
            }
        )
    result = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "sensors": tuple(updated if s.name == camera_name else s for s in scene.sensors),
                "version": "shared-world-camera-proposal-3"
                if static
                else "shared-world-camera-proposal-2",
            }
        ).model_dump()
    )
    final = evaluate(best, True)
    return result, {
        "camera": camera_name,
        "source_frames": [str(data["names"][row]) for row, _ in rows],
        "references": [t[0] for observation in observations for t in observation[3]],
        "occluding_prompts": list(occluding_prompts),
        "occlusion_scope": "fit residuals only; never a delivered-image patch",
        "unknown_references": unknown,
        "fit_resolution": list(size),
        "error_units": "fit pixels",
        "translation_bounds_m": list(translation_bounds_m),
        "rotation_bound_rad": rotation_bound_rad,
        "focal_log_bound": focal_log_bound,
        "intrinsics_locked": lock_intrinsics,
        "rasterizer": rasterizer_factory.__name__,
        "static_geometry": geometry_result,
        "feature_provider": feature_provider.__qualname__ if feature_provider else None,
        "feature_error_px": feature_errors(best, static[2](best[9:])).tolist() if features else [],
        "feature_observations": [o.model_dump(mode="json") for o in features],
        "objective": "mask mean+max in fit pixels; optional feature mean+max error/sigma",
        "objective_version": "finite-visible-silhouette-2",
        "empty_projection_penalty": float(2 * sum(size) + 5),
        "source_support_anchors": [a.model_dump(mode="json") for a in anchors],
        "line_observations": [line.model_dump(mode="json") for line in lines],
        "initial_line_error_px": line_errors(parameters).tolist(),
        "proposal_line_error_px": line_errors(best).tolist(),
        "initial_error_px": initial[0],
        "initial_iou": initial[1],
        "proposal_error_px": final[0],
        "proposal_iou": final[1],
        "scope": "one world and true depth order; proposal only, no fidelity acceptance",
    }
