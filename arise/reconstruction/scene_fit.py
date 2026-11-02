"""Fit a static instance to independently timed views of one shared world."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from arise.domain.contracts import Claim, Pose, SceneSpec
from arise.reconstruction.calibration import RecordedRig, mesh_silhouette, robot_meshes
from arise.reconstruction.geometry import Mesh, geometry
from arise.runtime.provenance import digest


def fit_static_instance(
    scene: SceneSpec,
    rig: RecordedRig,
    samples: Path,
    masks: Path,
    instance_name: str,
    prompt: str,
    support_name: str,
    *,
    max_evaluations: int = 500,
    dimension_bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    initial_state: bool = False,
    rasterizer_factory: Callable | None = None,
    translation_xy_bounds_m: tuple[float, float] = (0.15, 0.15),
    yaw_bound_rad: float = np.pi,
) -> tuple[SceneSpec, dict]:
    """Static temporal fit, or depth-ordered initialization from frame-zero views only."""
    if (
        len(translation_xy_bounds_m) != 2
        or not np.isfinite([*translation_xy_bounds_m, yaw_bound_rad]).all()
        or min(translation_xy_bounds_m) <= 0
        or not 0 < yaw_bound_rad <= np.pi
    ):
        raise ValueError("pose fitting requires positive finite SI/radian bounds")
    images = np.load(samples, allow_pickle=False)
    references = np.load(masks, allow_pickle=False)
    if not np.array_equal(images["names"], references["names"]):
        raise ValueError("static instance images and masks identify different frames")
    if initial_state and any(str(n).split("/")[-1] != "0" for n in images["names"]):
        raise ValueError("initial-state multiview fitting requires actual frame-zero observations")
    instance = next(i for i in scene.instances if i.name == instance_name)
    asset = next(a for a in scene.assets if a.name == instance.asset)
    support = next(i for i in scene.instances if i.name == support_name)
    support_asset = next(a for a in scene.assets if a.name == support.asset)
    if (asset.dynamic and not initial_state) or support_asset.shape != "box":
        raise ValueError("this fit requires a static target on an explicit planar box support")
    if not np.allclose(
        Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
    ):
        raise ValueError("static support must be horizontal")
    mesh, _ = geometry(asset)
    radial = asset.radial_dimensions_tied
    if dimension_bounds_m is not None:
        low, high = np.asarray(dimension_bounds_m, float)
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or not np.isfinite([low, high]).all()
            or np.any(low <= 0)
            or np.any(high < low)
        ):
            raise ValueError("static dimensions need finite, positive SI bounds")
        if len([item for item in scene.instances if item.asset == asset.name]) != 1:
            raise ValueError("dimension identification needs an independent asset identity")
        for dimensions in (low, high):
            type(asset).model_validate({**asset.model_dump(), "dimensions_m": tuple(dimensions)})
        if radial and not np.allclose([low[0], high[0]], [low[1], high[1]]):
            raise ValueError("radial dimension bounds must share their x/y diameter")
    column = list(references["prompts"]).index(prompt)
    rows = []
    cameras = set()
    sensors = {s.name: s for s in scene.sensors}
    for index, name in enumerate(images["names"]):
        _, case, camera, frame = str(name).split("/")
        if case != scene.case:
            raise ValueError("static fit received evidence from another episode")
        sensor = sensors[camera]
        if any(sensor.distortion):
            raise ValueError("select a distortion-aware static fit")
        predicted = references[f"m_{index}_{column}"]
        if len(predicted) != 1:
            raise ValueError("target identity must be independently associated in each view")
        target = predicted[0, 0].astype(bool)
        factor = min(1.0, 320 / max(sensor.resolution))
        size = tuple(round(n * factor) for n in sensor.resolution)
        scale = np.array(size) / sensor.resolution
        k = tuple(np.array(sensor.intrinsics) * np.tile(scale, 2))
        target = cv2.resize(target.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        world_parts = None
        pose = rig.camera(camera, int(frame))
        projector, part_index = None, None
        if initial_state or rasterizer_factory is not None:
            from arise.reconstruction.camera_fit import initial_world

            world_parts, _ = initial_world(scene, rig, camera, int(frame))
            occluder = None
            if rasterizer_factory is not None:
                present = [
                    i.name
                    for i in scene.instances
                    if int(frame) == 0
                    or not next(a.dynamic for a in scene.assets if a.name == i.asset)
                ]
                part_index = present.index(instance_name)
                labels = tuple(1 if i == part_index else 0 for i in range(len(world_parts)))
                projector = rasterizer_factory(world_parts, labels=labels)
        else:
            parts = []
            for robot in scene.robots:
                model = rig.models[robot.name]
                state = rig.state_at_image(robot.name, camera, int(frame))
                parts.extend(
                    robot_meshes(
                        model,
                        model.state_map(robot.joints, state[:-1], float(state[-1])),
                        robot.pose,
                    )
                )
            occluder = mesh_silhouette(parts, pose, k, size)
        distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
        rows.append(
            (
                str(name),
                target,
                distance,
                pose,
                k,
                size,
                occluder,
                world_parts,
                projector,
                part_index,
            )
        )
        cameras.add(camera)
    centers = np.array([row[3].position_m for row in rows])
    span = float(np.linalg.norm(centers[:, None] - centers[None], axis=2).max()) if rows else 0.0
    if len(rows) < (2 if initial_state else 3) or span < min(asset.dimensions_m) * 0.1:
        raise ValueError("static instance fitting needs independently located viewpoints")
    support_z = support.pose.position_m[2] + support_asset.dimensions_m[2] / 2
    original_rotation = Rotation.from_quat(instance.pose.quaternion_xyzw)
    yaw0 = 0.0 if initial_state else original_rotation.as_euler("xyz")[2]
    initial = np.array([*instance.pose.position_m[:2], yaw0])
    if dimension_bounds_m is not None:
        initial = np.r_[initial, np.clip(asset.dimensions_m, low, high)]
    target_index = [i.name for i in scene.instances].index(instance_name)

    def dimensions(values):
        x, y, z = values[3:6]
        return (x, x if radial else y, z)

    def evaluate(values, details=False):
        current = asset
        current_mesh = mesh
        if dimension_bounds_m is not None:
            current = asset.model_copy(update={"dimensions_m": dimensions(values)})
            current_mesh, _ = geometry(current)
        rotation = Rotation.from_euler("z", values[2])
        if initial_state:
            rotation = rotation * original_rotation
        vertices = rotation.apply(current_mesh.vertices)
        pose = Pose(
            position_m=(
                float(values[0]),
                float(values[1]),
                float(support_z - vertices[:, 2].min()),
            ),
            quaternion_xyzw=tuple(rotation.as_quat()),
        )
        world = Mesh(vertices + pose.position_m, current_mesh.faces)
        losses = []
        overlaps = []
        for (
            _,
            target,
            distance,
            camera,
            k,
            size,
            occluder,
            world_parts,
            projector,
            part_index,
        ) in rows:
            if projector is not None:
                projector.replace_part(part_index, world)
                rendered = projector(camera, k, size)
            elif initial_state:
                from arise.reconstruction.raster import TriangleProjector

                parts = list(world_parts)
                parts[target_index] = world
                labels = tuple(1 if i == target_index else 0 for i in range(len(parts)))
                rendered = TriangleProjector(parts, labels=labels)(camera, k, size)
            else:
                rendered = mesh_silhouette([world], camera, k, size) & ~occluder
            if not rendered.any():
                losses.append(500.0)
                overlaps.append(0.0)
                continue
            overlap = float((rendered & target).sum() / (rendered | target).sum())
            inverse = cv2.distanceTransform((~rendered).astype(np.uint8), cv2.DIST_L2, 3)
            losses.append(
                float(distance[rendered].mean() + inverse[target].mean() + 5 * (1 - overlap))
            )
            overlaps.append(overlap)
        return (pose, losses, overlaps) if details else float(max(losses) + np.mean(losses))

    before = evaluate(initial, True)
    bounds = [
        (
            float(initial[0] - translation_xy_bounds_m[0]),
            float(initial[0] + translation_xy_bounds_m[0]),
        ),
        (
            float(initial[1] - translation_xy_bounds_m[1]),
            float(initial[1] + translation_xy_bounds_m[1]),
        ),
        (yaw0 - yaw_bound_rad, yaw0 + yaw_bound_rad),
    ]
    if dimension_bounds_m is not None:
        bounds.extend(zip(low, high, strict=True))
        if radial:
            bounds[4] = (float(initial[4]), float(initial[4]))
    search = differential_evolution(
        evaluate, bounds, seed=0, maxiter=20, popsize=6, polish=False, x0=initial
    )
    refined = minimize(
        evaluate,
        search.x,
        method="Powell",
        bounds=bounds,
        options={"maxfev": max_evaluations, "maxiter": 20, "xtol": 1e-5},
    )
    best = refined.x if refined.fun < search.fun else search.x
    if evaluate(best) >= evaluate(initial):
        best = initial
    pose, losses, overlaps = evaluate(best, True)
    identified = asset
    if dimension_bounds_m is not None:
        identified = asset.model_copy(
            update={
                "dimensions_m": dimensions(best),
                "provenance": Claim(
                    kind="estimated",
                    source=f"{masks}/{digest(masks)}",
                    note="Multi-view silhouette dimensions conditional on camera calibration.",
                ),
            }
        )
    updated = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "instances": tuple(
                    i.model_copy(update={"pose": pose}) if i.name == instance_name else i
                    for i in scene.instances
                ),
                "version": "depth-ordered-initial-instance-1"
                if initial_state
                else "multiview-static-instance-1",
                "assets": tuple(
                    identified if item.name == asset.name else item for item in scene.assets
                ),
            }
        ).model_dump()
    )
    return updated, {
        "target": instance_name,
        "initial_state_only": initial_state,
        "depth_ordered": initial_state or rasterizer_factory is not None,
        "initial_dimensions_m": list(map(float, asset.dimensions_m)),
        "identified_dimensions_m": list(map(float, identified.dimensions_m)),
        "geometry_fitted": dimension_bounds_m is not None,
        "dimension_ties": {"y": "x"} if radial else {},
        "dimension_bounds_m": dimension_bounds_m,
        "translation_xy_bounds_m": translation_xy_bounds_m,
        "yaw_bound_rad": yaw_bound_rad,
        "source_frames": [r[0] for r in rows],
        "physical_cameras": sorted(cameras),
        "viewpoint_span_m": span,
        "initial_error_px": before[1],
        "initial_iou": before[2],
        "fit_error_px": losses,
        "fit_iou": overlaps,
        "scope": "initial geometry only" if initial_state else "shared static geometry estimate",
        "independent_dynamics_required": True,
    }
