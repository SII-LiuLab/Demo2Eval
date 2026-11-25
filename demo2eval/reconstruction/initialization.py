"""Recover episode initial objects without using future grasp locations as observations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Claim, Contract, InstanceSpec, Pose, SceneSpec
from demo2eval.reconstruction.calibration import mesh_silhouette, project, ray_plane
from demo2eval.reconstruction.geometry import Mesh, geometry
from demo2eval.runtime.provenance import digest


class RigidAssembly(Contract):
    anchor: str
    members: tuple[str, ...] = Field(min_length=1)
    xy_radius_m: float = Field(default=0.05, gt=0)
    yaw_radius_rad: float = Field(default=np.pi, gt=0, le=np.pi)
    anchor_sensor: str | None = None


class AssemblyPlan(Contract):
    """Shared internal transforms are hypotheses; only initial XY/yaw is estimated here."""

    version: str = "rigid-initialization-1"
    assemblies: tuple[RigidAssembly, ...] = Field(min_length=1)
    anchor_sensor: str
    optimization_width: int = Field(default=320, ge=80, le=1280)
    search_iterations: int = Field(default=24, ge=1, le=100)
    seed: int = Field(default=0, ge=0)
    positive_weight: float = Field(default=0.35, gt=0, le=4)
    allow_partial_anchors: bool = False


class InitializationRecipe(Contract):
    version: Literal["source-initialization-1"] = "source-initialization-1"
    reference: Path
    plan: Path


def fit_initial_assemblies(scene, bundle, models, reference_path: Path, plan: AssemblyPlan):
    """Fit declared assemblies using first-frame masks in all source camera clocks.

    The station, shape and internal assembly transforms remain conditional priors.
    No future actions, object paths or task outcomes enter this localization tool.
    """
    from demo2eval.domain.contracts import read_contract
    from demo2eval.domain.protocol import EpisodeState, LocalizationReference
    from demo2eval.reconstruction.calibration import RecordedRig
    from demo2eval.reconstruction.state import (
        episode_instances,
        observed_robot_initial_state,
        reset_mechanism_poses,
        station_signature,
    )

    reference = read_contract(reference_path, LocalizationReference)
    packet = (reference_path.parent / reference.masks).resolve()
    if reference.episode != bundle.episode or digest(packet) != reference.masks_sha256:
        raise ValueError("initial observations differ from their declared episode or packet hash")
    mask_data = np.load(packet, allow_pickle=False)
    for stream in bundle.streams:
        if stream.kind == "rgb" and reference.source_sha256.get(stream.name) != digest(
            stream.resource
        ):
            raise ValueError("initial reference source video changed")
    initial, robots = {}, []
    for robot in scene.robots:
        initial[robot.name] = observed_robot_initial_state(robot, bundle)
        q = tuple(initial[robot.name].joints_rad[name] for name in robot.joints)
        g = tuple(initial[robot.name].gripper[name] for name in robot.gripper_channels)
        robots.append(robot.model_copy(update={"initial_joint_rad": q, "initial_gripper": g}))
    scene = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "case": bundle.episode,
                "robots": tuple(robots),
            }
        ).model_dump()
    )
    rig = RecordedRig(scene, bundle, models)
    members = [name for a in plan.assemblies for name in a.members]
    if len(set(members)) != len(members) or set(members) != episode_instances(
        scene, reference.context_instances
    ):
        raise ValueError("assembly plan must initialize every episode object/context exactly once")
    instances = {i.name: i for i in scene.instances}
    assets = {a.name: a for a in scene.assets}
    meshes = {name: geometry(assets[instances[name].asset])[0] for name in members}
    sensors = {s.name: s for s in scene.sensors}
    rows = []
    for observation in reference.observations:
        sensor = sensors[observation.sensor]
        width, height = sensor.resolution
        scale = min(1, plan.optimization_width / width)
        size = (round(width * scale), round(height * scale))
        target = mask_data[observation.mask]
        if target.dtype != bool or target.shape != (height, width) or not target.any():
            raise ValueError("initial masks need native sensor resolution and positive support")
        target = cv2.resize(target.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0
        rows.append(
            {
                "observation": observation,
                "pose": rig.camera(sensor.name, 0),
                "k": tuple(np.array(sensor.intrinsics) * scale),
                "size": size,
                "target": target,
                "scale": scale,
                "distance": cv2.distanceTransform((~target).astype("uint8"), cv2.DIST_L2, 3),
            }
        )

    def silhouettes(poses, row):
        name = row["observation"].instance
        mesh, pose = meshes[name], poses[name]
        transformed = Mesh(
            Rotation.from_quat(pose.quaternion_xyzw).apply(mesh.vertices) + pose.position_m,
            mesh.faces,
        )
        return mesh_silhouette([transformed], row["pose"], row["k"], row["size"])

    poses, fits = {}, []
    for assembly in plan.assemblies:
        if assembly.anchor not in assembly.members:
            raise ValueError("assembly anchor must be a declared member")
        selected = [r for r in rows if r["observation"].instance in assembly.members]
        anchor = next(
            (
                r
                for r in selected
                if r["observation"].instance == assembly.anchor
                and r["observation"].sensor == (assembly.anchor_sensor or plan.anchor_sensor)
                and r["observation"].visibility == "silhouette"
            ),
            None,
        )
        if anchor is None and plan.allow_partial_anchors:
            anchor = next(
                (
                    r
                    for r in selected
                    if r["observation"].instance == assembly.anchor
                    and r["observation"].sensor == (assembly.anchor_sensor or plan.anchor_sensor)
                ),
                None,
            )
        if anchor is None:
            raise ValueError("anchor sensor needs an explicit initial anchor silhouette")
        pivot = np.array(instances[assembly.anchor].pose.position_m)
        yy, xx = np.nonzero(anchor["target"])
        seed = ray_plane(
            (float(xx.mean()), float(yy.mean())), anchor["pose"], anchor["k"], pivot[2]
        )[:2]

        def transform(values, *, pivot=pivot, assembly=assembly):
            delta = Rotation.from_euler("z", values[2])
            shift = np.r_[values[:2] - pivot[:2], 0]
            result = {}
            for name in assembly.members:
                pose = instances[name].pose
                result[name] = Pose(
                    position_m=delta.apply(np.array(pose.position_m) - pivot) + pivot + shift,
                    quaternion_xyzw=(delta * Rotation.from_quat(pose.quaternion_xyzw)).as_quat(),
                )
            return result

        def loss(values, details=False, *, transform=transform, selected=selected):
            proposal, errors, measured = transform(values), [], []
            for row in selected:
                rendered = silhouettes(proposal, row)
                target, observation = row["target"], row["observation"]
                distance = cv2.distanceTransform((~rendered).astype("uint8"), cv2.DIST_L2, 3)
                positive = float(distance[target].mean()) if rendered.any() else 100.0
                part = {
                    "sensor": observation.sensor,
                    "instance": observation.instance,
                    "positive_mean_px": positive / row["scale"],
                }
                if observation.visibility == "silhouette":
                    iou = float((rendered & target).sum() / (rendered | target).sum())
                    symmetric = positive + (
                        row["distance"][rendered].mean() if rendered.any() else 100.0
                    )
                    error = symmetric + 4 * (1 - iou)
                    part.update(iou=iou, symmetric_mean_px=float(symmetric / row["scale"]))
                else:
                    error = plan.positive_weight * positive
                errors.append(error)
                measured.append(part)
            return measured if details else float(np.mean(errors) + max(errors))

        radius = assembly.xy_radius_m
        bounds = [
            (seed[0] - radius, seed[0] + radius),
            (seed[1] - radius, seed[1] + radius),
            (-assembly.yaw_radius_rad, assembly.yaw_radius_rad),
        ]
        search = differential_evolution(
            loss,
            bounds,
            seed=plan.seed,
            popsize=6,
            maxiter=plan.search_iterations,
            x0=(*seed, 0),
            polish=False,
        )
        refine = minimize(
            loss, search.x, method="Powell", bounds=bounds, options={"maxfev": 500, "xtol": 1e-5}
        )
        best = refine.x if refine.fun < search.fun else search.x
        poses.update(transform(best))
        fits.append(
            {
                "anchor": assembly.anchor,
                "members": list(assembly.members),
                "xy_yaw": best.tolist(),
                "observations": loss(best, True),
            }
        )
    result = scene.model_copy(
        update={
            "instances": tuple(
                i.model_copy(update={"pose": poses[i.name]}) if i.name in poses else i
                for i in scene.instances
            )
        }
    )
    result = reset_mechanism_poses(result)
    state = EpisodeState(
        version="episode-state-2",
        episode=bundle.episode,
        world_frame=scene.world_frame,
        robots=initial,
        object_poses=poses,
        context_instances=reference.context_instances,
        station_sha256=station_signature(scene, reference.context_instances),
        reference_sha256=digest(reference_path),
        provenance=Claim(
            kind="estimated",
            source=f"{reference_path}/{digest(reference_path)}",
            note="All first RGB views; shared shape/rig/internal transforms are priors; "
            "XY/yaw only. Native occlusion and dynamics still require checking.",
        ),
    )
    return (
        result,
        state,
        {
            "episode": bundle.episode,
            "fits": fits,
            "native_acceptance": False,
            "reference_sha256": digest(reference_path),
            "source_frame": 0,
        },
    )


def assembly_main(argv=None):
    """Managed Python capability entry; outputs contain no raw source image or control array."""
    import argparse
    import json

    from demo2eval.adapters.datasets import read_episode
    from demo2eval.adapters.robots.description import geometry_models
    from demo2eval.domain.contracts import read_contract, write_contract

    parser = argparse.ArgumentParser()
    for name in ("scene", "episode", "models", "robot-asset", "reference", "plan", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    args = parser.parse_args(argv)
    scene = read_contract(args.scene, SceneSpec)
    bundle = read_episode(args.episode, bindings=args.bindings)
    models = geometry_models(scene, args.robot_asset, args.models, args.output / "geometry-cache")
    result, state, report = fit_initial_assemblies(
        scene,
        bundle,
        models,
        args.reference,
        read_contract(args.plan, AssemblyPlan),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_contract(args.output / "scene.yaml", result)
    write_contract(args.output / "initial-state.yaml", state)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def suggest_crop(scene: SceneSpec, camera: str, margin_px: int = 40) -> tuple[int, int, int, int]:
    """Propose inference context from uncertain initial geometry, never a visibility verdict."""
    sensor = next(s for s in scene.sensors if s.name == camera)
    if sensor.motion != "fixed" or margin_px < 1:
        raise ValueError("crop proposal needs a fixed anchor and a positive pixel margin")
    assets = {a.name: a for a in scene.assets}
    points = []
    for instance in scene.instances:
        if instance.name in scene.task.objects:
            mesh, _ = geometry(assets[instance.asset])
            points.extend(
                Rotation.from_quat(instance.pose.quaternion_xyzw).apply(mesh.vertices)
                + instance.pose.position_m
            )
    pixels, visible = project(np.array(points), sensor.pose, sensor.intrinsics)
    width, height = sensor.resolution
    if not visible.all():
        return (0, 0, width, height)
    low = np.floor(pixels.min(0)).astype(int) - margin_px
    high = np.ceil(pixels.max(0)).astype(int) + margin_px + 1
    bounds = (max(0, low[0]), max(0, low[1]), min(width, high[0]), min(height, high[1]))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return (0, 0, width, height)
    return tuple(map(int, bounds))


def initial_masks(
    source: Path,
    case: str,
    camera: str,
    prompt: str,
    resolution: tuple[int, int],
    confidence: float,
    *,
    reference_frame: int = 0,
    curation: Claim | None = None,
) -> list[np.ndarray]:
    """Filter estimated instance masks, retaining native pixel coordinates."""
    data = np.load(source, allow_pickle=False)
    if reference_frame < 0:
        raise ValueError("initial reference frame must be nonnegative")
    rows = [
        i
        for i, n in enumerate(data["names"])
        if str(n).split("/")[-3:] == [case, camera, str(reference_frame)]
    ]
    if len(rows) != 1 or prompt not in data["prompts"]:
        raise ValueError("initialization needs one explicit source frame and prompt")
    row, column = rows[0], list(data["prompts"]).index(prompt)
    masks = data[f"m_{row}_{column}"]
    if curation is None and f"s_{row}_{column}" not in data:
        raise ValueError("missing mask confidence; provide explicit curation provenance")
    scores = data[f"s_{row}_{column}"] if curation is None else None
    if curation is not None and len(masks) != 1:
        raise ValueError("curated initialization needs one explicitly associated instance mask")
    if masks.dtype != bool or masks.shape != (len(masks), 1, resolution[1], resolution[0]):
        raise ValueError("instance masks must retain the sensor's native resolution")
    if scores is not None and (
        len(scores) != len(masks)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("segmentation scores must be finite probabilities")
    if not 0 < confidence < 1:
        raise ValueError("instance confidence must lie in (0, 1)")
    crop = data["crop_xyxy"] if "crop_xyxy" in data else (0, 0, *resolution)
    accepted = []
    order = np.argsort(scores)[::-1] if scores is not None else np.arange(len(masks))
    for index in order:
        mask = masks[index, 0].astype(bool)
        yy, xx = np.nonzero(mask)
        if (scores is not None and scores[index] < confidence) or len(xx) < 9:
            continue
        # A clipped detection cannot constrain its complete shape or object count.
        if (
            xx.min() <= crop[0]
            or yy.min() <= crop[1]
            or xx.max() >= crop[2] - 1
            or yy.max() >= crop[3] - 1
        ):
            continue
        if any(
            np.logical_and(mask, old).sum() / np.logical_or(mask, old).sum() > 0.8
            for old in accepted
        ):
            continue
        accepted.append(mask)
    if not accepted:
        raise ValueError("no complete initial object masks; select another observation method")
    return sorted(accepted, key=lambda m: float(np.nonzero(m)[1].mean()))


def associate_masks(objects, masks, sensor) -> dict[str, int]:
    """Image order is not an object identity or a shared-asset instance order."""
    from scipy.optimize import linear_sum_assignment

    if not objects or len(objects) != len(masks):
        raise ValueError("initial association must preserve the declared object count")
    pixels, valid = project(
        np.array([i.pose.position_m for i in objects]), sensor.pose, sensor.intrinsics
    )
    if not valid.all():
        raise ValueError("declared initial objects cannot be projected into the source view")
    centers = np.array([[np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()] for m in masks])
    rows, columns = linear_sum_assignment(np.linalg.norm(pixels[:, None] - centers[None], axis=2))
    return {objects[i].name: int(j) for i, j in zip(rows, columns, strict=True)}


def fit_supported_instances(
    scene: SceneSpec,
    source: Path,
    camera: str,
    support_name: str,
    asset_name: str,
    prompt: str,
    dimension_bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    confidence: float = 0.5,
    seed: int = 0,
    postures: tuple[str, ...] = ("upright",),
    mask_indices: tuple[int, ...] | None = None,
    reference_frame: int = 0,
    stationarity: Claim | None = None,
    curation: Claim | None = None,
) -> tuple[SceneSpec, dict]:
    """Fit declared geometry to initial silhouettes on a horizontal support.

    Single-view fits remain conditional on camera, plane and shape priors. Object
    names follow image order; station fitting must freeze this episode definition
    before comparing candidates. No object poses are written during dynamics.
    """
    sensor = next(s for s in scene.sensors if s.name == camera)
    if reference_frame and stationarity is None:
        raise ValueError("a later initial observation needs explicit stationarity evidence")
    asset = next(a for a in scene.assets if a.name == asset_name)
    support = next(i for i in scene.instances if i.name == support_name)
    support_asset = next(a for a in scene.assets if a.name == support.asset)
    if sensor.motion != "fixed" or sensor.pose is None or sensor.intrinsics is None:
        raise ValueError("this initializer needs a calibrated fixed anchor camera")
    if support_asset.shape != "box":
        raise ValueError("this initializer needs an explicit box support")
    if (
        not postures
        or len(set(postures)) != len(postures)
        or not set(postures) <= {"upright", "side"}
    ):
        raise ValueError("rest postures must be unique upright/side hypotheses")
    if any(sensor.distortion):
        raise ValueError("select a distortion-aware initializer for nonzero distortion")
    if not np.allclose(
        Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
    ):
        raise ValueError("this initializer requires a horizontal support plane")
    low, high = np.asarray(dimension_bounds_m, float)
    if (
        low.shape != (3,)
        or np.any(low <= 0)
        or np.any(high < low)
        or not np.isfinite([low, high]).all()
    ):
        raise ValueError("dimension bounds must be positive, finite and ordered in metres")
    observations = initial_masks(
        source,
        scene.case,
        camera,
        prompt,
        sensor.resolution,
        confidence,
        reference_frame=reference_frame,
        curation=curation,
    )
    if mask_indices is not None:
        if (
            not mask_indices
            or len(set(mask_indices)) != len(mask_indices)
            or min(mask_indices) < 0
            or max(mask_indices) >= len(observations)
        ):
            raise ValueError("selected initial mask identities are invalid")
        observations = [observations[i] for i in mask_indices]
    prior_objects = [i for i in scene.instances if i.asset == asset_name]
    if len(observations) != len(prior_objects):
        raise ValueError(
            "detected object count differs from frozen task; "
            "review episode identities before optimization"
        )
    support_z = support.pose.position_m[2] + support_asset.dimensions_m[2] / 2
    dimensions = np.clip(asset.dimensions_m, low, high)
    pixel_centers, regions = [], []
    for mask in observations:
        yy, xx = np.nonzero(mask)
        pixel_centers.append([float(xx.mean()), float(yy.mean())])
        bounds = (
            max(0, xx.min() - 20),
            max(0, yy.min() - 20),
            min(sensor.resolution[0], xx.max() + 21),
            min(sensor.resolution[1], yy.max() + 21),
        )
        x0, y0, x1, y1 = bounds
        target = mask[y0:y1, x0:x1]
        distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
        regions.append((target, distance, bounds))
    radial = asset.radial_dimensions_tied
    if radial and not np.allclose([low[0], high[0]], [low[1], high[1]]):
        raise ValueError("rotational geometry needs the same diameter bounds on x and y")
    bounds = list(zip(low, high, strict=True))
    if radial:
        bounds[1] = (float(dimensions[1]), float(dimensions[1]))
    for _ in pixel_centers:
        bounds.extend(
            [
                (-0.04, 0.04),
                (-0.04, 0.04),
                (-np.pi, np.pi),
                (0, len(postures) - 1),
            ]
        )
    initial = np.r_[dimensions, np.zeros(len(pixel_centers) * 4)]

    def fitted_geometry(dimensions):
        parameters = dict(asset.parameters)
        if asset.shape == "bucket":
            # A similarity prior ties taper to diameter; wall thickness stays an SI parameter.
            ratio = (
                parameters.get("bottom_radius_m", asset.dimensions_m[0] * 0.4)
                / asset.dimensions_m[0]
            )
            parameters["bottom_radius_m"] = float(dimensions[0] * ratio)
        return asset.model_copy(
            update={"dimensions_m": tuple(dimensions), "parameters": parameters}
        )

    def evaluate(values, details=False):
        values = np.array(values, copy=True)
        if radial:
            values[1] = values[0]
        fitted_asset = fitted_geometry(values[:3])
        mesh, _ = geometry(fitted_asset)
        losses, overlaps, poses = [], [], []
        for index, (target, distance, roi) in enumerate(regions):
            x, y, yaw, posture = values[3 + index * 4 : 7 + index * 4]
            resting = Rotation.from_euler(
                "y", np.pi / 2 if postures[int(round(posture))] == "side" else 0
            )
            rotation = Rotation.from_euler("z", yaw) * resting
            rotated = rotation.apply(mesh.vertices)
            height = float(support_z - rotated[:, 2].min())
            center = ray_plane(pixel_centers[index], sensor.pose, sensor.intrinsics, height)
            pose = Pose(
                position_m=(float(center[0] + x), float(center[1] + y), height),
                quaternion_xyzw=tuple(rotation.as_quat()),
            )
            points = rotated + pose.position_m
            pixels, valid = project(points, sensor.pose, sensor.intrinsics)
            rendered = np.zeros(target.shape, np.uint8)
            if valid.all():
                if asset.shape == "box":
                    local = pixels - np.asarray(roi[:2])
                    cv2.fillConvexPoly(rendered, cv2.convexHull(np.rint(local).astype(np.int32)), 1)
                else:
                    fx, fy, cx, cy = sensor.intrinsics
                    rendered = mesh_silhouette(
                        [Mesh(points, mesh.faces)],
                        sensor.pose,
                        (fx, fy, cx - roi[0], cy - roi[1]),
                        (target.shape[1], target.shape[0]),
                    ).astype(np.uint8)
            prediction = rendered.astype(bool)
            union = np.logical_or(target, prediction).sum()
            overlap = float(np.logical_and(target, prediction).sum() / union)
            inverse = cv2.distanceTransform((~prediction).astype(np.uint8), cv2.DIST_L2, 3)
            error = (
                float(distance[prediction].mean() + inverse[target].mean())
                if prediction.any()
                else 50.0
            )
            losses.append(error + 5 * (1 - overlap))
            overlaps.append(overlap)
            poses.append(pose)
        return (overlaps, poses) if details else float(np.mean(losses))

    before = evaluate(initial)
    search = differential_evolution(
        evaluate,
        bounds,
        seed=seed,
        maxiter=30,
        popsize=6,
        x0=initial,
        polish=False,
        integrality=[False] * 3 + [v for _ in pixel_centers for v in (False, False, False, True)],
    )
    refine_bounds = list(bounds)
    for index in range(len(pixel_centers)):
        offset = 6 + index * 4
        refine_bounds[offset] = (search.x[offset], search.x[offset])
    refined = minimize(
        evaluate,
        search.x,
        method="Powell",
        bounds=refine_bounds,
        options={"maxiter": 20, "maxfev": 1500, "xtol": 1e-5},
    )
    best = refined if refined.fun < search.fun else search
    if best.fun >= before:
        best.x, best.fun = initial, before
    if radial:
        best.x[1] = best.x[0]
    overlaps, poses = evaluate(best.x, details=True)
    # Match image-ordered detections to existing identities through their initial projected centers.
    association = associate_masks(prior_objects, observations, sensor)
    replacements = {
        instance.name: InstanceSpec(
            name=instance.name, asset=asset_name, pose=poses[association[instance.name]]
        )
        for instance in prior_objects
    }
    claim = Claim(
        kind="estimated",
        source=f"{scene.case}/{camera}/{reference_frame}/{prompt}/{digest(source)}",
        note="initial silhouette fit conditional on camera, support plane and declared shape; "
        "bounds are priors",
    )
    geometry_changed = not np.array_equal(best.x[:3], asset.dimensions_m)
    fitted_asset = (
        fitted_geometry(best.x[:3]).model_copy(update={"provenance": claim})
        if geometry_changed
        else asset
    )
    result = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "assets": tuple(fitted_asset if a.name == asset_name else a for a in scene.assets),
                "instances": tuple(replacements.get(i.name, i) for i in scene.instances),
                "version": "initial-silhouettes-2",
            }
        ).model_dump()
    )
    return result, {
        "source_sha256": digest(source),
        "reference_frame": reference_frame,
        "stationarity": stationarity.model_dump(mode="json") if stationarity else None,
        "curation": curation.model_dump(mode="json") if curation else None,
        "objects": len(poses),
        "fit_iou": overlaps,
        "loss_before_px": before,
        "loss_after_px": float(best.fun),
        "dimensions_m": best.x[:3].tolist(),
        "geometry_fitted": geometry_changed,
        "parameters": fitted_asset.parameters,
        "posture_hypotheses": list(postures),
        "dimension_ties": {"y": "x"} if radial else {},
        "fitted_postures": [postures[int(round(best.x[6 + i * 4]))] for i in range(len(poses))],
        "dimension_bounds_m": [low.tolist(), high.tolist()],
        "scope": "single initial view; independent views and dynamics unverified",
    }


def fit_instance_shapes(
    scene: SceneSpec,
    source: Path,
    camera: str,
    support: str,
    asset: str,
    prompt: str,
    dimension_bounds_m,
    *,
    postures: tuple[str, ...] = ("upright",),
) -> tuple[SceneSpec, dict]:
    """Compare independent shapes without forcing same-category objects to share dimensions."""
    sensor = next(s for s in scene.sensors if s.name == camera)
    original = next(a for a in scene.assets if a.name == asset)
    objects = [i for i in scene.instances if i.asset == asset]
    masks = initial_masks(source, scene.case, camera, prompt, sensor.resolution, 0.5)
    association = associate_masks(objects, masks, sensor)
    reports = {}
    for instance in objects:
        name = f"{instance.name}_shape"
        if any(a.name == name for a in scene.assets):
            raise ValueError("independent-shape asset identity already exists")
        clone = original.model_copy(
            update={"name": name, "semantic_class": original.semantic_class or original.name}
        )
        updated = scene.model_copy(
            update={
                "assets": (*scene.assets, clone),
                "instances": tuple(
                    i.model_copy(update={"asset": name}) if i.name == instance.name else i
                    for i in scene.instances
                ),
            }
        )
        scene, report = fit_supported_instances(
            updated,
            source,
            camera,
            support,
            name,
            prompt,
            dimension_bounds_m,
            postures=postures,
            mask_indices=(association[instance.name],),
        )
        reports[instance.name] = report
    used = {i.asset for i in scene.instances}
    scene = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "assets": tuple(a for a in scene.assets if a.name in used),
                "version": "per-instance-silhouettes-1",
            }
        ).model_dump()
    )
    return scene, {
        "objects": reports,
        "scope": "independent initial shape hypotheses; other views and physical replay required",
    }


def refit_initial_instances(
    scene: SceneSpec,
    source: Path,
    camera: str,
    support: str,
    prompt: str,
    objects: tuple[str, ...],
    *,
    postures: tuple[str, ...],
) -> tuple[SceneSpec, dict]:
    """Refit initial poses while preserving independently identified shapes and identities."""
    sensor = next(s for s in scene.sensors if s.name == camera)
    instances = [next(i for i in scene.instances if i.name == name) for name in objects]
    if len(set(objects)) != len(objects):
        raise ValueError("initial object identities must be distinct")
    assets = {a.name: a for a in scene.assets}
    if any(sum(i.asset == item.asset for i in scene.instances) != 1 for item in instances):
        raise ValueError("fixed-shape refitting requires independent asset identities")
    masks = initial_masks(source, scene.case, camera, prompt, sensor.resolution, 0.5)
    association = associate_masks(instances, masks, sensor)
    reports = {}
    for instance in instances:
        asset = assets[instance.asset]
        scene, report = fit_supported_instances(
            scene,
            source,
            camera,
            support,
            asset.name,
            prompt,
            (asset.dimensions_m, asset.dimensions_m),
            postures=postures,
            mask_indices=(association[instance.name],),
        )
        reports[instance.name] = {"source_mask": association[instance.name], **report}
    return scene, reports


def main():
    import argparse
    import sys

    import yaml

    from demo2eval.domain.contracts import read_contract, write_contract

    if len(sys.argv) > 1 and sys.argv[1] == "assemblies":
        return assembly_main(sys.argv[2:])

    parser = argparse.ArgumentParser()
    for name in ["scene", "masks", "output"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ["camera", "support", "asset", "prompt"]:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--bounds-m", nargs=6, type=float, required=True)
    parser.add_argument("--individual-shapes", action="store_true")
    parser.add_argument("--postures", nargs="+", choices=["upright", "side"], default=["upright"])
    args = parser.parse_args()
    method = fit_instance_shapes if args.individual_shapes else fit_supported_instances
    scene, report = method(
        read_contract(args.scene, SceneSpec),
        args.masks,
        args.camera,
        args.support,
        args.asset,
        args.prompt,
        (tuple(args.bounds_m[:3]), tuple(args.bounds_m[3:])),
        postures=tuple(args.postures),
    )
    write_contract(args.output, scene)
    args.output.with_suffix(".fit.yaml").write_text(yaml.safe_dump(report, sort_keys=False))


if __name__ == "__main__":
    main()
