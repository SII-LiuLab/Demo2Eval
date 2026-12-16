"""Evaluate source-image correspondences at their recorded times in one shared rig."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import SceneSpec
from demo2eval.domain.protocol import CameraMaskReference, CameraReference
from demo2eval.domain.recording import frame_key
from demo2eval.reconstruction.calibration import RecordedRig, project
from demo2eval.runtime.provenance import digest


def read_reference(path):
    import yaml

    from demo2eval.domain.contracts import read_contract

    version = yaml.safe_load(path.read_text()).get("version", "camera-reference-1")
    mask_versions = {"camera-mask-reference-1", "camera-mask-reference-2"}
    if version not in mask_versions | {"camera-reference-1"}:
        raise ValueError("unsupported camera evidence version: " + str(version))
    cls = CameraMaskReference if version in mask_versions else CameraReference
    reference = read_contract(path, cls)
    if isinstance(reference, CameraMaskReference):
        reference = reference.model_copy(
            update={"masks": (path.parent / reference.masks).resolve()}
        )
    return reference


def fitting_targets(
    reference: CameraMaskReference, camera: str
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    observations = [o for o in reference.observations if o.sensor == camera and o.split == "fit"]
    if not any(o.robot_parts for o in observations):
        return {o.prompt: o.class_label for o in observations}, {}
    targets = {}
    per_frame = {}
    for observation in observations:
        identity = (observation.class_label, tuple(sorted(observation.robot_parts)))
        if observation.prompt in targets and targets[observation.prompt] != identity:
            raise ValueError("camera fitting prompt targets must remain consistent across times")
        targets[observation.prompt] = identity
        per_frame.setdefault(observation.frame, set()).add(observation.prompt)
    if any(prompts != set(targets) for prompts in per_frame.values()):
        raise ValueError("camera fitting needs the same declared prompt targets at every fit time")
    return (
        {prompt: identity[0] for prompt, identity in targets.items()},
        {prompt: identity[1] for prompt, identity in targets.items() if identity[1]},
    )


def fitting_frames(reference: CameraMaskReference, camera: str) -> tuple[int, ...]:
    observations = [o for o in reference.observations if o.sensor == camera and o.split == "fit"]
    fitting_targets(reference, camera)
    frames = tuple(sorted({o.frame for o in observations}))
    if len(frames) < 2 or any(
        len({o.class_label for o in observations if o.frame == frame}) < 2 for frame in frames
    ):
        raise ValueError(
            "camera fitting needs at least two declared reference entities at each of "
            "two fitting times; a single surface can be audited but cannot admit this fitter"
        )
    return frames


def _world_point(robots, rig, point):
    name = point.sensor
    xyz = np.asarray(point.point_m)
    if point.point_frame != "world":
        robot_name, link = point.point_frame.split("/", 1)
        robot = robots[robot_name]
        model = rig.models[robot_name]
        q = rig.state_at_image(robot_name, name, point.frame)
        bodies, _ = model.fk(model.state_map(robot.joints, q[:-1], float(q[-1])))
        base = Rotation.from_quat(robot.pose.quaternion_xyzw)
        xyz = base.apply((bodies[link] @ np.r_[xyz, 1])[:3]) + robot.pose.position_m
    return xyz


def _refit(sensor, rig, observations):
    from scipy.optimize import least_squares

    from demo2eval.domain.contracts import Pose

    robots = {r.name: r for r in rig.scene.robots}
    points = [p for p in observations if p.sensor == sensor.name and p.split == "fit"]
    if len(points) < 6 or len({p.frame for p in points}) < 2:
        raise ValueError("need six or more landmarks over at least two fitting frames")
    local = []
    for point in points:
        pose = rig.camera(sensor.name, point.frame)
        delta = _world_point(robots, rig, point) - pose.position_m
        local.append(Rotation.from_quat(pose.quaternion_xyzw).inv().apply(delta))
    # Priors are in metres, radians and log focal scale. Fit one local correction.
    pixels = np.asarray([p.pixel_xy for p in points])
    if np.linalg.matrix_rank(np.asarray(local) - local[0], tol=1e-5) < 2:
        raise ValueError("camera landmarks do not span two spatial directions")
    intrinsics = np.array(sensor.intrinsics, dtype=float)
    scale = np.array([0.01] * 3 + [0.05] * 4)

    def residual(x):
        xyz = Rotation.from_rotvec(x[3:6]).inv().apply(local - x[:3])
        uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 0.005)
        error = uv * intrinsics[:2] * np.exp(x[6]) + intrinsics[2:] - pixels
        return np.r_[error.ravel(), 4 * x / scale]

    fit = least_squares(
        residual, np.zeros(7), bounds=(-3 * scale, 3 * scale), loss="soft_l1", f_scale=4
    )
    if not fit.success:
        raise ValueError("camera fit did not converge")
    x = fit.x
    initial = Rotation.from_quat(sensor.pose.quaternion_xyzw)
    pose = Pose(
        position_m=initial.apply(x[:3]) + sensor.pose.position_m,
        quaternion_xyzw=(initial * Rotation.from_rotvec(x[3:6])).as_quat(),
    )
    intrinsics[:2] *= np.exp(x[6])
    return sensor.model_copy(update={"pose": pose, "intrinsics": tuple(intrinsics)})


def registration(case, scene, action, directory):
    from demo2eval.adapters.datasets import read_episode
    from demo2eval.adapters.robots.description import geometry_models
    from demo2eval.domain.contracts import read_contract

    if not action.reference or not action.max_rmse_px:
        raise ValueError("camera registration needs a reference and max_rmse_px")
    reference = read_contract(action.reference, CameraReference)
    bundle = read_episode(case.recording, bindings=case.bindings)
    check_streams(scene, bundle, reference)
    models = geometry_models(scene, case.robot_asset, directory, directory / "mesh")
    rig = RecordedRig(scene, bundle, models)

    def scores(rig):
        audit = audit_cameras(rig.scene, rig, reference, max_rmse_px=action.max_rmse_px)
        return {name: {s: row[s] for s in ("fit", "check")} for name, row in audit["views"].items()}

    before = scores(rig)
    name = action.camera
    if name not in before:
        raise ValueError("unknown camera")
    fitted = _refit(next(s for s in scene.sensors if s.name == name), rig, reference.observations)
    cameras = tuple(fitted if s.name == name else s for s in scene.sensors)
    after = scores(RecordedRig(scene.model_copy(update={"sensors": cameras}), bundle, models))[name]
    prior = before[name]["check"]["rmse_px"]
    result = {
        "camera": name,
        "baseline": before[name],
        "candidate": after,
        "conditional_on_anchors": True,
    }
    if (
        all(v["passed"] for v in after.values())
        and prior is not None
        and after["check"]["rmse_px"] < prior
    ):
        result["suggestion"] = fitted.model_dump(mode="json", include={"pose", "intrinsics"})
    return result


def audit_cameras(
    scene: SceneSpec,
    rig: RecordedRig,
    reference: CameraReference,
    *,
    max_rmse_px: float,
    min_fit_frames: int = 2,
    min_check_frames: int = 1,
) -> dict:
    """Report conditional registration; inferred anchors never become geometry truth."""
    if scene.case != reference.episode or scene.world_frame != reference.world_frame:
        raise ValueError("camera evidence must identify the same episode and metric frame")
    if not np.isfinite(max_rmse_px) or max_rmse_px <= 0:
        raise ValueError("camera evidence requires a positive finite pixel threshold")
    if min_fit_frames < 2 or min_check_frames < 1:
        raise ValueError("multi-time registration needs fitting and withheld source times")
    sensors = {s.name: s for s in scene.sensors}
    if set(reference.source_sha256) != set(sensors):
        raise ValueError("camera reference source identities must match the declared sensors")
    if {p.sensor for p in reference.observations} != set(sensors):
        raise ValueError("camera evidence must cover exactly the declared sensors")
    robots = {r.name: r for r in scene.robots}
    failures, views = [], {}
    for name, sensor in sensors.items():
        if sensor.intrinsics is None or any(sensor.distortion):
            raise ValueError("camera evidence currently requires undistorted pinhole optics")
        observations = [p for p in reference.observations if p.sensor == name]
        rows, poses = [], []
        for point in observations:
            xyz = _world_point(robots, rig, point)
            pose = rig.camera(name, point.frame)
            pixels, visible = project(np.asarray([xyz]), pose, sensor.intrinsics)
            error = float(np.linalg.norm(pixels[0] - point.pixel_xy)) if visible[0] else None
            rows.append(
                {
                    "frame": point.frame,
                    "point": point.point,
                    "split": point.split,
                    "error_px": error,
                }
            )
            poses.append(pose.position_m)
        parts = {}
        for split, minimum in (("fit", min_fit_frames), ("check", min_check_frames)):
            selected = [p for p in rows if p["split"] == split]
            frames = sorted({p["frame"] for p in selected})
            errors = [p["error_px"] for p in selected]
            known = bool(errors) and all(v is not None for v in errors)
            rmse = float(np.sqrt(np.mean(np.square(errors)))) if known else None
            passed = len(frames) >= minimum and rmse is not None and rmse <= max_rmse_px
            parts[split] = {
                "frames": frames,
                "points": len(errors),
                "rmse_px": rmse,
                "passed": passed,
            }
            if not passed:
                failures.append(f"{name}/{split}: insufficient times or reprojection error")
        poses = np.asarray(poses)
        views[name] = {
            **parts,
            "translation_span_m": float(np.linalg.norm(poses - poses[0], axis=1).max()),
            "observations": rows,
        }
    check_errors = [v["check"]["rmse_px"] for v in views.values()]
    return {
        "version": "camera-evidence-audit-1",
        "accepted": not failures,
        "views": views,
        "reprojection_rmse_px": max(check_errors)
        if all(v is not None for v in check_errors)
        else None,
        "registration_error_px": max(check_errors)
        if all(v is not None for v in check_errors)
        else None,
        "registration_error_metric": "worst-camera-held-reprojection-rmse-px",
        "failures": failures,
        "scope": "multi-time conditional registration against annotated image points",
        "independent_geometry_verified": False,
    }


def audit_masks(
    scene, rig, reference: CameraMaskReference, *, max_mean_px, min_iou=0.4, projector_factory=None
):
    """Use actual source times and full-resolution held silhouettes, never predicted depth."""
    import cv2

    from demo2eval.reconstruction.camera_fit import initial_world, robot_part_labels

    sensors = {s.name: s for s in scene.sensors}
    if reference.episode != scene.case or reference.world_frame != scene.world_frame:
        raise ValueError("camera masks refer to a different episode/frame")
    if set(p.sensor for p in reference.observations) != set(sensors):
        raise ValueError("multi-time camera masks must cover every declared view")
    dynamic = {a.class_label for a in scene.assets if a.dynamic}
    if any(o.frame and o.class_label in dynamic for o in reference.observations):
        raise ValueError("unknown dynamic object poses cannot constrain later camera frames")
    failures, rows, views = [], [], {}
    with np.load(reference.masks, allow_pickle=False) as masks:
        names, prompts = list(map(str, masks["names"])), list(map(str, masks["prompts"]))
        for observation in reference.observations:
            part_targets = (
                {observation.prompt: observation.robot_parts} if observation.robot_parts else {}
            )
            _, part_ids = robot_part_labels(scene, rig, part_targets)
            matches = [
                i
                for i, name in enumerate(names)
                if frame_key(name)[1:] == (scene.case, observation.sensor, observation.frame)
            ]
            if len(matches) != 1:
                raise ValueError("camera mask source frame identity is missing or ambiguous")
            index = matches[0]
            values = masks[f"m_{index}_{prompts.index(observation.prompt)}"]
            sensor = sensors[observation.sensor]
            target = values.any((0, 1)) if len(values) else np.zeros(sensor.resolution[::-1], bool)
            if target.dtype != bool or target.shape != sensor.resolution[::-1]:
                raise ValueError("camera masks must use native-size boolean source pixels")
            if not target.any():
                rows.append(
                    {
                        **observation.model_dump(),
                        "mean_px": None,
                        "iou": None,
                        "reference_status": "empty predictor output is not absence truth",
                    }
                )
                continue
            parts, labels = (
                initial_world(
                    scene,
                    rig,
                    observation.sensor,
                    observation.frame,
                    robot_part_targets=part_targets,
                )
                if part_targets
                else initial_world(scene, rig, observation.sensor, observation.frame)
            )
            if projector_factory is None:
                from demo2eval.reconstruction.raster import TriangleProjector

                projector_factory = TriangleProjector
            renderer = projector_factory(parts, labels=labels)
            result = renderer.render_labels(
                rig.camera(observation.sensor, observation.frame),
                sensor.intrinsics,
                sensor.resolution,
            )
            identifier = (
                part_ids[observation.prompt]
                if part_targets
                else scene.semantic_classes.index(observation.class_label) + 1
            )
            predicted = result == identifier
            valid = np.ones(target.shape, bool)
            support_key = f"valid_{index}_{prompts.index(observation.prompt)}"
            if support_key in masks:
                support = masks[support_key]
                if support.dtype != bool or support.shape != target.shape:
                    raise ValueError("reference support must be a native-size binary mask")
                valid &= support
            for prompt in reference.occluding_prompts:
                occlusion = masks[f"m_{index}_{prompts.index(prompt)}"]
                if len(occlusion):
                    valid &= ~occlusion.any((0, 1))
            target, predicted = target & valid, predicted & valid
            if not target.any():
                raise ValueError("source occlusion masks removed all camera target support")
            error, iou = None, 0.0
            if predicted.any():
                a = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5)
                b = cv2.distanceTransform((~predicted).astype(np.uint8), cv2.DIST_L2, 5)
                error = float((a[predicted].mean() + b[target].mean()) / 2)
                iou = float((target & predicted).sum() / (target | predicted).sum())
            rows.append({**observation.model_dump(), "mean_px": error, "iou": iou})
    for name in sensors:
        values = [r for r in rows if r["sensor"] == name]
        views[name] = {}
        for split, minimum in (("fit", 2), ("check", 1)):
            selected = [r for r in values if r["split"] == split]
            frames = sorted({r["frame"] for r in selected})
            known = bool(selected) and all(r["mean_px"] is not None for r in selected)
            error = max(r["mean_px"] for r in selected) if known else None
            iou = min((r["iou"] for r in selected if r["iou"] is not None), default=0)
            passed = (
                len(frames) >= minimum
                and error is not None
                and error <= max_mean_px
                and iou >= min_iou
            )
            views[name][split] = {
                "frames": frames,
                "mean_px_worst": error,
                "iou_worst": iou,
                "passed": passed,
            }
            if not passed:
                failures.append(f"{name}/{split}: source silhouette registration failed")
    errors = [v["check"]["mean_px_worst"] for v in views.values()]
    return {
        "version": "multi-time-camera-silhouette-2",
        "accepted": not failures,
        "views": views,
        "observations": rows,
        "failures": failures,
        "reprojection_rmse_px": None,
        "registration_error_px": max(errors) if all(e is not None for e in errors) else None,
        "registration_error_metric": "worst-held-silhouette-mean-px",
        "independent_geometry_verified": False,
        "scope": "conditional source-mask/CAD registration; mask uncertainty and nominal "
        "body/occlusion geometry remain unmeasured",
    }


def check_streams(scene, bundle, reference):
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    for sensor in scene.sensors:
        if reference.source_sha256.get(sensor.name) != digest(streams[sensor.name].resource):
            raise ValueError("camera annotations do not bind the original source image stream")


def main():
    import argparse
    from pathlib import Path

    import yaml

    from demo2eval.adapters.datasets import read_episode
    from demo2eval.adapters.robots.description import geometry_models
    from demo2eval.domain.contracts import read_contract

    parser = argparse.ArgumentParser()
    for name in ("scene", "episode", "reference", "robot-asset", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--max-rmse-px", type=float, required=True)
    parser.add_argument("--fit-camera")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--max-evaluations", type=int, default=120)
    parser.add_argument("--translation-bound-m", type=float, default=0.03)
    parser.add_argument("--rotation-bound-rad", type=float, default=0.2)
    parser.add_argument("--focal-log-bound", type=float, default=0.05)
    parser.add_argument("--support-anchors", type=Path)
    args = parser.parse_args()
    scene = read_contract(args.scene, SceneSpec)
    reference = read_reference(args.reference)
    bundle = read_episode(args.episode, bindings=args.bindings)
    check_streams(scene, bundle, reference)
    models = geometry_models(
        scene, args.robot_asset, args.models, args.output.parent / "geometry-cache"
    )
    fit = None
    if args.fit_camera:
        if not isinstance(reference, CameraMaskReference):
            raise ValueError("camera optimization currently uses the frozen silhouette interface")
        from demo2eval.reconstruction.camera_fit import SupportAnchor, fit_camera, support_landmarks

        classes, robot_parts = fitting_targets(reference, args.fit_camera)
        rig = RecordedRig(scene, bundle, models)
        anchors = (
            tuple(
                SupportAnchor.model_validate(a)
                for a in yaml.safe_load(args.support_anchors.read_text())
            )
            if args.support_anchors
            else ()
        )
        scene, fit = fit_camera(
            scene,
            rig,
            reference.masks,
            reference.masks,
            args.fit_camera,
            classes,
            robot_part_targets=robot_parts,
            frames=fitting_frames(reference, args.fit_camera),
            iterations=args.iterations,
            max_evaluations=args.max_evaluations,
            translation_bounds_m=(args.translation_bound_m,) * 3,
            rotation_bound_rad=args.rotation_bound_rad,
            focal_log_bound=args.focal_log_bound,
            occluding_prompts=reference.occluding_prompts,
            anchors=support_landmarks(scene, rig, anchors),
        )
        from demo2eval.domain.contracts import write_contract

        write_contract(args.output.parent / "candidate.yaml", scene)
    rig = RecordedRig(scene, bundle, models)
    report = (
        audit_masks(scene, rig, reference, max_mean_px=args.max_rmse_px)
        if isinstance(reference, CameraMaskReference)
        else audit_cameras(scene, rig, reference, max_rmse_px=args.max_rmse_px)
    )
    if fit is not None:
        report["fit_report"] = fit
        report["candidate_scene"] = str(args.output.parent / "candidate.yaml")
    args.output.write_text(yaml.safe_dump(report, sort_keys=False))


if __name__ == "__main__":
    main()
