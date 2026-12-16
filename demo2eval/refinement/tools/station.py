from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Contract, Finite, Pose, read_contract
from demo2eval.reconstruction.calibration import (
    fit_planar_pose,
    project,
    ray_plane,
    transfer_local_pose,
)
from demo2eval.refinement.agent import Edit, Proposal
from demo2eval.refinement.candidate import apply_edits
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.provenance import digest


class Corner(Contract):
    camera: str
    frame: int = Field(ge=0)
    signs: tuple[Literal[-1, 1], Literal[-1, 1]]
    pixel_xy: tuple[Finite, Finite]


class SupportEvidence(Contract):
    episode: str
    world_frame: str
    instance: str
    scale_basis: str = Field(min_length=1)
    axes: tuple[Literal[0, 1], ...] = (0, 1)
    fit: tuple[Corner, ...] = Field(min_length=3, max_length=48)
    check: tuple[Corner, ...] = Field(min_length=2, max_length=48)
    tolerance_px: Finite = Field(gt=0)


Pixel = tuple[Finite, Finite]


class PlaneView(Contract):
    camera: str
    frame: int = Field(ge=0)
    marks: tuple[tuple[Pixel, Pixel], ...] = Field(min_length=3, max_length=32)


class PlanarEvidence(Contract):
    episode: str
    world_frame: str
    instance: str
    height_m: Finite
    scale_basis: str = Field(min_length=1, max_length=500)
    fit: PlaneView
    check: tuple[PlaneView, ...] = Field(min_length=1, max_length=8)
    diagnose_camera: bool = False


def capture_pose(trace, camera, frame):
    slots = np.flatnonzero(trace[f"capture_{camera}_indices"] == frame)
    if len(slots) != 1:
        raise ValueError("source observation lacks an exact native capture pose")
    row = trace[f"capture_pose_{camera}_m_xyzw"][slots[0]]
    return Pose(position_m=row[:3], quaternion_xyzw=row[3:])


def rectified(sensor, pixels):
    import cv2

    fx, fy, cx, cy = sensor.intrinsics
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if any(sensor.distortion):
        pixels = cv2.undistortPoints(pixels, matrix, np.asarray(sensor.distortion), P=matrix)[:, 0]
    return pixels, matrix


def _camera_plane_readback(world, pixels, pose, intrinsics):
    import cv2

    if len(pixels) < 4:
        return {"status": "unavailable", "reason": "camera pose needs at least four plane marks"}
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    try:
        ok, rvec, tvec = cv2.solvePnP(
            np.ascontiguousarray(world), np.ascontiguousarray(pixels), k, np.zeros(5)
        )
    except cv2.error:
        ok = False
    if not ok:
        return {"status": "unavailable", "reason": "marks could not identify a camera projection"}
    rotation = Rotation.from_rotvec(rvec.ravel()).inv()
    fitted = Pose(position_m=-rotation.apply(tvec.ravel()), quaternion_xyzw=rotation.as_quat())
    projected, visible = project(world, fitted, intrinsics)
    if not visible.all():
        return {"status": "unavailable", "reason": "fitted plane lies behind the camera"}
    delta = rotation * Rotation.from_quat(pose.quaternion_xyzw).inv()
    return {
        "scope": "Single-view pose conditioned on the fitted metric plane and declared lens. "
        "These marks estimate this camera pose; check a displaced view before adopting a mount.",
        "world_camera": fitted.model_dump(mode="json"),
        "fit_rms_px": float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1)))),
        "camera_shift_m": (np.asarray(fitted.position_m) - pose.position_m).tolist(),
        "rotation_difference_deg": float(np.rad2deg(delta.magnitude())),
    }


def measure_planar_pose(case, scene, evidence_path, trace_path, instance_name):
    """Fit a source-image plane with the saved station model and check separate views."""
    import hashlib

    from demo2eval.adapters.datasets import frame, read_episode

    evidence = read_contract(evidence_path, PlanarEvidence)
    if (evidence.episode, evidence.world_frame, evidence.instance) != (
        scene.case,
        scene.world_frame,
        instance_name,
    ):
        raise ValueError("landmarks must name this episode, metric frame and instance")
    instance = next((i for i in scene.instances if i.name == instance_name), None)
    if instance is None:
        raise ValueError("planar evidence names an unknown instance")
    baseline = instance.pose
    rotation = Rotation.from_quat(baseline.quaternion_xyzw)
    if not np.allclose(rotation.apply([0, 0, 1]), [0, 0, 1]):
        raise ValueError("planar pose fitting needs a horizontal reference plane")
    height = evidence.height_m
    original = baseline.model_copy(update={"position_m": (*baseline.position_m[:2], height)})
    sensors = {s.name: s for s in scene.sensors}
    bundle = read_episode(case.recording, bindings=case.bindings)
    seen = set()
    readings = []
    with np.load(trace_path, allow_pickle=False) as trace:
        if (str(trace["capture_pose_frame"]), str(trace["capture_pose_axes"])) != (
            scene.world_frame,
            "opencv_right_down_forward",
        ):
            raise ValueError("planar evidence needs registered native camera poses")
        for view in (evidence.fit, *evidence.check):
            key = view.camera, view.frame
            sensor = sensors.get(view.camera)
            if key in seen or sensor is None or sensor.intrinsics is None:
                raise ValueError("use distinct camera frames with declared intrinsics")
            seen.add(key)
            source = frame(bundle, *key)
            local, pixels = np.asarray(view.marks).transpose(1, 0, 2)
            if not ((pixels >= 0) & (pixels < source.shape[:2][::-1])).all():
                raise ValueError("landmark pixels lie outside the source frame")
            pose = capture_pose(trace, *key)
            pixels, _ = rectified(sensor, pixels)
            if not readings:
                fitted = fit_planar_pose(local, pixels, pose, sensor.intrinsics, height)
                fit_origin = np.asarray(pose.position_m)
            errors = []
            for plane in (original, fitted):
                world = (
                    Rotation.from_quat(plane.quaternion_xyzw).apply(
                        np.c_[local, np.zeros(len(local))]
                    )
                    + plane.position_m
                )
                predicted, visible = project(world, pose, sensor.intrinsics)
                errors.append(
                    float(np.sqrt(np.mean(np.sum((predicted - pixels) ** 2, axis=1))))
                    if visible.all()
                    else None
                )
            readings.append(
                dict(
                    camera=key[0],
                    frame=key[1],
                    camera_shift_m=float(np.linalg.norm(np.asarray(pose.position_m) - fit_origin)),
                    baseline_px=errors[0],
                    fitted_px=errors[1],
                    source_rgb_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                )
            )
            if evidence.diagnose_camera and len(readings) > 1:
                readings[-1]["camera_plane_fit"] = _camera_plane_readback(
                    world, pixels, pose, sensor.intrinsics
                )
    instance_pose = transfer_local_pose(baseline, original, fitted)
    return {
        "scope": "Conditional pose at the declared height and scale. Compare held views before "
        "using it. The replay clock and calibrated camera pose are assumed.",
        "scale_basis": evidence.scale_basis,
        "evidence_sha256": digest(evidence_path),
        "trace_sha256": digest(trace_path),
        "conditional_instance_pose": instance_pose.model_dump(mode="json"),
        "fit": readings[0],
        "held_views": readings[1:],
    }


def fit_support(scene, asset, instance, evidence_path: Path, trace_path: Path):
    evidence = read_contract(evidence_path, SupportEvidence)
    if (evidence.episode, evidence.world_frame, evidence.instance) != (
        scene.case,
        scene.world_frame,
        instance.name,
    ):
        raise ValueError("support evidence must name this episode, metric frame and instance")
    if asset.shape != "box" or asset.dynamic or asset.kinematic or asset.visual_asset:
        raise ValueError("support fitting requires a static parametric box")
    if sum(i.asset == asset.name for i in scene.instances) != 1:
        raise ValueError("support dimensions need an instance-specific asset")
    axes = evidence.axes
    if not axes or len(set(axes)) != len(axes):
        raise ValueError("choose distinct horizontal axes with observable opposing edges")
    rotation = Rotation.from_quat(instance.pose.quaternion_xyzw)
    if not np.allclose(rotation.apply([0, 0, 1]), [0, 0, 1]):
        raise ValueError("support fitting requires a horizontal reference plane")
    sensors = {s.name: s for s in scene.sensors}
    cameras = {}
    with np.load(trace_path, allow_pickle=False) as trace:
        if (
            str(trace["capture_pose_frame"]) != scene.world_frame
            or str(trace["capture_pose_axes"]) != "opencv_right_down_forward"
        ):
            raise ValueError("support evidence needs registered native camera poses")
        for camera, frame in {(p.camera, p.frame) for p in (*evidence.fit, *evidence.check)}:
            sensor = sensors[camera]
            if sensor.intrinsics is None or sensor.resolution is None or any(sensor.distortion):
                raise ValueError("support fitting needs a calibrated undistorted camera")
            cameras[camera, frame] = capture_pose(trace, camera, frame), sensor.intrinsics
    fit_keys = {(p.camera, p.frame) for p in evidence.fit}
    check_keys = {(p.camera, p.frame) for p in evidence.check}
    fit_origins = np.array([cameras[key][0].position_m for key in fit_keys])
    check_origins = np.array([cameras[key][0].position_m for key in check_keys])
    if (
        fit_keys & check_keys
        or np.linalg.norm(np.ptp(fit_origins, axis=0)) < 0.05
        or not (
            np.linalg.norm(check_origins[:, None] - fit_origins, axis=-1).min(axis=1) >= 0.05
        ).any()
    ):
        raise ValueError(
            "support fitting needs distinct fit viewpoints and a displaced check viewpoint"
        )

    center = np.asarray(instance.pose.position_m)
    dimensions = np.asarray(asset.dimensions_m)
    height = center[2] + dimensions[2] / 2
    points = []
    for p in evidence.fit:
        pose, intrinsics = cameras[p.camera, p.frame]
        points.append(
            rotation.inv().apply(ray_plane(p.pixel_xy, pose, intrinsics, height) - center)
        )
    shift = np.zeros(3)
    fitted = dimensions.copy()
    for axis in axes:
        sides = [p.signs[axis] for p in evidence.fit]
        if len(set(sides)) != 2:
            raise ValueError("each fitted support axis needs both visible opposing sides")
        shift[axis], half = np.linalg.lstsq(
            np.c_[np.ones(len(sides)), sides], np.asarray(points)[:, axis], rcond=None
        )[0]
        fitted[axis] = 2 * half
    if not np.isfinite(fitted).all() or (fitted <= 0).any():
        raise ValueError("support observations imply invalid dimensions")
    new_center = center + rotation.apply(shift)

    def residual(p, origin, size):
        corner = np.r_[np.asarray(p.signs) * size[:2], size[2]] / 2
        projected, visible = project(
            (origin + rotation.apply(corner))[None], *cameras[p.camera, p.frame]
        )
        if not visible[0]:
            raise ValueError("support corner projects behind its observation camera")
        return float(np.linalg.norm(projected[0] - p.pixel_xy))

    checks = [
        {
            **p.model_dump(mode="json"),
            "before_px": residual(p, center, dimensions),
            "after_px": residual(p, new_center, fitted),
        }
        for p in evidence.check
    ]
    report = {
        "scope": "Conditional support fit at the declared plane and fixed native camera rig",
        "scale_basis": evidence.scale_basis,
        "evidence_sha256": digest(evidence_path),
        "trace_sha256": digest(trace_path),
        "held_view_checks": checks,
        "tolerance_px": evidence.tolerance_px,
        "dimensions_m": fitted.tolist(),
    }
    if max(r["after_px"] for r in checks) > evidence.tolerance_px or sum(
        r["after_px"] for r in checks
    ) >= sum(r["before_px"] for r in checks):
        return None, {
            **report,
            "reason": "support fit did not improve and pass the separate view checks",
        }

    import json

    pose = instance.pose.model_copy(update={"position_m": tuple(new_center)})
    changes = [
        (f"/assets/{asset.name}/dimensions_m", fitted.tolist()),
        (f"/instances/{instance.name}/pose", pose.model_dump(mode="json")),
    ]
    if asset.collision_dimensions_m is not None:
        raise ValueError(
            "support fitting requires a box with shared visual and collision dimensions"
        )
    if asset.material and asset.material.uv_extent_m == tuple(
        dimensions[i] for i in asset.material.uv_axes
    ):
        changes.append(
            (
                f"/assets/{asset.name}/material/uv_extent_m",
                [fitted[i] for i in asset.material.uv_axes],
            )
        )
    edit = Proposal(
        parent=1,
        change="Fit support in multiple source views",
        evidence=evidence.scale_basis,
        edits=tuple(Edit(path=k, value_json=json.dumps(v)) for k, v in changes),
    )
    return apply_edits(scene, edit, set(referenced_files(scene))), report


def fit_wrist_edges(scene, asset, instance, camera, bundle, trace_path: Path):
    """Propose a fixed-center wrist correction using separate moving-view edge samples."""
    import cv2
    from scipy.optimize import least_squares

    from demo2eval.adapters.datasets import frame

    if (
        camera.motion != "mounted"
        or not camera.pose
        or not camera.intrinsics
        or not camera.resolution
        or any(camera.distortion)
        or asset.shape != "box"
        or asset.dynamic
    ):
        raise ValueError("wrist edge fit needs a pinhole mount and a stationary planar table")
    width, height = camera.resolution
    mount = Rotation.from_quat(camera.pose.quaternion_xyzw)
    half = np.asarray(asset.dimensions_m) / 2
    corners = np.array(
        [
            [x, y, half[2]]
            for x, y in (
                (-half[0], half[1]),
                (half[0], half[1]),
                (half[0], -half[1]),
                (-half[0], -half[1]),
            )
        ]
    )
    corners = (
        Rotation.from_quat(instance.pose.quaternion_xyzw).apply(corners) + instance.pose.position_m
    )
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    with np.load(trace_path, allow_pickle=False) as trace:
        if str(trace["capture_pose_frame"]) != scene.world_frame:
            raise ValueError("wrist fit needs native pose readback in the scene frame")
        sample_ids = trace[f"capture_{camera.name}_indices"]
        camera_poses = trace[f"capture_pose_{camera.name}_m_xyzw"]
    indexes = np.unique(np.rint(np.linspace(0.04, 0.93, 17) * (len(sample_ids) - 1)).astype(int))
    held_slots = {3, 7, 11, 15}
    samples = []

    def line_segments(image):
        lines = cv2.HoughLinesP(
            cv2.Canny(image, 40, 100), 1, np.pi / 180, 36, minLineLength=68, maxLineGap=13
        )
        return () if lines is None else lines[:, 0]

    for j, i in enumerate(indexes):
        pose = Pose(position_m=camera_poses[i, :3], quaternion_xyzw=camera_poses[i, 3:])
        source = frame(bundle, camera.name, int(sample_ids[i]))
        r, g, b = source.astype(np.int16).transpose(2, 0, 1)
        segmented = np.uint8((r - b > 17) & (g - b > 4) & (r > 78)) * 255
        wood = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        channels = [line_segments(wood), line_segments(cv2.cvtColor(source, cv2.COLOR_RGB2GRAY))]
        uv, front = project(corners, pose, camera.intrinsics)
        link = Rotation.from_quat(pose.quaternion_xyzw) * mount.inv()
        for pair in pairs:
            if not front[pair].all() or np.abs(uv[pair]).max() > 9000:
                continue
            a, b = map(tuple, np.rint(uv[pair]).astype(int))
            ok, a, b = cv2.clipLine((0, 0, width, height), a, b)
            length = np.linalg.norm(np.subtract(b, a))
            if not ok or length < 70:
                continue
            direction = np.subtract(b, a) / length
            normal = direction[::-1] * [-1, 1]
            for spans in channels:
                fits = []
                for line in spans:
                    p = line.reshape(2, 2).astype(float)
                    d = p[1] - p[0]
                    span = np.linalg.norm(d)
                    interval = (p - a) @ direction
                    dev = np.mean(np.abs((p - a) @ normal))
                    if (
                        abs((d / span) @ direction) > 0.966
                        and dev < 50
                        and interval.max() > 35
                        and interval.min() < length - 35
                    ):
                        fits.append((dev - 0.044 * span, p))
                if not fits:
                    continue
                _, actual = min(fits, key=lambda x: x[0])
                samples.append(
                    (j in held_slots, int(sample_ids[i]), pose.position_m, link, pair, actual)
                )
                break
    fit = [s for s in samples if not s[0]]
    check = [s for s in samples if s[0]]
    report = {
        "sensor": camera.name,
        "fixed_optical_center": list(camera.pose.position_m),
        "fit_frames": sorted({s[1] for s in fit}),
        "withheld_frames": sorted({s[1] for s in check}),
        "scope": "Conditional on link motion readback, estimated table and fixed intrinsics.",
    }
    if min(len(report["fit_frames"]), len(report["withheld_frames"])) < 2:
        return None, {**report, "reason": "insufficient independent visible edges"}

    def residual(x, rows):
        rot = Rotation.from_rotvec(x) * mount
        distances = []
        for _, _, p, link, pair, actual in rows:
            view = Pose(position_m=p, quaternion_xyzw=(link * rot).as_quat())
            uv, front = project(corners[pair], view, camera.intrinsics)
            if not front.all():
                distances.extend([120.0, 120.0])
                continue
            tangent = uv[1] - uv[0]
            normal = (tangent / np.linalg.norm(tangent))[::-1] * [-1, 1]
            distances.extend((actual - uv[0]) @ normal)
        return np.array(distances)

    zero = np.zeros(3)
    result = least_squares(
        lambda x: np.r_[residual(x, fit), 17 * x],
        zero,
        bounds=(-0.12, 0.12),
        loss="soft_l1",
        f_scale=6,
        max_nfev=85,
    )
    raw = float(np.median(abs(residual(zero, check))))
    fitted = float(np.median(abs(residual(result.x, check))))
    report.update(
        held_median_px_before=raw,
        held_median_px_after=fitted,
        rotation_deg=np.rad2deg(result.x).tolist(),
    )
    if fitted > raw * 0.80 or raw - fitted < 2.0:
        return None, {
            **report,
            "reason": "independent displaced views did not justify the correction",
        }
    updated = camera.pose.model_copy(
        update={"quaternion_xyzw": tuple((Rotation.from_rotvec(result.x) * mount).as_quat())}
    )
    from demo2eval.refinement.agent import Edit

    edit = Proposal(
        parent=1,
        change=f"Fit {camera.name} from displaced real table edges",
        evidence=f"Held line residual {raw:.1f} to {fitted:.1f} px with fixed camera center.",
        edits=(Edit(path=f"/sensors/{camera.name}/pose", value_json=updated.model_dump_json()),),
    )
    return apply_edits(scene, edit, set(referenced_files(scene))), report
