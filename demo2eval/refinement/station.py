"""Fit visible box edges in a fixed metric camera rig, with separate view checks."""

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Contract, Finite, Pose, read_contract
from demo2eval.reconstruction.calibration import project, ray_plane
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
            slots = np.flatnonzero(trace[f"capture_{camera}_indices"] == frame)
            if len(slots) != 1:
                raise ValueError("source observation lacks an exact native capture pose")
            row = trace[f"capture_pose_{camera}_m_xyzw"][slots[0]]
            cameras[camera, frame] = (
                Pose(position_m=row[:3], quaternion_xyzw=row[3:]),
                sensor.intrinsics,
            )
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
    for j, i in enumerate(indexes):
        pose = Pose(position_m=camera_poses[i, :3], quaternion_xyzw=camera_poses[i, 3:])
        source = frame(bundle, camera.name, int(sample_ids[i]))
        r, g, b = source.astype(np.int16).transpose(2, 0, 1)
        segmented = np.uint8((r - b > 17) & (g - b > 4) & (r > 78)) * 255
        wood = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        spans = cv2.HoughLinesP(
            cv2.Canny(wood, 40, 100), 1, np.pi / 180, 36, minLineLength=68, maxLineGap=13
        )
        if spans is None:
            continue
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
            fits = []
            for line in spans[:, 0]:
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
            if fits:
                _, actual = min(fits, key=lambda x: x[0])
                samples.append(
                    (j in held_slots, int(sample_ids[i]), pose.position_m, link, pair, actual)
                )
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
