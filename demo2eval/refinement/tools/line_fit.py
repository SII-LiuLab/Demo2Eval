import hashlib
from pathlib import Path

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.adapters.datasets import frame, read_episode
from demo2eval.adapters.robots.description import geometry_models
from demo2eval.domain.contracts import Contract, Finite, Vec3, read_contract
from demo2eval.reconstruction.calibration import RecordedRig, line_reprojection_error, project
from demo2eval.refinement.tools.station import rectified
from demo2eval.runtime.provenance import digest


class LineSample(Contract):
    camera: str
    frame: int = Field(ge=0)
    pixels_xy: tuple[tuple[Finite, Finite], tuple[Finite, Finite]]
    held: bool = False


class BodyLine(Contract):
    name: str
    endpoints_local_m: tuple[Vec3, Vec3]
    attachment_axis_local: Vec3 | None = None
    samples: tuple[LineSample, ...] = Field(min_length=2, max_length=20)


class LineEvidence(Contract):
    episode: str
    instance: str
    features: tuple[BodyLine, ...] = Field(min_length=1, max_length=12)


def fit_body_lines(
    scene, case, source: Path, directory: Path, models_root: Path | None, *, frozen=None
):
    evidence = read_contract(source, LineEvidence)
    if evidence.episode != scene.case:
        raise ValueError("line evidence describes a different recording")
    body = next(i for i in scene.instances if i.name == evidence.instance)
    bundle = read_episode(case.recording, bindings=case.bindings)
    sensors = {s.name: s for s in scene.sensors}
    models = geometry_models(scene, case.robot_asset, models_root, directory / "geometry")
    rig = RecordedRig(scene, bundle, models)
    xyz = np.asarray(body.pose.position_m)
    rotation = Rotation.from_quat(body.pose.quaternion_xyzw)
    fits = {}
    for feature in evidence.features:
        start, end = xyz + rotation.apply(feature.endpoints_local_m)
        length = float(np.linalg.norm(end - start))
        if length == 0:
            raise ValueError("line needs a nonzero metric length prior")
        camera_rows, normals, centres, keys = [], [], [], set()
        for sample in feature.samples:
            key = sample.camera, sample.frame
            if key in keys:
                raise ValueError("a line sample cannot be used for fit and validation")
            keys.add(key)
            sensor = sensors[sample.camera]
            intrinsics = sensor.intrinsics
            if intrinsics is None:
                raise ValueError("body lines need calibrated cameras")
            rgb = frame(bundle, *key)
            pixels = np.asarray(sample.pixels_xy)
            if not ((pixels >= 0) & (pixels < np.asarray(rgb.shape[:2][::-1]))).all():
                raise ValueError("line pixels lie outside their original image")
            pixels, k = rectified(sensor, pixels)
            rays = np.linalg.solve(k, np.c_[pixels, np.ones(2)].T).T
            normal = np.cross(*rays)
            size = np.linalg.norm(normal)
            if size <= np.finfo(float).eps:
                raise ValueError("line sample must span distinct pixels")
            pose = rig.camera(*key)
            if not sample.held:
                normals.append(Rotation.from_quat(pose.quaternion_xyzw).apply(normal / size))
                centres.append(pose.position_m)
            camera_rows.append((sample, pixels, pose, intrinsics, hashlib.sha256(rgb).hexdigest()))
        if len(normals) < 2:
            raise ValueError("direction needs two independent fitting image planes")
        _, values, axes = np.linalg.svd(normals, full_matrices=True)
        if values[1] <= np.finfo(float).eps * values[0]:
            raise ValueError("direction is unobservable in the supplied planes")
        direction = axes[-1]
        if direction @ (end - start) < 0:
            direction = -direction
        alternative = [start, start + length * direction]
        options = [("baseline", [start, end]), ("fit", alternative)]
        offset = None
        if feature.attachment_axis_local is not None:
            axis = rotation.apply(feature.attachment_axis_local)
            length_axis = np.linalg.norm(axis)
            if length_axis == 0:
                raise ValueError("attachment axis cannot have zero length")
            axis /= length_axis
            leverage = np.asarray(normals) @ axis
            if leverage @ leverage > np.finfo(float).eps:
                miss = np.einsum("ij,ij->i", normals, start - np.asarray(centres))
                offset = float(-(leverage @ miss) / (leverage @ leverage))
                options.append(("along_attachment", np.asarray(alternative) + offset * axis))
        if candidate := (frozen or {}).get(feature.name):
            options.append(("candidate", xyz + rotation.apply(candidate)))
        checks = []
        for sample, pixels, pose, k, sha256 in camera_rows:
            record = {
                "camera": sample.camera,
                "frame": sample.frame,
                "held": sample.held,
                "decoded_rgb_sha256": sha256,
            }
            for tag, endpoints in options:
                projected, visible = project(np.asarray(endpoints), pose, k)
                if visible.all() and np.linalg.norm(projected[1] - projected[0]) > 1e-9:
                    delta = projected[1] - projected[0]
                    line = pixels[1] - pixels[0]
                    angle = np.degrees(
                        np.arctan2(delta[0] * line[1] - delta[1] * line[0], delta @ line)
                    )
                    record[tag] = {
                        "line_mean_px": float(
                            line_reprojection_error(endpoints, pixels, pose, k).mean()
                        ),
                        "direction_error_deg": float(abs((angle + 90) % 180 - 90)),
                    }
                else:
                    record[tag] = {"visibility": "unavailable"}
            checks.append(record)
        fits[feature.name] = {
            "baseline_elevation_deg": float(np.degrees(np.arcsin((end[2] - start[2]) / length))),
            "fit_elevation_deg": float(np.degrees(np.arcsin(direction[2]))),
            "endpoints_local_m": rotation.inv().apply(np.asarray(alternative) - xyz).tolist(),
            "fit_plane_observability": float(values[1]),
            "conditional_attachment_shift_m": offset,
            "reprojections": checks,
        }
    return {
        "scope": "Fixed-root and length prior. Source CAD/FK camera poses. Direction alone does "
        "not establish the attachment height, radius, part location or scoring geometry.",
        "source_sha256": digest(source),
        "features": fits,
    }
