"""Pose-first Atlas preparation and the admission gate for one refined reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from demo2eval.adapters import atlas
from demo2eval.rendering.gaussian.registration import Sim3
from demo2eval.runtime.provenance import digest

RUB_TO_RDF = np.diag([1.0, -1.0, -1.0])


def prepare_pose(packet: Path, path: Path, *, exclude: tuple[str, ...] = ()) -> dict:
    plan = atlas.packet_plan(packet, refine=True)
    allowed = {
        frame["imageAsset"]["assetId"]
        for frame in atlas.load(packet)["request_templates"]["images2PosedRGBD"]["frames"]
    }
    available = {v["key"] for v in plan["views"] if f":{v['key']}:rgb" in allowed}
    if not set(exclude) <= available:
        raise ValueError("excluded frame is not in the audited RGB-only inventory")
    selected = [v for v in plan["views"] if v["key"] in available and v["key"] not in exclude]
    if len(selected) < 3 or sum(v["role"] == "exterior" for v in selected) != 2:
        raise ValueError(
            "the pose-first comparison requires its two fixed anchors and one translated check view"
        )
    body = {
        "frames": [{"imageAsset": {"assetId": f":{v['key']}:rgb"}} for v in selected],
        "targetResolution": [selected[0]["camera"]["intrinsics"][a] for a in ("width", "height")],
        "canonicalizeToFirstFrame": False,
        "refinePoses": True,
    }
    assets = plan["assets"]
    return atlas.freeze(
        path,
        plan
        | {
            "version": "demo2eval-atlas-pose-1",
            "request": body,
            "views": selected,
            "reference_depths": {v["depth_slot"]: assets[v["depth_slot"]] for v in selected},
            "assets": {f":{v['key']}:rgb": assets[f":{v['key']}:rgb"] for v in selected},
            "excluded_views": sorted(exclude),
        },
    )


def _camera(camera: dict, grid: tuple[int, int]):
    k, e = camera["intrinsics"], camera["extrinsics"]
    values = np.asarray([k[x] for x in ("fx", "fy", "cx", "cy")])
    position, quaternion = np.asarray(e["position"]), np.asarray(e["quaternion"])
    axes = e["coordinateSystem"]
    if (
        (k["width"], k["height"]) != grid
        or not np.isfinite(values).all()
        or min(values[:2]) <= 0
        or position.shape != (3,)
        or not np.isfinite(position).all()
        or quaternion.shape != (4,)
        or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-6)
        or axes not in ("rdf", "rub")
    ):
        raise ValueError("Atlas pose output has invalid camera or grid")
    r = Rotation.from_quat(quaternion).as_matrix()
    return position, r @ RUB_TO_RDF if axes == "rub" else r, values


def _asset_id(record):
    return atlas._id(record["assetId"], "asset ID")


def materialize_pose(client, plan, state, response, state_path: Path):
    received = response["frames"]
    grid = tuple(plan["request"]["targetResolution"])
    if len(received) != len(plan["views"]):
        raise ValueError("Atlas did not return one frame per ordered image")
    directory = state_path.with_suffix("").with_name(state_path.stem + "-assets")
    directory.mkdir(exist_ok=True)

    def fetch(record, path):
        identity = _asset_id(record)
        atlas._retry_transfer(lambda: client.fetch(identity, path))
        return {"assetId": identity, "file": str(path.resolve()), "sha256": digest(path)}

    frames = []
    input_ids = {receipt["assetId"] for receipt in state["assets"].values()}
    for index, (view, result) in enumerate(zip(plan["views"], received, strict=True)):
        slot = f":{view['key']}:rgb"
        image_id = _asset_id(result["imageAsset"])
        input_image = plan["assets"][slot]
        source_id = state["assets"][slot]["assetId"]
        if image_id in input_ids and image_id != source_id:
            raise ValueError("Atlas returned original image assets out of the submitted order")
        if image_id == source_id:
            image = {k: input_image[k] for k in ("file", "sha256")} | {"assetId": image_id}
        else:
            image = fetch(result["imageAsset"], directory / f"{index:03d}-rgb")
        depth = {
            "depthAsset": fetch(result["depth"]["depthAsset"], directory / f"{index:03d}-depth.exr")
        }
        confidence = result["depth"].get("confidenceAsset")
        if confidence:
            depth["confidenceAsset"] = {"assetId": _asset_id(confidence)}
        _camera(result["camera"], grid)
        frames.append({"imageAsset": image, "camera": result["camera"], "depth": depth})
    return {"frames": frames, "poseRefinementAccepted": response.get("poseRefinementAccepted")}


def rebuild_request(result):
    frames = []
    for frame in result["frames"]:
        atlas.checked(frame["imageAsset"])
        atlas.checked(frame["depth"]["depthAsset"])
        depth = {"depthAsset": {"assetId": _asset_id(frame["depth"]["depthAsset"])}}
        frames.append(
            {
                "imageAsset": {"assetId": _asset_id(frame["imageAsset"])},
                "camera": frame["camera"],
                "depth": depth,
            }
        )
    return {"posedFrames": frames, "refine": True}


def _gauge(views, cameras):
    references = [np.asarray(v["camera_to_world_cv"]) for v in views]
    fixed = [i for i, v in enumerate(views) if v["role"] == "exterior"]
    if len(fixed) != 2 or len(views) < 3:
        raise ValueError("both fixed references and a translated check view are required")
    align = (
        Rotation.from_matrix([references[i][:3, :3] @ cameras[i][1].T for i in fixed])
        .mean()
        .as_matrix()
    )
    model = np.stack([cameras[i][0] for i in fixed])
    native = np.stack([references[i][:3, 3] for i in fixed])
    relative = align @ (model[1] - model[0])
    baseline = np.linalg.norm(native[1] - native[0])
    if relative @ relative < 1e-10 or baseline <= 0.01:
        raise ValueError("Atlas returned a collapsed relative camera baseline")
    scale = ((native[1] - native[0]) @ relative) / (relative @ relative)
    similarity = Sim3(scale, align, native.mean(axis=0) - scale * (align @ model.mean(axis=0)))
    checks = []
    for i, (v, ref, cam) in enumerate(zip(views, references, cameras, strict=True)):
        center_error = np.linalg.norm(similarity.points(cam[0]) - ref[:3, 3])
        angle_error = Rotation.from_matrix(ref[:3, :3].T @ align @ cam[1]).magnitude()
        checks.append(
            {
                "key": v["key"],
                "used_for_gauge": i in fixed,
                "center_error_m": float(center_error),
                "orientation_error_degrees": float(np.degrees(angle_error)),
            }
        )
    tolerance = max(0.035, 0.08 * baseline)
    for x in checks:
        if x["center_error_m"] > tolerance or x["orientation_error_degrees"] > 6:
            raise ValueError(
                f"returned rig disagrees with {x['key']} after metric alignment "
                f"({x['center_error_m']:.3f} m, {x['orientation_error_degrees']:.1f} degrees)"
            )
    return similarity, checks, float(tolerance)


def _check_depth(view, source, depth, camera, gauge):
    yy, xx = np.mgrid[2 : source.shape[0] : 6, 2 : source.shape[1] : 6]
    zz = source[yy, xx]
    valid = np.isfinite(zz) & (zz > 0)
    yy, xx, zz = yy[valid], xx[valid], zz[valid]
    if not len(zz):
        return {"key": view["key"], "coverage": None, "median_relative_depth_error": None}
    k = view["camera"]["intrinsics"]
    original = np.asarray(view["camera_to_world_cv"])
    xyz = np.column_stack(((xx - k["cx"]) * zz / k["fx"], (yy - k["cy"]) * zz / k["fy"], zz))
    world = xyz @ original[:3, :3].T + original[:3, 3]
    estimated_world = ((world - gauge.translation) @ gauge.rotation) / gauge.scale
    t, rot, intrinsics = camera
    xyz = (estimated_world - t) @ rot
    xyz = xyz[xyz[:, 2] > 0]
    z = xyz[:, 2]
    u, v = np.rint(xyz[:, :2] / z[:, None] * intrinsics[:2] + intrinsics[2:]).astype(int).T
    visible = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    pred = depth[v[visible], u[visible]]
    both = np.isfinite(pred) & (pred > 0)
    overlap = float(both.sum() / len(zz))
    error = float(np.median(np.abs(pred[both] / z[visible][both] - 1))) if both.any() else None
    return {"key": view["key"], "coverage": overlap, "median_relative_depth_error": error}


def _verify_rasters(original, observed, grid):
    with (
        Image.open(atlas.checked(original)) as first,
        Image.open(atlas.checked(observed)) as second,
    ):
        if first.size != grid or second.size != grid:
            raise ValueError("returned RGB framing does not match the frozen input grid")
        a = np.array(first.convert("RGB"), dtype=np.float32)
        b = np.array(second.convert("RGB"), dtype=np.float32)
    if np.abs(a - b).mean() > 0.04 * 255:
        raise ValueError("Atlas returned a different RGB frame or changed its framing")


def prepare_refined(pose_path: Path, state_path: Path, output: Path) -> dict:
    pose_path, state_path = pose_path.resolve(), state_path.resolve()
    plan = atlas.load(pose_path)
    state = atlas.load(state_path)
    if (
        plan["version"] not in {atlas.POSE_VERSION, "arise-atlas-pose-1"}
        or state["plan_sha256"] != digest(pose_path)
    ):
        raise ValueError("pose result does not belong to this exact frozen input plan")
    if not state.get("operation_id") or state.get("failed"):
        raise ValueError("formal reconstruction needs a successful pose operation")
    result = state["result"]
    if len(result["frames"]) != len(plan["views"]):
        raise ValueError("pose response frame count and ordering contract differ")
    grid = tuple(plan["request"]["targetResolution"])
    cameras = [_camera(frame["camera"], grid) for frame in result["frames"]]
    gauge, checks, center_limit = _gauge(plan["views"], cameras)
    depths = []
    for view, camera, frame in zip(plan["views"], cameras, result["frames"], strict=True):
        _verify_rasters(plan["assets"][f":{view['key']}:rgb"], frame["imageAsset"], grid)
        estimate = atlas._depth(atlas.checked(frame["depth"]["depthAsset"]))
        valid = np.isfinite(estimate)
        if estimate.shape != grid[::-1] or not valid.any() or np.any(estimate[valid] <= 0):
            raise ValueError("pose output depth does not match the returned camera")
        source = atlas._depth(atlas.checked(plan["reference_depths"][view["depth_slot"]]))
        depths.append(_check_depth(view, source, estimate, camera, gauge) | {"role": view["role"]})
    rebuilt = plan | {
        "version": "demo2eval-atlas-operation-1",
        "assets": {},
        "request": rebuild_request(result),
        "posed_receipt": {"file": str(state_path), "sha256": digest(state_path)},
        "atlas_to_world": {
            "scale": gauge.scale,
            "rotation": gauge.rotation.tolist(),
            "translation": gauge.translation.tolist(),
        },
        "pose_check": {
            "operation_id": state["operation_id"],
            "pose_refinement_accepted": result.get("poseRefinementAccepted"),
            "camera_checks": checks,
            "depth_checks": depths,
            "max_camera_center_delta_m": center_limit,
            "scope": "Metric validation preserves Atlas's paired image, camera and depth frames.",
        },
    }
    return atlas.freeze(output, rebuilt)
