"""Source-preserving plate completion and explicit shared-world representation repairs."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field

from arise.domain.contracts import Contract, Finite, Pose, SceneSpec, read_contract
from arise.runtime.provenance import digest


class Select(Contract):
    operation: Literal["select"]
    source: Path
    masks: Path | None = None
    count: int = Field(default=6, ge=2, le=16)


class Plate(Contract):
    operation: Literal["prepare"]
    source: Path
    remove_mask: Path
    context: tuple[Path, ...] = Field(default=(), max_length=3)
    padding_px: int = Field(default=0, ge=0, le=128)
    source_identity: str = Field(min_length=8)
    world_frame: str = Field(min_length=1)
    intrinsics: tuple[Finite, Finite, Finite, Finite] | None = None


class Compose(Contract):
    operation: Literal["compose"]
    source: Path
    completion: Path
    receipt: Path


class Partition(Contract):
    operation: Literal["partition"]
    source: Path
    world_frame: str
    workspaces: tuple[dict, ...] = Field(min_length=1)
    sigma: float = Field(default=3, gt=0, allow_inf_nan=False)
    projection: dict | None = None


class Coverage(Contract):
    operation: Literal["coverage"]
    source: Path
    scene: Path
    surface: str
    cameras: tuple[str, ...] = Field(min_length=1)


MODELS = {
    m.model_fields["operation"].annotation.__args__[0]: m
    for m in (Select, Plate, Compose, Partition, Coverage)
}


def select(spec, output):
    with np.load(spec.source, allow_pickle=False) as z:
        names = z["names"].astype(str)
        images = z["images"]
        times = z["time_s"] if "time_s" in z else np.arange(len(names))
        poses = z["camera_to_world"].copy() if "camera_to_world" in z else None
    if (
        images.dtype != np.uint8
        or images.ndim != 4
        or images.shape[-1] != 3
        or names.shape != (len(images),)
        or len(set(names)) != len(names)
    ):
        raise ValueError("selection needs unique source identities and aligned uint8 NHW3 frames")
    remove = np.zeros(images.shape[:3], bool)
    if spec.masks:
        with np.load(spec.masks, allow_pickle=False) as z:
            if not np.array_equal(z["names"].astype(str), names):
                raise ValueError("foreground masks changed source identities")
            remove = z["remove"].astype(bool)
        if remove.shape != images.shape[:3]:
            raise ValueError("foreground masks do not match native pixels")
    gray = images.astype(float).mean(-1)
    dy, dx = np.gradient(gray, axis=(1, 2))
    clear = ((dx * dx + dy * dy) * (~remove)).mean((1, 2))
    visible = (~remove).mean((1, 2))
    quality = visible * np.log1p(clear)
    quality /= max(quality.max(), 1e-12)
    cameras = np.array([n.split("/")[-2] for n in names])
    selected = []
    if spec.count < len(set(cameras)):
        raise ValueError("selection budget must retain each declared camera")
    for c in dict.fromkeys(cameras):
        ids = np.flatnonzero(cameras == c)
        selected.append(int(ids[np.argmax(quality[ids])]))
    features = ((times - times.min()) / max(float(np.ptp(times)), 1e-12))[:, None]
    if poses is not None:
        if poses.shape != (len(names), 4, 4) or not np.isfinite(poses).all():
            raise ValueError("invalid shared-world camera poses")
        features = np.c_[features, poses[:, :3, 3], poses[:, :3, :3].reshape(len(names), 9)]
    while len(selected) < min(spec.count, len(names)):
        distance = np.linalg.norm(features[:, None] - features[selected][None], axis=-1).min(1)
        score = 0.35 * quality + 0.65 * distance / max(distance.max(), 1e-12)
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    np.savez_compressed(
        output / "selected.npz",
        names=names[selected],
        images=images[selected],
        time_s=times[selected],
        remove=remove[selected],
        **({"camera_to_world": poses[selected]} if poses is not None else {}),
    )
    return {
        "selected": [
            {
                "id": names[i],
                "time_s": float(times[i]),
                "sharpness": float(clear[i]),
                "static_fraction": float(visible[i]),
            }
            for i in selected
        ],
        "scope": "frame recommendations by clarity, foreground visibility and temporal/pose "
        "diversity; agent reviews selection; no geometry coverage certification",
    }


def prepare(spec, output):
    rgb = np.asarray(Image.open(spec.source).convert("RGB"))
    remove = np.asarray(Image.open(spec.remove_mask).convert("L")) > 127
    if remove.shape != rgb.shape[:2]:
        raise ValueError("removal mask must match the source image")
    h, w = remove.shape
    p = spec.padding_px
    if spec.intrinsics is not None and min(spec.intrinsics[:2]) <= 0:
        raise ValueError("plate intrinsics need positive focal lengths")
    if p > min(h, w) * 0.2:
        raise ValueError("outpaint is limited to 20 percent per image edge")
    canvas = np.full((h + 2 * p, w + 2 * p, 3), 255, np.uint8)
    canvas[p : p + h, p : p + w] = rgb
    prior = np.ones(canvas.shape[:2], bool)
    prior[p : p + h, p : p + w] = remove
    canvas[prior] = (255, 0, 255)
    Image.fromarray(canvas).save(output / "edit.png")
    Image.fromarray(prior.astype(np.uint8) * 255).save(output / "prior.png")
    from arise.adapters.models.provider import ProviderRequest
    from arise.domain.contracts import write_contract

    prompt = (
        "Complete only the magenta holes and outer border in image 1 with a coherent static "
        "background. Robots, grippers and task objects have been removed. Continue supported "
        "surfaces and materials; no new objects, foreground residues or baked moving shadows. "
        "Context images depict the SAME metric scene; do not independently redesign any view. "
        "Preserve perspective, original visible pixels and camera framing. Output exactly "
        f"{w + 2 * p}x{h + 2 * p}; no crop or collage. Hidden/outpaint content is a prior, "
        "not recovered observation."
    )
    request = ProviderRequest(
        kind="image",
        prompt=prompt,
        images=(output / "edit.png", *spec.context),
        basis=spec.source_identity + "; static background completion in " + spec.world_frame,
    )
    write_contract(output / "generation.yaml", request)
    return {
        "world_frame": spec.world_frame,
        "source_identity": spec.source_identity,
        "source": str(spec.source),
        "remove_mask": str(spec.remove_mask),
        "padding_px": p,
        "shape": [h + 2 * p, w + 2 * p],
        "source_files": {str(x): digest(x) for x in (spec.source, spec.remove_mask, *spec.context)},
        "prior": str(output / "prior.png"),
        "request": str(output / "generation.yaml"),
        "request_sha256": digest(output / "generation.yaml"),
        "pixel_transform": [[1, 0, p], [0, 1, p]],
        "source_resolution": [w, h],
        "source_intrinsics": list(spec.intrinsics) if spec.intrinsics is not None else None,
        "intrinsics": [
            spec.intrinsics[0],
            spec.intrinsics[1],
            spec.intrinsics[2] + p,
            spec.intrinsics[3] + p,
        ]
        if spec.intrinsics is not None
        else None,
        "camera_scope": "padding translation only; upstream crops/resizes must already "
        "be reflected in supplied intrinsics. Missing calibration stays unknown.",
        "scope": "one anchor plate; register/bake into shared geometry before using in other "
        "views; prior map separate from collisions",
    }


def compose(host, spec, output):
    plan = json.loads(spec.source.read_text())
    receipt = json.loads(spec.receipt.read_text())
    if any(digest(Path(p)) != h for p, h in plan["source_files"].items()):
        raise ValueError("plate source changed after preparation")
    if receipt.get("request_sha256") != plan["request_sha256"] or receipt.get(
        "asset_sha256"
    ) != digest(spec.completion):
        raise ValueError(
            "completion receipt differs from the submitted plate request or generated image"
        )
    from arise.runtime.store import Store

    with Store(host.runner.root / "ledger.sqlite") as store:
        verified = any(
            (r := json.loads(row[0])).get("outputs", {}).get(str(spec.receipt))
            == digest(spec.receipt)
            and r["outputs"].get(str(spec.completion)) == digest(spec.completion)
            for row in store.db.execute("SELECT result FROM runs WHERE state='completed'")
        )
    if not verified:
        raise ValueError("completion needs a completed owned provider job receipt")
    h, w = plan["shape"]
    generated = Image.open(spec.completion).convert("RGB")
    original_size = generated.size
    generated = np.asarray(generated.resize((w, h), Image.Resampling.LANCZOS)).copy()
    source = np.asarray(Image.open(plan["source"]).convert("RGB"))
    remove = np.asarray(Image.open(plan["remove_mask"]).convert("L")) > 127
    p = plan["padding_px"]
    observed = np.zeros((h, w), bool)
    observed[p : p + len(source), p : p + source.shape[1]] = ~remove
    value = generated[p : p + len(source), p : p + source.shape[1]]
    value[~remove] = source[~remove]
    Image.fromarray(generated).save(output / "completed.png")
    Image.fromarray((~observed).astype(np.uint8) * 255).save(output / "prior.png")
    return {
        **plan,
        "completed": str(output / "completed.png"),
        "prior": str(output / "prior.png"),
        "completion_sha256": digest(spec.completion),
        "receipt_sha256": digest(spec.receipt),
        "generation_raster_resize": [list(original_size), [w, h]],
        "observed_pixels_preserved": bool(np.array_equal(value[~remove], source[~remove])),
        "observed_max_absolute_error": int(
            np.abs(value[~remove].astype(int) - source[~remove]).max()
        )
        if (~remove).any()
        else None,
        "generated_fraction": float((~observed).mean()),
        "generated_quality": "unmeasured hidden content; do not include as observed-image accuracy",
    }


def partition(spec, output):
    from arise.rendering.gaussian.field import GaussianCloud
    from arise.rendering.gaussian.partition import Workspace, partition_cloud, project_to_plane

    cloud = GaussianCloud.load(spec.source, expected_frame=spec.world_frame)
    count = len(cloud.means_m)
    projected = 0
    if spec.projection:
        p = spec.projection
        indices = np.asarray(p["indices"], int)
        if len(set(indices)) != len(indices) or np.any((indices < 0) | (indices >= count)):
            raise ValueError("invalid surface-prior row selection")
        selected = np.zeros(count, bool)
        selected[indices] = True
        projected = len(indices)
        cloud = project_to_plane(
            cloud, selected, p["point_m"], p["normal"], normal_std_m=p["normal_std_m"]
        )
    spaces = [
        Workspace(
            spec.world_frame,
            tuple(w["lower_m"]),
            tuple(w["upper_m"]),
            Pose.model_validate(w.get("pose", {})),
        )
        for w in spec.workspaces
    ]
    retained, keep = partition_cloud(cloud, spaces, sigma=spec.sigma)
    retained.save(output / "field.npz")
    np.savez_compressed(output / "partition.npz", keep=keep)
    return {
        "source_sha256": digest(spec.source),
        "input_rows": count,
        "retained_rows": int(keep.sum()),
        "removed_rows": int((~keep).sum()),
        "projected_rows": projected,
        "field": str(output / "field.npz"),
        "covariance_support_sigma": spec.sigma,
        "scope": "explicit covariance-support exclusion and selected plane prior; collision "
        "geometry unchanged; distant unselected rows retained exactly",
    }


def coverage(spec, output):
    from arise.reconstruction.handeye import matrix

    scene = read_contract(spec.scene, SceneSpec)
    instance = next(i for i in scene.instances if i.name == spec.surface)
    asset = next(a for a in scene.assets if a.name == instance.asset)
    if asset.dynamic or asset.shape != "box":
        raise ValueError("surface coverage currently needs one declared static box top plane")
    transform = matrix(instance.pose)
    inverse = np.linalg.inv(transform)
    rows = []
    with np.load(spec.source, allow_pickle=False) as z:
        if str(z["world_frame"]) != scene.world_frame:
            raise ValueError("query poses and surface need the same declared metric frame")
        names = z["names"].astype(str)
        poses = z["camera_to_world"]
        ks = z["intrinsics"]
        sizes = z["resolution"]
    if set(n.split("/")[-2] for n in names) != set(spec.cameras):
        raise ValueError("coverage must include each declared top/wrist camera")
    if (
        poses.shape != (len(names), 4, 4)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3, :], (0, 0, 0, 1))
        or not np.allclose(
            poses[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-6
        )
        or not np.isfinite(ks).all()
        or (ks[:, :2] <= 0).any()
        or (sizes <= 0).any()
    ):
        raise ValueError("invalid metric query poses")
    for n, pose, k, size in zip(names, poses, ks, sizes, strict=True):
        w, h = size
        xx, yy = np.meshgrid(np.linspace(0.5, w - 0.5, 24), np.linspace(0.5, h - 0.5, 18))
        rays = np.stack(((xx - k[2]) / k[0], (yy - k[3]) / k[1], np.ones_like(xx)), -1).reshape(
            -1, 3
        )
        direction = rays @ pose[:3, :3].T @ inverse[:3, :3].T
        origin = (inverse @ np.r_[pose[:3, 3], 1])[:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (asset.dimensions_m[2] / 2 - origin[2]) / direction[:, 2]
            points = origin + distance[:, None] * direction
        seen = (
            np.isfinite(points).all(1)
            & (distance > 0)
            & (abs(points[:, 0]) <= asset.dimensions_m[0] / 2)
            & (abs(points[:, 1]) <= asset.dimensions_m[1] / 2)
        )
        rows.append(
            {
                "id": n,
                "surface_fraction": float(seen.mean()),
                "unbacked_frustum_fraction": float(1 - seen.mean()),
            }
        )
    return {
        "world_frame": scene.world_frame,
        "queries": rows,
        "cameras": list(spec.cameras),
        "scope": "sampled declared moving-camera frusta against one common plane; unbacked "
        "room/background remains unknown; no camera-specific scene or full-room coverage claim",
    }


def execute(host, request, workspace, output):
    data = json.loads(request.read_text())
    spec = MODELS[data["operation"]].model_validate(data)
    for path in (
        request,
        *(v for v in vars(spec).values() if isinstance(v, Path)),
        *getattr(spec, "context", ()),
    ):
        if not path.is_file() or not path.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("background refinement consumes owned fitting files only")
    output.mkdir(parents=True, exist_ok=False)
    if spec.operation == "compose":
        result = compose(host, spec, output)
    else:
        result = globals()[spec.operation if spec.operation != "select" else "select"](spec, output)
    result.update(state="completed", operation=spec.operation)
    (output / "report.json").write_text(json.dumps(result, indent=2))
    return result
