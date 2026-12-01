"""Prepare local Gaussian fields and collect camera diagnostics in one metric frame."""

import json
from contextlib import closing, nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pydantic import Field
from scipy.spatial.transform import Rotation, Slerp

from demo2eval.adapters.models.flashworld import SOURCE_COMMIT, decode_scene, query_cameras
from demo2eval.domain.contracts import Contract, Pose, SceneSpec
from demo2eval.rendering.gaussian.field import GaussianCloud
from demo2eval.rendering.gaussian.partition import partition_cloud, workspace_from_scene
from demo2eval.rendering.gaussian.raster_sensor import RasterSensor, read_recipe
from demo2eval.runtime.config import REFERENCE_SOURCES, resolve_document
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest


class Camera(Contract):
    pose: Pose
    intrinsics: tuple[float, float, float, float]
    size: tuple[int, int]

    def calibrated(self):
        fx, fy, cx, cy = self.intrinsics
        camera = np.eye(4)
        camera[:3, :3] = Rotation.from_quat(self.pose.quaternion_xyzw).as_matrix()
        camera[:3, 3] = self.pose.position_m
        if not np.isfinite(self.intrinsics).all() or min(fx, fy) <= 0 or min(self.size) <= 0:
            raise ValueError("camera requires finite pinhole intrinsics and positive size")
        return np.linalg.inv(camera), np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1)))


class AuditView(Camera):
    key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    rgb: Path
    depth_npy: Path | None = None
    source_observation: str = Field(min_length=1)


class BackgroundPacket(Contract):
    episode: str
    world_frame: str
    conditioning_rgb: Path | None = None
    # First pose belongs to conditioning_rgb. Later poses set the query baseline in metres.
    trajectory: tuple[Camera, ...] = Field(default=(), max_length=8)
    audit_views: tuple[AuditView, ...] = Field(default=(), max_length=8)
    fit_views: tuple[AuditView, ...] = Field(default=(), max_length=8)
    depth_basis: str | None = Field(default=None, min_length=1)
    conditioning_basis: str | None = Field(default=None, min_length=1)
    background_classes: tuple[str, ...] = Field(min_length=1)
    exclude_instances: tuple[str, ...] = ()
    prompt: str | None = Field(default=None, min_length=1, max_length=600)
    seed: int = Field(default=123, ge=0, lt=2**32)


class FlashWorldProfile(Contract):
    executable: Path
    source: Path
    checkpoint: Path
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hf_home: Path
    wan_revision: str = Field(
        default=REFERENCE_SOURCES["wan"]["revision"], pattern=r"^[0-9a-f]{40}$"
    )
    cuda_toolkit: Path
    renderer_cache: Path
    libraries: tuple[Path, ...] = ()
    worker: Path | None = None
    timeout_s: float = Field(default=900, ge=30, le=3600)
    memory_gib: float = Field(default=48, gt=0)
    gpu_memory_gib: float = Field(default=28, gt=0)
    offload_vae: bool = False


def read_profile(path: Path) -> FlashWorldProfile:
    data, _ = resolve_document(path)
    profile = FlashWorldProfile.model_validate(data)
    files = (
        profile.executable,
        profile.source / "app.py",
        profile.checkpoint,
        *((profile.worker,) if profile.worker else ()),
    )
    directories = (profile.hf_home, profile.cuda_toolkit, *profile.libraries)
    if not all(p.is_absolute() and p.is_file() for p in files):
        raise ValueError("FlashWorld needs absolute existing Python, source, checkpoint and worker")
    if not all(p.is_absolute() and p.is_dir() for p in directories):
        raise ValueError("FlashWorld needs an existing local HF cache, toolkit and libraries")
    if not profile.renderer_cache.is_absolute():
        raise ValueError("FlashWorld renderer cache must be an absolute writable local path")
    return profile


def _read_packet(path: Path) -> BackgroundPacket:
    data, _ = resolve_document(path)
    # Older local packets keep their byte identity for generation receipts.
    data.pop("min_depth_coverage", None)
    data.pop("max_median_relative_error", None)
    return BackgroundPacket.model_validate(data)


def packet_inputs(path: Path) -> tuple[Path, ...]:
    packet = _read_packet(path)
    views = (*packet.audit_views, *packet.fit_views)
    resources = (packet.conditioning_rgb, *(p for v in views for p in (v.rgb, v.depth_npy)))
    return tuple(dict.fromkeys((path.parent / p).resolve() for p in resources if p is not None))


def _packet(path: Path, scene: SceneSpec) -> BackgroundPacket:
    packet = _read_packet(path)
    if (packet.episode, packet.world_frame) != (scene.case, scene.world_frame):
        raise ValueError("background packet describes a different episode or world frame")
    all_views = (*packet.audit_views, *packet.fit_views)
    if len({v.key for v in all_views}) != len(all_views):
        raise ValueError("fitting and audit view keys must be unique")
    for view in all_views:
        view.calibrated()
    return packet


def _query(poses: tuple[Camera, ...]) -> np.ndarray:
    if len(poses) < 2:
        raise ValueError("FlashWorld needs at least two query poses in the scene frame")
    if poses[0].size != (704, 480):
        raise ValueError("FlashWorld conditioning camera must use the 704x480 image grid")
    w2c, matrices = zip(*(cam.calibrated() for cam in poses), strict=True)
    rows = query_cameras(np.asarray(w2c), np.asarray(matrices), np.asarray([c.size for c in poses]))
    time = np.linspace(0.0, 1.0, len(poses))
    sample = np.linspace(0.0, 1.0, 24)
    rotations = Rotation.from_quat(rows[:, :4], scalar_first=True)
    orientations = Slerp(time, rotations)(sample).as_quat(scalar_first=True)
    continuous = np.column_stack([np.interp(sample, time, c) for c in rows[:, 4:].T])
    query = np.column_stack((orientations, continuous)).astype(np.float32)
    if np.all(query[:, 4:7] == query[0, 4:7]):
        raise ValueError("FlashWorld query requires a nonzero metric camera baseline")
    return query


def _view_data(view: AuditView, path: Path):
    with Image.open(path.parent / view.rgb) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape[:2][::-1] != view.size:
        raise ValueError(f"{view.key}: camera and RGB grids differ")
    if view.depth_npy is None:
        return rgb, None, None
    depth = np.load(path.parent / view.depth_npy, allow_pickle=False)
    if depth.shape != rgb.shape[:2] or depth.dtype.kind != "f":
        raise ValueError(f"{view.key}: depth needs a floating point camera-sized grid")
    if np.isinf(depth).any() or np.any(depth <= 0):
        raise ValueError(f"{view.key}: depth must contain positive camera-Z metres or NaN")
    return rgb, depth, np.isfinite(depth)


def fuse_depth(scene: SceneSpec, packet_path: Path, output: Path) -> dict:
    """Seed static Gaussian radiance from metric depth that agrees in other cameras."""
    packet = _packet(packet_path, scene)
    if len(packet.fit_views) < 2:
        raise ValueError("depth fusion needs at least two fitting views with metric depth")
    if any(view.depth_npy is None for view in packet.fit_views):
        raise ValueError("every depth fitting view needs depth_npy")
    views = [(v, *v.calibrated(), *_view_data(v, packet_path)) for v in packet.fit_views]
    chunks, evidence = [], []
    for view, w2c, k, rgb, depth, valid in views:
        yy, xx = np.indices(depth.shape)
        y, x = np.where(valid & (yy % 2 == 0) & (xx % 2 == 0))
        z = depth[y, x]
        to_world = np.linalg.inv(w2c)
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(k).T
        points = (rays * z[:, None]) @ to_world[:3, :3].T + to_world[:3, 3]
        agree = np.zeros(len(points), bool)
        conflict = np.zeros_like(agree)
        for other, pose, intrinsics, _, target, mask in views:
            if (
                other is view
                or np.linalg.norm(np.subtract(other.pose.position_m, view.pose.position_m)) < 0.02
            ):
                continue
            q = points @ pose[:3, :3].T + pose[:3, 3]
            xy = (q @ intrinsics.T)[:, :2] / np.maximum(q[:, 2, None], 1e-4)
            width, height = other.size
            match = np.flatnonzero(
                (q[:, 2] > 0)
                & (xy[:, 0] >= 0)
                & (xy[:, 0] < width - 1)
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < height - 1)
            )
            u, v = np.rint(xy[match]).astype(int).T
            visible = mask[v, u]
            offset = target[v, u] - q[match, 2]
            tolerance = np.maximum(0.025, q[match, 2] * 0.05)
            agree[match] |= visible & (np.abs(offset) <= tolerance)
            # A point in front of another measured surface creates an occluding floater.
            conflict[match] |= visible & (offset > tolerance)
        keep = agree & ~conflict
        px = np.clip(1.3 * z[keep, None] / np.array([k[0, 0], k[1, 1]]), 0.001, 0.04)
        scales = np.column_stack((px, np.full(len(px), 0.004)))
        rotation = Rotation.from_matrix(to_world[:3, :3]).as_quat(scalar_first=True)
        chunks.append(
            (
                points[keep],
                rgb[y[keep], x[keep]] / 255,
                scales,
                np.broadcast_to(rotation, (len(scales), 4)),
            )
        )
        evidence.append(
            {"view": view.key, "candidates": len(z), "cross_view_supported": int(keep.sum())}
        )
    means, rgb, scales, rotation = (np.vstack(parts) for parts in zip(*chunks, strict=True))
    if len(means) < 64:
        raise ValueError("too few static depths agree across translated views")
    _, keep = np.unique(np.floor(means / 0.006).astype(np.int64), axis=0, return_index=True)
    if len(keep) > 300_000:
        keep = np.sort(np.random.default_rng(123).choice(keep, 300_000, replace=False))
    cloud = GaussianCloud(
        means[keep].astype(np.float32),
        rotation[keep].astype(np.float32),
        scales[keep].astype(np.float32),
        np.full(len(keep), 0.92, np.float32),
        rgb[keep].astype(np.float32),
        world_frame=scene.world_frame,
    )
    if packet.exclude_instances:
        workspace = workspace_from_scene(
            scene, packet.exclude_instances, margin_m=0.025, clearance_m=0.3
        )
        cloud, _ = partition_cloud(cloud, [workspace], sigma=2)
    cloud.save(output)
    return {
        "field": str(output),
        "field_sha256": digest(output),
        "points": len(cloud.means_m),
        "fit_views": evidence,
        "depth_basis": packet.depth_basis,
    }


def _audit_view(rendered: dict, rgb: np.ndarray, target, valid) -> tuple[np.ndarray, dict]:
    depth, alpha = rendered["depth_z_m"], rendered["alpha"]
    # Alpha defines support for the reported depth statistics.
    supported = (alpha >= 0.25) & np.isfinite(depth) & (depth > 0)
    color = np.clip(rendered["rgb"] / np.maximum(alpha[..., None], 1e-8), 0, 1)
    metrics = {
        "rendered_fraction": float(supported.mean()),
        "evidence_pixels": 0 if valid is None else int(valid.sum()),
        "coverage": None,
        "median_relative_error": None,
        "p90_relative_error": None,
        "overlap_psnr_db": None,
    }
    if metrics["evidence_pixels"]:
        overlap = valid & supported
        metrics["coverage"] = float(overlap.sum() / metrics["evidence_pixels"])
        if overlap.any():
            errors = np.abs(depth[overlap] - target[overlap]) / target[overlap]
            mean_error = np.mean((color[overlap] - rgb[overlap] / 255) ** 2)
            metrics.update(
                median_relative_error=float(np.median(errors)),
                p90_relative_error=float(np.quantile(errors, 0.9)),
                overlap_psnr_db=-10 * float(np.log10(max(1e-10, mean_error))),
            )
    return np.rint(color * 255).astype(np.uint8), metrics


def metric_audit(scene: SceneSpec, raster: Path, packet_path: Path, output: Path) -> dict:
    packet = _packet(packet_path, scene)
    recipe = read_recipe(raster)
    if recipe.world_frame != scene.world_frame:
        raise ValueError("audit raster and source use different metric worlds")
    raster_sha256, field_sha256 = digest(raster), digest(recipe.field)
    output.mkdir(parents=True, exist_ok=True)
    facts = []
    context = closing(RasterSensor(raster)) if packet.audit_views else nullcontext()
    with context as sensor:
        for view in packet.audit_views:
            rgb, target, valid = _view_data(view, packet_path)
            w2c, k = view.calibrated()
            rendered = sensor.render(w2c, k, view.size)
            preview, measurements = _audit_view(rendered, rgb, target, valid)
            Image.fromarray(np.hstack((rgb, preview))).save(output / f"{view.key}.jpg", quality=92)
            facts.append({"key": view.key, "source": view.source_observation, **measurements})
    if digest(raster) != raster_sha256 or digest(recipe.field) != field_sha256:
        raise ValueError("raster or field changed during its metric audit")
    report = {
        "status": "measured" if facts else "no_views",
        "views": facts,
        "depth_basis": packet.depth_basis,
        "episode": scene.case,
        "world_frame": scene.world_frame,
        "inputs": {str(p): digest(p) for p in packet_inputs(packet_path)},
        "packet_sha256": digest(packet_path),
        "raster_sha256": raster_sha256,
        "field_sha256": field_sha256,
        "scope": "Camera diagnostics. Adoption uses matched native replay and physical audits.",
    }
    atomic_json(output / "metric-audit.json", report)
    return report


def generate(
    scene: SceneSpec,
    packet_path: Path,
    profile_path: Path,
    output: Path,
    runner: Runner,
):
    packet = _packet(packet_path, scene)
    if not (packet.conditioning_rgb and packet.conditioning_basis and packet.prompt):
        raise ValueError("FlashWorld needs conditioning_rgb, conditioning_basis and prompt")
    profile = read_profile(profile_path)
    image = (packet_path.parent / packet.conditioning_rgb).resolve(strict=True)
    with Image.open(image) as plate:
        if plate.size != (704, 480):
            raise ValueError("conditioning RGB must be 704x480 with matching camera intrinsics")
    output.mkdir(parents=True, exist_ok=True)
    cameras = output / "query.npy"
    query = _query(packet.trajectory)
    if cameras.is_file():
        if not np.array_equal(np.load(cameras, allow_pickle=False), query):
            raise ValueError("resume the frozen query or use a new output directory")
    else:
        np.save(cameras, query, allow_pickle=False)
    raw = output / "raw-field.npz"
    generation = output / "generation.json"
    paths = (
        packet_path,
        profile_path,
        cameras,
        *packet_inputs(packet_path),
        *((profile.worker,) if profile.worker else ()),
    )
    worker = (
        (str(profile.worker),)
        if profile.worker
        else (
            "-m",
            "demo2eval.adapters.models.flashworld_worker",
        )
    )
    spec = JobSpec(
        capability="flashworld",
        version=SOURCE_COMMIT,
        argv=(
            str(profile.executable),
            *worker,
            "--profile",
            str(profile_path),
            "--image",
            str(image),
            "--cameras",
            str(cameras),
            "--output",
            str(output),
            "--prompt",
            packet.prompt,
            "--seed",
            str(packet.seed),
        ),
        inputs=paths,
        outputs=(raw, generation),
        gpu=True,
        timeout_s=profile.timeout_s,
        memory_gib=profile.memory_gib,
        gpu_memory_gib=profile.gpu_memory_gib,
        environment={"DEMO2EVAL_TOOL_LIBRARIES": ":".join(map(str, profile.libraries))},
    )
    receipt_path = output / "generation-job.json"
    post = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    if post and post["state"] == "completed":
        for key, resources in (("inputs", paths), ("outputs", (raw, generation))):
            if any(digest(path) != post[key].get(str(path)) for path in resources):
                raise ValueError(f"completed FlashWorld {key} changed; use a fresh directory")
    else:
        post = runner.run(spec)
        atomic_json(receipt_path, post)
    if post["state"] != "completed":
        raise RuntimeError(post.get("error") or "FlashWorld worker failed; see generation-job.json")
    provenance = json.loads(generation.read_text())
    if (
        provenance.get("source_commit") != SOURCE_COMMIT
        or provenance.get("checkpoint_sha256") != profile.checkpoint_sha256
        or provenance.get("condition_sha256") != digest(image)
        or provenance.get("query_sha256") != digest(cameras)
    ):
        raise ValueError("FlashWorld worker provenance differs from the pinned inputs")
    # The pinned 24×480×704 route produces 4,055,040 raw samples at most.
    raw_limit = 4_055_040
    with ZipFile(raw) as archive:
        if sum(item.file_size for item in archive.infolist()) > raw_limit * 59 * 4 + 4096:
            raise ValueError("FlashWorld raw result exceeds the decoded byte limit")
    with np.load(raw, allow_pickle=False) as data:
        attrs = data["scene_params"]
        if (
            attrs.dtype != np.float32
            or attrs.ndim != 2
            or not 0 < len(attrs) <= raw_limit
            or attrs.shape[1] not in (14, 23, 38, 59)
            or not np.isfinite(attrs[:, 3]).all()
        ):
            raise ValueError("FlashWorld result exceeds the declared particle limit")
        # Apply the author's export opacity threshold before transforming SH in CPU memory.
        visible = attrs[attrs[:, 3] >= 0.00025]
        raw_count = len(attrs)
        del attrs
        extent = float(data["T_norm"])
        native_extent = np.linalg.norm(query[:, 4:7] - query[0, 4:7], axis=1).max()
        if not np.isclose(extent, native_extent, atol=1e-4, rtol=1e-3):
            raise ValueError("FlashWorld normalization extent differs from the query trajectory")
        reference = np.eye(4)
        reference[:3, :3] = Rotation.from_quat(query[0, :4], scalar_first=True).as_matrix()
        reference[:3, 3] = query[0, 4:7]
        if not np.allclose(data["ref_w2c"], np.linalg.inv(reference), atol=1e-5, rtol=0):
            raise ValueError("FlashWorld returned a different first-camera reference")
        cloud = decode_scene(
            visible,
            ref_world_to_camera=data["ref_w2c"],
            trajectory_extent_m=extent,
            world_frame=scene.world_frame,
        )
    if packet.exclude_instances:
        volume = workspace_from_scene(
            scene,
            packet.exclude_instances,
            margin_m=0.025,
            clearance_m=0.3,
        )
        cloud, _ = partition_cloud(cloud, [volume], sigma=2)
    field = output / "flashworld.npz"
    cloud.save(field)
    return (
        field,
        packet.background_classes,
        {
            "worker_job": post["id"],
            "field_samples": len(cloud.means_m),
            "raw_field_samples": raw_count,
            "query_baseline_m": extent,
            "conditioning_basis": packet.conditioning_basis,
            "scope": "Local FlashWorld generated prior on a metric camera trajectory.",
        },
    )


def prepare_flashworld(
    scene: SceneSpec,
    packet: Path,
    profile: Path,
    raster_profile: Path,
    output: Path,
    runner: Runner,
):
    from demo2eval.refinement.tools import Toolbox, _bind_raster

    field, classes, report = generate(scene, packet, profile, output, runner)
    candidate, manifest = _bind_raster(
        scene, Toolbox(actions=(), raster_profile=raster_profile), field, classes, output
    )
    raster = candidate.render.neural_background.render_recipe
    metric_audit(scene, raster, packet, output / "camera-audit")
    report.update(
        artifact=str(manifest),
        metric_audit=str(output / "camera-audit/metric-audit.json"),
    )
    return candidate, report
