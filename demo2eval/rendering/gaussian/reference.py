"""CPU-only fitting-data export for the reference 3DGRUT / 3DGUT renderer.

No inference, image discovery, gauge fitting, resampling or upstream imports occur here.
Callers supply only fitting RGB; the complete frozen role inventory contains IDs only.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.special import expit

from demo2eval.domain.protocol import ImageFitPlan
from demo2eval.rendering.gaussian.field import GaussianCloud
from demo2eval.rendering.gaussian.ply import TrainedPLY, inspect_ply
from demo2eval.rendering.gaussian.registration import _array, _cameras
from demo2eval.runtime.config import REFERENCE_SOURCES

UPSTREAM_COMMIT = REFERENCE_SOURCES["three_dgrut"]["source_revision"]


@dataclass(frozen=True, kw_only=True)
class FittingObservation:
    observation_id: str
    hardware_id: str
    rgb: np.ndarray
    fitting_support: np.ndarray
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray
    calibration_status: Literal["estimated", "measured"]
    calibration_provenance: str
    source_sha256: dict[str, str]
    camera_model: str = "PINHOLE"
    distortion: tuple[float, ...] = ()


@dataclass(frozen=True, kw_only=True)
class MetricPoints:
    """Explicit initialization estimates, not invented COLMAP triangulation tracks."""

    xyz_m: np.ndarray
    rgb_uint8: np.ndarray
    world_frame: str
    provenance: str
    source_sha256: dict[str, str]


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be explicit nonempty text")
    return value


def _hashes(value: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("source_sha256 must cite at least one source")
    for key, digest in value.items():
        _text(key, "source identity")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("source_sha256 needs lowercase SHA256 hex digests")
    return dict(value)


def _array_hash(value: np.ndarray) -> str:
    """Hash shape, dtype and C-order bytes; this is not a raw-recording file hash."""
    h = hashlib.sha256()
    h.update(json.dumps([value.dtype.str, list(value.shape)]).encode("ascii"))
    # Pillow mode-1 arrays may encode True as 255; boolean identity is semantic.
    canonical = value.astype(np.uint8) if value.dtype == bool else value
    h.update(canonical.tobytes(order="C"))
    return h.hexdigest()


def _observation(obs: FittingObservation) -> tuple[np.ndarray, np.ndarray]:
    _text(obs.observation_id, "observation ID")
    _text(obs.hardware_id, "hardware ID")
    _text(obs.calibration_provenance, "calibration provenance")
    _hashes(obs.source_sha256)
    if obs.calibration_status not in {"estimated", "measured"}:
        raise ValueError("calibration_status must be estimated or measured")
    if any(type(v) is not int or v <= 0 for v in (obs.width, obs.height)):
        raise ValueError("width and height must be positive integers")
    if (
        not isinstance(obs.rgb, np.ndarray)
        or obs.rgb.dtype != np.uint8
        or obs.rgb.shape != (obs.height, obs.width, 3)
    ):
        raise ValueError("RGB must be uint8 HW3 matching declared dimensions")
    if (
        not isinstance(obs.fitting_support, np.ndarray)
        or obs.fitting_support.dtype != np.bool_
        or obs.fitting_support.shape != (obs.height, obs.width)
        or not obs.fitting_support.any()
    ):
        raise ValueError("fitting support must be nonempty boolean HW matching RGB")
    d = _array(obs.distortion, "distortion")
    if obs.camera_model != "PINHOLE" or d.ndim != 1 or np.any(d != 0):
        raise ValueError("export supports only undistorted PINHOLE; rectify explicitly upstream")
    if not all(isinstance(v, np.ndarray) for v in (obs.intrinsics, obs.world_to_camera)):
        raise ValueError("K and E must be explicit NumPy arrays")
    k = _array(obs.intrinsics, "intrinsics")
    if (
        k.shape != (3, 3)
        or min(k[0, 0], k[1, 1]) <= 0
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.array_equal(k[2], [0, 0, 1])
    ):
        raise ValueError("intrinsics need positive focal lengths, zero skew and [0,0,1] row")
    e = _cameras(np.asarray(obs.world_to_camera)[None])[0]
    return k, e


def _ply_payload(cloud: GaussianCloud) -> tuple[bytes, int]:
    # Revalidate mutable ndarray payloads at the export boundary. Do not clip endpoints.
    GaussianCloud(**vars(cloud))
    if np.any((cloud.opacity <= 0) | (cloud.opacity >= 1)):
        raise ValueError("finite PLY opacity logits require strictly 0 < opacity < 1; no clipping")
    n = len(cloud.means_m)
    rest = np.empty((n, 0, 3)) if cloud.sh_rest is None else cloud.sh_rest
    degree = int(np.sqrt(rest.shape[1] + 1)) - 1
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(rest.shape[1] * 3)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    dc = cloud.sh_dc
    if dc is None:
        dc = (cloud.colors_srgb.astype(np.float64) - 0.5) / 0.28209479177387814
    opacity = cloud.opacity.astype(np.float64)
    values = np.column_stack(
        (
            cloud.means_m,
            np.zeros((n, 3)),
            dc,
            rest.transpose(0, 2, 1).reshape(n, -1),
            np.log(opacity) - np.log1p(-opacity),
            np.log(cloud.scales_m.astype(np.float64)),
            cloud.quaternions_wxyz,
        )
    )
    if np.any(np.abs(values) > np.finfo(np.float32).max):
        raise ValueError("PLY fields cannot be represented as finite float32")
    encoded = values.astype("<f4")
    if np.any((values != 0) & (encoded == 0)):
        raise ValueError("nonzero PLY fields underflow float32")
    with np.errstate(over="ignore", under="ignore"):
        decoded_scales = np.exp(encoded[:, -7:-4])
    if not np.isfinite(decoded_scales).all() or np.any(decoded_scales <= 0):
        raise ValueError("PLY log scales must decode to positive finite float32 scales")
    decoded_opacity = expit(encoded[:, -8])
    if np.any((decoded_opacity <= 0) | (decoded_opacity >= 1)):
        raise ValueError("PLY logits must decode strictly inside (0,1) in float32; no clipping")
    values = encoded
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment DEMO2EVAL metric initialization estimate\n"
        f"element vertex {n}\n" + "".join(f"property float {s}\n" for s in names) + "end_header\n"
    )
    return header.encode("ascii") + values.tobytes(), degree


def _output_path(output: Path, allowed_root: Path) -> Path:
    """Require a fresh tree inside an explicit caller-owned absolute root."""
    if not output.is_absolute() or not allowed_root.is_absolute():
        raise ValueError("output and allowed_root must be absolute paths")
    if ".." in output.parts or ".." in allowed_root.parts:
        raise ValueError("output paths cannot contain parent traversal")
    if any(p.is_symlink() for p in (allowed_root, *allowed_root.parents, output, *output.parents)):
        raise ValueError("output paths cannot traverse symlinks")
    root = allowed_root.resolve(strict=True)
    target = output.resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("output must be strictly inside allowed_root")
    if target.exists() or not target.parent.is_dir():
        raise ValueError("output must be fresh and its parent must already exist")
    return target


def refit_support(
    parent: Path,
    output: Path,
    *,
    allowed_root: Path,
    support: dict[str, np.ndarray],
    provenance: str,
    n_iterations: int,
) -> dict:
    """Replace fitting masks while retaining exact source RGB, cameras and PLY logits.

    A trained PLY may have finite logits whose float32 sigmoid saturates at zero or
    one. Reuse those logits directly; do not round-trip them through activated opacity.
    Immutable parent files are linked, and only new masks and the manifest are written.
    """
    target = _output_path(output, allowed_root)
    _text(provenance, "static support provenance")
    parent = parent.resolve()
    manifest = json.loads((parent / "manifest.json").read_text())
    if manifest["upstream_commit"] != UPSTREAM_COMMIT or type(n_iterations) is not int:
        raise ValueError(
            "support refit requires the pinned official dataset and integer iterations"
        )
    if n_iterations < 1:
        raise ValueError("support refit iterations must be positive")
    fitting = manifest["plan"]["fitting"]
    if set(support) != set(fitting):
        raise ValueError("support refit must preserve exactly the frozen fitting observations")
    rows = {row["id"]: row for row in manifest["observations"]}
    if set(rows) != set(fitting):
        raise ValueError("parent dataset observation inventory differs from its fitting plan")
    new_masks = {}
    for name, mask in support.items():
        row = rows[name]
        if mask.dtype != bool or mask.shape != (row["height"], row["width"]) or not mask.any():
            raise ValueError("refit masks need nonempty boolean support in parent image pixels")
        new_masks[row["mask"]] = mask
        row["array_sha256"]["fitting_support"] = _array_hash(mask)
    stage = Path(tempfile.mkdtemp(prefix=".reference-", dir=target.parent))
    try:
        for relative in manifest["file_sha256"]:
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("dataset resources must use relative paths inside their reference")
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if relative in new_masks:
                Image.fromarray(new_masks[relative]).save(destination)
                manifest["file_sha256"][relative] = hashlib.sha256(
                    destination.read_bytes()
                ).hexdigest()
            else:
                destination.symlink_to((parent / relative).resolve(strict=True))
        manifest["static_support_provenance"] = provenance
        manifest["parent_reference"] = str(parent)
        overrides = manifest["recommended_overrides"]
        overrides.update(path=str(target), n_iterations=n_iterations)
        if overrides.get("import_ply.enabled"):
            overrides["import_ply.path"] = str(target / "initialization.ply")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(target)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return manifest


def initialization_overrides(target: Path, n_iterations: int, degree: int | None) -> dict:
    """The fixed full-FOV metric import interface shared by export and official fitting."""
    overrides = {
        "path": str(target),
        "n_iterations": n_iterations,
        "dataset.type": "colmap",
        "dataset.test_split_interval": 0,
        "dataset.normalize_world_space": False,
        "dataset.downsample_factor": 1,
        "dataset.gsplat_image_downscale": False,
        "dataset.camera_names": None,
        "dataset.camera_ids": None,
        "dataset.load_exif": False,
        "export_usd.apply_normalizing_transform": False,
        "test_last": False,
        "validate_first": False,
        "val_frequency": n_iterations + 1,
        "writer.log_image_views": [0],
        "import_ply.enabled": degree is not None,
    }
    if degree is not None:
        overrides.update(
            {
                "import_ply.path": str(target / "initialization.ply"),
                "import_ply.init_global_step": 0,
                "model.feature_type": "sh",
                "model.density_activation": "sigmoid",
                "model.scale_activation": "exp",
                # The CUDA tracer strides SH using this separate compile-time degree.
                "render.particle_radiance_sph_degree": degree,
                "model.progressive_training.max_n_features": degree,
                "model.progressive_training.init_n_features": degree,
            }
        )
    else:
        overrides["initialization.method"] = "colmap"
    return overrides


def export_reference(
    output: Path,
    *,
    allowed_root: Path,
    plan: ImageFitPlan,
    declared_ids: tuple[str, ...],
    observations: tuple[FittingObservation, ...],
    world_frame: str,
    gauge_provenance: str,
    static_support_provenance: str,
    points: MetricPoints | None = None,
    cloud: GaussianCloud | None = None,
    cloud_provenance: str | None = None,
    cloud_source_sha256: dict[str, str] | None = None,
    trained_ply: TrainedPLY | None = None,
    n_iterations: int = 30000,
) -> dict:
    """Export only fitting observations and return manifest/recommended dotted overrides.

    `declared_ids` is the complete ID inventory (no context/held pixels). All supplied
    observations must be fitting. K is in full-resolution pixels; E maps the explicit
    metric world into CV x-right/y-down/z-forward. A global-shutter static support is
    assumed, not inferred. Calibration estimates keep their supplied status/provenance.
    Provide exactly one initialization: metric points, GaussianCloud, or exact TrainedPLY.
    """
    target = _output_path(output, allowed_root)
    _text(world_frame, "world frame")
    _text(gauge_provenance, "metric gauge provenance")
    _text(static_support_provenance, "static support provenance")
    if not isinstance(plan, ImageFitPlan):
        raise ValueError("plan must be a validated ImageFitPlan")
    # Revalidate even model_construct()/mutated contracts before selecting observations.
    plan = ImageFitPlan.model_validate(plan.model_dump())
    if any(not isinstance(s, str) for s in declared_ids):
        raise ValueError("declared IDs must be strings")
    plan.rows(declared_ids, "fitting")
    if any(not isinstance(o, FittingObservation) for o in observations):
        raise ValueError("observations must be explicit FittingObservation contracts")
    ids = [o.observation_id for o in observations]
    if len(ids) != len(set(ids)) or set(ids) != set(plan.fitting):
        raise ValueError("observations must contain exactly the fitting IDs, once each")
    if type(n_iterations) is not int or n_iterations < 1:
        raise ValueError("n_iterations must be a positive integer")
    if sum(x is not None for x in (points, cloud, trained_ply)) != 1:
        raise ValueError(
            "supply exactly one metric points, GaussianCloud or TrainedPLY initialization"
        )
    if points is not None and not isinstance(points, MetricPoints):
        raise ValueError("points must be an explicit MetricPoints contract")
    if cloud is not None and not isinstance(cloud, GaussianCloud):
        raise ValueError("cloud must be an explicit GaussianCloud contract")
    if trained_ply is not None and not isinstance(trained_ply, TrainedPLY):
        raise ValueError("trained_ply must be an explicit TrainedPLY contract")
    validated = {o.observation_id: (o, *_observation(o)) for o in observations}
    ply = None
    if trained_ply is not None:
        if trained_ply.world_frame != world_frame:
            raise ValueError("trained PLY and camera world frames differ")
        _text(trained_ply.provenance, "trained PLY provenance")
        if not isinstance(trained_ply.path, Path) or not trained_ply.path.is_absolute():
            raise ValueError("trained PLY requires an explicit absolute source path")
        sources = _hashes(trained_ply.source_sha256)
        ply = trained_ply.path.read_bytes()
        inspected = inspect_ply(ply)
        degree = inspected["sh_degree"]
        initialization = {
            "kind": "exact trained Gaussian PLY",
            "provenance": trained_ply.provenance,
            "source_sha256": sources,
            **inspected,
            "ply_sha256": hashlib.sha256(ply).hexdigest(),
            "opacity_policy": "preserve finite trained logits, including activated saturation",
            "ply_precision": "exact original binary float32 bytes; SH degree unchanged",
        }
        point_lines = []
    elif cloud is not None:
        if cloud.world_frame != world_frame:
            raise ValueError("Gaussian and camera world frames differ")
        _text(cloud_provenance, "cloud provenance")
        _hashes(cloud_source_sha256)
        ply, degree = _ply_payload(cloud)
        initialization = {
            "kind": "GaussianCloud estimate",
            "provenance": cloud_provenance,
            "source_sha256": cloud_source_sha256,
            "sh_degree": degree,
            "array_sha256": {
                k: _array_hash(v) for k, v in vars(cloud).items() if isinstance(v, np.ndarray)
            },
            "opacity_policy": "reject endpoints and float32 sigmoid saturation; no clipping",
            "ply_precision": "IEEE float32; original arrays untouched",
        }
        point_lines = []
    else:
        if points.world_frame != world_frame:
            raise ValueError("point and camera world frames differ")
        if not isinstance(points.xyz_m, np.ndarray):
            raise ValueError("metric points must be an explicit NumPy array")
        xyz = _array(points.xyz_m, "metric points")
        if xyz.ndim != 2 or xyz.shape[1:] != (3,) or not len(xyz):
            raise ValueError("points must be nonempty finite Nx3")
        rgb = points.rgb_uint8
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != xyz.shape:
            raise ValueError("point colors must be uint8 Nx3")
        _text(points.provenance, "point provenance")
        initialization = {
            "kind": "metric point estimates; no triangulation tracks",
            "provenance": points.provenance,
            "source_sha256": _hashes(points.source_sha256),
            "xyz_array_sha256": _array_hash(points.xyz_m),
            "rgb_array_sha256": _array_hash(rgb),
            "reprojection_error": "0 placeholder; not a measured error",
        }
        point_lines = [
            f"{i} "
            + " ".join(format(v, ".17g") for v in p)
            + " "
            + " ".join(str(int(v)) for v in c)
            + " 0\n"
            for i, (p, c) in enumerate(zip(xyz, rgb, strict=True), 1)
        ]
    overrides = initialization_overrides(target, n_iterations, degree if ply is not None else None)
    manifest = {
        "version": "demo2eval-3dgut-colmap-1",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_config": "apps/colmap_3dgut",
        "world_frame": world_frame,
        "units": "metres",
        "gauge_provenance": gauge_provenance,
        "static_support_provenance": static_support_provenance,
        "camera_convention": "rigid CV world_to_camera; x right, y down, z forward",
        "plan": plan.model_dump(mode="json"),
        "declared_ids": list(declared_ids),
        "pixel_transform": np.eye(3).tolist(),
        "pixel_scope": "full FOV; no crop/resize",
        "mask_encoding": "1-bit grayscale PNG samples 0/1; convert(L) yields 0/255",
        "diagnostic_scope": "fitting-only; reference test split also contains fitting only",
        "initialization": initialization,
        "recommended_overrides": overrides,
        "observations": [],
        "cameras": [],
    }
    camera_keys = {}
    camera_lines, image_lines = [], []
    # Stage beside destination: invalid inputs never leave an apparently complete dataset.
    stage = Path(tempfile.mkdtemp(prefix=".reference-", dir=target.parent))
    try:
        (stage / "images").mkdir()
        (stage / "sparse/0").mkdir(parents=True)
        for i, obs_id in enumerate(plan.fitting, 1):
            obs, k, e = validated[obs_id]
            key = (obs.hardware_id, obs.width, obs.height, *k.ravel())
            if key not in camera_keys:
                cid = len(camera_keys) + 1
                camera_keys[key] = cid
                params = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
                camera_lines.append(
                    f"{cid} PINHOLE {obs.width} {obs.height} "
                    + " ".join(format(v, ".17g") for v in params)
                    + "\n"
                )
                manifest["cameras"].append(
                    {
                        "camera_id": cid,
                        "hardware_id": obs.hardware_id,
                        "width": obs.width,
                        "height": obs.height,
                        "K": k.tolist(),
                    }
                )
            cid = camera_keys[key]
            # IDs are data, never filesystem paths. Numeric names sort in plan order upstream.
            filename = f"{i:08d}.png"
            maskname = f"{i:08d}_mask.png"
            Image.fromarray(obs.rgb).save(stage / "images" / filename)
            Image.fromarray(obs.fitting_support.astype(np.uint8) * 255).convert("1").save(
                stage / "images" / maskname
            )
            q = Rotation.from_matrix(e[:3, :3]).as_quat()[[3, 0, 1, 2]]
            image_lines.append(
                f"{i} "
                + " ".join(format(v, ".17g") for v in (*q, *e[:3, 3]))
                + f" {cid} {filename}\n\n"
            )
            manifest["observations"].append(
                {
                    "id": obs_id,
                    "hardware_id": obs.hardware_id,
                    "image_id": i,
                    "camera_id": cid,
                    "rgb": "images/" + filename,
                    "mask": "images/" + maskname,
                    "width": obs.width,
                    "height": obs.height,
                    "K": k.tolist(),
                    "cv_world_to_camera": e.tolist(),
                    "distortion": list(obs.distortion),
                    "calibration_status": obs.calibration_status,
                    "calibration_provenance": obs.calibration_provenance,
                    "source_sha256": dict(obs.source_sha256),
                    "array_sha256": {
                        name: _array_hash(value)
                        for name, value in (
                            ("rgb", obs.rgb),
                            ("fitting_support", obs.fitting_support),
                            ("K", obs.intrinsics),
                            ("cv_world_to_camera", obs.world_to_camera),
                        )
                    },
                }
            )
        for name, lines in (
            ("cameras", camera_lines),
            ("images", image_lines),
            ("points3D", point_lines),
        ):
            (stage / "sparse/0" / f"{name}.txt").write_text(
                "# DEMO2EVAL fitting-only initialization estimates\n" + "".join(lines)
            )
        if ply is not None:
            (stage / "initialization.ply").write_bytes(ply)
        manifest["file_sha256"] = {
            p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, allow_nan=False, separators=(",", ":")) + "\n"
        )
        # Recheck the destination after staging; never merge with an existing dataset.
        _output_path(output, allowed_root)
        stage.rename(target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest
