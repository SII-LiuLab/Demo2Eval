from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Contract
from demo2eval.rendering.gaussian.field import GaussianCloud
from demo2eval.rendering.gaussian.registration import Sim3, _cameras
from demo2eval.runtime.config import REFERENCE_SOURCES, resolve_document

SOURCE_COMMIT = REFERENCE_SOURCES["flashworld"]["source_revision"]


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


def query_cameras(
    world_to_camera_cv: np.ndarray,
    pinhole_intrinsics: np.ndarray,
    resolutions_wh: np.ndarray,
) -> np.ndarray:
    """Keep each ordered camera/FOV while converting CV to the model's GL rows.

    Rows contain wxyz, metric position, fx/W, fy/H, cx/W, cy/H. No image transform,
    camera averaging, distortion correction or trajectory interpolation occurs.
    A worker must bind the same order to its hardware/observation identities.
    """
    cameras = _cameras(world_to_camera_cv)
    count = len(cameras)
    k, dimensions = np.asarray(pinhole_intrinsics), np.asarray(resolutions_wh)
    if (
        not count
        or k.shape != (count, 3, 3)
        or not np.issubdtype(k.dtype, np.number)
        or not np.isrealobj(k)
        or not np.isfinite(k).all()
        or dimensions.shape != (count, 2)
        or not np.issubdtype(dimensions.dtype, np.integer)
        or np.any(dimensions <= 0)
        or np.any(k[:, [0, 1], [0, 1]] <= 0)
        or np.any(k[:, :2, 2] == 0)
        or not np.allclose(k[:, 2], [0, 0, 1], rtol=0, atol=1e-8)
        or np.any(np.abs(k[:, [0, 1], [1, 0]]) > 1e-8)
    ):
        raise ValueError("ordered cameras need explicit pinhole K and positive integer WxH")
    c2w = np.linalg.inv(cameras)
    gl_rotations = c2w[:, :3, :3] @ np.diag([1, -1, -1])
    wxyz = Rotation.from_matrix(gl_rotations).as_quat()[:, [3, 0, 1, 2]]
    norm = np.column_stack([k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]]).astype(np.float64)
    norm /= dimensions[:, [0, 1, 0, 1]]
    return np.column_stack([wxyz, c2w[:, :3, 3], norm])


def world_from_normalized(ref_world_to_camera: np.ndarray, trajectory_extent_m) -> Sim3:
    """Invert the source normalization, requiring a nonzero metric query baseline.

    ref_world_to_camera is the returned rigid OpenGL reference transform, not a
    CV camera or a learned pose correction. The source constructs float32 camera
    matrices, including its scale denominator; retain that addition's precision.
    """
    reference = np.asarray(ref_world_to_camera)
    if reference.shape != (4, 4):
        raise ValueError("one explicit 4x4 reference world-to-camera is required")
    reference = _cameras(reference[None])[0]
    extent = np.asarray(trajectory_extent_m)
    if (
        extent.shape != ()
        or not np.issubdtype(extent.dtype, np.number)
        or not np.isrealobj(extent)
        or not np.isfinite(extent)
        or extent <= 0
        or extent > np.finfo(np.float32).max / 2
    ):
        raise ValueError("FlashWorld needs a finite positive metric query-trajectory extent")
    denominator = float(np.float32(extent) + np.float32(0.01))
    camera_to_world = np.linalg.inv(reference)
    rotation = Rotation.from_matrix(camera_to_world[:3, :3]).as_matrix()
    return Sim3(denominator, rotation, camera_to_world[:3, 3])


def decode_scene(
    attributes: np.ndarray,
    *,
    ref_world_to_camera: np.ndarray,
    trajectory_extent_m,
    world_frame: str,
) -> GaussianCloud:
    """Decode post-activation Nx[xyz,alpha,scale,wxyz,band-major SH] scene_params.

    Inputs are explicit CPU arrays for one field, with SH degree 0..3. Raw
    quaternion magnitude is a representation choice and is normalized, as in the
    source renderer. Clipped DC colours are only the viewer fallback; raw DC and
    every directional band survive world rotation. Geometry remains an estimate.
    """
    if (
        not isinstance(attributes, np.ndarray)
        or attributes.ndim != 2
        or not len(attributes)
        or not np.issubdtype(attributes.dtype, np.number)
        or not np.isrealobj(attributes)
        or not np.isfinite(attributes).all()
        or attributes.shape[1] not in (14, 23, 38, 59)
    ):
        raise ValueError("one finite FlashWorld Nx{14,23,38,59} scene array is required")
    data = attributes.astype(np.float64, copy=True)
    rotations = data[:, 7:11]
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("FlashWorld rotations must be nonzero finite wxyz quaternions")
    rotations /= norms
    coefficients = data[:, 11:].reshape(len(data), -1, 3)
    return world_from_normalized(ref_world_to_camera, trajectory_extent_m).gaussians(
        means=data[:, :3],
        opacity=data[:, 3],
        scales=data[:, 4:7],
        quaternions_wxyz=rotations,
        colors_srgb=np.clip(0.5 + 0.28209479177387814 * coefficients[:, 0], 0, 1),
        sh_coefficients=coefficients,
        world_frame=world_frame,
    )
