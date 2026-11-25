"""Explicit Gaussian gauge conversion; diagnostics do not fit or admit a scene.

x_world = s * R_world_from_network * x_network + t. CV cameras have +z forward,
+y down. A caller must establish the scale/frame provenance independently.
Only NumPy and the existing core SciPy dependency are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.rendering.gaussian.field import GaussianCloud


def _array(value, name: str) -> np.ndarray:
    a = np.asarray(value)
    if not np.issubdtype(a.dtype, np.number) or not np.isrealobj(a) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite real numbers")
    return a.astype(np.float64, copy=True)


def _rotation(value) -> np.ndarray:
    r = _array(value, "rotation")
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("rotation must be a proper orthonormal 3x3 matrix (no reflection)")
    return r


def _cameras(value) -> np.ndarray:
    a = _array(value, "world-to-CV cameras")
    if a.ndim != 3 or a.shape[1:] != (4, 4) or not len(a):
        raise ValueError("cameras must be nonempty Nx4x4 rigid world-to-CV matrices")
    if not np.allclose(a[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("camera homogeneous rows must be [0,0,0,1]")
    for r in a[:, :3, :3]:
        _rotation(r)
    return a


@dataclass(frozen=True)
class Sim3:
    """Positive similarity, with t in destination units and s in destination/source units."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        s = _array(self.scale, "scale")
        r, t = _rotation(self.rotation), _array(self.translation, "translation")
        if s.shape != () or s <= 0 or t.shape != (3,):
            raise ValueError("Sim3 needs a positive scalar scale and length-3 translation")
        r.setflags(write=False)
        t.setflags(write=False)
        object.__setattr__(self, "scale", float(s))
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)

    def points(self, points: np.ndarray) -> np.ndarray:
        p = _array(points, "points")
        if p.ndim < 1 or p.shape[-1] != 3:
            raise ValueError("points must end in three coordinates")
        return self.scale * (p @ self.rotation.T) + self.translation

    def world_to_camera(self, cameras: np.ndarray) -> np.ndarray:
        """Keep cameras rigid: camera coordinates/depth scale by s; K stays unchanged.

        E_world = [A_network R.T, s*b_network - A_network R.T*t].
        Multiplying E_network by the inverse Sim3 alone would leave a nonrigid camera.
        """
        a = _cameras(cameras)
        out = a.copy()
        out[:, :3, :3] = a[:, :3, :3] @ self.rotation.T
        out[:, :3, 3] = self.scale * a[:, :3, 3] - out[:, :3, :3] @ self.translation
        return out

    def gaussians(
        self,
        *,
        means: np.ndarray,
        scales: np.ndarray,
        quaternions_wxyz: np.ndarray,
        opacity: np.ndarray,
        colors_srgb: np.ndarray,
        world_frame: str,
        sh_coefficients: np.ndarray | None = None,
    ) -> GaussianCloud:
        """Convert raw source-gauge arrays to the destination GaussianCloud contract.

        Scales are positive linear standard deviations, never log scales. Quaternions
        rotate principal axes into source world. SH is Nx(degree+1)^2x3, degree 0..3,
        gsplat real-SH order, evaluated along camera-to-mean world directions. Opacity,
        DC and sRGB fallback are unchanged. No clipping or appearance fitting occurs.
        """
        p, s = _array(means, "means"), _array(scales, "scales")
        q = _array(quaternions_wxyz, "wxyz quaternions")
        if p.ndim != 2 or p.shape[1:] != (3,) or not len(p):
            raise ValueError("means must be nonempty Nx3")
        if (
            s.shape != p.shape
            or np.any(s <= 0)
            or q.shape != (len(p), 4)
            or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5, rtol=0)
        ):
            raise ValueError("scales must be positive Nx3 and wxyz quaternions normalized Nx4")
        local = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        rotated = (Rotation.from_matrix(self.rotation) * local).as_quat()[:, [3, 0, 1, 2]]
        sh = None if sh_coefficients is None else rotate_sh(sh_coefficients, self.rotation)
        if sh is not None and len(sh) != len(p):
            raise ValueError("SH and Gaussian counts differ")
        return GaussianCloud(
            means_m=self.points(p),
            scales_m=s * self.scale,
            quaternions_wxyz=rotated,
            opacity=_array(opacity, "opacity"),
            colors_srgb=_array(colors_srgb, "colors"),
            world_frame=world_frame,
            sh_dc=None if sh is None else sh[:, 0],
            sh_rest=None if sh is None else sh[:, 1:],
        )


def real_sh_basis(directions: np.ndarray, degree: int) -> np.ndarray:
    """gsplat/Inria real-SH signs and ordering, degree 0..3, unit directions only.

    Polynomial constants match gsplat 1.5.3 cuda/_torch_impl.py::_eval_sh_bases_fast.
    This returns the linear basis, before gsplat's +0.5 and nonnegative clamp.
    """
    d = _array(directions, "SH directions")
    if (
        isinstance(degree, bool)
        or not isinstance(degree, (int, np.integer))
        or degree not in range(4)
        or d.ndim != 2
        or d.shape[1:] != (3,)
        or not np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("SH needs degree 0..3 and Nx3 unit directions")
    x, y, z = d.T
    b = [np.full(len(d), 0.28209479177387814)]
    if degree >= 1:
        b += [-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x]
    if degree >= 2:
        b += [
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * z * z - x * x - y * y),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
        ]
    if degree >= 3:
        b += [
            -0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * z * z - x * x - y * y),
            0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
            -0.4570457994644658 * x * (4 * z * z - x * x - y * y),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3 * y * y),
        ]
    return np.stack(b, axis=1)


def _sphere(count: int, phase: float = 0) -> np.ndarray:
    i = np.arange(count) + 0.5
    z = 1 - 2 * i / count
    phi = i * (np.pi * (3 - np.sqrt(5))) + phase
    return np.column_stack((np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z))


def rotate_sh(coefficients: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate each SH band so f_world(R*d_network) == f_network(d_network).

    Recover the small linear band maps by overdetermined polynomial collocation;
    independently verify the maps on different directions and verify orthogonality.
    Tolerances below check numerical algebra, not scene/calibration acceptance.
    No torch/e3nn imports and no per-Gaussian fitting or coefficient truncation.
    """
    c, r = _array(coefficients, "SH coefficients"), _rotation(rotation)
    if c.ndim != 3 or c.shape[1] not in (1, 4, 9, 16) or c.shape[2] != 3 or not len(c):
        raise ValueError("SH must be nonempty Nx{1,4,9,16}x3 (degree 0..3)")
    degree = int(np.sqrt(c.shape[1])) - 1
    out = c.copy()
    directions, checks = _sphere(64), _sphere(47, 0.37)
    a = real_sh_basis(directions, degree)
    b = real_sh_basis(directions @ r, degree)  # d_network = R.T*d_world
    va, vb = real_sh_basis(checks, degree), real_sh_basis(checks @ r, degree)
    for band in range(1, degree + 1):
        sl = slice(band * band, (band + 1) ** 2)
        m, _, rank, _ = np.linalg.lstsq(a[:, sl], b[:, sl], rcond=None)
        if (
            rank != 2 * band + 1
            or not np.allclose(va[:, sl] @ m, vb[:, sl], atol=2e-12, rtol=0)
            or not np.allclose(m.T @ m, np.eye(len(m)), atol=2e-12, rtol=0)
        ):
            raise ValueError("real-SH rotation failed independent numerical verification")
        out[:, sl] = np.einsum("ij,njc->nic", m, c[:, sl])
    return out


def diagnose_cameras(similarity: Sim3, source: np.ndarray, target: np.ndarray) -> dict:
    """Compare matched estimated world-to-CV cameras using only the explicit transform.

    Reports full SO(3) angles (including roll), destination-unit center residuals,
    centered singular values and rotation-information eigenvalues in both gauges.
    Rank is numerical rank, NOT a conditioning/acceptance threshold. Planar centers
    can constrain rotation; collinear centers leave roll about their line unobservable.
    Repeated centers are reported with rank zero. No fitting, gate, or truth claim.
    """
    a, b = _cameras(source), _cameras(target)
    if a.shape != b.shape or len(a) < 3:
        raise ValueError("diagnostics need matching cameras from at least three views")
    predicted = similarity.world_to_camera(a)

    def centers(e):
        return -np.einsum("nji,nj->ni", e[:, :3, :3], e[:, :3, 3])

    def conditioning(c):
        centered = c - c.mean(0)
        singular = np.linalg.svd(centered, compute_uv=False)
        # Infinitesimal rotation information: trace(C) I - C, C=sum(x*x.T).
        information = np.linalg.eigvalsh(
            np.sum(centered * centered) * np.eye(3) - centered.T @ centered
        )
        return {
            "singular_values": singular,
            "numerical_rank": int(np.linalg.matrix_rank(centered)),
            "second_to_first": float(singular[1] / singular[0]) if singular[0] else 0.0,
            "rotation_information_eigenvalues": information,
        }

    relative = predicted[:, :3, :3] @ b[:, :3, :3].transpose(0, 2, 1)
    return {
        "source_conditioning": conditioning(centers(a)),
        "target_conditioning": conditioning(centers(b)),
        "center_residual_destination_units": np.linalg.norm(
            centers(predicted) - centers(b), axis=1
        ),
        "orientation_residual_degrees": np.rad2deg(Rotation.from_matrix(relative).magnitude()),
    }
