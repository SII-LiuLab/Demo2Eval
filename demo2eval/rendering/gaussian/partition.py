"""Partition a shared radiance field from explicitly represented native geometry.

This conservative representation boundary does not reconstruct hidden geometry or
certify a collision-free real scene. Retain the native replacement and its uncertainty.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Pose, SceneSpec
from demo2eval.reconstruction.geometry import geometry
from demo2eval.rendering.gaussian.field import GaussianCloud


@dataclass(frozen=True)
class Workspace:
    world_frame: str
    lower_m: tuple[float, float, float]
    upper_m: tuple[float, float, float]
    pose: Pose

    def __post_init__(self):
        bounds = np.asarray([self.lower_m, self.upper_m])
        if (
            not self.world_frame.strip()
            or bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])
        ):
            raise ValueError("workspace needs a frame and increasing finite metric bounds")


def project_to_plane(
    cloud: GaussianCloud,
    selected: np.ndarray,
    point_m: np.ndarray,
    normal: np.ndarray,
    *,
    normal_std_m: float,
) -> GaussianCloud:
    """Apply an explicit geometric initialization prior, not measured reconstruction.

    Project selected means and tangential covariance onto a plane in the cloud's
    frame, retaining the supplied normal uncertainty and every radiance attribute.
    """
    selected = np.asarray(selected)
    if selected.dtype != np.bool_ or selected.shape != (len(cloud.means_m),):
        raise ValueError("selection must be a boolean (N,) array")
    point = np.asarray(point_m, dtype=float)
    axis = np.asarray(normal, dtype=float)
    std = np.asarray(normal_std_m, dtype=float)
    if (
        point.shape != (3,)
        or axis.shape != (3,)
        or not np.isfinite(point).all()
        or not np.isfinite(axis).all()
        or not np.any(axis)
    ):
        raise ValueError("plane needs a finite 3D point and finite nonzero 3D normal")
    if std.ndim != 0 or not np.isfinite(std) or std <= 0:
        raise ValueError("normal_std_m must be finite and positive")
    # Scaling first avoids overflow/underflow when normalizing finite normals.
    axis = axis / np.max(np.abs(axis))
    axis = axis / np.linalg.norm(axis)
    values = {
        name: value.copy() if isinstance(value, np.ndarray) else value
        for name, value in vars(cloud).items()
    }
    if selected.any():
        means = cloud.means_m[selected]
        values["means_m"][selected] = means - ((means - point) @ axis)[:, None] * axis
        rotations = Rotation.from_quat(
            cloud.quaternions_wxyz[selected][:, [1, 2, 3, 0]]
        ).as_matrix()
        covariance = np.einsum(
            "nik,nk,njk->nij", rotations, cloud.scales_m[selected] ** 2, rotations
        )
        normal_outer = np.outer(axis, axis)
        projection = np.eye(3) - normal_outer
        covariance = projection @ covariance @ projection + float(std) ** 2 * normal_outer
        eigenvalues, axes = np.linalg.eigh((covariance + covariance.swapaxes(1, 2)) * 0.5)
        # Eigenvectors may form a reflection; flip one column before quaternion conversion.
        axes[:, :, 0] *= np.where(np.linalg.det(axes) < 0, -1.0, 1.0)[:, None]
        values["scales_m"][selected] = np.sqrt(np.maximum(eigenvalues, np.finfo(float).tiny))
        values["quaternions_wxyz"][selected] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    return GaussianCloud(**values)


def workspace_from_scene(
    scene: SceneSpec,
    instances: Sequence[str],
    *,
    margin_m: float,
    clearance_m: float,
    poses_world: Mapping[str, np.ndarray] | None = None,
) -> Workspace:
    """Bound native meshes and optionally their recorded pose envelopes in world Z-up.

    Pose samples are Nx7 (metres, xyzw), supplied by the reconstruction host, never
    obtained from policy observations. No task, embodiment or camera names are assumed.
    Clearance extends the upper boundary; margin accounts for declared uncertainty.
    """
    names = tuple(instances)
    selected = {i.name: i for i in scene.instances}
    samples = {} if poses_world is None else poses_world
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= selected.keys()
        or not set(samples) <= set(names)
        or not np.isfinite([margin_m, clearance_m]).all()
        or min(margin_m, clearance_m) < 0
    ):
        raise ValueError("select known instances and explicit nonnegative margins")
    assets = {a.name: a for a in scene.assets}
    lower, upper = [], []
    for name in names:
        instance = selected[name]
        mesh = geometry(assets[instance.asset])[0]
        lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
        corners = np.asarray(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        poses = np.asarray(
            samples.get(name, [(*instance.pose.position_m, *instance.pose.quaternion_xyzw)]), float
        )
        if (
            poses.ndim != 2
            or poses.shape[1] != 7
            or not len(poses)
            or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)
        ):
            raise ValueError("native pose samples must be finite Nx7 metres/xyzw")
        rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
        points = np.einsum("nij,kj->nki", rotations, corners) + poses[:, None, :3]
        lower.append(points.min(axis=(0, 1)))
        upper.append(points.max(axis=(0, 1)))
    lo = np.min(lower, axis=0) - margin_m
    hi = np.max(upper, axis=0) + margin_m + [0, 0, clearance_m]
    return Workspace(scene.world_frame, tuple(lo), tuple(hi), Pose())


def partition_cloud(
    cloud: GaussianCloud, workspaces: Sequence[Workspace], *, sigma: float
) -> tuple[GaussianCloud, np.ndarray]:
    """Exclude covariance support intersecting native workspaces; retain exact rows.

    Axis-aligned covariance bounds are computed in each workspace's own orientation.
    This can conservatively remove particles whose support AABB intersects a corner.
    """
    if not workspaces or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("explicit workspaces and positive finite covariance support required")
    keep = np.ones(len(cloud.means_m), dtype=bool)
    rotations = Rotation.from_quat(cloud.quaternions_wxyz[:, [1, 2, 3, 0]]).as_matrix()
    for workspace in workspaces:
        if workspace.world_frame != cloud.world_frame:
            raise ValueError("workspace and Gaussian world frames differ")
        frame = Rotation.from_quat(workspace.pose.quaternion_xyzw).as_matrix()
        means = (cloud.means_m - workspace.pose.position_m) @ frame
        axes = np.einsum("ij,njk->nik", frame.T, rotations)
        std = np.sqrt(np.einsum("nij,nj,nij->ni", axes, cloud.scales_m**2, axes))
        intersects = (means + sigma * std >= workspace.lower_m).all(1) & (
            means - sigma * std <= workspace.upper_m
        ).all(1)
        keep &= ~intersects
    if not keep.any():
        raise ValueError("workspace partition removed the entire field")
    return GaussianCloud(
        **{
            name: value[keep] if isinstance(value, np.ndarray) else value
            for name, value in vars(cloud).items()
        }
    ), keep
