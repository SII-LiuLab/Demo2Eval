"""Continuous surface-radiance backing for holes in a shared Gaussian appearance field."""

from __future__ import annotations

import numpy as np
from PIL import Image

from demo2eval.domain.contracts import SceneSpec
from demo2eval.reconstruction.geometry import Mesh, geometry, texture_uv
from demo2eval.reconstruction.handeye import matrix


def sample_atlas(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    if texture.ndim != 3 or texture.shape[-1] != 3 or uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("surface sampling needs an RGB atlas and explicit 2D coordinates")
    xy = np.clip(uv, 0, 1) * (np.array(texture.shape[1::-1]) - 1)
    return np.column_stack(
        [map_coordinates(texture[..., c], xy[:, ::-1].T, order=1, mode="nearest") for c in range(3)]
    )


def validate_backing(scene: SceneSpec, backing: SceneSpec, classes: tuple[str, ...]):
    if scene.model_dump(exclude={"assets"}) != backing.model_dump(exclude={"assets"}):
        raise ValueError("surface backing must preserve the native world, poses and task")
    if len(scene.assets) != len(backing.assets):
        raise ValueError("surface backing must preserve every native asset")
    for original, proposed in zip(scene.assets, backing.assets, strict=True):
        allowed = {"color_rgb", "material", "surface_bands", "provenance"}
        if original.dynamic or original.class_label not in classes:
            allowed = set()
        if original.model_dump(exclude=allowed) != proposed.model_dump(exclude=allowed):
            raise ValueError("surface backing can change only static room appearance")


def surface_composite(
    native, static, rgb, alpha, depth, backing, surface_depth, transition, *, tolerance_m: float
):
    """Alpha-composite over a coherent 3D surface, rather than a different native backdrop."""
    if (
        native.shape != rgb.shape
        or native.shape != backing.shape
        or native.shape[:2] != static.shape
        or static.dtype != np.bool_
        or any(x.shape != static.shape for x in (alpha, depth, surface_depth, transition))
        or not np.isfinite(tolerance_m)
        or tolerance_m <= 0
        or any(not np.isfinite(x).all() for x in (native, rgb, alpha, backing, transition))
        or (alpha < 0).any()
        or (alpha > 1).any()
        or (transition < 0).any()
        or (transition > 1).any()
    ):
        raise ValueError("surface layers need aligned finite RGB, alpha and native static masks")
    valid = static & np.isfinite(surface_depth) & (surface_depth > 0)
    consistent = np.isfinite(depth) & (depth > 0) & (abs(depth - surface_depth) <= tolerance_m)
    weight = transition * consistent
    value = rgb * weight[..., None] + backing * (1 - (alpha * weight)[..., None])
    return np.where(valid[..., None], np.clip(value, 0, 1), native), valid


class SurfaceRadiance:
    def __init__(self, scene: SceneSpec, backing: SceneSpec, classes: tuple[str, ...]):
        from demo2eval.reconstruction.raster import TriangleProjector

        validate_backing(scene, backing, classes)
        assets = {a.name: a for a in backing.assets}
        self.parts = []
        meshes = []
        for instance in backing.instances:
            asset = assets[instance.asset]
            if asset.class_label not in classes:
                continue
            transform = matrix(instance.pose)
            mesh, _ = geometry(asset)
            meshes.append(Mesh(mesh.vertices @ transform[:3, :3].T + transform[:3, 3], mesh.faces))
            texture = None
            if asset.material and asset.material.texture:
                texture = np.asarray(Image.open(asset.material.texture).convert("RGB")) / 255
                if asset.material.uv_extent_m is None:
                    raise ValueError("surface-radiance textures require explicit object-fixed UVs")
            self.parts.append((asset, np.linalg.inv(transform), texture))
        self.projector = TriangleProjector(meshes, labels=tuple(range(1, len(meshes) + 1)))

    def render(self, pose, intrinsics, resolution):
        width, height = resolution
        fx, fy, cx, cy = intrinsics
        depth, labels = self.projector.depth(pose, intrinsics, resolution)
        yy, xx = np.mgrid[:height, :width]
        local = np.stack(((xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy, np.ones_like(xx)), -1)
        camera = matrix(pose)
        world = (local * depth[..., None]) @ camera[:3, :3].T + camera[:3, 3]
        rgb = np.zeros((height, width, 3), np.float32)
        for index, (asset, inverse, texture) in enumerate(self.parts, 1):
            selected = labels == index
            if not selected.any():
                continue
            if texture is None:
                rgb[selected] = asset.color_rgb
                continue
            points = world[selected] @ inverse[:3, :3].T + inverse[:3, 3]
            uv = texture_uv(points, asset.material, upper_left=True)
            # These atlases cover one cited physical surface; no repeated camera images.
            rgb[selected] = sample_atlas(texture, uv)
        return rgb, depth
