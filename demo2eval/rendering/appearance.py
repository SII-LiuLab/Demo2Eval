"""Recover object-fixed surface appearance and preserve unobserved-area uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Claim, MaterialSpec, Pose, SceneSpec
from demo2eval.reconstruction.calibration import project, ray_plane
from demo2eval.reconstruction.geometry import curtain_offset


def fuse_views(
    colors: np.ndarray,
    visibility: np.ndarray,
    quality: np.ndarray,
    camera_ids: np.ndarray,
    anchor: int,
    *,
    quantile: float = 0.5,
    normalize_exposure: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Fuse static, object-fixed texels; no view-dependent material survives the bake."""
    if (
        colors.shape[:-1] != visibility.shape
        or colors.shape[-1] != 3
        or quality.shape != visibility.shape
        or len(camera_ids) != len(colors)
        or not 0 <= quantile <= 1
        or anchor not in camera_ids
    ):
        raise ValueError(
            "surface fusion needs aligned RGB, visibility, quality and camera identities"
        )
    if (
        not np.isfinite(colors).all()
        or np.any((colors < 0) | (colors > 255))
        or not np.isfinite(quality).all()
        or np.any(quality < 0)
    ):
        raise ValueError("surface samples and footprint quality must be finite and nonnegative")

    cameras = np.unique(camera_ids)
    views, weights, support = [], [], []
    for camera in cameras:
        selected = camera_ids == camera
        valid = visibility[selected]
        samples = np.sort(np.where(valid[..., None], colors[selected], np.inf), axis=0)
        # Short temporal stacks can be reduced in arrays; nanquantile otherwise
        # invokes a separate Python reduction for millions of surface texels.
        position = np.maximum(valid.sum(0) - 1, 0) * quantile
        low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
        first = np.take_along_axis(samples, low[None, ..., None], axis=0)[0]
        second = np.take_along_axis(samples, high[None, ..., None], axis=0)[0]
        observed = valid.any(0)
        first[~observed], second[~observed] = 0, 0
        value = first + (second - first) * (position - low)[..., None]
        value[~observed] = np.nan
        views.append(value)
        weights.append(np.max(np.where(valid, quality[selected], 0), axis=0))
        support.append(observed)
    views, weights, support = np.asarray(views), np.asarray(weights), np.asarray(support)
    gains = np.ones((len(cameras), 3))
    anchor_row = list(cameras).index(anchor)

    def linear(rgb):
        value = rgb / 255
        return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)

    if normalize_exposure:
        reference = linear(views[anchor_row])
        for index, rgb in enumerate(views):
            overlap = support[index] & support[anchor_row]
            if index == anchor_row:
                continue
            if overlap.sum() < 32:
                raise ValueError("exposure estimation needs at least 32 common surface texels")
            current = linear(rgb)
            gains[index] = np.median((reference[overlap] + 0.005) / (current[overlap] + 0.005), 0)
            if np.any((gains[index] < 0.5) | (gains[index] > 2)):
                raise ValueError("cross-view colors exceed the bounded exposure model")
            adjusted = np.clip(current * gains[index], 0, 1)
            views[index] = 255 * np.where(
                adjusted <= 0.0031308, adjusted * 12.92, 1.055 * adjusted ** (1 / 2.4) - 0.055
            )
    winner = weights.argmax(0)
    fused = np.take_along_axis(views, winner[None, ..., None], axis=0)[0]
    observed = support.any(0)
    dominant = cameras[winner].astype(np.int16)
    dominant[~observed] = -1
    return (
        np.nan_to_num(fused).clip(0, 255).astype(np.uint8),
        observed,
        {
            "camera_ids": cameras,
            "dominant_camera": dominant,
            "exposure_gain_rgb": gains,
            "camera_coverage": support.mean(axis=tuple(range(1, support.ndim))),
        },
    )


def fit_support(
    scene: SceneSpec, samples: Path, masks: Path, anchor: str, instance_name: str
) -> SceneSpec:
    data = np.load(samples, allow_pickle=False)
    seg = np.load(masks, allow_pickle=False)
    if not np.array_equal(data["names"], seg["names"]):
        raise ValueError("support images and masks refer to different frames")
    row = next(
        i for i, n in enumerate(data["names"]) if str(n).split("/")[1:] == [scene.case, anchor, "0"]
    )
    prediction = seg[f"m_{row}_{list(seg['prompts']).index('table')}"]
    if not len(prediction):
        raise ValueError("no observed support mask")
    mask = prediction.any(0).squeeze().astype(np.uint8)
    contour = max(
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea
    )
    border = cv2.convexHull(contour).reshape(-1, 2)
    sensor = next(s for s in scene.sensors if s.name == anchor)
    instance = next(i for i in scene.instances if i.name == instance_name)
    asset = next(a for a in scene.assets if a.name == instance.asset)
    if sensor.motion != "fixed" or asset.shape != "box":
        raise ValueError("support fitting needs a fixed camera and planar box face")
    if not np.allclose(
        Rotation.from_quat(instance.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
    ):
        raise ValueError("support fitting needs a horizontal top plane")
    height = instance.pose.position_m[2] + asset.dimensions_m[2] / 2
    points = np.array([ray_plane(p, sensor.pose, sensor.intrinsics, height) for p in border])
    local = Rotation.from_quat(instance.pose.quaternion_xyzw).inv().apply(points)
    low, high = local[:, :2].min(0), local[:, :2].max(0)
    center = np.r_[(high + low) / 2, instance.pose.position_m[2]]
    center = Rotation.from_quat(instance.pose.quaternion_xyzw).apply(center)
    claim = Claim(
        kind="estimated",
        source=f"{scene.case}/{anchor}/SAM3-support",
        note="visible planar support bounds; clipped edges and plane height remain uncertain",
    )
    dimensions = (*tuple(high - low), asset.dimensions_m[2])
    assets = tuple(
        a.model_copy(update={"dimensions_m": dimensions, "provenance": claim})
        if a.name == asset.name
        else a
        for a in scene.assets
    )
    instances = tuple(
        i.model_copy(update={"pose": i.pose.model_copy(update={"position_m": tuple(center)})})
        if i.name == instance_name
        else i
        for i in scene.instances
    )
    return scene.model_copy(
        update={"assets": assets, "instances": instances, "version": "support-silhouette-1"}
    )


def bake_surface(
    scene: SceneSpec,
    samples: Path,
    masks: Path,
    destination: Path,
    anchor: str,
    instance_name: str,
    size: tuple[int, int] = (1024, 1024),
    prompt: str = "table",
    *,
    cameras: tuple[str, ...] | None = None,
    pose_at: Callable[[str, int], Pose] | None = None,
    aggregation: Literal["median", "unshadowed"] = "median",
    normalize_exposure: bool = False,
):
    data = np.load(samples, allow_pickle=False)
    segmentation = np.load(masks, allow_pickle=False)
    images = data["images"]
    if not np.array_equal(data["names"], segmentation["names"]):
        raise ValueError("surface images and masks refer to different frames")
    row = next(
        (
            i
            for i, name in enumerate(data["names"])
            if str(name).split("/")[1:] == [scene.case, anchor, "0"]
        ),
        None,
    )
    if row is None:
        raise ValueError("surface baking needs a declared fitting frame")
    sensors = {s.name: s for s in scene.sensors}
    selected_cameras = cameras or (anchor,)
    if anchor not in selected_cameras or not set(selected_cameras).issubset(sensors):
        raise ValueError("surface cameras must include the declared anchor and known sensors")
    if any(sensors[name].motion != "fixed" for name in selected_cameras) and pose_at is None:
        raise ValueError("moving-camera surface baking needs a pose at each image timestamp")
    instance = next(i for i in scene.instances if i.name == instance_name)
    asset = next(a for a in scene.assets if a.name == instance.asset)
    if asset.shape not in {"box", "curtain"}:
        raise ValueError("surface baker supports box tops and folded curtains")
    column = list(segmentation["prompts"]).index(prompt)
    predicted = segmentation[f"m_{row}_{column}"]
    if len(predicted) == 0:
        raise ValueError("support reference missing")
    width, height = size
    x, y, z = asset.dimensions_m
    # Image row zero corresponds to UV v=1; the texture belongs to the physical face.
    if asset.shape == "box":
        xx, yy = np.meshgrid(np.linspace(-x / 2, x / 2, width), np.linspace(y / 2, -y / 2, height))
        local = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z / 2)))
        axes, extent = (0, 1), (x, y)
    else:
        yy, zz = np.meshgrid(np.linspace(-y / 2, y / 2, width), np.linspace(z / 2, -z / 2, height))
        xx = curtain_offset(yy, zz, z, asset.parameters)
        local = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
        axes, extent = (1, 2), (y, z)
    world = Rotation.from_quat(instance.pose.quaternion_xyzw).apply(local)
    world += np.asarray(instance.pose.position_m)
    colors, visibility, quality, identities, used_rows = [], [], [], [], []
    rows = [
        i
        for i, n in enumerate(data["names"])
        if str(n).split("/")[1] == scene.case and str(n).split("/")[2] in selected_cameras
    ]
    for index in rows:
        _, _, name, frame = str(data["names"][index]).split("/")
        sensor = sensors[name]
        if any(sensor.distortion):
            raise ValueError("select a distortion-aware baker for nonzero camera distortion")
        pose = pose_at(name, int(frame)) if pose_at else sensor.pose
        pixels, positive = project(world, pose, sensor.intrinsics)
        pixels[~positive] = -1000
        maps = pixels.reshape(height, width, 2).astype(np.float32)
        prediction = segmentation[f"m_{index}_{column}"]
        if not len(prediction):
            continue
        mask = cv2.erode(prediction.any(0).squeeze().astype(np.uint8), np.ones((7, 7), np.uint8))
        for other in range(len(segmentation["prompts"])):
            if other == column:
                continue
            foreground = segmentation[f"m_{index}_{other}"]
            if len(foreground):
                mask[
                    cv2.dilate(
                        foreground.any(0).squeeze().astype(np.uint8), np.ones((3, 3), np.uint8)
                    )
                    > 0
                ] = 0
        valid = cv2.remap(mask, maps[..., 0], maps[..., 1], cv2.INTER_NEAREST) > 0
        rgb = cv2.remap(images[index], maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
        delta = np.asarray(pose.position_m) - world
        distance = np.linalg.norm(delta, axis=1)
        normal = Rotation.from_quat(instance.pose.quaternion_xyzw).apply(
            [0, 0, 1] if asset.shape == "box" else [-1, 0, 0]
        )
        cosine = delta @ normal / np.maximum(distance, 1e-6)
        if asset.shape == "curtain":
            cosine = np.abs(cosine)
        footprint = (
            np.prod(sensor.intrinsics[:2]) * np.maximum(cosine, 0) / np.maximum(distance**2, 1e-12)
        ).reshape(height, width)
        valid &= positive.reshape(height, width) & (footprint > 0)
        colors.append(rgb.astype(np.float32))
        visibility.append(valid)
        quality.append(footprint)
        identities.append(selected_cameras.index(name))
        used_rows.append(index)
    if not colors:
        raise ValueError("no visible surface observations; select another reconstruction method")
    rgb, observed, fusion = fuse_views(
        np.asarray(colors),
        np.asarray(visibility),
        np.asarray(quality),
        np.asarray(identities),
        selected_cameras.index(anchor),
        quantile=0.75 if aggregation == "unshadowed" else 0.5,
        normalize_exposure=normalize_exposure,
    )
    if observed.mean() < 0.3:
        raise ValueError("less than 30 percent of the proposed surface is observed")
    # Nearest observed texels fill hidden areas; no invented detail becomes measured evidence.
    _, nearest = cv2.distanceTransformWithLabels(
        (~observed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    known = rgb[observed]
    filled = known[nearest - 1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(filled).save(destination)
    np.savez_compressed(
        destination.with_suffix(".npz"),
        observed=observed,
        source_frames=data["names"][used_rows],
        camera_names=np.asarray(selected_cameras),
        **fusion,
    )
    material = MaterialSpec(
        texture=destination.resolve(),
        uv_axes=axes,
        uv_extent_m=extent,
        roughness=0.65,
        provenance=Claim(
            kind="estimated",
            source=str(data["names"][row]),
            note=f"{aggregation} object-fixed radiance from {len(selected_cameras)} cameras; "
            "unobserved texels use nearest observed priors",
        ),
    )
    assets = tuple(
        a.model_copy(update={"material": material}) if a.name == asset.name else a
        for a in scene.assets
    )
    return scene.model_copy(update={"assets": assets, "version": "surface-appearance-1"})


def export_planar_support_visual(
    scene: SceneSpec,
    instance_name: str,
    footprint: np.ndarray,
    destination: Path,
    *,
    grid_size: int = 192,
) -> SceneSpec:
    """Display an explicit atlas footprint while preserving the support's collider.

    Use after bake_surface for a static box top. The caller owns footprint evidence,
    including any extrapolation; this function neither infers nor fills hidden areas.
    The GLB stays object-fixed, in metres, and may expose less than the collision proxy.
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial

    from demo2eval.adapters.geometry.visual import Y_TO_Z

    instance = next(i for i in scene.instances if i.name == instance_name)
    asset = next(a for a in scene.assets if a.name == instance.asset)
    material = asset.material
    if (
        asset.dynamic
        or asset.shape != "box"
        or asset.surface_bands
        or material is None
        or material.texture is None
        or material.uv_axes != (0, 1)
        or material.uv_extent_m != asset.dimensions_m[:2]
    ):
        raise ValueError("select a static box top with its baked planar atlas")
    with Image.open(material.texture) as source:
        texture = source.convert("RGB")
    if (
        footprint.dtype != np.bool_
        or footprint.shape != texture.size[::-1]
        or not footprint.any()
        or not 2 <= grid_size <= 512
        or destination.suffix.lower() != ".glb"
    ):
        raise ValueError("support visual needs a nonempty bool atlas footprint and GLB output")
    x, y, height = asset.dimensions_m
    u, v = np.meshgrid(np.linspace(0, 1, grid_size), np.linspace(1, 0, grid_size))
    vertices = np.column_stack(
        ((u.ravel() - 0.5) * x, (v.ravel() - 0.5) * y, np.full(u.size, height / 2))
    )
    cells = cv2.resize(
        footprint.astype(np.uint8),
        (grid_size - 1, grid_size - 1),
        interpolation=cv2.INTER_AREA,
    )
    row, column = np.where(cells > 0)
    index = row * grid_size + column
    faces = np.concatenate(
        (
            np.column_stack((index, index + grid_size, index + 1)),
            np.column_stack((index + 1, index + grid_size, index + grid_size + 1)),
        )
    )
    if not len(faces):
        raise ValueError("support footprint is smaller than the requested visual grid")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack((u.ravel(), v.ravel())),
        material=PBRMaterial(
            name="observed_support",
            baseColorTexture=texture,
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=material.metallic,
            roughnessFactor=material.roughness,
            doubleSided=True,
        ),
    )
    mesh.remove_unreferenced_vertices()
    mesh.apply_transform(np.linalg.inv(Y_TO_Z))
    destination.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(destination)
    replacement = asset.model_copy(
        update={"visual_asset": destination.resolve(), "material": None}
    )
    return scene.model_copy(
        update={
            "assets": tuple(replacement if a.name == asset.name else a for a in scene.assets)
        }
    )
