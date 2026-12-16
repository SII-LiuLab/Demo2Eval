from __future__ import annotations

import numpy as np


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
