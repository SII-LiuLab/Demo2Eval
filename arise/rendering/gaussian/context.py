"""Observed static context support and fixed-camera temporal completion.

Masks select fitting evidence, never surface geometry. Completion copies observed RGB
from fitting times of the same stationary camera; missing pixels remain unknown.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from arise.domain.protocol import ImageFitPlan


def _fitting_names(names, plan: ImageFitPlan) -> tuple[str, ...]:
    names = tuple(map(str, names))
    if not names or len(set(names)) != len(names) or not set(names) <= set(plan.fitting):
        raise ValueError("context preparation accepts unique, explicitly fitting observations")
    return names


def static_support(
    samples: Mapping,
    masks: Mapping,
    *,
    plan: ImageFitPlan,
    exclude_prompts: Sequence[str],
    dilation_px: int,
    required_visible: Sequence[str] = (),
    required_groups: Sequence[Sequence[str]] = (),
    audit_prompts: Sequence[str] = (),
) -> tuple[np.ndarray, dict]:
    """Exclude only explicitly assigned native/dynamic instances, retaining static RGB.

    `samples` and SAM-style `masks` share ordered source names. Role names are caller
    facts, not defaults inferred from a task. Required visible detections fail explicitly.
    """
    import cv2

    names = _fitting_names(samples["names"], plan)
    if not np.array_equal(samples["names"], masks["names"]):
        raise ValueError("context masks and source observations differ")
    images = samples["images"]
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("context images must be source-aligned uint8 NHW3 RGB")
    if len(images) != len(names) or type(dilation_px) is not int or not 0 <= dilation_px <= 64:
        raise ValueError("context needs matching rows and an explicit pixel dilation")
    prompts = tuple(map(str, masks["prompts"]))
    requested = set(exclude_prompts) | set(audit_prompts)
    if (
        not exclude_prompts
        or len(set(prompts)) != len(prompts)
        or not requested <= set(prompts)
        or not set(required_visible) <= set(exclude_prompts)
        or any(not group or not set(group) <= set(exclude_prompts) for group in required_groups)
    ):
        raise ValueError("context roles require explicit, available segmentation prompts")
    height, width = images.shape[1:3]
    supports, rows = [], []
    for row, name in enumerate(names):
        selected = {}
        for prompt in requested:
            value = masks[f"m_{row}_{prompts.index(prompt)}"]
            if value.dtype != bool or value.shape[1:] != (1, height, width):
                raise ValueError("context instance masks must be boolean M1HW in source pixels")
            selected[prompt] = value[:, 0].any(0)
        absent = [p for p in exclude_prompts if not selected[p].any()]
        if set(absent) & set(required_visible):
            raise ValueError(f"required visible exclusion missing at {name}: {absent}")
        if any(not any(selected[p].any() for p in group) for group in required_groups):
            raise ValueError(f"required foreground group is missing at {name}")
        excluded = np.logical_or.reduce([selected[p] for p in exclude_prompts])
        if dilation_px:
            size = 2 * dilation_px + 1
            excluded = cv2.dilate(excluded.astype(np.uint8), np.ones((size, size), np.uint8))
        support = ~excluded.astype(bool)
        if not support.any():
            raise ValueError(f"no observed static fitting pixels at {name}")
        supports.append(support)
        rows.append(
            {
                "observation": name,
                "fitting_pixels": int(support.sum()),
                "excluded_pixels": int((~support).sum()),
                "empty_exclusion_prompts": absent,
                "region_fit_fraction": {
                    p: float(support[selected[p]].mean()) if selected[p].any() else None
                    for p in audit_prompts
                },
            }
        )
    return np.stack(supports), {
        "scope": "Observed fitting support; segmentation is estimated, not geometry truth",
        "excluded_prompts": list(exclude_prompts),
        "dilation_px": dilation_px,
        "rows": rows,
    }


def fuse_fixed_views(
    samples: Mapping,
    support: np.ndarray,
    *,
    plan: ImageFitPlan,
    camera_ids: Sequence[str],
    fixed_cameras: Sequence[str],
    translation_tolerance_m: float,
    angle_tolerance_rad: float,
) -> dict[str, dict]:
    """Select a real observed RGB donor near the temporal median at each fixed pixel.

    No optical warping, wrist-frame averaging or extrapolation occurs. Each output
    pixel has its original global source-row index, or -1 when never observed.
    """
    names = _fitting_names(samples["names"], plan)
    rgb, transforms, intrinsics = (
        samples["images"],
        samples["world_to_camera"],
        samples["intrinsics"],
    )
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 4
        or rgb.shape[-1] != 3
        or support.shape != rgb.shape[:3]
        or support.dtype != bool
        or len(camera_ids) != len(names)
        or transforms.shape != (len(names), 4, 4)
        or intrinsics.shape != (len(names), 3, 3)
        or not set(fixed_cameras) <= set(camera_ids)
        or not np.isfinite([translation_tolerance_m, angle_tolerance_rad]).all()
        or min(translation_tolerance_m, angle_tolerance_rad) <= 0
    ):
        raise ValueError(
            "fixed-view completion needs aligned RGB, masks, cameras and explicit limits"
        )
    results = {}
    camera_ids = np.asarray(camera_ids)
    for camera in fixed_cameras:
        rows = np.flatnonzero(camera_ids == camera)
        e, k = transforms[rows], intrinsics[rows]
        centers = np.linalg.inv(e)[:, :3, 3]
        relative = e[:, :3, :3] @ e[0, :3, :3].T
        angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
        if (
            np.linalg.norm(centers - centers[0], axis=1).max() > translation_tolerance_m
            or angles.max() > angle_tolerance_rad
            or not np.allclose(k, k[0], rtol=0, atol=1e-8)
        ):
            raise ValueError(f"camera {camera} is not stationary with one unchanged projection")
        valid, images = support[rows], rgb[rows]
        values = np.where(valid[..., None], images.astype(np.float32), np.nan)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            median = np.nanmedian(values, axis=0)
        observed = valid.any(0)
        median[~observed] = 0
        distances = np.abs(images.astype(np.float32) - median).sum(-1)
        distances[~valid] = np.inf
        selected = np.argmin(distances, axis=0)
        yy, xx = np.indices(observed.shape)
        completed = images[selected, yy, xx].copy()
        completed[~observed] = 0
        donor = np.where(observed, rows[selected], -1).astype(np.int32)
        results[str(camera)] = {
            "rgb": completed,
            "observed": observed,
            "source_row": donor,
            "observation_count": valid.sum(0, dtype=np.uint16),
        }
    return results
