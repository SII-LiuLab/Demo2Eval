"""Optional rectified stereo priors with explicit calibration uncertainty."""

from __future__ import annotations

import cv2
import numpy as np


def rectified_depth(
    left: np.ndarray,
    right: np.ndarray,
    *,
    focal_px: float,
    baseline_m: float,
    baseline_uncertainty_m: float,
    disparity_uncertainty_px: float = 2.0,
    disparities: int = 192,
) -> dict[str, np.ndarray]:
    """Use SGBM and left/right agreement; rejected pixels stay unknown.

    Images must already be rectified. The caller supplies camera evidence, including
    baseline uncertainty and any residual principal-point/disparity uncertainty.
    This produces an estimated depth interval, never independent geometry truth.
    """
    if (
        left.dtype != np.uint8
        or right.dtype != np.uint8
        or left.shape != right.shape
        or left.ndim != 3
        or left.shape[2] != 3
        or disparities % 16
        or disparities < 16
        or disparities >= left.shape[1]
        or not np.isfinite(
            [focal_px, baseline_m, baseline_uncertainty_m, disparity_uncertainty_px]
        ).all()
        or not 0 <= baseline_uncertainty_m < baseline_m
        or not focal_px > 0
        or not disparity_uncertainty_px >= 0
    ):
        raise ValueError(
            "rectified RGB pairs need aligned uint8 images and explicit SI calibration"
        )
    first = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=disparities,
        blockSize=5,
        P1=8 * 25,
        P2=32 * 25,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = matcher.compute(first, second).astype(np.float32) / 16
    reverse = matcher.compute(np.fliplr(second), np.fliplr(first)).astype(np.float32) / 16
    reverse = np.fliplr(reverse)
    yy, xx = np.mgrid[:first.shape[0], :first.shape[1]]
    other_x = np.rint(xx - disparity).astype(int)
    inside = (other_x >= 0) & (other_x < first.shape[1])
    paired = reverse[yy, np.clip(other_x, 0, first.shape[1] - 1)]
    valid = inside & (disparity > 1) & (disparity < disparities - 2)
    valid &= (paired > 1) & (np.abs(paired - disparity) <= 1)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    depth = np.full(first.shape, np.nan, np.float32)
    lower = depth.copy()
    depth[valid] = focal_px * baseline_m / disparity[valid]
    lower[valid] = focal_px * (baseline_m - baseline_uncertainty_m) / (
        disparity[valid] + disparity_uncertainty_px
    )
    return {"depth_m": depth, "lower_m": lower, "valid": valid, "disparity_px": disparity}
