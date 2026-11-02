"""Conservative semantic support for shared static appearance reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


@dataclass(frozen=True)
class BackgroundSupport:
    observed: np.ndarray
    foreground: np.ndarray
    static_detail: np.ndarray
    native_background_coverage: float | None


def background_support(
    source_background: np.ndarray,
    source_robot: np.ndarray,
    interaction_objects: np.ndarray,
    table: np.ndarray,
    static_detail: np.ndarray,
    native_foreground: np.ndarray,
    native_background: np.ndarray,
    *,
    foreground_margin: int = 17,
    static_guard: int = 65,
) -> BackgroundSupport:
    """Resolve stationary stands mislabeled as robots using independent geometric guards.

    Native background is an estimated support proposal, not source ground truth. Source
    objects/table and native foreground take precedence. Static-detail evidence may repair
    a source robot false positive only well outside the protected interaction silhouette.
    These masks select fitting observations; they are never delivered rendering masks.
    """
    arrays = (
        source_background,
        source_robot,
        interaction_objects,
        table,
        static_detail,
        native_foreground,
        native_background,
    )
    if (
        source_background.ndim != 2
        or not source_background.size
        or any(x.shape != source_background.shape or x.dtype != np.bool_ for x in arrays)
        or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1 or v % 2 == 0
            for v in (foreground_margin, static_guard)
        )
    ):
        raise ValueError("background support needs aligned boolean masks and odd positive margins")

    def dilate(mask, width):
        return maximum_filter(mask, size=width, mode="constant", cval=0)

    protected = dilate(native_foreground | interaction_objects, static_guard)
    supported_detail = dilate(static_detail, 7) & ~protected
    robot = source_robot & ~supported_detail
    foreground = dilate(robot | interaction_objects | native_foreground, foreground_margin)
    tabletop = dilate(table, 11)
    observed = minimum_filter(
        (source_background | native_background | static_detail) & ~foreground & ~tabletop,
        size=5,
        mode="constant",
        cval=0,
    )
    domain = native_background & ~interaction_objects & ~tabletop & ~native_foreground
    coverage = float((observed & domain).sum() / domain.sum()) if domain.any() else None
    return BackgroundSupport(observed, foreground, supported_detail, coverage)
