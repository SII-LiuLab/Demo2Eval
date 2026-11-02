"""Metric convex-solid comparisons, independent of triangulation and redundant vertices."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def surface_error(first: np.ndarray, second: np.ndarray) -> float:
    """Symmetric Hausdorff distance between convex hulls, in the input length unit.

    Distance to a convex solid is convex, so its maximum over another polytope
    occurs at a vertex. Point-to-triangle distances handle edges and corners;
    support-plane distances alone would underestimate those cases.
    """
    arrays = [np.asarray(vertices, float) for vertices in (first, second)]
    if any(
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 4
        or not np.isfinite(vertices).all()
        for vertices in arrays
    ):
        raise ValueError("convex comparison needs finite N-by-3 point sets with volume")
    combined = np.concatenate(arrays)
    scale = float(np.ptp(combined, axis=0).max())
    if scale <= 0:
        raise ValueError("convex comparison needs nonzero three-dimensional volume")
    origin = combined.mean(0)
    points = [(vertices - origin) / scale for vertices in arrays]
    try:
        hulls = [ConvexHull(vertices) for vertices in points]
    except QhullError as error:
        raise ValueError("convex comparison needs nonzero three-dimensional volume") from error
    epsilon = 64 * np.finfo(float).eps

    def directed(vertices, target, hull):
        outside = (vertices @ hull.equations[:, :3].T + hull.equations[:, 3] > epsilon).any(1)
        if not outside.any():
            return 0.0
        queries = vertices[outside]
        triangles = target[hull.simplices]
        a, b, c = (triangles[:, i] for i in range(3))
        normal = hull.equations[:, :3]
        signed = np.einsum("nmi,mi->nm", queries[:, None] - a, normal)
        projected = queries[:, None] - signed[..., None] * normal
        ab, ac = b - a, c - a
        aa, bb, cc = ((ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1))
        delta = projected - a
        u = np.einsum("nmi,mi->nm", delta, ab)
        v = np.einsum("nmi,mi->nm", delta, ac)
        denominator = aa * cc - bb * bb
        s = (cc * u - bb * v) / np.maximum(denominator, 1e-28)
        t = (aa * v - bb * u) / np.maximum(denominator, 1e-28)
        interior = (s >= 0) & (t >= 0) & (s + t <= 1) & (denominator > 1e-28)
        squared = np.where(interior, signed * signed, np.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            parameter = np.einsum("nmi,mi->nm", queries[:, None] - start, edge)
            parameter /= np.maximum((edge * edge).sum(1), 1e-28)
            closest = start + np.clip(parameter, 0, 1)[..., None] * edge
            squared = np.minimum(squared, ((queries[:, None] - closest) ** 2).sum(2))
        return float(np.sqrt(squared.min(1)).max())

    error = max(directed(points[0], points[1], hulls[1]), directed(points[1], points[0], hulls[0]))
    return float((error + epsilon) * scale)
