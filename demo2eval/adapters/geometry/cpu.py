from __future__ import annotations

import numpy as np


def query_frame(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    vertices = np.asarray(vertices, float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("query meshes need finite Nx3 vertices in metres")
    extent = float(np.ptp(vertices, axis=0).max())
    if extent <= 0:
        raise ValueError("query mesh has zero spatial extent")
    return (vertices.min(0) + vertices.max(0)) / 2, 100.0 / extent
