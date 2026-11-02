"""Metric mesh queries with size-conditioned internal coordinates."""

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


class MetricMeshQuery:
    """Keep absolute triangle tolerances from changing small CAD geometry."""

    def __init__(self, mesh):
        import trimesh

        self.origin, self.unit_scale = query_frame(mesh.vertices)
        self.source = trimesh.Trimesh(
            (mesh.vertices - self.origin) * self.unit_scale, mesh.faces, process=False
        )
        self.proximity = trimesh.proximity.ProximityQuery(self.source)

    def signed_distance(self, points):
        points = (np.asarray(points, float) - self.origin) * self.unit_scale
        return self.proximity.signed_distance(points) / self.unit_scale

    def on_surface(self, points):
        local = (np.asarray(points, float) - self.origin) * self.unit_scale
        closest, distance, face = self.proximity.on_surface(local)
        return closest / self.unit_scale + self.origin, distance / self.unit_scale, face
