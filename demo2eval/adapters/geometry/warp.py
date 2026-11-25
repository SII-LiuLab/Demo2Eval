"""Optional GPU triangle queries, isolated from simulation and image processing."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import warp as wp

from demo2eval.adapters.geometry.cpu import MetricMeshQuery


@wp.kernel
def _closest(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    closest: wp.array(dtype=wp.vec3),
    signed: wp.array(dtype=wp.float32),
    faces: wp.array(dtype=wp.int32),
):
    index = wp.tid()
    point = points[index]
    query = wp.mesh_query_point_no_sign(mesh, point, 1000000.0)
    if query.result:
        position = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        closest[index] = position
        signed[index] = wp.length(point - position)
        faces[index] = query.face
    else:
        faces[index] = -1


class WarpQuery(MetricMeshQuery):
    def __init__(self, mesh):
        super().__init__(mesh)
        cache = os.environ.get("DEMO2EVAL_GEOMETRY_CACHE")
        if cache is None:
            raise ValueError("the GPU query tool needs an explicit writable kernel cache")
        Path(cache).mkdir(parents=True, exist_ok=True)
        wp.config.kernel_cache_dir = cache
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("the selected GPU mesh-query capability has no CUDA device")
        self.device = "cuda:0"
        self.vertices = wp.array(
            np.asarray(self.source.vertices, np.float32),
            dtype=wp.vec3,
            device=self.device,
        )
        self.indices = wp.array(
            np.asarray(mesh.faces, np.int32).ravel(), dtype=wp.int32, device=self.device
        )
        self.mesh = wp.Mesh(points=self.vertices, indices=self.indices)
        self.cached_points = self.cached_result = None

    def _query(self, points):
        points = np.asarray(points, np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("mesh-query points must be a finite Nx3 array in metres")
        if self.cached_points is not None and np.array_equal(points, self.cached_points):
            return self.cached_result
        # Normalize tiny CAD features for fixed-tolerance GPU triangle routines.
        local = np.asarray((points - self.origin) * self.unit_scale, np.float32)
        samples = wp.array(local, dtype=wp.vec3, device=self.device)
        positions = wp.empty(len(points), dtype=wp.vec3, device=self.device)
        signed = wp.empty(len(points), dtype=wp.float32, device=self.device)
        faces = wp.empty(len(points), dtype=wp.int32, device=self.device)
        wp.launch(
            _closest,
            dim=len(points),
            inputs=[self.mesh.id, samples, positions, signed, faces],
            device=self.device,
        )
        result = positions.numpy().astype(float), signed.numpy().astype(float), faces.numpy()
        if np.any(result[2] < 0) or not np.isfinite(result[1]).all():
            raise RuntimeError("GPU mesh query failed to locate a valid source triangle")
        import trimesh

        # Use the conditioned reference face/ray convention for signed distances.
        closest, distances, triangle = result
        query_points = (np.asarray(points, float) - self.origin) * self.unit_scale
        normals = self.source.face_normals[triangle]
        triangles = self.source.triangles[triangle]
        projection = (
            query_points
            - normals * np.sum((query_points - triangles[:, 0]) * normals, axis=1)[:, None]
        )
        barycentric = trimesh.triangles.points_to_barycentric(triangles, projection)
        nonzero = distances > trimesh.constants.tol.merge
        on_face = nonzero & (
            (barycentric >= -trimesh.constants.tol.merge)
            & (barycentric <= 1 + trimesh.constants.tol.merge)
        ).all(axis=1)
        signed_distance = distances.copy()
        signed_distance[on_face] *= -np.sign(
            np.sum(normals[on_face] * (query_points[on_face] - projection[on_face]), axis=1)
        )
        other = nonzero & ~on_face
        if other.any():
            signed_distance[other] *= (
                self.source.ray.contains_points(query_points[other]).astype(int) * 2 - 1
            )
        result = (
            closest / self.unit_scale + self.origin,
            signed_distance / self.unit_scale,
            triangle,
        )
        self.cached_points, self.cached_result = points.copy(), result
        return result

    def signed_distance(self, points):
        return self._query(points)[1]

    def on_surface(self, points):
        position, signed, faces = self._query(points)
        return position, abs(signed), faces
