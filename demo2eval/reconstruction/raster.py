"""Optional metric triangle projection; native RGB remains the independent evaluator."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from demo2eval.adapters.geometry.cpu import query_frame
from demo2eval.reconstruction.geometry import Mesh, merge


@wp.kernel
def draw(
    mesh: wp.uint64,
    origin: wp.vec3,
    rotation: wp.mat33,
    focal: wp.vec2,
    principal: wp.vec2,
    near: wp.float32,
    width: int,
    face_labels: wp.array(dtype=wp.int32),
    pixels: wp.array(dtype=wp.int32),
):
    index = wp.tid()
    x, y = index % width, index // width
    hit = False
    label = 0
    # Pixel coverage preserves thin CAD edges without a screen-space dilation.
    for sample in range(5):
        dx = 0.0
        dy = 0.0
        if sample > 0:
            dx = -0.5
            dy = -0.5
            if sample == 2 or sample == 4:
                dx = 0.5
            if sample == 3 or sample == 4:
                dy = 0.5
        local = wp.vec3(
            (float(x) + dx - principal[0]) / focal[0],
            (float(y) + dy - principal[1]) / focal[1],
            1.0,
        )
        direction = wp.normalize(rotation * local)
        start = origin + direction * near * wp.length(local)
        result = wp.mesh_query_ray(mesh, start, direction, 1000000.0)
        if not hit and result.result:
            label = face_labels[result.face]
            hit = True
    pixels[index] = label


class TriangleProjector:
    def __init__(self, parts: list[Mesh], labels: tuple[int, ...] | None = None):
        if not parts:
            raise ValueError("a triangle projector needs explicit source geometry")
        for part in parts:
            if (
                part.faces.ndim != 2
                or part.faces.shape[1] != 3
                or not len(part.faces)
                or not np.issubdtype(part.faces.dtype, np.integer)
                or part.faces.min() < 0
                or part.faces.max() >= len(part.vertices)
            ):
                raise ValueError("projector faces must be valid source triangle indices")
        mesh = merge(parts)
        self.vertices_m = mesh.vertices.copy()
        self.part_faces = tuple(part.faces.copy() for part in parts)
        offsets = np.r_[0, np.cumsum([len(part.vertices) for part in parts])]
        self.part_slices = tuple(
            slice(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)
        )
        labels = labels if labels is not None else (1,) * len(parts)
        if len(labels) != len(parts) or any(
            isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < 2**31 for n in labels
        ):
            raise ValueError("each source part needs a nonnegative semantic label")
        cache = os.environ.get("DEMO2EVAL_GEOMETRY_CACHE")
        if not cache:
            raise ValueError("the GPU projector requires an explicit kernel cache")
        Path(cache).mkdir(parents=True, exist_ok=True)
        wp.config.kernel_cache_dir = cache
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("the selected projector requires a CUDA device")
        self.origin, self.scale = query_frame(mesh.vertices)
        self.points = wp.array(
            (mesh.vertices - self.origin) * self.scale, dtype=wp.vec3, device="cuda:0"
        )
        self.faces = wp.array(mesh.faces.astype(np.int32).ravel(), dtype=wp.int32, device="cuda:0")
        self.mesh = wp.Mesh(points=self.points, indices=self.faces)
        self.face_labels = wp.array(
            np.concatenate(
                [
                    np.full(len(part.faces), label, dtype=np.int32)
                    for part, label in zip(parts, labels, strict=True)
                ]
            ),
            dtype=wp.int32,
            device="cuda:0",
        )

    def replace_part(self, index: int, part: Mesh):
        """Refit one explicit 3D part; topology and semantic identity remain fixed."""
        if not 0 <= index < len(self.part_slices):
            raise ValueError("projector update refers to an unknown source part")
        span = self.part_slices[index]
        if (
            part.vertices.shape != self.vertices_m[span].shape
            or not np.isfinite(part.vertices).all()
            or not np.array_equal(part.faces, self.part_faces[index])
        ):
            raise ValueError("projector updates need finite vertices and unchanged source topology")
        self.vertices_m[span] = part.vertices
        self.points.assign(np.asarray((self.vertices_m - self.origin) * self.scale, np.float32))
        self.mesh.refit()

    def render_labels(self, pose, k, resolution):
        width, height = resolution
        if (
            any(
                isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
                for n in resolution
            )
            or len(k) != 4
            or not np.isfinite(k).all()
            or min(k[:2]) <= 0
        ):
            raise ValueError(
                "projector needs positive native image dimensions and finite intrinsics"
            )
        output = wp.empty(width * height, dtype=wp.int32, device="cuda:0")
        rotation = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
        wp.launch(
            draw,
            width * height,
            inputs=[
                self.mesh.id,
                wp.vec3(*((np.array(pose.position_m) - self.origin) * self.scale)),
                wp.mat33(*rotation.ravel()),
                wp.vec2(*k[:2]),
                wp.vec2(*k[2:]),
                0.005 * self.scale,  # Match the calibration projector's CV z clipping plane.
                width,
                self.face_labels,
                output,
            ],
            device="cuda:0",
        )
        return output.numpy().reshape(height, width)

    def render(self, pose, k, resolution):
        return self.render_labels(pose, k, resolution) > 0

    def __call__(self, pose, intrinsics, resolution):
        return self.render(pose, intrinsics, resolution)

    def depth(self, pose, k, resolution):
        """Central-ray CV-z depth in metres; estimates from the supplied mesh, not sensors."""
        width, height = resolution
        if (
            any(
                isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
                for n in resolution
            )
            or len(k) != 4
            or not np.isfinite(k).all()
            or min(k[:2]) <= 0
        ):
            raise ValueError("metric depth needs positive resolution and pinhole focal lengths")
        rotation = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
        depth = wp.empty(width * height, dtype=wp.float32, device="cuda:0")
        labels = wp.empty(width * height, dtype=wp.int32, device="cuda:0")
        wp.launch(
            depth_rays,
            width * height,
            inputs=[
                self.mesh.id,
                wp.vec3(*((np.array(pose.position_m) - self.origin) * self.scale)),
                wp.mat33(*rotation.ravel()),
                wp.vec2(*k[:2]),
                wp.vec2(*k[2:]),
                width,
                self.scale,
                self.face_labels,
                depth,
                labels,
            ],
            device="cuda:0",
        )
        return depth.numpy().reshape(height, width), labels.numpy().reshape(height, width)


@wp.kernel
def depth_rays(
    mesh: wp.uint64,
    origin: wp.vec3,
    rotation: wp.mat33,
    focal: wp.vec2,
    principal: wp.vec2,
    width: int,
    scale: float,
    face_labels: wp.array(dtype=wp.int32),
    depths: wp.array(dtype=wp.float32),
    labels: wp.array(dtype=wp.int32),
):
    index = wp.tid()
    local = wp.vec3(
        (float(index % width) + 0.5 - principal[0]) / focal[0],
        (float(index // width) + 0.5 - principal[1]) / focal[1],
        1.0,
    )
    result = wp.mesh_query_ray(mesh, origin, wp.normalize(rotation * local), 1000000.0)
    depths[index] = 0.0
    labels[index] = 0
    if result.result:
        depths[index] = result.t / (wp.length(local) * scale)
        labels[index] = face_labels[result.face]
