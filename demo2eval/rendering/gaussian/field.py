"""Static metric Gaussians and conservative hybrid rendering, outside the physics runtime.

gsplat / torch are optional tool dependencies. A splat is an appearance estimate, never a
collider or an independently validated world. All cameras use the same metric cloud.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def configure_toolkit(root: Path):
    """Use a standard CUDA toolkit or the local overlay before importing the JIT backend."""
    root = root.resolve()
    toolkit = root / "cuda"
    ninja = [p for p in (root / "site").glob("ninja-*.data/scripts") if (p / "ninja").is_file()]
    if (root / "bin/nvcc").is_file():
        toolkit = root
        ninja = [Path(executable).parent] if (executable := shutil.which("ninja")) else []
    if not (toolkit / "bin/nvcc").is_file() or len(ninja) != 1:
        raise ValueError("configure a CUDA toolkit with nvcc and a single Ninja installation")
    if "torch.utils.cpp_extension" in sys.modules:
        raise ValueError("configure the isolated toolkit before importing the CUDA JIT backend")
    os.environ["CUDA_HOME"] = str(toolkit)
    os.environ["PATH"] = os.pathsep.join((str(toolkit / "bin"), str(ninja[0]), os.environ["PATH"]))
    if toolkit != root:
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(root / "cache"))
    os.environ["MAX_JOBS"] = "1"


@dataclass(frozen=True)
class GaussianCloud:
    means_m: np.ndarray
    quaternions_wxyz: np.ndarray
    scales_m: np.ndarray
    opacity: np.ndarray
    colors_srgb: np.ndarray
    world_frame: str = field(kw_only=True)
    sh_rest: np.ndarray | None = field(default=None, kw_only=True)
    sh_dc: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.world_frame, str) or not self.world_frame.strip():
            raise ValueError("Gaussian coordinates require an explicit world frame")
        count = len(self.means_m)
        for name, shape in (
            ("means_m", (count, 3)),
            ("quaternions_wxyz", (count, 4)),
            ("scales_m", (count, 3)),
            ("opacity", (count,)),
            ("colors_srgb", (count, 3)),
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, np.ndarray)
                or not count
                or value.shape != shape
                or not np.issubdtype(value.dtype, np.number)
                or not np.isrealobj(value)
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Gaussian {name} must be a finite nonempty {shape} array")
        if np.any(self.scales_m <= 0):
            raise ValueError("Gaussian scales must be positive metres")
        if not np.allclose(np.linalg.norm(self.quaternions_wxyz, axis=1), 1, atol=1e-5):
            raise ValueError("Gaussian rotations must be normalized wxyz quaternions")
        if any(np.any((x < 0) | (x > 1)) for x in (self.opacity, self.colors_srgb)):
            raise ValueError("Gaussian opacity and sRGB channels must lie in [0, 1]")
        if self.sh_rest is not None and (
            not isinstance(self.sh_rest, np.ndarray)
            or self.sh_rest.ndim != 3
            or self.sh_rest.shape[0] != count
            or self.sh_rest.shape[1] not in (0, 3, 8, 15)
            or self.sh_rest.shape[2] != 3
            or not np.issubdtype(self.sh_rest.dtype, np.number)
            or not np.isrealobj(self.sh_rest)
            or not np.isfinite(self.sh_rest).all()
        ):
            raise ValueError("SH residuals need finite Nx{0,3,8,15}x3 coefficients")
        if self.sh_dc is not None and (
            self.sh_rest is None
            or not isinstance(self.sh_dc, np.ndarray)
            or self.sh_dc.shape != (count, 3)
            or not np.issubdtype(self.sh_dc.dtype, np.number)
            or not np.isrealobj(self.sh_dc)
            or not np.isfinite(self.sh_dc).all()
        ):
            raise ValueError("raw SH DC needs finite Nx3 coefficients and explicit SH residuals")

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        values = {k: v for k, v in vars(self).items() if v is not None}
        version = "metric-static-gaussians-2"
        if self.sh_rest is not None:
            version = (
                "metric-static-gaussians-4"
                if self.sh_dc is not None
                else "metric-static-gaussians-3"
            )
        np.savez_compressed(path, version=version, units="metres", **values)

    def overlaps_box(self, center, rotation, lower, upper) -> np.ndarray:
        """Conservative 3-sigma footprint overlap in a metric box's oriented axes."""
        lower, upper = np.asarray(lower), np.asarray(upper)
        result = np.zeros(len(self.means_m), bool)
        for first in range(0, len(result), 131072):
            window = slice(first, first + 131072)
            means = (self.means_m[window] - center) @ rotation
            axes = Rotation.from_quat(self.quaternions_wxyz[window], scalar_first=True).as_matrix()
            radius = 3 * np.linalg.norm(
                (rotation.T @ axes) * self.scales_m[window, None, :], axis=-1
            )
            result[window] = ((means + radius >= lower) & (means - radius <= upper)).all(axis=1)
        return result

    @classmethod
    def load(cls, path: Path, *, expected_frame: str):
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["version"])
                not in {
                    "metric-static-gaussians-2",
                    "metric-static-gaussians-3",
                    "metric-static-gaussians-4",
                }
                or str(data["units"]) != "metres"
            ):
                raise ValueError("unknown Gaussian format or metric gauge")
            if str(data["world_frame"]) != expected_frame:
                raise ValueError("Gaussian and camera world frames differ")
            if (str(data["version"]) != "metric-static-gaussians-2") != ("sh_rest" in data):
                raise ValueError("Gaussian format version contradicts its SH payload")
            if (str(data["version"]) == "metric-static-gaussians-4") != ("sh_dc" in data):
                raise ValueError("Gaussian format version contradicts its raw DC payload")
            return cls(
                **{
                    name: data[name].copy()
                    for name in cls.__dataclass_fields__
                    if name not in {"world_frame", "sh_rest", "sh_dc"}
                },
                world_frame=expected_frame,
                sh_rest=data["sh_rest"].copy() if "sh_rest" in data else None,
                sh_dc=data["sh_dc"].copy() if "sh_dc" in data else None,
            )

    def ply(self, path: Path):
        """Standard 3DGS PLY: log scales, opacity logits, channel-major SH residuals."""
        names = (
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        )
        clipped = np.clip(self.opacity, 1e-6, 1 - 1e-6)
        residual = (
            ()
            if self.sh_rest is None
            else (self.sh_rest.transpose(0, 2, 1).reshape(len(self.means_m), -1),)
        )
        if residual:
            names = (*names[:9], *(f"f_rest_{i}" for i in range(residual[0].shape[1])), *names[9:])
        values = np.column_stack(
            (
                self.means_m,
                np.zeros_like(self.means_m),
                self.sh_dc
                if self.sh_dc is not None
                else (self.colors_srgb - 0.5) / 0.28209479177387814,
                *residual,
                np.log(clipped / (1 - clipped)),
                np.log(self.scales_m),
                self.quaternions_wxyz,
            )
        ).astype("<f4")
        header = (
            "ply\nformat binary_little_endian 1.0\ncomment DEMO2EVAL metres static appearance\n"
            f"element vertex {len(values)}\n"
            + "".join(f"property float {name}\n" for name in names)
            + "end_header\n"
        )
        path.write_bytes(header.encode("ascii") + values.tobytes())


def camera_arrays(world_to_camera, intrinsics):
    """Validate OpenCV x-right, y-down, z-forward poses without silently reorienting them."""
    transform, k = np.asarray(world_to_camera), np.asarray(intrinsics)
    if (
        transform.shape != (4, 4)
        or k.shape != (3, 3)
        or not np.isfinite(transform).all()
        or not np.isfinite(k).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("splat camera needs a rigid metric world-to-CV pose and pinhole K")
    return transform.astype(np.float32), k.astype(np.float32)


class GaussianRenderer:
    def __init__(
        self, cloud: GaussianCloud, device: str = "cuda", *, rasterize_mode: str = "antialiased"
    ):
        import torch

        if rasterize_mode not in {"classic", "antialiased"}:
            raise ValueError("rasterization profile must be classic or antialiased")
        self.values = {
            name: torch.as_tensor(value, dtype=torch.float32, device=device)
            for name, value in vars(cloud).items()
            if name != "world_frame" and value is not None
        }
        self.world_frame = cloud.world_frame
        self.device = device
        self.rasterize_mode = rasterize_mode
        self.colors = self.values["colors_srgb"]
        self.sh_degree = None
        if "sh_rest" in self.values:
            dc = self.values.get("sh_dc", (self.colors - 0.5) / 0.28209479177387814)
            self.colors = torch.cat((dc[:, None], self.values["sh_rest"]), dim=1)
            self.sh_degree = int(round(self.colors.shape[1] ** 0.5)) - 1

    def render(self, world_to_camera, intrinsics, resolution, *, world_frame: str):
        import torch
        from gsplat import rasterization

        if world_frame != self.world_frame:
            raise ValueError("Gaussian and camera world frames differ")
        transform, k = camera_arrays(world_to_camera, intrinsics)
        width, height = resolution
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in resolution):
            raise ValueError("splat image dimensions must be positive integers")
        values = self.values
        colors, degree = self.colors, self.sh_degree
        with torch.no_grad():
            image, alpha, _ = rasterization(
                means=values["means_m"],
                quats=values["quaternions_wxyz"],
                scales=values["scales_m"],
                opacities=values["opacity"],
                colors=colors,
                sh_degree=degree,
                viewmats=torch.as_tensor(transform[None], device=self.device),
                Ks=torch.as_tensor(k[None], device=self.device),
                width=width,
                height=height,
                render_mode="RGB+ED",
                packed=False,
                rasterize_mode=self.rasterize_mode,
            )
        # Saturate display RGB consistently with fitting; SH can extrapolate above unit colour.
        rgb = (
            torch.minimum(image[0, ..., :3], alpha[0]) if degree is not None else image[0, ..., :3]
        )
        return (
            rgb.cpu().numpy(),
            alpha[0, ..., 0].cpu().numpy(),
            image[0, ..., 3].cpu().numpy(),
        )


def composite_background(
    native_rgb, replaceable, splat_rgb, alpha, depth_m, surface_depth_m, *, tolerance_m=0.02
):
    """Replace only declared opaque static pixels supported by a nearby 3D surface.

    RGB is premultiplied sRGB from gsplat. Non-static pixels (including transparent task
    objects) remain exactly native. This preserves their original transport, not a new
    physically accurate refraction of the splat. Such output is labelled hybrid/diagnostic.
    """
    h, w = native_rgb.shape[:2]
    if (
        native_rgb.shape != (h, w, 3)
        or native_rgb.dtype != np.uint8
        or splat_rgb.shape != (h, w, 3)
        or replaceable.shape != (h, w)
        or replaceable.dtype != np.bool_
        or any(x.shape != (h, w) for x in (alpha, depth_m, surface_depth_m))
    ):
        raise ValueError("hybrid layers need aligned native RGB, static mask and metric z depths")
    if (
        not np.isfinite(splat_rgb).all()
        or not np.isfinite(alpha).all()
        or np.any((alpha < 0) | (alpha > 1))
        or np.any(splat_rgb < 0)
        or np.any(splat_rgb > alpha[..., None] + 1e-5)
        or not np.isfinite(tolerance_m)
        or tolerance_m <= 0
    ):
        raise ValueError("hybrid colours, opacity and metric tolerance must be valid")
    supported = (
        replaceable
        & np.isfinite(depth_m)
        & np.isfinite(surface_depth_m)
        & (depth_m > 0)
        & (surface_depth_m > 0)
        & (np.abs(depth_m - surface_depth_m) <= tolerance_m)
    )
    result = native_rgb.copy()
    mixed = splat_rgb + native_rgb.astype(float) / 255 * (1 - alpha[..., None])
    result[supported] = np.uint8(np.rint(np.clip(mixed[supported], 0, 1) * 255))
    return result, supported


def blend_static_appearance(
    native, premultiplied, alpha, replaceable, *, transition=None, backend="numpy"
):
    """Shared training/export rule for a diagnostic static appearance layer.

    This confidence-gated fallback is not a physical refraction/secondary-ray renderer.
    The caller supplies native static semantics and independently bounded room geometry.
    """
    if backend == "numpy":
        module, boolean = np, np.bool_
        clip = np.clip
    elif backend == "torch":
        import torch

        module, boolean = torch, torch.bool
        clip = torch.clamp
    else:
        raise ValueError("unknown static-layer array backend")
    if transition is not None and (
        transition.shape != alpha.shape
        or not bool(module.isfinite(transition).all())
        or bool((transition < 0).any())
        or bool((transition > 1).any())
    ):
        raise ValueError("static transition requires finite aligned weights in [0,1]")
    if (
        native.ndim != 3
        or native.shape[-1] != 3
        or premultiplied.shape != native.shape
        or alpha.shape != native.shape[:2]
        or replaceable.shape != alpha.shape
        or replaceable.dtype != boolean
    ):
        raise ValueError(
            "static layers require aligned HWC RGB, alpha and boolean native semantics"
        )
    if (
        not bool(module.isfinite(native).all())
        or not bool(module.isfinite(premultiplied).all())
        or not bool(module.isfinite(alpha).all())
        or bool((alpha < 0).any())
        or bool((alpha > 1).any())
        or bool((native < 0).any())
        or bool((native > 1).any())
        or bool((premultiplied < 0).any())
        or bool((premultiplied > alpha[..., None] + 1e-5).any())
    ):
        raise ValueError("static layers require finite [0,1] native RGB and premultiplied splats")
    confidence = clip((alpha - 0.9) / 0.1, 0, 1)
    confidence = (
        confidence.square() * (3 - 2 * confidence)
        if backend == "torch"
        else (confidence**2 * (3 - 2 * confidence))
    )
    if transition is not None:
        confidence = confidence * transition
    effective = alpha * confidence
    value = clip(premultiplied * confidence[..., None] + native * (1 - effective[..., None]), 0, 1)
    return module.where(replaceable[..., None], value, native)
