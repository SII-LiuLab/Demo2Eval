from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import yaml
from pydantic import Field, model_validator

from demo2eval.domain.contracts import Contract, Finite, Vec3
from demo2eval.rendering.gaussian.sensor import (
    DEPTH,
    CameraWorker,
    _receive,
    _send,
    _UnixEndpoint,
)


class RasterOcclusion(Contract):
    """Admit closer Gaussian radiance from a documented metric region."""

    occluder_bounds_m: tuple[Vec3, Vec3]
    native_classes: tuple[str, ...] = Field(min_length=1)
    native_max_z_m: Finite
    min_alpha: Finite = Field(default=0.9, gt=0, le=1)
    min_depth_separation_m: Finite = Field(default=0.05, gt=0)

    @model_validator(mode="after")
    def ordered_bounds(self):
        lower, upper = self.occluder_bounds_m
        if any(a >= b for a, b in zip(lower, upper, strict=True)):
            raise ValueError("raster occluder bounds must be ordered metres")
        return self


class RasterRecipe(Contract):
    version: Literal["raster-camera-1"] = "raster-camera-1"
    renderer: Literal["gsplat"] = "gsplat"
    worker_module: ClassVar[str] = "demo2eval.rendering.gaussian.raster_sensor"
    upstream_commit: str
    executable: Path
    source: Path
    toolkit: Path
    libraries: tuple[Path, ...]
    cache: Path
    field: Path
    world_frame: str
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    transition_px: int = Field(default=4, ge=0, le=16)
    foreground_occlusion: RasterOcclusion | None = None
    startup_timeout_s: float = Field(default=180, gt=0, le=600)
    render_timeout_s: float = Field(default=30, gt=0, le=120)
    memory_gib: float = Field(default=12, gt=0)
    max_pixels: int = Field(default=4194304, gt=0)


def read_recipe(path: Path) -> RasterRecipe:
    return RasterRecipe.model_validate(yaml.safe_load(path.read_text()))


def depth_occlusion_mask(native_z, receiver, gaussian, to_world, intrinsics, rule):
    """Check depth order and the near surface's world-space ownership."""
    depth = np.asarray(gaussian["depth_z_m"])
    candidate = (
        receiver
        & np.isfinite(native_z)
        & (native_z > 0)
        & np.isfinite(depth)
        & (depth > 0)
        & (gaussian["alpha"] >= rule.min_alpha)
        & (depth + rule.min_depth_separation_m < native_z)
    )
    y, x = np.nonzero(candidate)
    rays = (
        np.column_stack(
            (
                (x - intrinsics[0, 2]) / intrinsics[0, 0],
                (y - intrinsics[1, 2]) / intrinsics[1, 1],
                np.ones_like(x),
            )
        )
        @ to_world[:3, :3].T
    )
    origin = to_world[:3, 3]
    near = origin + depth[y, x, None] * rays
    native_height = origin[2] + native_z[y, x] * rays[:, 2]
    lower, upper = rule.occluder_bounds_m
    candidate[y, x] = (
        (native_height <= rule.native_max_z_m)
        & np.all(near >= lower, axis=1)
        & np.all(near <= upper, axis=1)
    )
    return candidate


_DERIVED = {".git", "__pycache__", "cache", ".cache", "build", "dist", ".pytest_cache"}
_SOURCE_SUFFIXES = {
    ".py",
    ".so",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".cpp",
    ".c",
    ".cc",
    ".slang",
    ".slangh",
    ".inl",
    ".inc",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".cmake",
    ".txt",
}


def _stable_files(root: Path, *, sources_only=False) -> tuple[Path, ...]:
    if root.name in _DERIVED:
        raise ValueError("derived build/cache directories are not authored environment inputs")
    if root.is_file():
        return (root,)
    if not root.is_dir():
        raise ValueError("missing declared raster source/environment input: " + str(root))
    files = []
    visited = set()
    for directory, dirs, names in os.walk(root, followlinks=True):
        resolved = Path(directory).resolve()
        if resolved in visited:
            dirs[:] = []
            continue
        visited.add(resolved)
        dirs[:] = sorted(d for d in dirs if d not in _DERIVED)
        for name in sorted(names):
            p = Path(directory) / name
            if p.suffix not in {".pyc", ".pyo"} and (
                not sources_only or p.suffix in _SOURCE_SUFFIXES
            ):
                files.append(p)
    return tuple(files)


def render_inputs(path: Path, background) -> tuple[Path, ...]:

    recipe = read_recipe(path)
    if recipe.field.resolve() != background.asset.resolve():
        raise ValueError("raster recipe field differs from scene")
    files = [path, recipe.executable, recipe.field]
    for resource in (recipe.source, *recipe.libraries):
        files.extend(_stable_files(resource, sources_only=True))
    if any(not p.is_file() for p in files):
        raise ValueError("missing raster renderer dependency")
    return tuple(dict.fromkeys(files))


class RasterSensor(CameraWorker):
    def __init__(self, path: Path):
        super().__init__(path, recipe=read_recipe(path))
        self.report.update(
            backend="isolated-gsplat",
            transition_px=self.recipe.transition_px,
            depth="gsplat RGB+ED opacity-weighted camera-Z; metres; support diagnostic only",
            limitations=[
                "Static context radiance only; native foreground pixels retained.",
                "No Gaussian collision, relighting, shadow or refraction fidelity claim.",
            ],
        )
        if self.recipe.foreground_occlusion:
            self.report["foreground_occlusion"] = self.recipe.foreground_occlusion.model_dump()
            self.report["depth"] = "gsplat opacity-weighted Z for scoped foreground occlusion"
            self.report["limitations"][0] = "Native foreground retained outside declared occlusion."


def _renderer(recipe: RasterRecipe):
    sys.path[:0] = [str(p) for p in (recipe.source, *recipe.libraries)]
    from demo2eval.rendering.gaussian.field import (
        GaussianCloud,
        GaussianRenderer,
        configure_toolkit,
    )

    configure_toolkit(recipe.toolkit)
    os.environ["TORCH_EXTENSIONS_DIR"] = os.getenv("DEMO2EVAL_RASTER_CACHE", str(recipe.cache))
    return GaussianRenderer(
        GaussianCloud.load(recipe.field, expected_frame=recipe.world_frame),
        rasterize_mode=recipe.rasterize_mode,
    )


def _probe(recipe: RasterRecipe, scene_path: Path, output: Path):
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from demo2eval.domain.contracts import SceneSpec, read_contract
    from demo2eval.runtime.layout import atomic_json
    from demo2eval.runtime.provenance import digest

    scene = read_contract(scene_path, SceneSpec)
    if scene.world_frame != recipe.world_frame:
        raise ValueError("probe scene coordinate frame differs from the raster field")
    sensor = next(
        (
            s
            for s in scene.sensors
            if s.motion == "fixed"
            and s.pose
            and s.intrinsics
            and s.resolution
            and not any(s.distortion)
        ),
        None,
    )
    if sensor is None or np.prod(sensor.resolution) > recipe.max_pixels:
        raise ValueError("raster probe needs a bounded, calibrated fixed camera")
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_quat(sensor.pose.quaternion_xyzw).as_matrix()
    camera[:3, 3] = sensor.pose.position_m
    fx, fy, cx, cy = sensor.intrinsics
    intrinsics = np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1)))
    started = time.monotonic()
    rgb, alpha, depth = _renderer(recipe).render(
        np.linalg.inv(camera),
        intrinsics,
        sensor.resolution,
        world_frame=scene.world_frame,
    )
    observed = (alpha > 0.5) & np.isfinite(depth) & (depth > 0)
    if not observed.any():
        raise ValueError("Gaussian field did not project into the fixed validation camera")
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(output / "frame.png")
    atomic_json(
        output / "probe.json",
        {
            "field_sha256": digest(recipe.field),
            "scene_sha256": digest(scene_path),
            "camera": sensor.name,
            "world_frame": scene.world_frame,
            "observed_fraction": float(observed.mean()),
            "elapsed_s": time.monotonic() - started,
        },
    )


def serve(path: Path):
    recipe = read_recipe(path)
    model = _renderer(recipe)
    connection = _UnixEndpoint()
    try:
        connection.settimeout(recipe.render_timeout_s)
        _send(connection, json.dumps({"ready": True, "depth": DEPTH}).encode())
        while True:
            try:
                request = json.loads(_receive(connection, 8192, 600))
            except RuntimeError:
                return
            if set(request) != {"pose", "K", "size"}:
                raise ValueError("raster worker accepts only current pose/K/resolution")
            width, height = request["size"]
            if (
                type(width) is not int
                or type(height) is not int
                or min(width, height) < 1
                or width * height > recipe.max_pixels
            ):
                raise ValueError("invalid raster camera dimensions")
            rgb, alpha, depth = model.render(
                request["pose"], request["K"], (width, height), world_frame=recipe.world_frame
            )
            arrays = np.concatenate((rgb, alpha[..., None], depth[..., None]), axis=-1)
            connection.settimeout(recipe.render_timeout_s)
            _send(connection, struct.pack("!II", width, height) + arrays.astype("<f4").tobytes())
    finally:
        os.close(0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--probe-scene", type=Path)
    parser.add_argument("--probe-output", type=Path)
    args = parser.parse_args()
    if args.probe_scene and args.probe_output:
        _probe(read_recipe(args.recipe), args.probe_scene, args.probe_output)
    elif args.probe_scene or args.probe_output:
        parser.error("provide a scene and output for the raster probe")
    else:
        serve(args.recipe)
