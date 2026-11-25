"""Optional official camera worker over a private, bounded local Unix connection.

Only current metric cameras cross this boundary. No images, source observations,
actions or evaluator inputs enter the worker. Stdout/stderr remain ordinary job logs.
"""

from __future__ import annotations

import json
import os
import select
import socket
import struct
import tempfile
import time
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field

from demo2eval.domain.contracts import Contract
from demo2eval.rendering.gaussian.official import MIN_DEPTH_ALPHA
from demo2eval.rendering.gaussian.official_inputs import _stable_files
from demo2eval.rendering.gaussian.reference import UPSTREAM_COMMIT
from demo2eval.runtime.process import process_memory_gib, spawn_process, terminate_process

DEPTH = "opacity-normalized mean particle ray distance times normalized CV ray z; metres"
LIMITATIONS = [
    "Gaussian depth is a representative opacity-weighted estimate, not a first opaque surface",
    "single-layer depth ordering cannot resolve interleaved Gaussian/CG layers",
    "incomplete Gaussian alpha uses current native RGB as the residual; gaps are counted",
    "no Gaussian shadows/reflections/relighting; no collider or dynamics validation",
]


class RenderRecipe(Contract):
    version: Literal["official-camera-1"] = "official-camera-1"
    upstream_commit: Literal[UPSTREAM_COMMIT]
    executable: Path
    source: Path
    toolkit: Path
    environment_adapter: Path
    environment_inputs: tuple[Path, ...] = Field(min_length=1)
    field: Path
    renderer: Literal["3dgrt", "3dgut"]
    world_frame: str = Field(min_length=1)
    startup_timeout_s: float = Field(default=180, gt=0, le=600, allow_inf_nan=False)
    render_timeout_s: float = Field(default=30, gt=0, le=120, allow_inf_nan=False)
    memory_gib: float = Field(default=8, gt=0, allow_inf_nan=False)
    max_pixels: int = Field(default=4194304, gt=0, le=16777216, strict=True)


def read_recipe(path: Path) -> RenderRecipe:
    data = yaml.safe_load(path.read_text())
    for key in ("executable", "source", "toolkit", "environment_adapter", "field"):
        # Preserve executable symlinks: resolving them bypasses their virtual environment.
        data[key] = (path.parent / data[key]).absolute()
    data["environment_inputs"] = [(path.parent / p).absolute() for p in data["environment_inputs"]]
    return RenderRecipe.model_validate(data)


def render_inputs(path: Path, background=None) -> tuple[Path, ...]:
    recipe = read_recipe(path)
    if background is not None and (
        recipe.field.resolve() != background.asset.resolve()
        or recipe.world_frame != background.world_frame
    ):
        raise ValueError("official render recipe field/frame differs from neural background")
    files = [path, recipe.executable, recipe.environment_adapter, recipe.field]
    files.extend(_stable_files(recipe.source, sources_only=True))
    for resource in recipe.environment_inputs:
        files.extend(_stable_files(resource))
    if any(not p.is_file() for p in files):
        raise ValueError("official render recipe has missing source/field/environment files")
    return tuple(dict.fromkeys(p.resolve() for p in files))


def compose(native_rgb, native_z, foreground, gaussian):
    """Metric mean-depth ordering; opaque CG wins only when actually in front."""
    rgb, alpha, depth = (np.asarray(gaussian[k]) for k in ("rgb", "alpha", "depth_z_m"))
    native_rgb, native_z, foreground = map(np.asarray, (native_rgb, native_z, foreground))
    shape = native_rgb.shape[:2]
    if (
        native_rgb.dtype != np.uint8
        or native_rgb.shape != (*shape, 3)
        or native_z.shape != shape
        or foreground.shape != shape
        or foreground.dtype != bool
        or rgb.shape != (*shape, 3)
        or alpha.shape != shape
        or depth.shape != shape
        or not np.isfinite(rgb).all()
        or not np.isfinite(alpha).all()
        or ((alpha < 0) | (alpha > 1)).any()
    ):
        raise ValueError("sensor buffers must share exact dimensions and finite RGB/opacity")
    present = alpha > 1e-6
    known_depth = alpha >= MIN_DEPTH_ALPHA
    if ((~np.isfinite(depth) | (depth <= 0)) & known_depth).any():
        raise ValueError("Gaussian opacity has no valid positive camera-Z depth")
    if ((~np.isfinite(native_z) | (native_z <= 0)) & foreground).any():
        raise ValueError("native foreground lacks distance_to_image_plane depth")
    front = foreground & (~present | (known_depth & (native_z <= depth)))
    contribution = np.where(present[..., None], rgb, 0)
    blended = contribution + (1 - np.where(present, alpha, 0))[..., None] * native_rgb / 255.0
    result = np.uint8(np.rint(np.clip(blended, 0, 1) * 255))
    result[front] = native_rgb[front]
    return result, {
        "opaque_native_front_pixels": int(front.sum()),
        "foreground_occluded_by_gaussians": int((foreground & ~front).sum()),
        "gaussian_alpha_gap_pixels": int((alpha < 0.999).sum()),
        "gaussian_empty_pixels": int((~present).sum()),
        "low_alpha_unknown_depth_pixels": int((present & ~known_depth).sum()),
        "unknown_depth_over_foreground": int((foreground & present & ~known_depth).sum()),
    }


def require_opaque_scene(scene):
    hidden = set(scene.render.neural_background.superseded_static_instances)
    hidden.update(scene.render.neural_background.static_task_appearance)
    visible = {i.asset for i in scene.instances if i.name not in hidden}
    for asset in scene.assets:
        materials = (
            asset.material,
            *asset.visual_materials.values(),
            *(band.material for band in asset.surface_bands),
        )
        if asset.name in visible and any(m and m.transmission > 0 for m in materials):
            raise ValueError("isolated official sensor does not support transparent CG materials")


def require_opaque_stage(stage):
    """Check effective surface bindings, including imported robot/mesh materials."""
    from pxr import Usd, UsdGeom, UsdShade

    checked = set()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if (
            not prim.IsA(UsdGeom.Gprim)
            or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
        ):
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material or str(material.GetPath()) in checked:
            continue
        checked.add(str(material.GetPath()))
        source = material.ComputeSurfaceSource("mdl")[0] or material.ComputeSurfaceSource()[0]
        if not source:
            raise ValueError("isolated sensor cannot verify an imported CG surface shader")
        identity = source.GetIdAttr().Get() or source.GetSourceAssetSubIdentifier("mdl")
        if str(identity) not in {"UsdPreviewSurface", "OmniPBR", "OmniSurface"}:
            raise ValueError(
                "isolated sensor requires a known opaque CG surface shader: " + str(identity)
            )
        for item in source.GetInputs():
            name, value = item.GetBaseName(), item.Get()
            if name in {"opacity", "opacity_constant", "geometry_opacity"}:
                if item.HasConnectedSource() or (
                    value is not None and np.any(np.asarray(value) < 1)
                ):
                    raise ValueError("transparent/connected-opacity CG compositing is unsupported")
            if name == "opacity_texture" and source.GetInput("enable_opacity").Get():
                # Enabling opacity with a constant one is still an opaque material.
                if item.HasConnectedSource() or (value is not None and str(value.path)):
                    raise ValueError("unverified opacity-textured CG compositing is unsupported")
            if name in {
                "specular_transmission_weight",
                "transmission",
                "enable_specular_transmission",
                "specular_transmission_weight_image",
            }:
                if item.HasConnectedSource() or (value is not None and bool(value)):
                    raise ValueError("transmitting CG compositing is unsupported")


def _send(connection, payload):
    connection.sendall(struct.pack("!I", len(payload)) + payload)


class _UnixEndpoint:
    """Bounded I/O on an existing private Unix endpoint, without address discovery."""

    def __init__(self, fd=0, owner=None):
        self.fd, self.owner = fd, owner
        self.timeout = 30.0

    def settimeout(self, value):
        self.timeout = value

    def recv(self, count):
        if not select.select([self.fd], [], [], self.timeout)[0]:
            raise TimeoutError("official Unix receive timed out")
        return os.read(self.fd, count)

    def sendall(self, payload):
        deadline = time.monotonic() + self.timeout
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self.fd], [], remaining)[1]:
                raise TimeoutError("official Unix send timed out")
            view = view[os.write(self.fd, view) :]

    def close(self):
        if self.owner is not None:
            self.owner.close()


def _receive(connection, limit, timeout, check=lambda: None):
    deadline = time.monotonic() + timeout

    def read(count):
        buffer = bytearray()
        next_check = 0.0
        while len(buffer) < count:
            now = time.monotonic()
            if now >= next_check:
                check()
                next_check = now + 0.1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("official sensor response timed out")
            connection.settimeout(min(0.1, remaining))
            try:
                chunk = connection.recv(min(count - len(buffer), 1048576))
            except TimeoutError:
                continue
            if not chunk:
                raise RuntimeError("official sensor connection closed")
            buffer.extend(chunk)
        check()
        return bytes(buffer)

    size = struct.unpack("!I", read(4))[0]
    if size > limit:
        raise ValueError("official sensor message exceeds its declared bound")
    return read(size)


def _worker_argv(recipe, recipe_path):
    return [
        str(recipe.executable),
        "-u",
        "-m",
        getattr(recipe, "worker_module", "demo2eval.rendering.gaussian.sensor"),
        "--recipe",
        str(recipe_path),
    ]


class OfficialSensor:
    def __init__(self, recipe_path: Path, *, recipe=None):
        self.recipe = read_recipe(recipe_path) if recipe is None else recipe
        self.process = self.connection = None
        self._cache: list[tuple[bytes, bytes]] = []
        self.directory = tempfile.TemporaryDirectory(prefix="demo2eval-camera-")
        self.report = {
            "backend": "isolated-official",
            "renderer": self.recipe.renderer,
            "render_count": 0,
            "cache_hits": 0,
            "render_s": 0.0,
            "depth": DEPTH,
            "depth_min_alpha": MIN_DEPTH_ALPHA,
            "upstream_commit": self.recipe.upstream_commit,
            "limitations": list(LIMITATIONS),
        }
        start = time.monotonic()
        try:
            parent, child = socket.socketpair(socket.AF_UNIX)
            self.connection = _UnixEndpoint(parent.fileno(), parent)
            with child:
                environment = {
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
                }
                self.process = spawn_process(
                    _worker_argv(self.recipe, recipe_path),
                    env=environment,
                    cwd=self.directory.name,
                    stdin=child,
                )
            ready = json.loads(
                _receive(self.connection, 4096, self.recipe.startup_timeout_s, self._check)
            )
            if ready != {"ready": True, "depth": DEPTH}:
                raise RuntimeError("official sensor startup/depth contract failed")
            self.report["startup_s"] = time.monotonic() - start
        except BaseException:
            self.close()
            raise

    def _check(self):
        if self.process.poll() is not None:
            raise RuntimeError("official sensor worker exited")
        if process_memory_gib(self.process.pid) > self.recipe.memory_gib:
            raise RuntimeError("official sensor exceeded RAM limit")

    def render(self, pose, k, size):
        width, height = size
        if (
            any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                for value in (width, height)
            )
            or width < 1
            or height < 1
            or int(width) * int(height) > self.recipe.max_pixels
        ):
            raise ValueError("official sensor resolution exceeds recipe limit")
        width, height = int(width), int(height)
        start = time.monotonic()
        try:
            self._check()
            pose, k = np.asarray(pose), np.asarray(k)
            if (
                pose.shape != (4, 4)
                or k.shape != (3, 3)
                or not np.isfinite(pose).all()
                or not np.isfinite(k).all()
            ):
                raise ValueError("official sensor requires finite pose (4, 4) and K (3, 3)")
            request = json.dumps(
                {"pose": pose.tolist(), "K": k.tolist(), "size": [width, height]},
                allow_nan=False,
            ).encode()
            # Compare exact wire requests; keep the four most recently used static frames.
            for index, (key, cached_raw) in enumerate(self._cache):
                if key == request:
                    raw = cached_raw
                    self._cache.append(self._cache.pop(index))
                    self.report["cache_hits"] += 1
                    break
            else:
                # Release an old response before allocating another full frame.
                if len(self._cache) == 4:
                    self._cache.pop(0)
                self.connection.settimeout(self.recipe.render_timeout_s)
                _send(self.connection, request)
                raw = _receive(
                    self.connection,
                    8 + width * height * 20,
                    self.recipe.render_timeout_s,
                    self._check,
                )
                if len(raw) != 8 + width * height * 20 or struct.unpack("!II", raw[:8]) != (
                    width,
                    height,
                ):
                    raise ValueError("official sensor returned incorrect frame dimensions")
                self._cache.append((request, raw))
                self.report["render_count"] += 1
                self.report["render_s"] += time.monotonic() - start
            # Each call gets fresh views/dict over immutable bytes, including on hits.
            arrays = np.frombuffer(raw, dtype="<f4", offset=8).reshape(height, width, 5)
            return {"rgb": arrays[..., :3], "alpha": arrays[..., 3], "depth_z_m": arrays[..., 4]}
        except BaseException:
            self.close()
            raise

    def close(self):
        self._cache.clear()
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            terminate_process(self.process)
        self.directory.cleanup()


def serve(recipe_path: Path):
    from demo2eval.rendering.gaussian.official import OfficialRenderer

    recipe = read_recipe(recipe_path)
    model = OfficialRenderer(
        source=recipe.source,
        toolkit=recipe.toolkit,
        environment_adapter=recipe.environment_adapter,
        ply=recipe.field,
        renderer=recipe.renderer,
    )
    # Managed supervisor and child inherit fd 0; the endpoint is never public.
    try:
        connection = _UnixEndpoint()
        connection.settimeout(recipe.render_timeout_s)
        _send(connection, json.dumps({"ready": True, "depth": DEPTH}).encode())
        while True:
            try:
                request = json.loads(_receive(connection, 8192, 600))
            except RuntimeError:  # Parent closed the private connection.
                return
            if set(request) != {"pose", "K", "size"}:
                raise ValueError("official camera accepts only pose/K/resolution")
            width, height = request["size"]
            if (
                type(width) is not int
                or type(height) is not int
                or min(width, height) < 1
                or (width * height > recipe.max_pixels)
            ):
                raise ValueError("invalid official camera dimensions")
            frame = model.render(
                np.asarray(request["pose"]), np.asarray(request["K"]), (width, height)
            )
            arrays = np.concatenate(
                (frame["rgb"], frame["alpha"][..., None], frame["depth_z_m"][..., None]), axis=-1
            ).astype("<f4")
            connection.settimeout(recipe.render_timeout_s)
            _send(connection, struct.pack("!II", width, height) + arrays.tobytes())
    finally:
        os.close(0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    options = parser.parse_args()
    serve(options.recipe)
