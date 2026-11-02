"""Current-camera gsplat background worker, sharing the bounded sensor transport.

This preserves the reviewed static-context composition, including its limitations:
native foreground is unchanged; Gaussian clutter has no physical shadow/refraction.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import yaml
from pydantic import Field

from arise.domain.contracts import Contract
from arise.rendering.gaussian.sensor import (
    DEPTH,
    OfficialSensor,
    _receive,
    _send,
    _UnixEndpoint,
)


class RasterRecipe(Contract):
    version: Literal["raster-camera-1"] = "raster-camera-1"
    renderer: Literal["gsplat"] = "gsplat"
    worker_module: ClassVar[str] = "arise.rendering.gaussian.raster_sensor"
    upstream_commit: str
    executable: Path
    source: Path
    toolkit: Path
    libraries: tuple[Path, ...]
    cache: Path
    field: Path
    world_frame: str
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    startup_timeout_s: float = Field(default=180, gt=0, le=600)
    render_timeout_s: float = Field(default=30, gt=0, le=120)
    memory_gib: float = Field(default=12, gt=0)
    max_pixels: int = Field(default=4194304, gt=0)


def read_recipe(path: Path) -> RasterRecipe:
    return RasterRecipe.model_validate(yaml.safe_load(path.read_text()))


def render_inputs(path: Path, background) -> tuple[Path, ...]:
    from arise.rendering.gaussian.official_inputs import _stable_files

    recipe = read_recipe(path)
    if recipe.field.resolve() != background.asset.resolve():
        raise ValueError("raster recipe field differs from scene")
    files = [path, recipe.executable, recipe.field]
    for resource in (recipe.source, *recipe.libraries):
        files.extend(_stable_files(resource, sources_only=True))
    if any(not p.is_file() for p in files):
        raise ValueError("missing raster renderer dependency")
    return tuple(dict.fromkeys(files))


class RasterSensor(OfficialSensor):
    def __init__(self, path: Path):
        super().__init__(path, recipe=read_recipe(path))
        self.report.update(
            backend="isolated-gsplat",
            depth="gsplat RGB+ED opacity-weighted camera-Z; metres; support diagnostic only",
            limitations=[
                "Static context radiance only; native foreground pixels retained.",
                "No Gaussian collision, relighting, shadow or refraction fidelity claim.",
            ],
        )


def serve(path: Path):
    recipe = read_recipe(path)
    sys.path[:0] = [str(p) for p in (recipe.source, *recipe.libraries)]
    from arise.rendering.gaussian.field import GaussianCloud, GaussianRenderer, configure_toolkit

    configure_toolkit(recipe.toolkit)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(recipe.cache)
    model = GaussianRenderer(
        GaussianCloud.load(recipe.field, expected_frame=recipe.world_frame),
        rasterize_mode=recipe.rasterize_mode,
    )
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
                type(width) is not int or type(height) is not int
                or min(width, height) < 1 or width * height > recipe.max_pixels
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
    serve(parser.parse_args().recipe)
