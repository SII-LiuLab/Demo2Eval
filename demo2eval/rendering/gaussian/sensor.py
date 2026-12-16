from __future__ import annotations

import json
import os
import select
import socket
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from demo2eval.runtime.process import (
    isolated_environment,
    process_memory_gib,
    spawn_process,
    terminate_process,
)

DEPTH = "opacity-normalized mean particle ray distance times normalized CV ray z; metres"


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
            raise TimeoutError("raster Unix receive timed out")
        return os.read(self.fd, count)

    def sendall(self, payload):
        deadline = time.monotonic() + self.timeout
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self.fd], [], remaining)[1]:
                raise TimeoutError("raster Unix send timed out")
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
                raise TimeoutError("raster sensor response timed out")
            connection.settimeout(min(0.1, remaining))
            try:
                chunk = connection.recv(min(count - len(buffer), 1048576))
            except TimeoutError:
                continue
            if not chunk:
                raise RuntimeError("raster sensor connection closed")
            buffer.extend(chunk)
        check()
        return bytes(buffer)

    size = struct.unpack("!I", read(4))[0]
    if size > limit:
        raise ValueError("raster sensor message exceeds its declared bound")
    return read(size)


def _worker_argv(recipe, recipe_path):
    return [
        str(recipe.executable),
        "-u",
        "-m",
        recipe.worker_module,
        "--recipe",
        str(recipe_path),
    ]


class CameraWorker:
    def __init__(self, recipe_path: Path, *, recipe):
        self.recipe = recipe
        self.process = self.connection = None
        self._cache: list[tuple[bytes, bytes]] = []
        self.directory = tempfile.TemporaryDirectory(prefix="demo2eval-camera-")
        self.report = {
            "renderer": self.recipe.renderer,
            "render_count": 0,
            "cache_hits": 0,
            "render_s": 0.0,
            "depth": DEPTH,
        }
        start = time.monotonic()
        try:
            parent, child = socket.socketpair(socket.AF_UNIX)
            self.connection = _UnixEndpoint(parent.fileno(), parent)
            with child:
                environment = {
                    **isolated_environment(os.environ),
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
                raise RuntimeError("raster sensor startup/depth contract failed")
            self.report["startup_s"] = time.monotonic() - start
        except BaseException:
            self.close()
            raise

    def _check(self):
        if self.process.poll() is not None:
            raise RuntimeError("raster sensor worker exited")
        if process_memory_gib(self.process.pid) > self.recipe.memory_gib:
            raise RuntimeError("raster sensor exceeded RAM limit")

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
            raise ValueError("raster sensor resolution exceeds recipe limit")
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
                raise ValueError("raster sensor requires finite pose (4, 4) and K (3, 3)")
            request = json.dumps(
                {"pose": pose.tolist(), "K": k.tolist(), "size": [width, height]},
                allow_nan=False,
            ).encode()
            for index, (key, cached_raw) in enumerate(self._cache):
                if key == request:
                    raw = cached_raw
                    self._cache.append(self._cache.pop(index))
                    self.report["cache_hits"] += 1
                    break
            else:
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
                    raise ValueError("raster sensor returned incorrect frame dimensions")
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
