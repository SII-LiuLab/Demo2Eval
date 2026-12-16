from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np


class VideoWriter:
    """Stream RGB frames to the native recorder or a comparison export."""

    def __init__(
        self, path: Path, size: tuple[int, int], fps: float | Fraction, *, comparison=False
    ):
        w, h = size
        path.parent.mkdir(parents=True, exist_ok=True)
        encoder = ["-c:v", "libx264", "-preset", "fast"]
        if comparison:
            encoder.extend(["-threads", "4"])
        encoder.extend(["-crf", "18" if comparison else "20", "-pix_fmt", "yuv420p"])
        if comparison:
            encoder.extend(["-movflags", "+faststart"])
        raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps)]
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", *raw, "-i", "pipe:0", "-an", *encoder, str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, image):
        self.proc.stdin.write(np.ascontiguousarray(image[..., :3], dtype=np.uint8))

    def close(self):
        try:
            self.proc.stdin.close()
            if self.proc.wait(timeout=60):
                raise RuntimeError("video encoder failed")
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=10)


@contextmanager
def video_frames(path: Path, *, select: tuple[int, ...] | None = None):
    """Decode native RGB sequentially and close ffmpeg on partial consumption."""
    info = video_info(path)
    w, h = int(info["width"]), int(info["height"])
    filters = []
    if select is not None:
        if not select or any(type(i) is not int or i < 0 for i in select):
            raise ValueError("select nonnegative video frame numbers")
        expr = "+".join(f"eq(n,{i})" for i in select)
        filters = ["-vf", f"select='{expr}'", "-vsync", "0"]
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            *filters,
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    exhausted = False

    def frames():
        nonlocal exhausted
        while True:
            data = process.stdout.read(w * h * 3)
            if not data:
                exhausted = True
                break
            if len(data) != w * h * 3:
                raise ValueError(f"truncated RGB frame: {path}")
            yield np.frombuffer(data, np.uint8).reshape(h, w, 3)

    try:
        yield frames()
    finally:
        process.stdout.close()
        process.stdout = None
        if not exhausted and process.poll() is None:
            process.terminate()
        error = process.communicate(timeout=15)[1].decode(errors="replace")
        if process.returncode not in (0, -15, 255):
            raise RuntimeError(f"video decoding failed: {error[-500:]}")


def video_info(path: Path) -> dict:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(r.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    return streams[0]


def decode_frame(path: Path, index: int, size: tuple[int, int] | None = None) -> np.ndarray:
    info = video_info(path)
    width, height = size or (int(info["width"]), int(info["height"]))
    if index < 0 or index >= int(info["nb_frames"]):
        raise IndexError(f"video frame outside recording: {index}")
    vf = f"select=eq(n\\,{index}),scale={width}:{height}"
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    if len(r.stdout) != width * height * 3:
        raise ValueError("decoder returned an incomplete RGB frame")
    return np.frombuffer(r.stdout, np.uint8).reshape(height, width, 3)
