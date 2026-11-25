from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def video_frames(path: Path):
    """Decode native RGB sequentially and close ffmpeg on partial consumption."""
    info = video_info(path)
    w, h = int(info["width"]), int(info["height"])
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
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
    # MP4 index selects a recorded row; its PTS is not the camera clock.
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
