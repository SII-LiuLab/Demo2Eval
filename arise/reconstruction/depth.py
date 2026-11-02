"""Local DA3 priors retain network scale, camera convention and missing outputs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def sample_rows(names, episode: str, frame: int | None = 0) -> list[int]:
    if frame is not None and frame < 0:
        raise ValueError("sample frame must be nonnegative")
    if len(set(map(str, names))) != len(names):
        raise ValueError("sample identities are duplicated")
    rows = []
    for i, name in enumerate(names):
        parts = str(name).split("/")
        if len(parts) != 4 or not parts[-1].isdigit():
            raise ValueError("samples must identify group/episode/sensor/source-frame")
        if parts[1] == episode and (frame is None or int(parts[-1]) == frame):
            rows.append(i)
    if not rows:
        raise ValueError("no declared sample matches the requested episode/frame")
    return rows


def infer(
    samples: Path,
    model_path: Path,
    output: Path,
    episode: str,
    *,
    frame: int | None = 0,
    resolution: int = 504,
    expect_cameras: bool = False,
    input_cameras: bool = False,
):
    if (frame is not None and frame < 0) or resolution < 14:
        raise ValueError("depth inference needs a nonnegative frame and a valid processing size")
    if (
        not (model_path / "config.json").is_file()
        or not (model_path / "model.safetensors").is_file()
    ):
        raise ValueError(
            "explicit local model/config files are required; implicit downloads are disabled"
        )
    source = np.load(samples, allow_pickle=False)
    rows = sample_rows(source["names"], episode, frame)
    images = source["images"][rows]
    sys.path[:0] = [p for p in os.environ.get("ARISE_TOOL_LIBRARIES", "").split(":") if p]
    import torch
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(str(model_path)).eval().cuda()
    conditioned = {}
    if input_cameras:
        if not expect_cameras or "world_frame" not in source:
            raise ValueError("camera-conditioned depth requires camera output and a named world")
        from arise.rendering.gaussian.field import camera_arrays

        for row in rows:
            camera_arrays(source["world_to_camera"][row], source["intrinsics"][row])
        conditioned = {
            "extrinsics": source["world_to_camera"][rows],
            "intrinsics": source["intrinsics"][rows],
            "align_to_input_ext_scale": True,
        }
    with torch.inference_mode():
        prediction = model.inference(
            list(images),
            process_res=resolution,
            export_dir=None,
            ref_view_strategy="first",
            **conditioned,
        )
    depth = np.asarray(prediction.depth)
    if depth.ndim != 3 or depth.shape[0] != len(rows):
        raise ValueError("model depth does not match the requested views")
    arrays = {
        "names": source["names"][rows],
        "network_depth": depth,
        "valid": np.isfinite(depth) & (depth > 0),
        "processed_images": np.asarray(prediction.processed_images),
        "source_rgb_shape": images.shape[1:3],
        "evidence_kind": "estimated",
        "scale": "network output; no measured metric alignment",
        "extrinsics_convention": "world_to_camera_cv_xyz_right_down_forward",
        "camera_conditioned": input_cameras,
    }
    flag = prediction.is_metric
    if input_cameras:
        arrays["world_frame"] = source["world_frame"]
        arrays["scale"] = (
            "Depth estimate conditioned on nominal input camera rig and metric baseline"
        )
    arrays["model_metric_flag"] = int(flag) if isinstance(flag, (bool, np.bool_, int)) else -1
    for name in ("intrinsics", "extrinsics", "conf"):
        value = getattr(prediction, name, None)
        if isinstance(value, np.ndarray):
            if not np.isfinite(value).all():
                raise ValueError(f"model {name} contains nonfinite values")
            arrays[name] = value
    if expect_cameras and not all(name in arrays for name in ("intrinsics", "extrinsics")):
        raise ValueError("selected capability did not provide its declared joint camera output")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print(
        f"ARISE depth prior: {len(rows)} views, {depth.shape[1:]}, "
        f"metric_flag={arrays['model_metric_flag']}; estimates only",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ("samples", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--all-frames", action="store_true")
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--expect-cameras", action="store_true")
    parser.add_argument("--input-cameras", action="store_true")
    args = parser.parse_args()
    infer(
        args.samples,
        args.model,
        args.output,
        args.episode,
        frame=None if args.all_frames else args.frame,
        resolution=args.resolution,
        expect_cameras=args.expect_cameras,
        input_cameras=args.input_cameras,
    )


if __name__ == "__main__":
    main()
