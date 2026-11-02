"""Offline cross-view matches with explicit checkpoints and geometric outlier rejection."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def match(source: Path, masks: Path, checkpoint: Path, output: Path, anchor: str):
    with (
        np.load(source, allow_pickle=False) as data,
        np.load(masks, allow_pickle=False) as segmentation,
    ):
        names = data["names"]
        images = data["images"]
        if (
            names.ndim != 1
            or names.dtype.kind not in "US"
            or not len(names)
            or len(set(map(str, names))) != len(names)
            or not np.array_equal(names, segmentation["names"])
        ):
            raise ValueError("matching requires aligned, unique image/mask frame identities")
        if (
            images.dtype != np.uint8
            or images.ndim != 4
            or images.shape[0] != len(names)
            or images.shape[-1] != 3
        ):
            raise ValueError(
                "matching images must be uint8 RGB frames aligned with their identities"
            )
        identities = [str(name).split("/") for name in names]
        if any(len(parts) != 4 for parts in identities):
            raise ValueError("matching frame identities must declare group/episode/camera/frame")
        anchors = {}
        for i, (group, episode, camera, _) in enumerate(identities):
            if camera == anchor:
                anchors.setdefault((group, episode), i)
        if any(tuple(parts[:2]) not in anchors for parts in identities):
            raise ValueError("matching anchor camera is absent from a source group/episode")
        if "table" not in segmentation["prompts"]:
            raise ValueError("matching requires an explicit table support mask")
        column = list(segmentation["prompts"]).index("table")
        table_masks = [segmentation[f"m_{i}_{column}"] for i in range(len(names))]
        if any(
            m.size
            and (
                m.ndim not in (3, 4)
                or (m.ndim == 4 and m.shape[1] != 1)
                or m.shape[-2:] != images.shape[1:3]
            )
            for m in table_masks
        ):
            raise ValueError("matching masks must preserve their source image dimensions")
        pairs = [
            (anchors[(group, episode)], i)
            for i, (group, episode, camera, _) in enumerate(identities)
            if camera != anchor
        ]
    _match(images, names, table_masks, pairs, checkpoint, output)


def _match(images, names, table_masks, source_pairs, checkpoint: Path, output: Path):
    # Optional native dependencies belong to this tool process, never to Isaac.
    sys.path[:0] = [p for p in os.environ.get("ARISE_TOOL_LIBRARIES", "").split(":") if p]
    import cv2
    import torch
    from kornia.feature import LoFTR

    model = LoFTR(pretrained=None).eval().cuda()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["state_dict"])
    output_data, pairs = {}, []
    with torch.inference_mode():
        for j, i in source_pairs:
            group, episode, camera, frame = str(names[i]).split("/")
            inputs = {}
            for key, row in [("image0", j), ("image1", i)]:
                gray = cv2.cvtColor(images[row], cv2.COLOR_RGB2GRAY)
                inputs[key] = torch.tensor(gray / 255, dtype=torch.float32, device="cuda")[
                    None, None
                ]
            result = model(inputs)
            uv0 = result["keypoints0"].cpu().numpy() - 0.5
            uv1 = result["keypoints1"].cpu().numpy() - 0.5
            confidence = result["confidence"].cpu().numpy()
            valid = confidence >= 0.4
            for row, points in [(j, uv0), (i, uv1)]:
                predicted = table_masks[row]
                if len(predicted) == 0:
                    valid[:] = False
                    break
                surface = predicted.any(0).squeeze().astype(np.uint8)
                surface = cv2.erode(surface, np.ones((11, 11), np.uint8))
                p = np.rint(points).astype(int)
                inside = (p[:, 0] >= 0) & (p[:, 0] < surface.shape[1])
                inside &= (p[:, 1] >= 0) & (p[:, 1] < surface.shape[0])
                okay = np.zeros(len(p), bool)
                okay[inside] = surface[p[inside, 1], p[inside, 0]] > 0
                valid &= okay
            a, b, score = uv0[valid], uv1[valid], confidence[valid]
            if len(a) >= 12:
                _, inliers = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.5)
                good = inliers.ravel() > 0 if inliers is not None else np.zeros(len(a), bool)
                a, b, score = a[good], b[good], score[good]
            else:
                a, b, score = a[:0], b[:0], score[:0]
            index = len(pairs)
            pairs.append([j, i])
            output_data[f"pair_{index}"] = np.column_stack((a, b, score)).astype(np.float32)
            print(
                f"ARISE matched {group}/{episode}/{camera}/{frame}: {len(a)} plane inliers",
                flush=True,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, names=names, pairs=np.asarray(pairs), **output_data)


def main():
    p = argparse.ArgumentParser()
    for name in ["source", "masks", "checkpoint", "output"]:
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--anchor", required=True)
    a = p.parse_args()
    match(a.source, a.masks, a.checkpoint, a.output, a.anchor)


if __name__ == "__main__":
    main()
