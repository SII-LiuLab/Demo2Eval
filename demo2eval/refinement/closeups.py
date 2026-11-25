"""Focused review images tied to the original RGB pixel and frame coordinates."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from demo2eval.adapters.datasets import frame
from demo2eval.refinement.agent import Closeup
from demo2eval.rendering.media import _review_video_frames
from demo2eval.runtime.provenance import digest


def capture_closeup(
    bundle,
    request: Closeup,
    output: Path,
    candidate: tuple[Path, dict],
    incumbent: tuple[Path, dict] | None = None,
) -> dict:
    camera, number = request.camera, request.source_frame
    source = Image.fromarray(frame(bundle, camera, number))
    box = request.crop
    crop = (box.x0, box.y0, box.x1, box.y1) if box else (0, 0, *source.size)
    x0, y0, x1, y1 = crop
    if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
        raise ValueError("closeup crop is outside the original image or has no area")
    versions = [("INCUMBENT", incumbent)] if incumbent is not None else []
    versions.append(("CANDIDATE", candidate))
    images = [("SOURCE", source)]
    capture = {"source_frame": number}
    clock = None
    for label, (directory, artifacts) in versions:
        trace, video = directory / "replay.npz", directory / f"{camera}.mp4"
        if any(artifacts.get(p.name) != digest(p) for p in (trace, video)):
            raise ValueError("closeup replay inputs failed capture hash verification")
        with np.load(trace, allow_pickle=False) as data:
            indices = data[f"capture_{camera}_indices"]
            origin = int(data.get("origin_unix_ns", 0))
        if clock is not None and (origin != clock[0] or not np.array_equal(indices, clock[1])):
            raise ValueError("closeup replays use different source frame clocks")
        clock = origin, indices
        slots = np.flatnonzero(indices == number)
        if len(slots) != 1:
            raise ValueError("requested source frame lacks an exact native capture")
        slot = int(slots[0])
        capture[f"{label.lower()}_capture_index"] = slot
        native = Image.fromarray(_review_video_frames(video, (slot,), len(indices))[slot])
        if native.size != source.size:
            raise ValueError("closeup native and source pixel coordinates disagree")
        images.append((label, native))

    tiles = [ImageOps.contain(im.crop(crop), (480, 384)) for _, im in images]
    width, height = tiles[0].size
    column = max(128, width)
    sheet = Image.new("RGB", (max(len(tiles) * column, 420), height + 43), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), f"{camera} source frame {number}   ·   original crop {crop}", fill="black")
    for i, ((label, _), tile) in enumerate(zip(images, tiles, strict=True)):
        left = i * column
        draw.text((left + 6, 23), label, fill="black")
        sheet.paste(tile, (left, 43))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=94)
    return {
        "image": str(output.resolve()),
        "sha256": digest(output),
        "source_resolution": source.size,
        "crop_xyxy": crop,
        "tile_resolution": (width, height),
        "pairs": [capture],
    }
