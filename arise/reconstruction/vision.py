"""Offline image tools produce evidence, never acceptance judgments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from arise.domain.contracts import EvidenceBundle


def associate_instances(
    bundle: EvidenceBundle,
    plan_path: Path,
    samples: Path,
    masks: Path,
    output: Path,
    *,
    resource_root: Path,
):
    """Build identity references from RGB masks; pixel knots guide association, never simulation."""
    from arise.domain.contracts import read_contract
    from arise.domain.protocol import InstanceReferencePlan
    from arise.runtime.provenance import digest

    plan = read_contract(plan_path, InstanceReferencePlan)
    if plan.episode != bundle.episode:
        raise ValueError("instance association plan refers to another episode")
    images, references = np.load(samples, allow_pickle=False), np.load(masks, allow_pickle=False)
    if not np.array_equal(images["names"], references["names"]):
        raise ValueError("instance mask identities differ from their source samples")
    records, upstream = {}, [digest(samples), digest(masks)]
    for name, path in plan.initial_masks.items():
        source_path = (resource_root / path).resolve()
        source = np.load(source_path, allow_pickle=False)
        upstream.append(digest(source_path))
        if len(source["prompts"]) != 1:
            raise ValueError("initial instance masks need one independently associated prompt")
        for i, frame_name in enumerate(source["names"]):
            _, episode, sensor, frame = str(frame_name).split("/")
            mask = source[f"m_{i}_0"]
            if episode != bundle.episode or frame != "0" or len(mask) != 1 or mask.dtype != bool:
                raise ValueError(
                    "initial instance association needs unambiguous frame-zero evidence"
                )
            records[(sensor, 0, name)] = (mask[0, 0], "partial")
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    for track in plan.tracks:
        if track.sensor not in streams or track.knots[-1][0] >= streams[track.sensor].samples:
            raise ValueError("image track lies outside its source sensor clock")
        column = list(references["prompts"]).index(track.prompt)
        knots = np.array(track.knots)
        for i, frame_name in enumerate(images["names"]):
            _, episode, sensor, frame = str(frame_name).split("/")
            if episode != bundle.episode:
                raise ValueError("instance samples include another episode")
            if sensor != track.sensor:
                continue
            frame, target = int(frame), None
            if knots[0, 0] <= frame <= knots[-1, 0]:
                centre = np.array([np.interp(frame, knots[:, 0], knots[:, j]) for j in [1, 2]])
                candidates = []
                prediction = references[f"m_{i}_{column}"]
                scores = references[f"s_{i}_{column}"]
                for index in np.argsort(scores)[::-1]:
                    mask = prediction[index, 0]
                    if mask.dtype != bool or not mask.any():
                        continue
                    if any((mask & old).sum() / (mask | old).sum() > 0.8 for old in candidates):
                        continue
                    candidates.append(mask)
                distances = [
                    np.linalg.norm(np.array(np.nonzero(m)).mean(1)[::-1] - centre)
                    for m in candidates
                ]
                order = np.argsort(distances)
                if len(order) and distances[order[0]] <= track.radius_px:
                    ambiguous = len(order) > 1 and (
                        distances[order[1]] - distances[order[0]] < track.ambiguity_px
                    )
                    if not ambiguous:
                        target = candidates[order[0]]
            records.setdefault(
                (sensor, frame, track.object),
                (target, "partial" if target is not None else "unknown"),
            )
    conflicts = set()
    grouped = {}
    for key, (mask, _) in records.items():
        if mask is None:
            continue
        for other_key, other in grouped.setdefault(key[:2], []):
            if mask.shape != other.shape:
                raise ValueError("instance masks disagree about their source image size")
            if (mask & other).sum() / (mask | other).sum() > 0.8:
                conflicts.update((key, other_key))
        grouped[key[:2]].append((key, mask))
    for key in conflicts:
        records[key] = (None, "unknown")
    rows = list(records.items())
    sensors = sorted({key[0] for key in records})
    if not rows or set(sensors) - streams.keys():
        raise ValueError("instance references need declared RGB sensors and observations")
    arrays = {
        "version": "instance-masks-1",
        "episode": bundle.episode,
        "kind": "estimated",
        "sensor": [k[0] for k, _ in rows],
        "frame": [k[1] for k, _ in rows],
        "object": [k[2] for k, _ in rows],
        "visibility": [v[1] for _, v in rows],
        "source_sensors": sensors,
        "source_sha256": [digest(streams[n].resource) for n in sensors],
        "plan_sha256": digest(plan_path),
        "upstream_mask_sha256": upstream,
        "identity_conflicts": len(conflicts),
    }
    arrays.update({f"m_{i}": value[0] for i, (_, value) in enumerate(rows) if value[0] is not None})
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)


def segment(
    source: Path,
    output: Path,
    checkpoint: Path,
    prompts: tuple[str, ...],
    crop_xyxy: tuple[int, int, int, int] | None = None,
    confidence: float = 0.3,
    box_prompts: bool = False,
    crop_boxes: bool = False,
):
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    source_data = np.load(source, allow_pickle=False)
    images, names = source_data["images"], source_data["names"]
    boxes = None
    if box_prompts or crop_boxes:
        if (
            (box_prompts and len(prompts) != 1)
            or crop_xyxy is not None
            or (box_prompts and crop_boxes)
        ):
            raise ValueError("geometric segmentation needs one output alias and source-pixel boxes")
        boxes = source_data["boxes_xyxy"]
        if boxes.shape != (len(names), 4) or not np.isfinite(boxes).all():
            raise ValueError("geometric prompts require one finite source-pixel XYXY box per image")
        height, width = images.shape[1:3]
        if (
            np.any(boxes[:, :2] < 0)
            or np.any(boxes[:, 2:] > [width, height])
            or np.any(boxes[:, 2:] <= boxes[:, :2])
        ):
            raise ValueError("geometric prompt boxes must lie inside source images")
    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 worker requires authorized GPU access")
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda", eval_mode=True
    )
    if not 0 < confidence < 1:
        raise ValueError("segmentation confidence must lie in (0, 1)")
    processor = Sam3Processor(model, confidence_threshold=confidence)
    saved = {"names": names, "prompts": np.asarray(prompts), "confidence": confidence}
    if boxes is not None:
        saved["boxes_xyxy"] = boxes
        saved["boxes_role"] = "instance_prompt" if box_prompts else "source_crop"
    if crop_xyxy is not None:
        saved["crop_xyxy"] = np.asarray(crop_xyxy)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (rgb, name) in enumerate(zip(images, names, strict=True)):
            h, w = rgb.shape[:2]
            x0, y0, x1, y1 = tuple(map(int, boxes[i])) if crop_boxes else crop_xyxy or (0, 0, w, h)
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"crop lies outside source image: {name}")
            state = processor.set_image(Image.fromarray(rgb[y0:y1, x0:x1]))
            for j, prompt in enumerate(prompts):
                processor.reset_all_prompts(state)
                if not box_prompts:
                    result = processor.set_text_prompt(prompt, state)
                else:
                    left, top, right, bottom = boxes[i]
                    box = [
                        (left + right) / (2 * w),
                        (top + bottom) / (2 * h),
                        (right - left) / w,
                        (bottom - top) / h,
                    ]
                    result = processor.add_geometric_prompt(box, True, state)
                predicted = result["masks"].detach().cpu().numpy().astype(bool)
                scores = result["scores"].detach().float().cpu().numpy()
                if box_prompts and len(predicted):
                    # One geometric prompt denotes one instance, not all decoder proposals.
                    chosen = int(scores.argmax())
                    predicted, scores = predicted[chosen : chosen + 1], scores[chosen : chosen + 1]
                # Cropping aids small-object inference; evidence stays in source pixel coordinates.
                masks = np.zeros((len(predicted), 1, h, w), dtype=bool)
                masks[:, :, y0:y1, x0:x1] = predicted
                saved[f"m_{i}_{j}"] = masks
                saved[f"s_{i}_{j}"] = scores
            print(f"ARISE segmented {i + 1}/{len(images)} {name}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **saved)


def track_instances(source, seeds, checkpoint, output, frames, cache=None, seed_frame=0):
    """Preserve source part identities with the installed SAM3 video tracker.

    This is an offline annotation operation. Missing/occluded objects stay absent
    from that frame's ID list; they are not evidence that a physical part is absent.
    """
    import json
    import os
    import time

    import cv2
    import torch
    from sam3.model_builder import build_sam3_video_model

    if output.suffix != ".npz" or output.resolve() in {
        p.resolve() for p in (source, seeds, checkpoint)
    }:
        raise ValueError("tracking needs a distinct NPZ output")
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("use a new output for a new tracking run")
    if (
        not frames
        or len(set(frames)) != len(frames)
        or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in frames)
    ):
        raise ValueError("tracking needs distinct nonnegative source-frame indices")
    if (
        isinstance(seed_frame, bool)
        or not isinstance(seed_frame, (int, np.integer))
        or seed_frame < 0
        or min(frames) < seed_frame
    ):
        raise ValueError("forward tracking cannot infer frames before the observed seed")
    video = cv2.VideoCapture(str(source))
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(video.get(cv2.CAP_PROP_FRAME_WIDTH)))
    video.release()
    if max(frames) >= count or min(size) < 1:
        raise ValueError("tracking frames lie outside a readable source video")
    with np.load(seeds, allow_pickle=False) as packet:
        masks = packet["masks"]
        ids = packet["object_ids"] if "object_ids" in packet else np.arange(1, len(masks) + 1)
    if (
        masks.dtype != bool
        or masks.ndim != 3
        or masks.shape[1:] != size
        or not len(masks)
        or not masks.any((1, 2)).all()
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.shape != (len(masks),)
        or len(set(ids)) != len(ids)
        or (ids <= 0).any()
    ):
        raise ValueError("seed masks need nonempty native-size parts and distinct positive IDs")
    if not checkpoint.is_file() or not torch.cuda.is_available():
        raise ValueError("tracking requires the local checkpoint and an admitted CUDA worker")
    cache = cache or output.parent / "cache"
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    os.environ["CUDA_CACHE_PATH"] = str(cache / "cuda")
    started = time.monotonic()
    model = (
        build_sam3_video_model(checkpoint_path=str(checkpoint), load_from_HF=False, compile=False)
        .cuda()
        .eval()
    )
    selected, details = {}, []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = model.init_state(
            str(source),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            video_loader_type="cv2",
        )
        for identity, mask in zip(ids, masks, strict=True):
            model.add_tracker_new_mask(
                state,
                frame_idx=int(seed_frame),
                obj_id=int(identity),
                mask=torch.as_tensor(mask, device="cuda"),
            )
        for index, result in model.propagate_in_video(
            state,
            start_frame_idx=int(seed_frame),
            max_frame_num_to_track=int(max(frames) - seed_frame),
        ):
            if index not in frames:
                continue
            objects = np.asarray(result["out_obj_ids"])
            pixels = result["out_binary_masks"]
            if torch.is_tensor(pixels):
                pixels = pixels.cpu().numpy()
            selected[f"ids_{index}"], selected[f"masks_{index}"] = objects, pixels
            details.append(
                {
                    "frame": index,
                    "object_ids": objects.tolist(),
                    "support_pixels": pixels.sum((1, 2)).tolist(),
                }
            )
    if {row["frame"] for row in details} != set(frames):
        raise RuntimeError("tracker did not produce every requested source frame")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, frames=np.array(frames), **selected)
    report = {
        "scope": "Estimated source video-instance annotations, not calibration, geometry "
        "or task acceptance. Frame indices retain the original recording clock.",
        "source": str(source.resolve()),
        "seeds": str(seeds.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "seed_frame": int(seed_frame),
        "frames": details,
        "elapsed_s": time.monotonic() - started,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def sample_fit_images(
    batch: Path,
    output: Path,
    frames: int = 4,
    group: str | None = None,
    view_protocol: Path | None = None,
):
    import yaml

    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
    from arise.adapters.datasets.video import decode_frame

    config = yaml.safe_load(batch.read_text())
    if frames < 1:
        raise ValueError("image sampling needs a positive frame count")
    if group is not None and group not in config["groups"]:
        raise ValueError("requested group is absent from the frozen batch")
    if view_protocol and group is None:
        raise ValueError("an explicit view protocol needs its declared group")
    adapter = NpyMp4Adapter()
    episodes = {p.name: p for p in adapter.discover(Path(config["raw_root"]))}
    images, names = [], []
    for group_name, split in config["groups"].items():
        if group is not None and group_name != group:
            continue
        for name in split.get("fit", []):
            bundle = adapter.read(episodes[name])
            from arise.adapters.datasets import admitted_views

            allowed = admitted_views(
                batch,
                group_name,
                tuple(s.name for s in bundle.streams if s.kind == "rgb"),
                view_protocol,
            )
            for stream in bundle.streams:
                if stream.kind != "rgb" or stream.name not in allowed:
                    continue
                indices = np.unique(np.linspace(0, stream.samples - 1, frames).astype(int))
                for index in indices:
                    images.append(decode_frame(stream.resource, int(index)))
                    names.append(f"{group_name}/{name}/{stream.name}/{index}")
    if len({x.shape for x in images}) != 1:
        raise ValueError("heterogeneous sensors require separate sample batches, not resizing")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, images=np.stack(images), names=np.asarray(names))


def inpaint(source: Path, support: Path, checkpoint: Path, output: Path):
    import torch
    import torch.nn.functional as functional

    torch.set_num_threads(4)
    rgb = np.asarray(Image.open(source).convert("RGB"))
    observed = np.load(support, allow_pickle=False)["observed"]
    if observed.shape != rgb.shape[:2]:
        raise ValueError("surface support and texture dimensions differ")
    missing = ~observed
    context = rgb.copy()
    context[missing] = 0
    model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    image = torch.from_numpy(context.transpose(2, 0, 1).copy()).float()[None] / 255
    mask = torch.from_numpy(missing.astype(np.float32))[None, None]
    h, w = observed.shape
    padding = (0, (-w) % 8, 0, (-h) % 8)
    with torch.inference_mode():
        prediction = model(
            functional.pad(image, padding, mode="reflect"),
            functional.pad(mask, padding, mode="reflect"),
        )[0, :, :h, :w]
    predicted = (prediction.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    result = rgb.copy()
    result[missing] = predicted[missing]
    if not np.array_equal(result[observed], rgb[observed]):
        raise RuntimeError("completion changed observed surface evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(output)
    print(
        f"ARISE completed {int(missing.sum())} unobserved texels; they remain estimates", flush=True
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--batch", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--frames", type=int, default=4)
    sample.add_argument("--group")
    sample.add_argument("--view-protocol", type=Path)
    seg = sub.add_parser("segment")
    seg.add_argument("--source", type=Path, required=True)
    seg.add_argument("--output", type=Path, required=True)
    seg.add_argument("--checkpoint", type=Path, required=True)
    seg.add_argument("--prompts", nargs="+", required=True)
    seg.add_argument("--crop-xyxy", nargs=4, type=int)
    seg.add_argument("--confidence", type=float, default=0.3)
    seg.add_argument("--box-prompts", action="store_true")
    seg.add_argument("--crop-boxes", action="store_true")
    track = sub.add_parser("track", help="offline source-instance tracking from frame-zero masks")
    for name in ("source", "seeds", "checkpoint", "output"):
        track.add_argument("--" + name, type=Path, required=True)
    track.add_argument("--frames", type=int, nargs="+", required=True)
    track.add_argument("--cache", type=Path)
    track.add_argument("--seed-frame", type=int, default=0)
    fill = sub.add_parser("inpaint")
    for name in ["source", "support", "checkpoint", "output"]:
        fill.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        sample_fit_images(args.batch, args.output, args.frames, args.group, args.view_protocol)
    elif args.command == "segment":
        segment(
            args.source,
            args.output,
            args.checkpoint,
            tuple(args.prompts),
            tuple(args.crop_xyxy) if args.crop_xyxy else None,
            args.confidence,
            args.box_prompts,
            args.crop_boxes,
        )
    elif args.command == "track":
        track_instances(
            args.source,
            args.seeds,
            args.checkpoint,
            args.output,
            tuple(args.frames),
            args.cache,
            args.seed_frame,
        )
    else:
        inpaint(args.source, args.support, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
