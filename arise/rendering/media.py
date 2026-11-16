"""Unlabelled delivery videos and explicitly labelled, host-only evidence reviews."""

import argparse
import hashlib
import json
import math
import subprocess
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image

from arise.adapters.datasets import frames as recording_frames
from arise.adapters.datasets import read_bindings, read_episode
from arise.adapters.datasets.video import video_frames, video_info
from arise.domain.recording import HdfBindings
from arise.runtime.provenance import digest


def reference_review(bundle, reference_path: Path, directory: Path) -> dict:
    """Show every declared fit/check target before calibration; never an actor packet."""
    from PIL import ImageDraw

    from arise.adapters.datasets import frame
    from arise.domain.protocol import CameraMaskReference
    from arise.reconstruction.camera_evidence import read_reference

    reference = read_reference(reference_path)
    if reference.episode != bundle.episode:
        raise ValueError("reference review requires its actual source episode")
    source_root = bundle.root if bundle.root.is_dir() else bundle.root.parent
    if directory.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("reference reviews must stay outside original recordings")
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    if set(reference.source_sha256) != set(streams):
        raise ValueError("reference cameras differ from the source recording")
    for name, stream in streams.items():
        if digest(stream.resource) != reference.source_sha256[name]:
            raise ValueError("reference source bytes changed: " + name)
    identity = {
        "reference_sha256": digest(reference_path),
        "masks_sha256": digest(reference.masks)
        if isinstance(reference, CameraMaskReference)
        else None,
    }
    manifest = directory / "review.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity:
            raise ValueError("use a new review directory for changed references")
        if all(Path(view["image"]).is_file() for view in previous["views"]):
            return previous
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "source-reference-review-1",
        "scope": "Host-only fit/check reference review. Do not deliver check RGB to actors. "
        "Masks/points retain their declared provenance; this export grants no acceptance.",
        "episode": bundle.episode,
        "reference": str(reference_path.resolve()),
        "identity": identity,
        "representation": "masks" if isinstance(reference, CameraMaskReference) else "points",
        "layout": "Source RGB above reference overlay; robot masks red, other masks green.",
        "views": [],
    }
    with ExitStack() as stack:
        masks = (
            stack.enter_context(np.load(reference.masks, allow_pickle=False))
            if isinstance(reference, CameraMaskReference)
            else None
        )
        names = list(map(str, masks["names"])) if masks is not None else []
        prompts = list(map(str, masks["prompts"])) if masks is not None else []
        for camera in streams:
            rows = [r for r in reference.observations if r.sensor == camera]
            frames = sorted({r.frame for r in rows})
            if not frames:
                raise ValueError("reference has no targets for camera " + camera)
            sample = frame(bundle, camera, frames[0])
            h, w = sample.shape[:2]
            sheet = Image.new("RGB", (3 * w, math.ceil(len(frames) / 3) * (2 * h + 24)))
            draw = ImageDraw.Draw(sheet)
            details = []
            for column, index in enumerate(frames):
                source = frame(bundle, camera, index)
                if source.shape != sample.shape:
                    raise ValueError("source image dimensions changed within a camera")
                overlay = source.copy()
                observations = [r for r in rows if r.frame == index]
                counts = {}
                for observation in observations:
                    color = (230, 35, 35)
                    if masks is not None:
                        if observation.class_label != "robot":
                            color = (40, 190, 70)
                        match = [
                            i
                            for i, name in enumerate(names)
                            if name.split("/")[1:] == [bundle.episode, camera, str(index)]
                        ]
                        if len(match) != 1:
                            raise ValueError("mask review lacks an unambiguous source frame")
                        row, prompt = match[0], prompts.index(observation.prompt)
                        values = masks[f"m_{row}_{prompt}"]
                        target = values.any((0, 1)) if len(values) else np.zeros((h, w), bool)
                        valid = masks.get(f"valid_{row}_{prompt}", np.ones((h, w), bool)).copy()
                        for occlusion in reference.occluding_prompts:
                            values = masks[f"m_{row}_{prompts.index(occlusion)}"]
                            if len(values):
                                valid &= ~values.any((0, 1))
                        target &= valid
                        overlay[target] = 0.4 * overlay[target] + 0.6 * np.array(color)
                        counts[observation.prompt] = int(target.sum())
                    else:
                        point = Image.fromarray(overlay)
                        painter = ImageDraw.Draw(point)
                        x, y = observation.pixel_xy
                        painter.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
                        overlay = np.array(point)
                        counts[observation.point] = 1
                x, y = column % 3 * w, column // 3 * (2 * h + 24)
                sheet.paste(Image.fromarray(source), (x, y + 24))
                sheet.paste(Image.fromarray(overlay), (x, y + 24 + h))
                draw.text(
                    (x + 5, y + 5),
                    f"{camera} frame {index} / {observations[0].split}",
                    fill="white",
                )
                details.append(
                    {"frame": index, "split": observations[0].split, "target_counts": counts}
                )
            image_path = directory / f"camera-{len(report['views']):02d}.png"
            sheet.save(image_path)
            report["views"].append(
                {
                    "camera": camera,
                    "resolution": [w, h],
                    "image": str(image_path.resolve()),
                    "frames": details,
                }
            )
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report


def initial_review(bundle, native_packet: Path, cameras: tuple[str, ...], output: Path):
    """Fitting RGB only: source frame zero above current native reset, no evaluator layers."""
    from PIL import ImageOps

    from arise.adapters.datasets import frame

    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("review requires distinct source cameras")
    sheet = Image.new("RGB", (640 * len(cameras), 720), "white")
    with np.load(native_packet, allow_pickle=False) as packet:
        for i, camera in enumerate(cameras):
            source, native = frame(bundle, camera, 0), packet[camera]
            for row, pixels in enumerate((source, native)):
                if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                    raise ValueError("review accepts current RGB only")
                tile = ImageOps.pad(Image.fromarray(pixels), (640, 360), color="white")
                sheet.paste(tile, (640 * i, 360 * row))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "scope": "fitting RGB frame zero / native legal reset; no extra simulation",
                "episode": bundle.episode,
                "cameras": [
                    {
                        "camera": name,
                        "source_frame": 0,
                        "native_time_s": 0,
                        "clock": streams[name].clock.model_dump(mode="json")
                        if streams[name].clock
                        else None,
                        "source_sha256": digest(streams[name].resource),
                    }
                    for name in cameras
                ],
                "native_packet_sha256": digest(native_packet),
            },
            indent=2,
        )
    )


def _review_video_frames(path, chosen, expected):
    wanted, selected, count = set(map(int, chosen)), {}, 0
    with video_frames(path) as frames:
        for index, pixels in enumerate(frames):
            if index in wanted:
                selected[index] = pixels
            count += 1
    if count != expected or set(selected) != wanted:
        raise ValueError("review video contradicts stored capture frame identities")
    return selected


def paired_review(bundle, rollout: Path, cameras: tuple[str, ...], output: Path) -> dict:
    """Bind fitting source/native pixels by original frame index, including failed replays."""
    from PIL import ImageDraw, ImageOps

    from arise.adapters.datasets import camera_times, frame

    output.mkdir(parents=True, exist_ok=True)
    source_root = bundle.root if bundle.root.is_dir() else bundle.root.parent
    if output.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("fitting reviews must remain outside original recordings")
    inspect_packet = rollout / "inspect.npz"
    trace_path = rollout / "replay.npz"
    buffers = rollout / "frames.npz"
    videos = trace_path.exists() and all((rollout / f"{name}.mp4").is_file() for name in cameras)
    if (not inspect_packet.exists()
        and not (trace_path.exists() and buffers.exists()) and not videos):
        return {"available": False, "reason": "no saved fitting RGB buffers or complete videos"}
    images, views = [], []
    with ExitStack() as stack:
        packet = (
            stack.enter_context(np.load(
                inspect_packet if inspect_packet.exists() else buffers, allow_pickle=False
            )) if inspect_packet.exists() or buffers.exists() else None
        )
        trace = (
            stack.enter_context(np.load(trace_path, allow_pickle=False))
            if not inspect_packet.exists()
            else None
        )
        contact_times = []
        if trace is not None and "contacts_force_xyz_N_depth_m_count" in trace:
            from arise.simulation.diagnostics import contact_summary

            for row in contact_summary(trace, limit=12):
                stamp = row["penetration_time_s"]
                if all(abs(stamp - old) > 0.05 for old in contact_times):
                    contact_times.append(stamp)
                if len(contact_times) == 3:
                    break
        for camera in cameras:
            pixels = packet[camera][None] if trace is None else (
                packet[f"rgb_{camera}"] if packet is not None else None
            )
            indices = np.array([0]) if trace is None else (
                packet[f"indices_{camera}"] if packet is not None
                else trace[f"capture_{camera}_indices"]
            )
            native_times = np.array([0.0]) if trace is None else trace[f"capture_{camera}_s"]
            native_slots = np.arange(len(native_times))
            if trace is not None and len(indices) != len(native_times):
                captured = trace[f"capture_{camera}_indices"]
                if len(captured) != len(native_times) or len(np.unique(captured)) != len(captured):
                    raise ValueError("native capture clock identities disagree")
                slots = {int(index): slot for slot, index in enumerate(captured)}
                if not all(int(index) in slots for index in indices):
                    raise ValueError("RGB preview samples lack attested capture identities")
                native_slots = np.array([slots[int(index)] for index in indices])
                native_times = native_times[native_slots]
            if ((pixels is not None and len(pixels) != len(indices))
                or len(indices) != len(native_times)):
                raise ValueError("fitting RGB buffers and capture identities disagree")
            if not len(indices):
                continue
            chosen = np.unique(np.linspace(0, len(indices) - 1, min(8, len(indices))).astype(int))
            if contact_times:
                chosen = np.unique([
                    *np.linspace(0, len(indices) - 1, min(5, len(indices))).astype(int),
                    *(int(np.argmin(abs(native_times - stamp))) for stamp in contact_times),
                ])
            if pixels is None:
                pixels = _review_video_frames(rollout / f"{camera}.mp4", chosen, len(indices))
            origin = (
                int(trace["origin_unix_ns"])
                if trace is not None and "origin_unix_ns" in trace
                else 0
            )
            source_times = camera_times(bundle, camera, origin) if trace is not None else None
            # Keep later phases visible without shrinking every tile into one wide strip.
            for page, group in enumerate(np.array_split(chosen, (len(chosen) + 3) // 4)):
                sheet = Image.new("RGB", (512 * len(group), 2 * (384 + 28)), "white")
                painter = ImageDraw.Draw(sheet)
                pairs = []
                for column, j in enumerate(group):
                    source_index = int(indices[j])
                    pair = (frame(bundle, camera, source_index), pixels[j])
                    for row, rgb in enumerate(pair):
                        tile = ImageOps.contain(Image.fromarray(rgb), (512, 384))
                        x, y = column * 512, row * (384 + 28)
                        sheet.paste(tile, (x, y + 28))
                        label = ("SOURCE" if row == 0 else "NATIVE") + (
                            f" {camera} frame={source_index}"
                        )
                        if trace is not None:
                            stamp = source_times[source_index] if row == 0 else native_times[j]
                            label += f" t={stamp:.4f}s"
                        painter.text((x + 6, y + 6), label, fill="black")
                    pairs.append(
                        {
                            "source_frame": source_index,
                            "native_capture_index": int(native_slots[j]),
                            "source_s": float(source_times[source_index])
                            if trace is not None
                            else None,
                            "native_s": float(native_times[j]),
                        }
                    )
                suffix = "" if page == 0 else f"-{page + 1:02d}"
                path = output / f"{camera}-source-native{suffix}.jpg"
                sheet.save(path, quality=92)
                images.append(str(path.resolve()))
                views.append(
                    {
                        "camera": camera,
                        "image": str(path.resolve()),
                        "sha256": digest(path),
                        "pairs": pairs,
                    }
                )
        event_path = rollout / "event-frames.npz"
        if trace is not None and event_path.is_file():
            events = stack.enter_context(np.load(event_path, allow_pickle=False))
            stamps = events["times_s"]
            names = events["names"].astype(str)
            event_limit = max(4, 2 * len(trace.get("robot_names", ())) + 2)
            if len(stamps) != len(names) or len(stamps) > event_limit:
                raise ValueError("native diagnostic event identities are invalid")
            for camera in cameras:
                pixels = events[f"rgb_{camera}"]
                if len(pixels) != len(stamps):
                    raise ValueError("event pixels and native timestamps disagree")
                if not len(stamps):
                    continue
                source_times = camera_times(bundle, camera, origin)
                sheet = Image.new("RGB", (512 * len(stamps), 824), "white")
                painter, pairs = ImageDraw.Draw(sheet), []
                for column, (stamp, label) in enumerate(zip(stamps, names, strict=True)):
                    index = int(np.argmin(np.abs(source_times - stamp)))
                    for row, rgb in enumerate((frame(bundle, camera, index), pixels[column])):
                        x, y = column * 512, row * 412
                        sheet.paste(ImageOps.contain(Image.fromarray(rgb), (512, 384)), (x, y + 28))
                        actual = source_times[index] if row == 0 else stamp
                        prefix = "SOURCE nearest" if row == 0 else "NATIVE event"
                        painter.text(
                            (x + 5, y + 5), f"{prefix} {label} t={actual:.4f}s", fill="black"
                        )
                    pairs.append(
                        {
                            "event": label,
                            "source_frame": index,
                            "source_s": float(source_times[index]),
                            "native_s": float(stamp),
                        }
                    )
                path = output / f"{camera}-physical-events.jpg"
                sheet.save(path, quality=92)
                images.append(str(path.resolve()))
                views.append(
                    {
                        "camera": camera,
                        "image": str(path.resolve()),
                        "sha256": digest(path),
                        "pairs": pairs,
                        "scope": "Diagnostic event times, separate from CV scoring samples",
                    }
                )
    manifest = {
        "split": "fit",
        "available": bool(images),
        "episode": bundle.episode,
        "scope": "Matched fitting source/current native RGB; no new simulation or score",
        "rgb_capture": "initial-packet" if inspect_packet.exists() else
        "saved-buffers" if buffers.exists() else "complete-video",
        "contact_peak_times_s": contact_times,
        "native_rgb_sha256": {
            str(path.resolve()): digest(path) for path in (
                (inspect_packet,) if inspect_packet.exists() else
                (buffers,) if buffers.exists() else
                tuple(rollout / f"{name}.mp4" for name in cameras)
            )
        },
        "native_trace_sha256": digest(trace_path) if trace_path.exists() else None,
        "layout": "Source upper row, native lower row; each row has a 28px header. "
        "Display tiles fit 512x384; sheet coordinates are not raw-image coordinates.",
        "images": images,
        "views": views,
    }
    path = output / "visual-evidence.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {**manifest, "manifest": str(path.resolve()), "manifest_sha256": digest(path)}


def export_comparison(
    episode: Path,
    rollout: Path,
    frames: Path,
    output: Path,
    *,
    bindings: HdfBindings | None = None,
    views: tuple[str, ...] | None = None,
    simulation: Path | None = None,
    diagnostic: bool = False,
    appearance: bool = False,
) -> dict:
    """Export all source-frame identities as N columns × two rows, without overlays.

    Columns preserve native pixels, letterboxing different heights. This explicit
    frame-index comparison requires equal per-view counts. Asynchronous/ragged
    recordings need a separately declared timing/layout recipe; never drop a view
    or silently resample its clock to fit the grid.
    """
    bundle = read_episode(episode, bindings=bindings)
    if frames.resolve() != (rollout / "frames.npz").resolve() and not appearance:
        raise ValueError(
            "external frame buffers require an explicit offline appearance declaration"
        )
    source_directory = (bundle.root if bundle.root.is_dir() else bundle.root.parent).resolve()
    destinations_paths = [output, *((simulation,) if simulation else ())]
    if (
        len({path.resolve() for path in destinations_paths}) != len(destinations_paths)
        or any(path.suffix.lower() != ".mp4" for path in destinations_paths)
        or any(path.resolve().is_relative_to(source_directory) for path in destinations_paths)
    ):
        raise ValueError("use distinct MP4 export paths outside the original recording")
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    views = views or tuple(streams)
    if not views or len(set(views)) != len(views) or set(views) != set(streams):
        raise ValueError("comparison must include every distinct declared camera")
    counts = {s.samples for s in streams.values()}
    if len(counts) != 1:
        raise ValueError("different camera frame counts require an explicit alignment recipe")
    count = counts.pop()
    report = yaml.safe_load((rollout / "replay.yaml").read_text())
    if (
        report.get("episode") != bundle.episode
        or report.get("pose_injections_after_reset") != 0
        or report.get("diagnostic_until_s") is not None
        or not math.isclose(report["duration_s"], report["source_duration_s"], abs_tol=1e-7)
        or report["duration_s"] <= 0
        or report.get("solver_settings", {}).get("valid") is not True
        or report.get("rigid_body_ccd", {}).get("valid") is not True
        or not report.get("actuator_drive_types")
        or any(v.get("valid") is not True for v in report["actuator_drive_types"].values())
        or (not diagnostic and report.get("task_outcome", {}).get("success") is not True)
    ):
        raise ValueError("comparison requires an audited complete rollout of this source episode")
    with (
        np.load(frames, allow_pickle=False) as data,
        np.load(rollout / "replay.npz", allow_pickle=False) as trace,
    ):
        images = {name: data[f"rgb_{name}"] for name in views}
        for name in views:
            indices = data[f"indices_{name}"]
            if (
                not np.array_equal(indices, np.arange(count))
                or not np.array_equal(indices, trace[f"capture_{name}_indices"])
                or len(trace[f"capture_{name}_s"]) != count
                or images[name].shape
                != (count, *next(s.resolution[::-1] for s in bundle.sensors if s.name == name), 3)
            ):
                raise ValueError(
                    "comparison needs complete, matching native source-frame identities"
                )
    widths = [images[name].shape[2] for name in views]
    row_height = max(images[name].shape[1] for name in views)
    width = sum(widths) + sum(widths) % 2
    height = 2 * row_height
    fps = Fraction(str(count / report["duration_s"])).limit_denominator(1_000_000)
    destinations = {"comparison": (output, height)}
    if simulation:
        destinations["simulation"] = (simulation, row_height + row_height % 2)
    processes = {}
    try:
        for name, (path, h) in destinations.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            processes[name] = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-threads",
                    "4",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(path),
                ],
                stdin=subprocess.PIPE,
            )
        with ExitStack() as stack:
            sources = {name: stack.enter_context(recording_frames(bundle, name)) for name in views}
            for index in range(count):
                top = Image.new("RGB", (width, row_height))
                bottom = Image.new("RGB", (width, row_height))
                x = 0
                for name, w in zip(views, widths, strict=True):
                    reference = next(sources[name])
                    if reference.shape != images[name][index].shape:
                        raise ValueError("source and simulation pixel dimensions differ")
                    offset = (x, (row_height - reference.shape[0]) // 2)
                    top.paste(Image.fromarray(reference), offset)
                    bottom.paste(Image.fromarray(images[name][index]), offset)
                    x += w
                combined = Image.new("RGB", (width, height))
                combined.paste(top, (0, 0))
                combined.paste(bottom, (0, row_height))
                processes["comparison"].stdin.write(combined.tobytes())
                if simulation:
                    plain = Image.new("RGB", (width, destinations["simulation"][1]))
                    plain.paste(bottom, (0, 0))
                    processes["simulation"].stdin.write(plain.tobytes())
                if index in {0, count // 2, count - 1}:
                    combined.save(output.with_name(output.stem + f"-{index:06d}.jpg"), quality=92)
            if any(next(source, None) is not None for source in sources.values()):
                raise ValueError("source images exceed their declared sample count")
        for process in processes.values():
            process.stdin.close()
            if process.wait(timeout=60) != 0:
                raise RuntimeError("comparison video encoding failed")
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
    result = {
        "episode": bundle.episode,
        "layout": {"columns": len(views), "rows": 2},
        "views": list(views),
        "source_frames_per_view": count,
        "output_fps": str(fps),
        "physical_duration_s": report["duration_s"],
        "text_overlay": False,
        "task_success": report["task_outcome"]["success"],
        "timing": "frame-index comparison paced to full physical duration; source clocks "
        "and precise native capture times remain in recording metadata and replay.npz",
        "policy_observation_certified": False,
        "frames_kind": "offline appearance" if appearance else "native camera RGB",
        "adapter_bindings": (
            read_bindings(episode, bindings) if isinstance(bindings, Path) else bindings
        ).model_dump(mode="json")
        if bindings
        else None,
        "recording_clocks": {
            s.name: s.clock.model_dump(mode="json") if s.clock else None for s in streams.values()
        },
        "sources": {
            str(p): digest(p)
            for p in (*bundle.input_files, frames, rollout / "replay.yaml", rollout / "replay.npz")
        },
        "videos": {
            name: {"path": str(path), "sha256": digest(path), "info": video_info(path)}
            for name, (path, _) in destinations.items()
        },
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result


def export_preview(manifest: Path, output: Path, *, diagnostic: bool = False):
    """Reuse captured RGB; explicit diagnosis permits an honestly labelled failed rollout."""
    a = SimpleNamespace(manifest=manifest, output=output)
    m = json.loads(manifest.read_text())
    for path, version in m["sources"].items():
        if digest(Path(path)) != version:
            raise ValueError(f"Native evidence changed: {path}")
    root = Path(m["directory"])
    appearance = m.get("appearance")
    frames_path = Path(m.get("frames_override", root / "frames.npz"))
    if "frames_override" in m and (not appearance or str(frames_path) not in m["sources"]):
        raise ValueError("Appearance layers need explicit kind and hashed frame provenance")
    report = yaml.safe_load((root / "replay.yaml").read_text())
    trace = np.load(root / "replay.npz")
    data = np.load(frames_path)
    views = m["views"]
    if not (
        (diagnostic or report["task_outcome"]["success"] is True)
        and report["pose_injections_after_reset"] == 0
        and report["diagnostic_until_s"] is None
        and abs(report["source_duration_s"] - report["duration_s"]) < 1e-7
        and report["solver_settings"]["valid"]
        and all(v["valid"] for v in report["actuator_drive_types"].values())
    ):
        raise ValueError(
            "Preview requires audited complete dynamics; failed outcomes need diagnostic=True"
        )
    if (
        report["capture_mode"] != "diagnostic_keyframes"
        or not views
        or len(set(views)) != len(views)
    ):
        raise ValueError(
            "This layout requires three or five explicitly sampled native camera views"
        )
    images = {v: data[f"rgb_{v}"] for v in views}
    shapes = {x.shape[1:] for x in images.values()}
    if len(shapes) != 1:
        raise ValueError("Mixed camera resolutions need an explicit layout")
    h, w, c = next(iter(shapes))
    assert c == 3
    duration = report["duration_s"]
    fps = 15
    times = np.minimum(np.arange(math.ceil(duration * fps) + 1) / fps, duration)
    mapping = {}
    details = []
    for view in views:
        indices = data[f"indices_{view}"]
        stamps = trace[f"capture_{view}_s"]
        expected = np.linspace(0, m["source_frame_counts"][view] - 1, len(stamps)).astype(int)
        if not (
            len(images[view]) == len(stamps)
            and np.array_equal(indices, expected)
            and np.array_equal(indices, trace[f"capture_{view}_indices"])
            and (np.diff(stamps) > 0).all()
        ):
            raise ValueError(f"Capture identities/clocks disagree: {view}")
        mapping[view] = np.clip(
            np.searchsorted(stamps, times, side="right") - 1, 0, len(stamps) - 1
        )
        details.append(
            {
                "camera": view,
                "source_frames": m["source_frame_counts"][view],
                "native_captures": len(stamps),
                "first_capture_s": float(stamps[0]),
                "last_capture_s": float(stamps[-1]),
                "max_capture_gap_s": float(np.diff(stamps).max()),
                "mapping_sha256": hashlib.sha256(mapping[view].astype("<i8").tobytes()).hexdigest(),
            }
        )
    columns = min(3, len(views))
    rows = math.ceil(len(views) / columns)
    positions = []
    for index in range(len(views)):
        row = index // columns
        row_count = min(columns, len(views) - row * columns)
        positions.append((int((columns - row_count) * w / 2) + (index % columns) * w, row * h))
    size = (columns * w, rows * h)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        m["ffmpeg"],
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{size[0]}x{size[1]}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.output),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    qa = []
    try:
        for index, _time in enumerate(times):
            frame = Image.new("RGB", size, (16, 21, 18))
            for view, position in zip(views, positions, strict=True):
                frame.paste(Image.fromarray(images[view][mapping[view][index]]), position)
            proc.stdin.write(frame.tobytes())
            if index in (0, len(times) // 2, len(times) - 1):
                qa.append(frame.copy())
        proc.stdin.close()
        proc.stdin = None
        error = proc.communicate(timeout=60)[1].decode(errors="replace")
        if proc.returncode:
            raise RuntimeError(error)
    except BaseException:
        proc.kill()
        proc.communicate()
        raise
    sheet = Image.new("RGB", (size[0], size[1] * len(qa)))
    for i, frame in enumerate(qa):
        sheet.paste(frame, (0, i * size[1]))
    sheet.thumbnail((1152, 2400))
    sheet.save(a.output.with_suffix(".jpg"), quality=95)
    qa[0].resize((960, round(size[1] * 960 / size[0]))).save(
        a.output.with_name(a.output.stem + "-poster.jpg"), quality=95
    )
    result = {
        "method": "plain-gaussian-hybrid-preview-1"
        if appearance
        else "plain-native-multiview-preview-1",
        "run": m["run"],
        "appearance": appearance,
        "scope": (
            "Shared Gaussian background, native foreground and physical trace. "
            "No new glass refraction or light transport. "
            if appearance
            else ""
        )
        + "Camera RGB images only, no added text. Full physical timeline, all cameras sampled. "
        "Previous capture at each common time; no image interpolation or geometric warping.",
        "text_overlay": False,
        "all_declared_views_sampled": True,
        "frame_complete_video": False,
        "source_duration_s": duration,
        "preview_fps": fps,
        "output_frames": len(times),
        "views": details,
        "layout": {
            "canvas": size,
            "native_camera_resolution": [w, h],
            "camera_positions": dict(zip(views, positions, strict=True)),
        },
        "task_success": report["task_outcome"].get("success"),
        "diagnostic": diagnostic,
        "policy_observation_certified": False,
        "pose_injections_after_reset": 0,
        "contact_penetration_max_m": report["contact_penetration_max_m"],
        "physical_steps": report["physical_steps"],
        "sources": m["sources"],
        "video": video_info(a.output),
        "video_sha256": digest(a.output),
        "visual_fidelity_accepted": False,
    }
    a.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"video": str(a.output), "native_run": m["run"], "text_overlay": False}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--diagnostic", action="store_true", help="Retain failed task outcomes honestly")
    a = p.parse_args()
    export_preview(a.manifest, a.output, diagnostic=a.diagnostic)


if __name__ == "__main__":
    main()
