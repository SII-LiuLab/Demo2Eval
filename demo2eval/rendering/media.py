import json
import math
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from demo2eval.adapters.datasets import frames as recording_frames
from demo2eval.adapters.datasets import presentation_rate, read_bindings, read_episode
from demo2eval.adapters.datasets.video import VideoWriter, video_frames, video_info
from demo2eval.domain.recording import HdfBindings
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.replay_evidence import physical_constraints


def _review_video_frames(path, chosen, expected):
    wanted = set(map(int, chosen))
    if expected < 1 or any(i < 0 or i >= expected for i in wanted):
        raise ValueError("review frame outside stored capture")
    indices = sorted(wanted | {int(expected) - 1})
    with video_frames(path, select=(*indices, int(expected))) as frames:
        selected = list(frames)
    if len(selected) != len(indices):
        raise ValueError("review video contradicts stored capture frame identities")
    return {i: v for i, v in zip(indices, selected, strict=True) if i in wanted}


def paired_review(
    bundle, rollout: Path, cameras: tuple[str, ...], output: Path, *, incumbent: Path | None = None
) -> dict:
    """Bind fitting source/native pixels by original frame index, including failed replays."""
    from PIL import ImageDraw, ImageOps

    from demo2eval.adapters.datasets import camera_times, frame

    output.mkdir(parents=True, exist_ok=True)
    source_root = bundle.root if bundle.root.is_dir() else bundle.root.parent
    if output.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("fitting reviews must remain outside original recordings")
    inspect_packet = rollout / "inspect.npz"
    trace_path = rollout / "replay.npz"
    buffers = rollout / "frames.npz"
    videos = trace_path.exists() and all((rollout / f"{name}.mp4").is_file() for name in cameras)
    if incumbent is not None and (
        not videos or not all((incumbent / f"{name}.mp4").is_file() for name in cameras)
    ):
        raise ValueError("comparative review needs complete native videos for both versions")
    if (
        not inspect_packet.exists()
        and not (trace_path.exists() and buffers.exists())
        and not videos
    ):
        return {"available": False, "reason": "no saved fitting RGB buffers or complete videos"}
    images, views = [], []
    with ExitStack() as stack:
        reference = (
            stack.enter_context(np.load(incumbent / "replay.npz", allow_pickle=False))
            if incumbent is not None
            else None
        )
        packet = (
            stack.enter_context(
                np.load(inspect_packet if inspect_packet.exists() else buffers, allow_pickle=False)
            )
            if reference is None and (inspect_packet.exists() or buffers.exists())
            else None
        )
        trace = (
            stack.enter_context(np.load(trace_path, allow_pickle=False))
            if reference is not None or not inspect_packet.exists()
            else None
        )
        contact_times = []
        if trace is not None and "contacts_force_xyz_N_depth_m_count" in trace:
            from demo2eval.simulation.diagnostics import contact_summary

            for row in contact_summary(trace, limit=12):
                stamp = row["penetration_time_s"]
                if all(abs(stamp - old) > 0.05 for old in contact_times):
                    contact_times.append(stamp)
                if len(contact_times) == 3:
                    break
        for camera in cameras:
            pixels = (
                packet[camera][None]
                if trace is None
                else (packet[f"rgb_{camera}"] if packet is not None else None)
            )
            indices = (
                np.array([0])
                if trace is None
                else (
                    packet[f"indices_{camera}"]
                    if packet is not None
                    else trace[f"capture_{camera}_indices"]
                )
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
            if (pixels is not None and len(pixels) != len(indices)) or len(indices) != len(
                native_times
            ):
                raise ValueError("fitting RGB buffers and capture identities disagree")
            if not len(indices):
                continue
            chosen = np.unique(np.linspace(0, len(indices) - 1, min(8, len(indices))).astype(int))
            if contact_times:
                chosen = np.unique(
                    [
                        *np.linspace(0, len(indices) - 1, min(5, len(indices))).astype(int),
                        *(int(np.argmin(abs(native_times - stamp))) for stamp in contact_times),
                    ]
                )
            if pixels is None:
                pixels = _review_video_frames(rollout / f"{camera}.mp4", chosen, len(indices))
            previous = None
            if reference is not None:
                previous_indices = reference[f"capture_{camera}_indices"]
                previous_times = reference[f"capture_{camera}_s"]
                if (
                    not np.array_equal(previous_indices, indices)
                    or len(previous_times) != len(indices)
                    or int(reference.get("origin_unix_ns", 0))
                    != int(trace.get("origin_unix_ns", 0))
                ):
                    raise ValueError("candidate and incumbent use different source frame clocks")
                previous = _review_video_frames(incumbent / f"{camera}.mp4", chosen, len(indices))
            origin = (
                int(trace["origin_unix_ns"])
                if trace is not None and "origin_unix_ns" in trace
                else 0
            )
            source_times = camera_times(bundle, camera, origin) if trace is not None else None
            for page, group in enumerate(np.array_split(chosen, (len(chosen) + 3) // 4)):
                labels = (
                    ("SOURCE", "NATIVE")
                    if previous is None
                    else ("SOURCE", "INCUMBENT", "CANDIDATE")
                )
                sheet = Image.new("RGB", (512 * len(group), len(labels) * (384 + 28)), "white")
                painter = ImageDraw.Draw(sheet)
                pairs = []
                for column, j in enumerate(group):
                    source_index = int(indices[j])
                    source_image = frame(bundle, camera, source_index)
                    images_at_index = (
                        (source_image, pixels[j])
                        if previous is None
                        else (source_image, previous[j], pixels[j])
                    )
                    for row, (rgb, prefix) in enumerate(zip(images_at_index, labels, strict=True)):
                        tile = ImageOps.contain(Image.fromarray(rgb), (512, 384))
                        x, y = column * 512, row * (384 + 28)
                        sheet.paste(tile, (x, y + 28))
                        label = f"{prefix} {camera} frame={source_index}"
                        if trace is not None:
                            stamp = source_times[source_index] if row == 0 else native_times[j]
                            if prefix == "INCUMBENT":
                                stamp = previous_times[j]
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
                    if previous is not None:
                        pairs[-1]["incumbent_s"] = float(previous_times[j])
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
                        "compared_incumbent": previous is not None,
                    }
                )
        event_path = rollout / "event-frames.npz"
        if reference is None and trace is not None and event_path.is_file():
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
    sampled = incumbent is None and (inspect_packet.exists() or buffers.exists())
    image_inputs = (
        (inspect_packet if inspect_packet.exists() else buffers,)
        if sampled
        else tuple(rollout / f"{name}.mp4" for name in cameras)
    )
    manifest = {
        "split": "fit",
        "available": bool(images),
        "episode": bundle.episode,
        "scope": "Matched source-frame identities from retained native evidence",
        "rgb_capture": "initial-packet"
        if sampled and inspect_packet.exists()
        else "saved-buffers"
        if sampled
        else "complete-video",
        "contact_peak_times_s": contact_times,
        "native_rgb_sha256": {str(path.resolve()): digest(path) for path in image_inputs},
        "native_trace_sha256": digest(trace_path) if trace_path.exists() else None,
        "layout": (
            "Rows: source, incumbent, candidate. "
            if incumbent is not None
            else "Rows: source, native. "
        )
        + "Tiles fit 512x384 with a 28px header; sheet coordinates are not raw-image coordinates.",
        "images": images,
        "views": views,
    }
    if incumbent is not None:
        manifest["incumbent"] = str(incumbent.resolve())
        manifest["incumbent_trace_sha256"] = digest(incumbent / "replay.npz")
        manifest["incumbent_rgb_sha256"] = {
            camera: digest(incumbent / f"{camera}.mp4") for camera in cameras
        }
    path = output / "visual-evidence.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {**manifest, "manifest": str(path.resolve()), "manifest_sha256": digest(path)}


def export_comparison(
    episode: Path,
    rollout: Path,
    frames: Path | None,
    output: Path,
    *,
    bindings: HdfBindings | None = None,
    views: tuple[str, ...] | None = None,
    simulation: Path | None = None,
    diagnostic: bool = False,
    appearance: bool = False,
) -> dict:
    """Export all source-frame identities as N columns × two rows, without overlays."""
    bundle = read_episode(episode, bindings=bindings)
    if appearance and frames is None:
        raise ValueError("appearance export requires a complete frame buffer")
    if frames and frames.resolve() != (rollout / "frames.npz").resolve() and not appearance:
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
    outcome = physical_constraints(report)["task_success"]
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
        or (not diagnostic and outcome is not True)
    ):
        raise ValueError("comparison requires an audited complete rollout of this source episode")
    sizes = {s.name: s.resolution for s in bundle.sensors}
    videos = {name: rollout / f"{name}.mp4" for name in views}
    inputs = [frames] if frames else list(videos.values())
    if any(p.resolve() == v.resolve() for p in destinations_paths for v in videos.values()):
        raise ValueError("export must not overwrite a captured video")
    with np.load(rollout / "replay.npz", allow_pickle=False) as trace:
        for name in views:
            if (
                not np.array_equal(trace[f"capture_{name}_indices"], np.arange(count))
                or len(trace[f"capture_{name}_s"]) != count
            ):
                raise ValueError(
                    "comparison needs complete, matching native source-frame identities"
                )
    widths = [sizes[name][0] for name in views]
    row_height = max(sizes[name][1] for name in views)
    width = sum(widths) + sum(widths) % 2
    height = 2 * row_height
    rates = {presentation_rate(bundle, name, report["duration_s"]) for name in views}
    fps = Fraction(str(rates.pop() if len(rates) == 1 else count / report["duration_s"]))
    fps = fps.limit_denominator(1_000_000)
    destinations = {"comparison": (output, height)}
    if simulation:
        destinations["simulation"] = (simulation, row_height + row_height % 2)
    with ExitStack() as stack:
        writers = {}
        for name, (path, h) in destinations.items():
            writers[name] = VideoWriter(path, (width, h), fps, comparison=True)
            stack.callback(writers[name].close)
        sources = {name: stack.enter_context(recording_frames(bundle, name)) for name in views}
        if frames:
            data = stack.enter_context(np.load(frames, allow_pickle=False))
            if not all(np.array_equal(data[f"indices_{k}"], np.arange(count)) for k in views):
                raise ValueError(
                    "comparison needs complete, matching native source-frame identities"
                )
            images = {k: iter(data[f"rgb_{k}"]) for k in views}
        else:
            images = {k: stack.enter_context(video_frames(v)) for k, v in videos.items()}
        canvas = np.zeros((height + row_height % 2, width, 3), dtype=np.uint8)
        for index in range(count):
            x = 0
            for name, w in zip(views, widths, strict=True):
                reference = next(sources[name], None)
                simulated = next(images[name], None)
                if reference is None or simulated is None:
                    raise ValueError("missing source or native video frames")
                if reference.shape != simulated.shape or reference.shape != (
                    *sizes[name][::-1],
                    3,
                ):
                    raise ValueError("source and simulation pixel dimensions differ")
                y = (row_height - len(reference)) // 2
                for image in (reference, simulated):
                    if image.dtype != np.uint8:
                        raise ValueError("expected uint8 RGB pixels")
                    canvas[y : y + len(image), x : x + w] = image
                    y += row_height
                x += w
            writers["comparison"].write(canvas[:height])
            if simulation:
                writers["simulation"].write(canvas[row_height:])
            if index in {0, count // 2, count - 1}:
                Image.fromarray(canvas[:height]).save(
                    output.with_name(output.stem + f"-{index:06d}.jpg"), quality=92
                )
        if any(next(it, None) is not None for it in (*sources.values(), *images.values())):
            raise ValueError("source or native images exceed their declared sample count")
    result = {
        "episode": bundle.episode,
        "layout": {"columns": len(views), "rows": 2},
        "views": list(views),
        "source_frames_per_view": count,
        "output_fps": str(fps),
        "physical_duration_s": report["duration_s"],
        "text_overlay": False,
        "task_success": outcome,
        "timing": "Frame-index comparison at the common source presentation rate where available. "
        "Recording clocks and replay.npz specify the source and native capture times.",
        "policy_observation_certified": False,
        "frames_kind": "offline appearance"
        if appearance
        else ("native camera RGB" if frames else "decoded native MP4"),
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
            for p in (*bundle.input_files, *inputs, rollout / "replay.yaml", rollout / "replay.npz")
        },
        "videos": {
            name: {"path": str(path), "sha256": digest(path), "info": video_info(path)}
            for name, (path, _) in destinations.items()
        },
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result
