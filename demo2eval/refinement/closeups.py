import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from demo2eval.adapters.datasets import camera_times, frame
from demo2eval.refinement.agent import Closeup
from demo2eval.rendering.media import _review_video_frames
from demo2eval.runtime.layout import atomic_json, saved
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.contact_analysis import contact_evidence


def signed_image(root, source, version):
    path = Path(source).resolve()
    if path.is_relative_to(root.resolve()) and path.is_file() and digest(path) == version:
        return path
    return None


def source_picture(bundle, root, camera, index):
    stream = next(s for s in bundle.streams if s.kind == "rgb" and s.name == camera)
    color_order = getattr(stream, "decoded_color_order", None)
    key = hashlib.sha256(
        json.dumps(
            [
                "source-png-v1",
                bundle.adapter,
                bundle.episode,
                camera,
                stream.dataset_key,
                digest(stream.resource),
                index,
                *([color_order] if color_order else []),
            ],
        ).encode()
    ).hexdigest()
    path = root / "source-frames" / f"original-{index:06d}-{key[:16]}.png"
    receipt = path.with_suffix(".json")
    if receipt.is_file():
        if saved(receipt) != {"key": key, "png_sha256": digest(path)}:
            raise ValueError("original image cache failed hash verification")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".part")
    Image.fromarray(frame(bundle, camera, index)).save(staged, format="PNG")
    staged.replace(path)
    atomic_json(receipt, {"key": key, "png_sha256": digest(path)})
    return path


def capture_closeup(
    bundle,
    request: Closeup,
    output: Path,
    candidate: tuple[Path, dict],
    incumbent: tuple[Path, dict] | None = None,
    *,
    captured=None,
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
        key = label.lower()
        sparse = None
        if captured is not None and label == "CANDIDATE":
            origin, indices, timestamps, pixels = captured
        else:
            trace, video = directory / "replay.npz", directory / f"{camera}.mp4"
            frames = directory / "frames.npz"
            storage = video if video.name in artifacts else frames
            if any(artifacts.get(p.name) != digest(p) for p in (trace, storage)):
                raise ValueError("closeup replay inputs failed capture hash verification")
            with np.load(trace, allow_pickle=False) as data:
                indices = data[f"capture_{camera}_indices"]
                origin = int(data.get("origin_unix_ns", 0))
                timestamps = data.get(f"capture_{camera}_s")
            pixels = None
            if storage == frames:
                with np.load(frames, allow_pickle=False) as data:
                    sparse = data[f"indices_{camera}"]
                    pixels = data[f"rgb_{camera}"]
                if (
                    len(pixels) != len(sparse)
                    or len(set(sparse)) != len(sparse)
                    or not set(sparse) <= set(indices)
                ):
                    raise ValueError("closeup buffers lack attested native capture identities")
        if clock is not None and (
            origin != clock[0]
            or not np.array_equal(indices, clock[1])
            or not np.array_equal(timestamps, clock[2])
        ):
            raise ValueError("closeup replays use different source frame clocks")
        clock = origin, indices, timestamps
        slots = np.flatnonzero(indices == number)
        if timestamps is not None:
            capture["source_s"] = float(camera_times(bundle, camera, origin)[number])
        if sparse is not None and number not in sparse:
            capture[f"{key}_status"] = "frame_not_captured"
            continue
        if len(slots) != 1:
            raise ValueError("requested source frame lacks an exact native capture")
        slot = int(slots[0])
        capture[f"{key}_capture_index"] = slot
        if timestamps is not None:
            capture[f"{key}_s"] = float(timestamps[slot])
        if sparse is not None:
            slot = int(np.flatnonzero(sparse == number)[0])
        native = Image.fromarray(
            (pixels if pixels is not None else _review_video_frames(video, (slot,), len(indices)))[
                slot
            ]
        )
        if native.size != source.size:
            raise ValueError("closeup native and source pixel coordinates disagree")
        images.append((label, native))

    tiles = [ImageOps.contain(im.crop(crop), (480, 384)) for _, im in images]
    width, height = tiles[0].size
    column = max(128, width)
    sheet = Image.new("RGB", (max(len(tiles) * column, 420), height + 43), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), f"{camera} source frame {number}   ·   original crop {crop}", fill="black")
    if len(images) == 1:
        draw.text((94, 23), "No native frame at this index", fill="black")
    for i, ((label, _), tile) in enumerate(zip(images, tiles, strict=True)):
        left = i * column
        draw.text((left + 6, 23), label, fill="black")
        sheet.paste(tile, (left, 43))
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".staged.jpg")
    sheet.save(staged, quality=94)
    staged.replace(output)
    return {
        "image": str(output.resolve()),
        "sha256": digest(output),
        "source_resolution": source.size,
        "crop_xyxy": crop,
        "tile_resolution": (width, height),
        "pairs": [capture],
    }


def contact_events(data, fingers=None):
    return contact_evidence(data, fingers or {})["events"]


def item_checks(protocol, names):
    if status := protocol.get("hanging"):
        pegs = status["assigned"]
        return {
            str(n): n in status["supported"]
            and n in pegs
            and list(pegs.values()).count(pegs[n]) == 1
            for n in names
        }
    if status := protocol.get("sorting"):
        return {
            k: status["inside"].get(k) == [dest] and k in status["supported"]
            for k, dest in protocol["destinations"].items()
        }
    return protocol.get("seated", {})


def _motion_anchor(data, checks, contact_channels_recorded):
    names = data.get("object_names")
    if names is not None and len(names):
        poses = data["objects_pose"]
    else:
        names, poses = data.get("context_body_names"), data.get("context_body_pose")
    if names is None or not len(names) or poses is None or len(poses) < 2:
        return None
    displacement = np.linalg.norm(poses[..., :3] - poses[0, :, :3], axis=2)
    alignment = np.abs(np.einsum("tbi,bi->tb", poses[..., 3:], poses[0, :, 3:]))
    moving = (displacement >= 0.001) | (alignment <= np.cos(np.deg2rad(1)))
    samples, bodies = np.nonzero(moving)
    if not len(samples):
        return None
    i = min(range(len(samples)), key=lambda j: (checks.get(names[bodies[j]]) is not False, j))
    tick, body = samples[i], bodies[i]
    time = float(data["time_s"][tick])
    return dict(
        subject=str(names[body]),
        arm=None,
        start_s=time,
        end_s=time,
        body_motion=True,
        contact_channels_recorded=contact_channels_recorded,
    )


def focus_frames(bundle, directory, row, cameras, events=None, *, mounts=None, settling_s=0.5):
    """Use a matched close-up during contact and after separation, per recorded clock."""
    with np.load(directory / "replay.npz", allow_pickle=False) as data:
        fingers = row["physics"].get("finger_filters") or {}
        observed = {
            "contact_object_names",
            "contact_filter_names",
            "contacts_force_xyz_N_depth_m_count",
        } <= data.keys()
        if events is None:
            events = contact_events(data, fingers) if observed else []
        row["physics"]["interactions"] = events[:12]
        checks = item_checks(row["physics"].get("predicate") or {}, data.get("object_names", ()))
        row["physics"]["item_checks"] = checks
        candidates = [e for e in events if e["supported"] or checks.get(e["subject"]) is False]
        channels = data.get("command_gripper_normalized")
        actuators = (
            zip(data["robot_names"], channels.T, strict=True) if channels is not None else ()
        )
        for arm, opening in actuators:
            if not observed or len(fingers.get(arm, ())) < 2:
                continue
            low, high = np.percentile(opening, (5, 95))
            if high - low < 0.07:
                continue
            closed = opening < (low + high) / 2
            clock = data["time_s"]
            for event in events:
                if event["arm"] != arm:
                    continue
                end = event.get("last_loaded_s", event["end_s"])
                window = closed[(clock >= end) & (clock <= end + 0.30)]
                if (
                    len(window)
                    and clock[-1] >= end + 0.30
                    and window.all()
                    and not any(e["arm"] == arm and end < e["start_s"] < end + 0.30 for e in events)
                ):
                    candidates.append(dict(event, early_separation=True))
            transitions = np.flatnonzero(np.diff(np.r_[False, closed, False])).reshape(-1, 2)
            for i, stop in transitions:
                if not i:
                    continue
                t = float(clock[i])
                for e in events:
                    if (
                        e["arm"] == arm
                        and 0.15 < t - e["start_s"] < 1.25
                        and not closed[(clock >= e["start_s"]) & (clock < t)].any()
                    ):
                        e["before_midclose_s"] = round(t - e["start_s"], 4)
                        candidates.append(e)
                if not any(
                    e["arm"] == arm and e["start_s"] <= clock[stop - 1] and e["end_s"] + 0.4 > t
                    for e in events
                ):
                    candidates.append(
                        dict(arm=str(arm), subject=None, start_s=t, end_s=t, empty_grasp=True)
                    )
        event = min(
            candidates,
            key=lambda e: (
                checks.get(e["subject"]) is not False,
                e["start_s"],
                not e.get("before_midclose_s"),
                not e.get("early_separation"),
            ),
            default=None,
        )
        if event is None:
            event = (
                {**events[0], "contact_anchor_only": True}
                if events
                else _motion_anchor(data, checks, observed)
            )
        if (
            checks
            and all(checks.values())
            and events
            and row.get("task", {}).get("status") == "failure"
        ):
            moving = (row["physics"].get("trace_summary") or {}).get("terminal_motion") or {}
            actors = [e for e in events if e["subject"] in moving]
            last = max(actors or events, key=lambda e: e["end_s"])
            span = (row["physics"]["predicate"].get("settling") or {}).get("required_s", settling_s)
            end = float(data["time_s"][-1])
            event = dict(
                arm=last["arm"],
                subject=last["subject"],
                start_s=max(0.0, end - span),
                end_s=end,
                settling=True,
                release_s=last.get("last_loaded_s", last["end_s"]),
            )
        row["physics"]["focus"] = event
        if not event:
            return []
        if mounts:
            fixed = [c for c in cameras if not mounts.get(c)]
            active = [c for c in cameras if (mounts.get(c) or "").partition("/")[0] == event["arm"]]
            if event.get("settling"):
                cameras = fixed[:1] or active[:1] or list(cameras)[:1]
            else:
                cameras = (fixed[:1] + active[:1]) or list(cameras)[:2]
        active_camera = cameras[-1]
        views = []
        for camera in cameras:
            times = data[f"capture_{camera}_s"]
            indices = data[f"capture_{camera}_indices"]
            end = event["end_s"]
            missed = checks.get(event["subject"]) is False
            impact = event.get("new_contact_during_load")
            if event.get("settling") and len(times):
                instants = [
                    ("release", event["release_s"]),
                    ("settling", min(event["release_s"] + settling_s, event["start_s"])),
                    ("terminal", times[-1]),
                ]
            elif impact and (missed or event.get("unsupported_load")):
                touch = impact["first_s"]
                instants = [
                    ("approach", max(event["start_s"], touch - 0.08)),
                    ("contact", touch),
                    ("separation", end + 0.20),
                ]
                if camera == active_camera:
                    instants.insert(0, ("pickup", event["start_s"]))
                    if (lift := event.get("unsupported_load")) and "start_s" in lift:
                        instants.insert(1, ("lift_off", lift["start_s"]))
            elif event.get("before_midclose_s"):
                instants = [
                    ("contact", event["start_s"]),
                    ("load", event["start_s"] + event["before_midclose_s"]),
                ]
            elif event.get("early_separation") or (missed and not event.get("body_motion")):
                instants = [
                    ("pre_contact", event["start_s"]),
                    ("contact", max(event["start_s"], end - 0.10)),
                    ("separation", end + 0.20),
                ]
                load = event.get("first_loaded_s")
                if camera == active_camera and load is not None and load < instants[1][1]:
                    instants.insert(1, ("first_load", load))
            else:
                label = "motion" if event.get("body_motion") else "contact"
                instants = [
                    (f"pre_{label}", event["start_s"]),
                    (label, event["start_s"]),
                    ("after_motion" if label == "motion" else "separation", end + 0.20),
                ]
            chosen = {}
            for phase, t in instants:
                if not len(times) or t > times[-1]:
                    continue
                boundary = int(np.searchsorted(times, t))
                if phase in {"pre_contact", "pre_motion"}:
                    if not boundary:
                        continue
                    slot = boundary - 1
                elif phase in {"contact", "first_load", "motion"}:
                    slot = min(boundary, len(times) - 1)
                else:
                    slot = np.argmin(abs(times - t))
                number = int(indices[slot])
                chosen.setdefault(number, (phase, t, slot))
            args = {}
            if bundle is not None and len(chosen) > 1:
                video = directory / f"{camera}.mp4"
                trace = directory / "replay.npz"
                if any(row["artifacts"].get(p.name) != digest(p) for p in (trace, video)):
                    raise ValueError("closeup replay inputs failed capture hash verification")
                pixels = _review_video_frames(
                    video, [s for _, _, s in chosen.values()], len(indices)
                )
                args["captured"] = (int(data.get("origin_unix_ns", 0)), indices, times, pixels)
            for number, (phase, t, _) in chosen.items():
                filename = f"events/{camera}-{number}.jpg"
                req = Closeup(
                    camera=camera, source_frame=number, question="Check contact and separation"
                )
                info = capture_closeup(
                    bundle, req, directory / filename, (directory, row["artifacts"]), **args
                )
                views.append(
                    dict(
                        camera=camera,
                        file=filename,
                        scope="closeup",
                        phase=phase,
                        acting=camera == active_camera,
                        event_s=t,
                        sha256=info["sha256"],
                        pairs=info["pairs"],
                    )
                )
        return views
