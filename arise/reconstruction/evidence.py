"""Prepare declared source views and fitting-only image packets without fitting a scene."""

from pathlib import Path

import numpy as np

from arise.adapters.datasets import (
    camera_times,
    command_timeline,
    frame,
    measured_states,
    read_episode,
    recording_origin,
)


def temporal_samples(bundle, camera: str, count: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Cover time, joint configurations and gripper states in one permitted demonstration."""
    timelines = [command_timeline(bundle, arm, "state") for arm in bundle.arms]
    origin = recording_origin(bundle, timelines)
    times = camera_times(bundle, camera, origin)
    if count < 4 or len(times) < 1 or not np.isfinite(times).all():
        raise ValueError("source sampling needs a finite camera clock and at least four slots")
    features = []
    for arm in bundle.arms:
        clock, joints, opening = measured_states(bundle, arm, origin)
        values = np.column_stack((joints, opening))
        if not np.isfinite(values).all():
            raise ValueError("source sampling cannot replace invalid measured states")
        features.extend(np.interp(times, clock, v) for v in values.T)
    state = np.column_stack(features) if features else np.zeros((len(times), 1))
    scale = np.ptp(state, axis=0)
    state = (state - state.min(axis=0)) / np.maximum(scale, 0.05)
    duration = max(float(times[-1] - times[0]), 1e-9)
    state = np.column_stack((state, (times - times[0]) / duration))
    selected = list(np.unique(np.linspace(0, len(times) - 1, max(2, count // 3)).astype(int)))
    distance = np.full(len(times), np.inf)
    for index in selected:
        distance = np.minimum(distance, np.sum((state - state[index]) ** 2, axis=1))
    while len(selected) < min(count, len(times)):
        distance[selected] = -1
        index = int(np.argmax(distance))
        selected.append(index)
        distance = np.minimum(distance, np.sum((state - state[index]) ** 2, axis=1))
    indices = np.asarray(sorted(selected), dtype=int)
    return indices, times[indices], origin


def sample_recording(source: Path, output: Path, group: str, cameras, count: int) -> list[Path]:
    """Preserve source frame IDs and native pixel sizes; batch heterogeneous sizes separately."""
    if count < 4:
        raise ValueError("calibration preparation needs at least four candidate source times")
    bundle = read_episode(source)
    if set(cameras) != {s.name for s in bundle.sensors}:
        raise ValueError("prepare the exact camera projection before sampling")
    packets = {}
    for stream in bundle.streams:
        if stream.kind != "rgb":
            continue
        indices, timestamps, origin = temporal_samples(bundle, stream.name, count)
        for index, timestamp in zip(indices, timestamps, strict=True):
            rgb = frame(bundle, stream.name, int(index))
            values = packets.setdefault(rgb.shape[:2], {"images": [], "names": [], "time_s": []})
            values["images"].append(rgb)
            values["names"].append(f"{group}/{bundle.episode}/{stream.name}/{index}")
            values["time_s"].append(float(timestamp))
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for (height, width), packet in packets.items():
        path = output / f"source-{width}x{height}.npz"
        np.savez_compressed(
            path,
            images=np.stack(packet["images"]),
            names=packet["names"],
            time_s=packet["time_s"],
            origin_ns=origin,
            selection="motion-diverse-v1",
        )
        paths.append(path)
    return paths


def calibration_source_observability(source: dict) -> dict:
    """Select source-pixel support under supplied, fixed fit/check roles.

    Labels are declared by policy.min_pixels. Missing label counts stay unknown;
    an explicit zero means observed zero support. Counts bound each mask separately
    because semantic masks may overlap. No residual or geometric rank is estimated.
    No inputs are mutated, no frames are reassigned, and no evaluation is filtered.
    """

    def fields(value, expected, where):
        if not isinstance(value, dict) or set(value) != set(expected):
            raise ValueError(f"{where}: expected exactly {sorted(expected)}")

    def integer(value, minimum, where):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{where}: expected an integer >= {minimum}")
        return value

    def label(value, where):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: expected a nonempty source identity")

    fields(source, {"cameras", "policy", "frames"}, "source")
    cameras = source["cameras"]
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("cameras: declare every participating source camera")
    for camera in cameras:
        label(camera, "camera")
    if len(set(cameras)) != len(cameras):
        raise ValueError("cameras: duplicate source identities")
    policy = source["policy"]
    fields(
        policy,
        {
            "minimum_fit_frames",
            "minimum_check_frames",
            "minimum_entities_per_frame",
            "min_pixels",
        },
        "policy",
    )
    required = {
        "fit": integer(policy["minimum_fit_frames"], 2, "minimum_fit_frames"),
        "check": integer(policy["minimum_check_frames"], 1, "minimum_check_frames"),
    }
    minimum_entities = integer(
        policy["minimum_entities_per_frame"], 1, "minimum_entities_per_frame"
    )
    thresholds = policy["min_pixels"]
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError("min_pixels: declare semantic labels and positive support thresholds")
    for entity, threshold in thresholds.items():
        label(entity, "semantic label")
        integer(threshold, 1, f"min_pixels[{entity!r}]")
    if not isinstance(source["frames"], list):
        raise TypeError("frames: expected a list of source rows")

    selected, excluded_rows, excluded_entities = [], [], []
    counts = {camera: {"fit": 0, "check": 0} for camera in cameras}
    seen = set()
    for row in source["frames"]:
        fields(row, {"sensor", "frame", "split", "image_pixels", "pixels"}, "frame row")
        label(row["sensor"], "sensor")
        if row["sensor"] not in counts:
            raise ValueError(f"unexpected source camera {row['sensor']!r}")
        integer(row["frame"], 0, "frame")
        if row["split"] not in ("fit", "check"):
            raise ValueError("split: supplied role must be fit or check")
        identity = (row["sensor"], row["frame"])
        if identity in seen:
            raise ValueError(
                f"duplicate source frame identity {identity!r}; fit/check must be disjoint"
            )
        seen.add(identity)
        image_pixels = integer(row["image_pixels"], 1, "image_pixels")
        if not isinstance(row["pixels"], dict):
            raise TypeError("pixels: expected observed semantic pixel counts")
        key = {name: row[name] for name in ("sensor", "frame", "split")}
        for entity, count in row["pixels"].items():
            label(entity, "semantic label")
            integer(count, 0, f"pixels[{entity!r}]")
            if count > image_pixels:
                raise ValueError(f"{identity!r}/{entity}: pixel count exceeds image_pixels")
            if entity not in thresholds:
                excluded_entities.append(
                    {
                        **key,
                        "label": entity,
                        "observed_pixels": count,
                        "reason": "entity_not_declared_by_policy",
                    }
                )
        supported = {}
        for entity, threshold in thresholds.items():
            count = row["pixels"].get(entity)
            if count is not None and count >= threshold:
                supported[entity] = count
            else:
                excluded_entities.append(
                    {
                        **key,
                        "label": entity,
                        "observed_pixels": count,
                        "minimum_pixels": threshold,
                        "reason": "evidence_unavailable"
                        if count is None
                        else "insufficient_source_pixels",
                    }
                )
        if len(supported) < minimum_entities:
            excluded_rows.append(
                {
                    **key,
                    "image_pixels": image_pixels,
                    "supported_entities": list(supported),
                    "minimum_entities": minimum_entities,
                    "reason": "insufficient_supported_entities",
                }
            )
            for entity, count in supported.items():
                excluded_entities.append(
                    {
                        **key,
                        "label": entity,
                        "observed_pixels": count,
                        "reason": "frame_has_insufficient_supported_entities",
                    }
                )
        else:
            selected.append({**key, "image_pixels": image_pixels, "pixels": supported})
            counts[row["sensor"]][row["split"]] += 1

    coverage = {
        camera: {
            "selected_frames": dict(counts[camera]),
            "gaps": {
                split: max(0, needed - counts[camera][split]) for split, needed in required.items()
            },
        }
        for camera in cameras
    }
    return {
        "ready": all(not any(view["gaps"].values()) for view in coverage.values()),
        "selected_observations": selected,
        "excluded_rows": excluded_rows,
        "excluded_entities": excluded_entities,
        "cameras": coverage,
        "scope": "source-pixel coverage only; not calibration, geometry or replay acceptance",
    }
