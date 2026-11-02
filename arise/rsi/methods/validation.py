"""Closed, host-owned method diagnostics; never scene completion scores."""

from __future__ import annotations

import math
from types import MappingProxyType


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def temporal_metrics(reference: dict) -> dict:
    """Explicit source identities and nonuniform seconds; no FPS or frame-zero default.

    Positions, when present, are translations in a common declared world frame in m.
    They measure trace motion, not physical registration or pose accuracy.
    """
    if (
        not isinstance(reference, dict)
        or not isinstance(reference.get("cameras"), dict)
        or not reference["cameras"]
    ):
        raise ValueError("missing camera reference")
    metrics = {}
    for camera, trace in reference["cameras"].items():
        if not isinstance(camera, str) or not camera or not isinstance(trace, dict):
            raise ValueError("camera references require explicit identities and frame dictionaries")
        times = [_number(t) for t in trace["intended_timestamps_s"]]
        frames = trace["frames"]
        if not times or any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("reference timestamps must strictly increase")
        stamps = [_number(f["timestamp_s"]) for f in frames]
        if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
            raise ValueError("frame timestamps must strictly increase")
        if not set(stamps) <= set(times):
            raise ValueError("frame timestamp outside intended camera clock")
        present = ["error_px" in f for f in frames]
        if any(present) and not all(present):
            raise ValueError("partial pixel references need explicit separate diagnostics")
        errors = [_number(f["error_px"]) for f in frames] if all(present) else []
        if any(e < 0 for e in errors):
            raise ValueError("pixel errors must be nonnegative")
        coverage = (
            "full"
            if stamps == times and len(times) > 1
            else "first_frame_only"
            if stamps == times[:1]
            else "partial"
        )
        row = {
            "coverage": coverage,
            "frame_count": len(frames),
            "rmse_px": math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None,
            "max_error_px": max(errors) if errors else None,
        }
        if any("position_m" in f for f in frames):
            if not trace.get("world_frame"):
                raise ValueError("positions require an explicit common world frame")
            positions = [tuple(_number(x) for x in f["position_m"]) for f in frames]
            if any(len(p) != 3 for p in positions):
                raise ValueError("position_m requires three coordinates")
            row["translation_span_m"] = max(math.dist(positions[0], p) for p in positions)
        for value in row.values():
            if isinstance(value, float):
                _number(value)
        metrics[camera] = row
    return {"cameras": metrics}


def temporal_frame_metrics(reference: dict) -> dict:
    """Frame identity remains authoritative when native timestamps are repeated."""
    if not isinstance(reference, dict) or not reference.get("cameras"):
        raise ValueError("missing camera reference")
    converted = {"cameras": {}}
    duplicates = {}
    for camera, trace in reference["cameras"].items():
        intended = trace["intended_frame_indices"]
        indices = [f["source_index"] for f in trace["frames"]]
        for values in (intended, indices):
            if not values or any(type(v) is not int or v < 0 for v in values):
                raise ValueError("frame identities require nonnegative integer indices")
            if any(b <= a for a, b in zip(values, values[1:], strict=False)):
                raise ValueError("source frame identities must be unique and ordered")
        times = [_number(f["timestamp_s"]) for f in trace["frames"]]
        if any(b < a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("camera capture clock moves backwards")
        duplicates[camera] = sum(a == b for a, b in zip(times, times[1:], strict=False))
        converted["cameras"][camera] = {
            **trace,
            "intended_timestamps_s": intended,
            "frames": [{**f, "timestamp_s": f["source_index"]} for f in trace["frames"]],
        }
    result = temporal_metrics(converted)
    for camera, row in result["cameras"].items():
        row["duplicate_timestamps"] = duplicates[camera]
    return result


def _score_temporal(reference, output, metric):
    try:
        expected = metric(reference)
    except (KeyError, TypeError, ValueError):
        return {
            "known": False,
            "accepted": False,
            "score": None,
            "reason": "missing or invalid temporal reference",
            "scope": "camera trace diagnostic",
        }
    # Each expected field has equal weight; extra cameras/claims cannot create gain.
    hits = total = 0
    actual = output.get("cameras", {}) if isinstance(output, dict) else {}
    if not isinstance(actual, dict):
        actual = {}
    for camera, row in expected["cameras"].items():
        got = actual.get(camera, {})
        for key, truth in row.items():
            total += 1
            if not isinstance(got, dict) or key not in got:
                continue
            value = got.get(key) if isinstance(got, dict) else None
            if isinstance(truth, float):
                try:
                    hits += math.isclose(_number(value), truth, rel_tol=1e-9, abs_tol=1e-9)
                except ValueError:
                    pass
            else:
                hits += type(value) is type(truth) and value == truth
    exact = hits == total and set(actual) == set(expected["cameras"])
    return {
        "known": True,
        "accepted": exact,
        "score": hits / total,
        "scope": "camera trace diagnostic; no calibration or reconstruction acceptance",
    }


def _temporal(reference, output):
    return _score_temporal(reference, output, temporal_metrics)


def _temporal_frames(reference, output):
    return _score_temporal(reference, output, temporal_frame_metrics)


def native_links_benchmark(evidence: dict, output: list[dict]) -> dict:
    """SDK-observed paths are the reference; candidate self-ratings are ignored."""
    robots = evidence["robots"]
    if len(output) != len(robots) or not robots:
        return {"accepted": False, "reason": "robot coverage changed"}
    expected = [dict(zip(r["bodies"], r["body_paths"], strict=True)) for r in robots]
    matches = sum(got == truth for got, truth in zip(output, expected, strict=True))
    legacy = [{n: f"{r['root']}/{n}" for n in r["bodies"]} for r in robots]
    old_matches = sum(got == truth for got, truth in zip(legacy, expected, strict=True))
    return {
        "accepted": matches == len(robots),
        "robot_count": len(robots),
        "exact_path_fraction": matches / len(robots),
        "baseline_exact_path_fraction": old_matches / len(robots),
        "improved": matches > old_matches,
        "scope": "native articulation link discovery",
    }


def _native(reference, output):
    if not isinstance(reference, dict) or not reference.get("robots"):
        return {"known": False, "accepted": False, "score": None, "reason": "missing SDK reference"}
    try:
        result = native_links_benchmark(reference, output)
    except (KeyError, TypeError, ValueError):
        result = {"accepted": False}
    return {**result, "known": True, "score": result.get("exact_path_fraction", 0.0)}


# A closed host registry. Config cannot supply imports, expressions or evaluator code.
EVALUATORS = MappingProxyType(
    {
        "native-links-v1": _native,
        "temporal-camera-v1": _temporal,
        "temporal-camera-frames-v2": _temporal_frames,
    }
)
