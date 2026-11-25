"""Frozen, camera-specific image comparisons; no registration at scoring time."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from demo2eval.adapters.datasets import camera_times, content_fingerprint, read_episode
from demo2eval.adapters.datasets import frames as recording_frames
from demo2eval.adapters.datasets.video import video_frames
from demo2eval.domain.contracts import EvidenceBundle
from demo2eval.domain.recording import HdfBindings
from demo2eval.runtime.provenance import digest


def initial_image_metrics(images: dict, rendered) -> dict:
    """Exact local source/native initial RGB; no registration, resampling or view dropping."""
    from PIL import Image

    metrics = {}
    for name, path in images.items():
        with Image.open(path) as source:
            reference = np.asarray(source.convert("RGB"))
        native = rendered[name]
        values = image_metrics(reference, native)
        metrics[f"visual.{name}.ssim"] = values["ssim"]
        metrics[f"visual.{name}.rmse"] = float(
            np.sqrt(np.square(reference.astype(float) / 255 - native.astype(float) / 255).mean())
        )
    metrics["visual.ssim_worst"] = min(metrics[f"visual.{name}.ssim"] for name in images)
    metrics["visual.rmse_worst"] = max(metrics[f"visual.{name}.rmse"] for name in images)
    return metrics


def image_metrics(reference: np.ndarray, rendered: np.ndarray, region=None) -> dict:
    """RGB PSNR in dB and Wang SSIM (11 px, sigma 1.5, population moments)."""
    if reference.shape != rendered.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("visual comparison requires matching native RGB shapes")
    if reference.dtype != np.uint8 or rendered.dtype != np.uint8 or min(reference.shape[:2]) < 11:
        raise ValueError("visual comparison requires uint8 pixels and an 11-pixel SSIM window")
    a, b = reference.astype(np.float32) / 255, rendered.astype(np.float32) / 255
    valid = np.ones(a.shape[:2], bool) if region is None else np.asarray(region, bool)
    if valid.shape != a.shape[:2]:
        raise ValueError("region shape differs from the sensor")
    if not valid.any():
        return {"psnr_db": None, "ssim": None, "pixels": 0}
    mse = float(np.square(a - b)[valid].mean())
    # The explicit 100 dB cap represents exact equality, not an infinite JSON value.
    psnr = min(100.0, -10 * math.log10(mse)) if mse > 0 else 100.0

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT_101)

    ma, mb = blur(a), blur(b)
    va, vb = np.maximum(0, blur(a * a) - ma * ma), np.maximum(0, blur(b * b) - mb * mb)
    cov = blur(a * b) - ma * mb
    score = ((2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2)) / (
        (ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2)
    )
    # Exclude boundary windows; local regions must not include unrelated neighboring pixels.
    interior = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    interior[:5] = interior[-5:] = False
    interior[:, :5] = interior[:, -5:] = False
    return {
        "psnr_db": psnr,
        "ssim": float(score[interior].mean()) if interior.any() else None,
        "pixels": int(valid.sum()),
        "ssim_pixels": int(interior.sum()),
        "exact_match": mse == 0,
    }


def boundary_error(reference: np.ndarray, rendered: np.ndarray) -> float | None:
    """Symmetric visible-mask boundary distance in pixels, without alignment."""
    if reference.shape != rendered.shape or reference.ndim != 2:
        raise ValueError("boundary masks need matching two-dimensional pixels")
    if not reference.any() or not rendered.any():
        return None
    kernel = np.ones((3, 3), np.uint8)
    edges = [m & ~(cv2.erode(m.astype(np.uint8), kernel) > 0) for m in (reference, rendered)]
    distances = [cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) for m in edges]
    return float((distances[0][edges[1]].mean() + distances[1][edges[0]].mean()) / 2)


def region_perceptual(reference, rendered, support, perceptual):
    """Use one source-derived pixel box; small objects must not vanish in room-size pooling."""
    y, x = np.where(support)
    if not len(x):
        return None
    slices = []
    for values, size in ((y, support.shape[0]), (x, support.shape[1])):
        low, high = max(0, int(values.min()) - 16), min(size, int(values.max()) + 17)
        width = min(size, max(64, high - low))
        low = min(max(0, (low + high - width) // 2), size - width)
        slices.append(slice(low, low + width))
    box = tuple(slices)
    region = support[box][..., None]
    return perceptual(np.where(region, reference[box], 0), np.where(region, rendered[box], 0))


def mask_iou(reference: np.ndarray, rendered: np.ndarray) -> float | None:
    if reference.shape != rendered.shape:
        raise ValueError("silhouette shapes differ")
    a, b = np.asarray(reference, bool), np.asarray(rendered, bool)
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


def instance_motion(bundle: EvidenceBundle, reference: Path, rollout: Path) -> tuple[dict, dict]:
    """Compare identity-specific visible masks at exact source frames, without registration."""
    observed = np.load(reference, allow_pickle=False)
    truth_path = rollout / "semantic.npz"
    truth = np.load(truth_path, allow_pickle=False)
    physical = yaml.safe_load((rollout / "replay.yaml").read_text())
    if str(observed["episode"]) != bundle.episode or physical["episode"] != bundle.episode:
        raise ValueError("instance motion evidence refers to another episode")
    if str(observed["version"]) != "instance-masks-1" or str(observed["kind"]) != "estimated":
        raise ValueError("select an adapter for this instance evidence format or evidence kind")
    columns = [observed[name] for name in ("sensor", "frame", "object", "visibility")]
    if any(c.ndim != 1 or len(c) != len(columns[0]) for c in columns):
        raise ValueError("instance observations have inconsistent identity columns")
    if not np.issubdtype(columns[1].dtype, np.integer):
        raise ValueError("instance source frames must be integer indices")
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    source_names, hashes = observed["source_sensors"], observed["source_sha256"]
    if len(source_names) != len(hashes) or len(set(map(str, source_names))) != len(source_names):
        raise ValueError("instance references need unique source stream hashes")
    sources = dict(zip(map(str, source_names), map(str, hashes), strict=True))
    if set(map(str, columns[0])) - sources.keys():
        raise ValueError("instance observation lacks its original source video hash")
    for name, expected in sources.items():
        if name not in streams or digest(streams[name].resource) != expected:
            raise ValueError("instance reference source video failed its hash check")
    if "instances" not in truth or len(set(truth["instances"])) != len(truth["instances"]):
        raise ValueError("rollout lacks distinct native instance identities")
    identifiers = list(map(str, truth["instances"]))
    if set(map(str, columns[2])) - set(identifiers):
        raise ValueError("instance reference names are absent from the actual rollout")
    seen, rows, unknown, missing = set(), [], 0, 0
    for index, (sensor, frame, name, visibility) in enumerate(zip(*columns, strict=True)):
        sensor, name, frame, visibility = str(sensor), str(name), int(frame), str(visibility)
        key = (sensor, frame, name)
        if key in seen or frame < 0 or frame >= streams[sensor].samples:
            raise ValueError("instance source observations are duplicated or outside their clock")
        seen.add(key)
        if visibility not in {"visible", "partial", "unknown"}:
            raise ValueError("instance visibility must distinguish unknown observations")
        if visibility == "unknown":
            unknown += 1
            continue
        target = observed[f"m_{index}"]
        if target.dtype != bool or target.ndim != 2 or not target.any():
            raise ValueError("visible instance references need nonempty native-size binary masks")
        matches = np.flatnonzero(truth[f"indices_{sensor}"] == frame)
        if len(matches) != 1:
            missing += 1
            continue
        predicted = truth[f"instances_{sensor}"][matches[0]] == identifiers.index(name) + 1
        overlap = mask_iou(target, predicted)
        centre = np.array(np.nonzero(target)).mean(1)[::-1]
        estimate = (
            np.array(np.nonzero(predicted)).mean(1)[::-1] if predicted.any() else np.full(2, np.nan)
        )
        rows.append((sensor, name, frame, overlap, centre, estimate))
    report = {
        "version": "instance-visible-motion-1",
        "episode": bundle.episode,
        "sources": {"reference": digest(reference), "native_semantics": digest(truth_path)},
        "observed": len(rows),
        "unknown": unknown,
        "uncaptured": missing,
        "objects": {},
        "scope": "estimated visible-mask diagnostic; no fitted alignment or fidelity certification",
        "limitations": ["occlusion changes visible centroids", "absent masks remain unknown"],
    }
    for sensor, name in sorted({r[:2] for r in rows}):
        selected = sorted((r for r in rows if r[:2] == (sensor, name)), key=lambda r: r[2])
        a, b = np.array([r[4] for r in selected]), np.array([r[5] for r in selected])
        valid = np.isfinite(b).all(1)
        distance = np.linalg.norm(a[valid] - b[valid], axis=1)
        paired = valid[1:] & valid[:-1]
        motion = np.linalg.norm((np.diff(a, axis=0) - np.diff(b, axis=0))[paired], axis=1)
        report["objects"].setdefault(name, {})[sensor] = {
            "frames": len(selected),
            "missing_in_simulation": int((~valid).sum()),
            "iou_mean": float(np.mean([r[3] for r in selected])),
            "centroid_error_mean_px": float(distance.mean()) if len(distance) else None,
            "displacement_error_mean_px": float(motion.mean()) if len(motion) else None,
        }
    traces = {
        "sensor": np.array([r[0] for r in rows]),
        "object": np.array([r[1] for r in rows]),
        "frame": np.array([r[2] for r in rows], np.int64),
        "iou": np.array([r[3] for r in rows]),
        "observed_centroid_px": np.array([r[4] for r in rows]),
        "rendered_centroid_px": np.array([r[5] for r in rows]),
    }
    return report, traces


def aggregate(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("metric series must be nonempty and finite")
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.1)),
        "min": float(values.min()),
    }


def score_rollout(
    episode: Path,
    rollout: Path,
    output: Path,
    masks: Path | None = None,
    classes: dict[str, str] | None = None,
    *,
    diagnostic: bool = False,
    appearance_frames: Path | None = None,
    reference_views: tuple[str, ...] | None = None,
    bindings: HdfBindings | None = None,
    perceptual=None,
    region_roles: dict[str, str] | None = None,
) -> dict:
    """Evaluate every encoded frame; sampled semantic references remain explicitly estimated."""
    evidence = read_episode(episode, bindings=bindings)
    available = {s.name for s in evidence.streams if s.kind == "rgb"}
    selected = set(reference_views) if reference_views is not None else available
    if (
        not selected
        or not selected <= available
        or reference_views is not None
        and len(selected) != len(reference_views)
    ):
        raise ValueError("reference views must identify distinct recorded RGB streams")
    trace = np.load(rollout / "replay.npz", allow_pickle=False)
    if "origin_unix_ns" in trace:
        origin = int(trace["origin_unix_ns"])
    elif "origin_relative_s" in trace and evidence.adapter == "robodojo-hdf5-1":
        if float(trace["origin_relative_s"]) != 0:
            raise ValueError("HDF clocks require an explicit supported origin mapping")
        origin = 0
    else:
        raise ValueError("rollout is missing its recording clock reference")
    ref = np.load(masks, allow_pickle=False) if masks else None
    truth_path = rollout / "semantic.npz"
    truth = np.load(truth_path, allow_pickle=False) if truth_path.exists() else None
    mapping = classes or {}
    if ref is not None and not set(mapping) <= set(map(str, ref["prompts"])):
        raise ValueError("regional scoring references unknown source-mask prompts")
    if appearance_frames is not None and not diagnostic:
        raise ValueError("appearance-only frames require diagnostic scoring")
    keyframes_path = appearance_frames if appearance_frames is not None else rollout / "frames.npz"
    if diagnostic and not keyframes_path.is_file():
        raise ValueError("diagnostic scoring needs explicitly recorded keyframes")
    keyframes = np.load(keyframes_path, allow_pickle=False) if diagnostic else None
    references = {}
    if ref is not None:
        for i, name in enumerate(ref["names"]):
            _, identity, camera, index = str(name).split("/")
            if identity == evidence.episode:
                references[(camera, int(index))] = i
    arrays, views = {}, {}
    complete = not diagnostic
    for stream in evidence.streams:
        if stream.kind != "rgb" or stream.name not in selected:
            continue
        name = stream.name
        path = rollout / f"{name}.mp4"
        if keyframes is None and not path.is_file():
            views[name] = {"status": "missing_render"}
            complete = False
            continue
        captured = trace[f"capture_{name}_s"]
        # Integer epoch subtraction avoids losing sub-millisecond timestamp precision.
        reference_s = camera_times(evidence, name, origin)
        indices = (
            keyframes[f"indices_{name}"] if keyframes is not None else np.arange(len(reference_s))
        )
        if (
            indices.ndim != 1
            or len(indices) == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(np.diff(indices) <= 0)
            or indices[0] < 0
            or indices[-1] >= len(reference_s)
        ):
            raise ValueError("rendered source-frame indices must be increasing and in range")
        if len(captured) != len(indices) and diagnostic:
            capture_ids = trace[f"capture_{name}_indices"]
            slots = {int(index): i for i, index in enumerate(capture_ids)}
            if not all(int(index) in slots for index in indices):
                raise ValueError(f"sampled frames lack attested capture clocks: {name}")
            captured = captured[[slots[int(index)] for index in indices]]
        if len(captured) != len(indices):
            raise ValueError(f"capture count differs from the recorded clock: {name}")
        selected_times = reference_s[indices]
        series, local, perceptual_series, temporal = [], {}, [], []
        previous_residual, previous_index = None, None
        truth_indices = {}
        truth_labels = None
        if truth is not None:
            truth_indices = {int(k): i for i, k in enumerate(truth[f"indices_{name}"])}
            if ref is not None and mapping:
                # NPZ indexing decompresses a whole member; reuse it across masks and frames.
                truth_labels = truth[f"labels_{name}"]

        def pairs(stream=stream, path=path, name=name, indices=indices):
            if keyframes is None:
                with recording_frames(evidence, name) as real, video_frames(path) as simulated:
                    for index, pair in enumerate(zip(real, simulated, strict=True)):
                        yield index, *pair
            else:
                images = keyframes[f"rgb_{name}"]
                if len(images) != len(indices):
                    raise ValueError("keyframe pixels and source indices differ")
                cursor, source_count = 0, 0
                with recording_frames(evidence, name) as real:
                    for index, image in enumerate(real):
                        source_count += 1
                        if cursor < len(indices) and index == indices[cursor]:
                            yield index, image, images[cursor]
                            cursor += 1
                if cursor != len(indices) or source_count != stream.samples:
                    raise ValueError("source video contradicts the diagnostic frame index")

        for index, image, render in pairs():
            result = image_metrics(image, render)
            series.append([result["ssim"], result["psnr_db"]])
            perceptual_series.append(perceptual(image, render) if perceptual else None)
            residual = (image.astype(np.float32) - render.astype(np.float32)) / 255
            # Adjacent original frames only; sparse diagnostics cannot invent motion rates.
            if previous_index is not None and index == previous_index + 1:
                temporal.append(float(np.mean(np.abs(residual - previous_residual))))
            previous_residual, previous_index = residual, index
            ref_index = references.get((name, index))
            if ref_index is None:
                continue
            for prompt, native_class in mapping.items():
                j = list(ref["prompts"]).index(prompt)
                predicted = ref[f"m_{ref_index}_{j}"]
                if len(predicted) == 0:
                    # An empty prediction is not evidence of an absent object.
                    continue
                region = predicted.any(0).squeeze()
                metric = image_metrics(image, render, region)
                intersection = None
                boundary = None
                if index in truth_indices and truth_labels is not None:
                    labels = list(truth["classes"])
                    if native_class in labels:
                        silhouette = (
                            truth_labels[truth_indices[index]] == labels.index(native_class) + 1
                        )
                        intersection = mask_iou(region, silhouette)
                        boundary = boundary_error(region, silhouette)
                    elif (region_roles or {}).get(prompt) == "foreground":
                        # A declared physical foreground class absent from the native
                        # scene has no silhouette overlap. A radiance-only background
                        # has no independently comparable semantic geometry.
                        intersection = 0.0
                perceptual_region = None
                if perceptual:
                    perceptual_region = region_perceptual(image, render, region, perceptual)
                local.setdefault(prompt, []).append(
                    [
                        index,
                        metric["psnr_db"],
                        metric["ssim"],
                        intersection,
                        boundary,
                        perceptual_region,
                    ]
                )
        if len(series) != len(indices):
            raise ValueError(f"video frames contradict source timestamps: {name}")
        metrics = np.asarray(series)
        arrays[f"{name}_ssim_psnr"] = metrics.astype(np.float32)
        arrays[f"{name}_clock_error_s"] = captured - selected_times
        arrays[f"{name}_source_indices"] = indices
        view = {
            "frames": len(metrics),
            "source_selection_sha256": hashlib.sha256(
                np.asarray(indices, dtype="<i8").tobytes()
            ).hexdigest(),
            "source_frames": len(reference_s),
            "coverage": len(indices) / len(reference_s),
            "source_endpoints_sampled": bool(
                len(indices) >= 2 and indices[0] == 0 and indices[-1] == len(reference_s) - 1
            ),
            "ssim": aggregate(metrics[:, 0]),
            "psnr_db": aggregate(metrics[:, 1]),
            "lpips": aggregate(np.asarray(perceptual_series)) if perceptual else None,
            "temporal_error": aggregate(np.asarray(temporal)) if temporal else None,
            "clock_error_max_s": float(np.max(np.abs(captured - selected_times))),
            "phases": [
                {"ssim": aggregate(p[:, 0]), "psnr_db": aggregate(p[:, 1])}
                for p in np.array_split(metrics, min(3, len(metrics)))
            ],
            "regions": {},
        }
        if perceptual:
            arrays[f"{name}_lpips"] = np.asarray(perceptual_series, np.float32)
            for phase, values in zip(
                view["phases"], np.array_split(perceptual_series, len(view["phases"])), strict=True
            ):
                phase["lpips"] = aggregate(np.asarray(values))
        arrays[f"{name}_temporal_residual_change"] = np.asarray(temporal, np.float32)
        for label, rows in local.items():
            view["regions"][label] = {
                "frames": len(rows),
                "reference": "SAM3 estimate",
                "role": (region_roles or {}).get(label, "unspecified"),
            }
            for col, metric in [
                (1, "psnr_db"),
                (2, "ssim"),
                (3, "iou"),
                (4, "boundary_mean_px"),
                (5, "lpips"),
            ]:
                data = [row[col] for row in rows if row[col] is not None]
                view["regions"][label][metric] = aggregate(np.asarray(data)) if data else None
            arrays[f"{name}_{label.replace(' ', '_')}"] = np.asarray(rows, dtype=np.float32)
        view["role_regions"] = {}
        for role in ("foreground", "background"):
            members = {n: v for n, v in view["regions"].items() if v["role"] == role}
            grouped = {"regions": list(members), "aggregation": "worst visible semantic region"}
            for metric in ("ssim", "psnr_db", "lpips", "boundary_mean_px"):
                values = [v[metric]["mean"] for v in members.values() if v.get(metric) is not None]
                grouped[metric] = (
                    {
                        "mean": (min(values) if metric in {"ssim", "psnr_db"} else max(values)),
                        "known_regions": len(values),
                    }
                    if values
                    else None
                )
            view["role_regions"][role] = grouped
        views[name] = view
    native_path = rollout / "replay.yaml"
    native = yaml.safe_load(native_path.read_text()) if native_path.is_file() else {}
    conditions = {
        k: native.get(k)
        for k in (
            "execution_profile",
            "target_sources",
            "physics_dt_s",
            "actuator_drive_types",
            "solver_settings",
        )
    }
    try:
        fingerprint = native.get("source_fingerprint") or content_fingerprint(
            evidence, cameras=selected
        )
    except OSError:
        fingerprint = None
    report = {
        "episode": evidence.episode,
        "source_fingerprint": fingerprint,
        "roi_protocol": "source-mask-visible-regions" if masks else "full-frame-rgb",
        "execution_conditions": hashlib.sha256(
            json.dumps(conditions, sort_keys=True).encode()
        ).hexdigest(),
        "recording_adapter": evidence.adapter,
        "clock_reference": {
            s.name: s.clock.model_dump(mode="json") if s.clock else None
            for s in evidence.streams
            if s.kind == "rgb" and s.name in selected
        },
        "all_views": complete and selected == available,
        "all_declared_views_sampled": selected == available
        and set(views) == selected
        and all(v.get("source_endpoints_sampled", False) for v in views.values()),
        "selection_complete": complete,
        "withheld_views": sorted(available - selected),
        "scope": "diagnostic keyframes; not eligible for promotion"
        if diagnostic
        else "complete recording"
        if selected == available
        else "complete selected-view recording",
        "metric_version": "rgb-visible-region-role-residual-time-v4",
        "perceptual": getattr(perceptual, "paths", None),
        "temporal_protocol": "mean absolute change of RGB residual on adjacent source indices",
        "region_perceptual_protocol": "one source-mask box with16px margin/min64px; "
        "no resize; identical zero fill outside source support",
        "metric_implementation_sha256": digest(Path(__file__)),
        "sources": {
            "rollout": digest(rollout / "replay.npz"),
            "masks": digest(masks) if masks else None,
            "frames": digest(keyframes_path) if diagnostic else None,
            "videos": {
                stream.name: digest(rollout / f"{stream.name}.mp4")
                for stream in evidence.streams
                if stream.kind == "rgb"
                and stream.name in selected
                and (rollout / f"{stream.name}.mp4").is_file()
            },
            "semantics": digest(truth_path) if truth is not None else None,
        },
        "views": views,
        "limitations": [
            "Lossy encoding adds pixel error; scoring fits no exposure or image registration.",
            "SAM3 mask uncertainty is not calibrated metrology; missing masks remain unknown.",
            "Image similarity alone cannot certify physics or task success.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    output.write_text(yaml.safe_dump(report, sort_keys=False))
    return report


def main():
    """Optional isolated scoring process; LPIPS uses only explicit local weights."""
    import argparse
    import json

    parser = argparse.ArgumentParser()
    for name in ("episode", "rollout", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("masks", "bindings", "alexnet", "lpips-linear"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--views", nargs="+")
    parser.add_argument("--regions", default="{}")
    parser.add_argument("--region-roles", default="{}")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    perceptual = None
    if bool(args.alexnet) != bool(args.lpips_linear):
        parser.error("provide both LPIPS weight files")
    if args.alexnet:
        from demo2eval.rendering.visual_alignment import LocalLPIPS

        perceptual = LocalLPIPS(args.alexnet, args.lpips_linear)
    score_rollout(
        args.episode,
        args.rollout,
        args.output,
        args.masks,
        json.loads(args.regions),
        diagnostic=args.diagnostic,
        reference_views=tuple(args.views) if args.views else None,
        bindings=args.bindings,
        perceptual=perceptual,
        region_roles=json.loads(args.region_roles),
    )


if __name__ == "__main__":
    main()
