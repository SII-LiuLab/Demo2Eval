"""Local fitting diagnostics only; never a scoring or policy observation backend."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field, model_validator

from arise.adapters.datasets import camera_times, frames, read_bindings, read_episode
from arise.adapters.datasets.video import video_frames
from arise.domain.contracts import Claim, Contract, Finite, SceneSpec, read_contract
from arise.runtime.provenance import digest


class AuditPhase(Contract):
    """Explicit half-open source-clock intervals; the final endpoint is included."""

    name: str = Field(min_length=1)
    start_s: Finite = Field(ge=0)
    end_s: Finite = Field(gt=0)


class AppearanceAudit(Contract):
    version: Literal["appearance-audit-1"] = "appearance-audit-1"
    recipe: Path
    recording: Path
    bindings: Path | None = None
    phases: tuple[AuditPhase, ...] = Field(min_length=1)
    masks: Path | None = None
    fitting_support: Path | None = None
    mask_provenance: Claim | None = None
    mask_source_sha256: dict[str, str] = Field(default_factory=dict)
    # Prompts explicitly name each region. An incomplete foreground's complement
    # is not independent background evidence.
    regions: dict[str, Literal["foreground", "background"]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def explicit_evidence(self):
        if (
            self.phases[0].start_s != 0
            or len({p.name for p in self.phases}) != len(self.phases)
            or any(p.end_s <= p.start_s for p in self.phases)
            or any(a.end_s != b.start_s for a, b in zip(self.phases, self.phases[1:], strict=False))
        ):
            raise ValueError("audit phases must uniquely partition the source clock from zero")
        if self.masks is not None and (
            not self.mask_provenance
            or self.mask_provenance.kind not in {"estimated", "measured"}
            or not self.mask_source_sha256
            or not self.regions
        ):
            raise ValueError("source masks need independent provenance, stream hashes and regions")
        if self.masks is None and (self.regions or self.mask_source_sha256 or self.mask_provenance):
            raise ValueError("mask metadata requires its concrete reference file")
        return self


def audit_inputs(path: Path, admit=lambda p: None) -> tuple[Path, ...]:
    """Expand only consumed inputs, checking permission BEFORE opening every document.

    The trusted FrozenCase uses this to freeze resources. Runtime admission uses exact
    frozen files or owned files, including symlink targets, never directory allowlists.
    Model/toolkit paths in GaussianComposite are unused execution hints in this audit.
    """
    from arise.rendering.gaussian.composite import GaussianComposite
    from arise.runtime.artifacts import referenced_files

    paths = []

    def add(p):
        if not p.is_absolute():
            raise ValueError("audit resources must use absolute paths")
        admit(p)
        if not p.is_file():
            raise ValueError("missing concrete audit input: " + str(p))
        paths.append(p.resolve())

    add(path)
    plan = read_contract(path, AppearanceAudit)
    add(plan.recipe)
    recipe = read_contract(plan.recipe, GaussianComposite)
    if not recipe.native.is_absolute() or not recipe.output.is_absolute():
        raise ValueError("audit capture directories must use absolute paths")
    add(recipe.scene)
    scene = read_contract(recipe.scene, SceneSpec)
    # referenced_files checks existence but does not open asset contents.
    for p in referenced_files(scene):
        add(p)
    add(recipe.cloud)
    if recipe.surface_backing:
        add(recipe.surface_backing)
        for p in referenced_files(read_contract(recipe.surface_backing, SceneSpec)):
            add(p)
    for name in ("replay.yaml", "replay.npz", "semantic.npz"):
        add(recipe.native / name)
    if (recipe.native / "frames.npz").is_file():
        add(recipe.native / "frames.npz")
    else:
        for sensor in scene.sensors:
            add(recipe.native / f"{sensor.name}.mp4")
    for name in ("frames.npz", "report.json"):
        candidate = recipe.output / name
        if candidate.is_file():
            add(candidate)
    if plan.bindings:
        add(plan.bindings)
        binding = read_bindings(plan.recording, plan.bindings)
        from arise.domain.recording import HdfBindings

        if isinstance(binding, HdfBindings):
            for estimate in (binding.rate_estimate, *binding.stream_rates.values()):
                if estimate:
                    add(estimate.evidence)
        elif binding.intrinsics_path:
            add(binding.intrinsics_path)
    if not plan.recording.is_absolute():
        raise ValueError("audit recording must use an absolute path")
    admit(plan.recording)
    if plan.recording.is_file() and plan.recording.suffix.lower() in {".h5", ".hdf5"}:
        import h5py

        # HDF external/soft links and virtual/external storage could bypass the
        # resource allowlist before the adapter returns its input inventory.
        with h5py.File(plan.recording, "r") as data:
            seen = set()

            def check_group(group):
                address = h5py.h5o.get_info(group.id).addr
                if address in seen:
                    return
                seen.add(address)
                for name in group:
                    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                        raise ValueError("audit recordings require local HDF hard links")
                    item = group[name]
                    if isinstance(item, h5py.Group):
                        check_group(item)
                    elif item.is_virtual or item.external:
                        raise ValueError("audit recordings cannot use external HDF storage")

            check_group(data)
    if plan.recording.is_dir():
        # The NPY/MP4 adapter is flat. Check its identity-derived paths before
        # allowing the adapter to open numeric files or invoke local ffprobe.
        add(plan.recording / "metadata.json")
        metadata = json.loads((plan.recording / "metadata.json").read_text())
        names = [*metadata["arm_names"], *(c["name"] for c in metadata["cameras"])]
        if any(
            not isinstance(n, str) or not n or "/" in n or "\\" in n or n in {".", ".."}
            for n in names
        ):
            raise ValueError("recording channel identities must be flat names")
        for child in plan.recording.iterdir():
            if child.is_file():
                add(child)
    binding = plan.bindings
    bundle = read_episode(plan.recording, bindings=binding)
    for p in bundle.input_files:
        add(p)
    if plan.masks:
        add(plan.masks)
    if plan.fitting_support:
        add(plan.fitting_support)
    return tuple(dict.fromkeys(paths))


def _indices(value, samples, label):
    if (
        value.ndim != 1
        or not np.issubdtype(value.dtype, np.integer)
        or np.any(np.diff(value) <= 0)
        or np.any(value < 0)
        or np.any(value >= samples)
    ):
        raise ValueError(label + ": frame IDs must be increasing and within the source timeline")
    return value


def _summary(rows):
    """Keep metrics separate and expose worst frames; no reward or aggregate gate."""
    result = {"frames": len(rows)}
    for key in (
        "mae_rgb",
        "psnr_db",
        "ssim",
        "usable_fraction",
        "native_static_overlap",
        "fitting_foreground_overlap",
    ):
        values = [r[key] for r in rows if r.get(key) is not None]
        result[key] = (
            {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}
            if values
            else None
        )
    if rows:
        result["worst_mae_frame"] = max(rows, key=lambda r: r["mae_rgb"])["frame"]
        result["signed_bias_rgb_mean"] = np.mean([r["signed_bias_rgb"] for r in rows], 0).tolist()
    return result


def region_errors(reference, rendered, regions):
    """RGB errors use explicit independent source regions, including uncertain edges."""
    from arise.rendering.metrics import image_metrics

    result = {}
    for name, region in regions.items():
        metric = image_metrics(reference, rendered, region)
        metric["mae_rgb"] = (
            float(np.abs(reference.astype(float) - rendered.astype(float))[region].mean() / 255)
            if region.any()
            else None
        )
        metric["usable_fraction"] = float(region.mean())
        metric["signed_bias_rgb"] = (
            ((rendered.astype(float) - reference.astype(float))[region].mean(0) / 255).tolist()
            if region.any()
            else None
        )
        result[name] = metric
    return result


def audit(
    path: Path, expected_inputs: dict[str, str] | None = None, recording: Path | None = None
) -> dict:
    """Worker entrypoint; the host has already admitted and frozen the complete inputs."""
    import cv2

    from arise.rendering.gaussian.composite import GaussianComposite
    from arise.rendering.gaussian.field import GaussianCloud

    def admit(p):
        if (
            expected_inputs is not None
            and str(p.resolve()) not in expected_inputs
            and p.resolve() != recording
        ):
            raise ValueError("worker audit resource was not frozen by the host")

    inputs = audit_inputs(path, admit)
    before = {str(p): digest(p) for p in inputs}
    if expected_inputs is not None and before != expected_inputs:
        raise ValueError("host-frozen audit input identities changed before worker execution")
    plan = read_contract(path, AppearanceAudit)
    recipe = read_contract(plan.recipe, GaussianComposite)
    scene = read_contract(recipe.scene, SceneSpec)
    cloud = GaussianCloud.load(recipe.cloud, expected_frame=scene.world_frame)
    bound = plan.bindings
    bundle = read_episode(plan.recording, bindings=bound)
    physical = yaml.safe_load((recipe.native / "replay.yaml").read_text())
    if scene.case != bundle.episode or physical["episode"] != bundle.episode:
        raise ValueError("appearance source/native episode identity differs")
    identity_issues = []
    if physical.get("scene_sha256") != digest(recipe.scene):
        identity_issues.append("native scene hash differs or is missing")
    source_hashes = {str(p): before[str(p)] for p in bundle.input_files}
    # Legacy replay reports have no byte binding. Same episode and clocks alone
    # cannot establish that a native job used these exact source bytes.
    if physical.get("source_sha256") != source_hashes:
        identity_issues.append("native source byte binding missing or differs")
    if (recipe.output / "frames.npz").is_file():
        report_path = recipe.output / "report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if report.get("config") != recipe.model_dump(mode="json") or report.get(
            "cloud_sha256"
        ) != digest(recipe.cloud):
            identity_issues.append("composite recipe/cloud binding missing or differs")
    dynamic = {a.class_label for a in scene.assets if a.dynamic} | {"robot", "gripper"}
    static = {a.class_label for a in scene.assets if not a.dynamic}
    if set(recipe.static_classes) & dynamic or not set(recipe.static_classes) <= static:
        raise ValueError("appearance static classes disagree with the scene")
    sensors = {s.name: s for s in scene.sensors}
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    if set(sensors) != set(streams):
        raise ValueError("source and scene camera inventories differ")
    views = {}
    with ExitStack() as stack:
        trace = stack.enter_context(np.load(recipe.native / "replay.npz", allow_pickle=False))
        semantic = stack.enter_context(np.load(recipe.native / "semantic.npz", allow_pickle=False))
        native = (
            stack.enter_context(np.load(recipe.native / "frames.npz", allow_pickle=False))
            if (recipe.native / "frames.npz").is_file()
            else None
        )
        composite = (
            stack.enter_context(np.load(recipe.output / "frames.npz", allow_pickle=False))
            if (recipe.output / "frames.npz").is_file()
            else None
        )
        masks = stack.enter_context(np.load(plan.masks, allow_pickle=False)) if plan.masks else None
        support = (
            stack.enter_context(np.load(plan.fitting_support, allow_pickle=False))
            if plan.fitting_support
            else None
        )
        expected_keys = {f"capture_{n}_indices" for n in sensors}
        actual_keys = {
            k for k in trace.files if k.startswith("capture_") and k.endswith("_indices")
        }
        if actual_keys != expected_keys:
            raise ValueError("native capture view inventory differs from the declared scene")
        for packet in (native, composite, semantic):
            if packet is not None and {
                k[8:] for k in packet.files if k.startswith("indices_")
            } != set(sensors):
                raise ValueError("image/semantic view inventory differs from the declared scene")
        classes = list(map(str, semantic["classes"]))
        if len(set(classes)) != len(classes) or not set(recipe.static_classes) <= set(classes):
            raise ValueError("native semantic class identities disagree")
        codes = [classes.index(c) + 1 for c in recipe.static_classes]
        refs = {}
        support_rows = {}
        support_masks = None
        if support is not None:
            support_masks = support["masks"]
            if (
                support_masks.dtype != np.bool_
                or support_masks.ndim != 3
                or len(support_masks) != len(support["names"])
            ):
                raise ValueError("fitting support requires aligned boolean masks and frame names")
            for row, identity in enumerate(support["names"]):
                parts = str(identity).split("/")
                if len(parts) != 4 or parts[1] != bundle.episode or parts[2] not in streams:
                    raise ValueError("invalid fitting support view/episode")
                key = parts[2], int(parts[3])
                if not 0 <= key[1] < streams[key[0]].samples or key in support_rows:
                    raise ValueError("invalid fitting support timeline")
                support_rows[key] = row
        if masks is not None:
            prompts = list(map(str, masks["prompts"]))
            if len(set(prompts)) != len(prompts) or not set(plan.regions) <= set(prompts):
                raise ValueError("source mask prompts disagree with declared regions")
            for name, expected in plan.mask_source_sha256.items():
                if name not in streams or digest(streams[name].resource) != expected:
                    raise ValueError("semantic reference source hash differs")
            for row, identity in enumerate(masks["names"]):
                parts = str(identity).split("/")
                if len(parts) != 4 or parts[1] != bundle.episode or parts[2] not in streams:
                    raise ValueError("invalid source mask view/episode identity")
                camera, frame = parts[2], int(parts[3])
                if (
                    camera not in plan.mask_source_sha256
                    or not 0 <= frame < streams[camera].samples
                ):
                    raise ValueError("source mask frame outside its bound timeline")
                if (camera, frame) in refs:
                    raise ValueError("duplicate source mask frame identity")
                refs[camera, frame] = row
        if "origin_unix_ns" in trace:
            origin = int(trace["origin_unix_ns"])
            clock_rounding_s = 1e-9  # Integer-ns origin versus floating source-clock conversion.
        elif bundle.adapter == "robodojo-hdf5-1" and float(trace["origin_relative_s"]) == 0:
            origin = 0
            clock_rounding_s = 0.0
        else:
            raise ValueError("native trace lacks a supported source clock origin")
        for name, sensor in sensors.items():
            times = camera_times(bundle, name, origin)
            if (
                times.shape != (streams[name].samples,)
                or not len(times)
                or not np.isfinite(times).all()
                or np.any(times < -clock_rounding_s)
                or np.any(np.diff(times) < 0)
                or times[-1] > plan.phases[-1].end_s
            ):
                raise ValueError("source timeline or declared task phase coverage is invalid")
            # Preserve raw times for clock residuals; only bin sub-ns origin rounding at zero.
            phase_times = np.maximum(times, 0)
            indices = _indices(trace[f"capture_{name}_indices"], len(times), name)
            stamps = trace[f"capture_{name}_s"]
            if (
                stamps.shape != indices.shape
                or not np.isfinite(stamps).all()
                or np.any(np.diff(stamps) < 0)
            ):
                raise ValueError("invalid native capture timeline")
            clock_error = float(np.max(abs(stamps - times[indices]))) if len(indices) else None
            selected = indices
            if composite is not None:
                selected = _indices(composite[f"indices_{name}"], len(times), name)
                if not set(map(int, selected)) <= set(map(int, indices)):
                    raise ValueError("appearance frame IDs have no matching native capture")
            if native is not None and not np.array_equal(native[f"indices_{name}"], indices):
                raise ValueError("native image frame IDs disagree with the trace")
            sem_ids = _indices(semantic[f"indices_{name}"], len(times), name)
            if not np.array_equal(sem_ids, indices):
                raise ValueError("native semantic frame IDs disagree with the trace")
            labels = semantic[f"labels_{name}"]
            width, height = sensor.resolution
            if labels.shape != (len(indices), height, width) or not np.issubdtype(
                labels.dtype, np.integer
            ):
                raise ValueError("native semantic dimensions differ from capture inventory")
            poses = (
                trace[f"capture_pose_{name}_m_xyzw"]
                if f"capture_pose_{name}_m_xyzw" in trace
                else None
            )
            pose_status = "missing_native_readback"
            if poses is not None:
                if (
                    poses.shape != (len(indices), 7)
                    or not np.isfinite(poses).all()
                    or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)
                    or str(trace["capture_pose_frame"]) != scene.world_frame
                    or str(trace["capture_pose_axes"]) != "opencv_right_down_forward"
                ):
                    raise ValueError("native camera pose frame/shape is invalid")
                pose_status = "native_sdk"
                repeated = np.flatnonzero(np.diff(stamps) == 0)
                if len(repeated) and (
                    not np.allclose(poses[repeated, :3], poses[repeated + 1, :3], atol=1e-8, rtol=0)
                    or not np.allclose(
                        abs(np.sum(poses[repeated, 3:] * poses[repeated + 1, 3:], axis=1)),
                        1,
                        atol=1e-7,
                        rtol=0,
                    )
                ):
                    raise ValueError("same-time capture poses conflict; rendering advanced state")
            phase_rows = {
                p.name: {"matching_frame_ids": [], "regions": {}, "missing_references": 0}
                for p in plan.phases
            }
            render_rows = {int(v): i for i, v in enumerate(selected)}
            native_rows = {int(v): i for i, v in enumerate(indices)}
            native_images = native[f"rgb_{name}"] if native is not None else None
            output_images = composite[f"rgb_{name}"] if composite is not None else None
            for images, ids in ((native_images, indices), (output_images, selected)):
                if images is not None and (
                    images.dtype != np.uint8 or images.shape != (len(ids), height, width, 3)
                ):
                    raise ValueError("RGB dimensions differ from capture inventory")
            changed_foreground = 0
            reference_conflict_pixels = 0
            with frames(bundle, name) as source:
                with ExitStack() as videos:
                    native_video = (
                        videos.enter_context(video_frames(recipe.native / f"{name}.mp4"))
                        if native is None
                        else None
                    )
                    count = captured_count = 0
                    for frame_id, real in enumerate(source):
                        count += 1
                        if frame_id not in native_rows:
                            continue
                        row = native_rows[frame_id]
                        rgb = (
                            next(native_video, None)
                            if native_video is not None
                            else native_images[row]
                        )
                        if rgb is None:
                            raise ValueError("native video is shorter than its capture inventory")
                        if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                            raise ValueError("native video dimensions differ from the capture")
                        captured_count += 1
                        if frame_id not in render_rows:
                            continue
                        rendered = (
                            output_images[render_rows[frame_id]]
                            if output_images is not None
                            else rgb
                        )
                        phase = next(
                            p
                            for p in plan.phases
                            if p.start_s <= phase_times[frame_id] < p.end_s
                            or (p == plan.phases[-1] and phase_times[frame_id] == p.end_s)
                        )
                        group = phase_rows[phase.name]
                        group["matching_frame_ids"].append(frame_id)
                        static_mask = np.isin(labels[row], codes)
                        changed_foreground += int(
                            np.any(rendered[~static_mask] != rgb[~static_mask])
                        )
                        regions = {"whole": np.ones((height, width), bool)}
                        ref_row = refs.get((name, frame_id))
                        if ref_row is None:
                            group["missing_references"] += 1
                        else:
                            for region_name in ("foreground", "background"):
                                pieces = []
                                for prompt, role in plan.regions.items():
                                    if role != region_name:
                                        continue
                                    prediction = masks[f"m_{ref_row}_{prompts.index(prompt)}"]
                                    if prediction.size:
                                        if (
                                            prediction.shape[-2:] != (height, width)
                                            or prediction.dtype != np.bool_
                                        ):
                                            raise ValueError("source mask dimensions/dtype differ")
                                        pieces.append(prediction.reshape(-1, height, width).any(0))
                                if pieces:
                                    regions[region_name] = np.logical_or.reduce(pieces)
                            if "foreground" in regions:
                                fg = regions["foreground"].astype(np.uint8)
                                kernel = np.ones((3, 3), np.uint8)
                                regions["boundary"] = cv2.dilate(fg, kernel) != cv2.erode(
                                    fg, kernel
                                )
                            if "foreground" in regions and "background" in regions:
                                conflict = regions["foreground"] & regions["background"]
                                reference_conflict_pixels += int(conflict.sum())
                                for region_name in ("foreground", "background", "boundary"):
                                    regions[region_name] &= ~conflict
                        errors = region_errors(real, rendered, regions)
                        for region_name, metric in errors.items():
                            if metric["mae_rgb"] is None:
                                continue
                            if region_name == "foreground":
                                metric["native_static_overlap"] = float(
                                    static_mask[regions[region_name]].mean()
                                )
                                support_row = support_rows.get((name, frame_id))
                                if support_row is not None:
                                    used = support_masks[support_row]
                                    if used.shape != (height, width):
                                        raise ValueError("fitting support resolution differs")
                                    metric["fitting_foreground_overlap"] = float(
                                        used[regions[region_name]].mean()
                                    )
                            group["regions"].setdefault(region_name, []).append(
                                {"frame": frame_id, **metric}
                            )
                    if (
                        count != len(times)
                        or captured_count != len(indices)
                        or (native_video is not None and next(native_video, None) is not None)
                    ):
                        raise ValueError(
                            "decoded source/native video contradicts full capture inventory"
                        )
            for phase in plan.phases:
                group = phase_rows[phase.name]
                expected = np.flatnonzero(
                    (phase_times >= phase.start_s)
                    & (
                        (phase_times < phase.end_s)
                        | ((phase == plan.phases[-1]) & (phase_times == phase.end_s))
                    )
                )
                group["source_frames"] = len(expected)
                group["capture_fraction"] = len(group["matching_frame_ids"]) / max(len(expected), 1)
                group["native_camera_pose"] = pose_status
                group["regions"] = {
                    r: _summary(group["regions"].get(r, []))
                    for r in ("whole", "foreground", "background", "boundary")
                }
            views[name] = {
                "source_frames": len(times),
                "native_frame_ids": indices.tolist(),
                "matching_frame_ids": selected.tolist(),
                "native_camera_pose": pose_status,
                "clock_error_max_s": clock_error,
                "source_time_min_s": float(times.min()),
                "phase_origin_rounding_bound_s": clock_rounding_s,
                "full_inventory": np.array_equal(indices, np.arange(len(times)))
                and np.array_equal(selected, indices),
                "changed_native_foreground_frames": changed_foreground,
                "phases": phase_rows,
                "source_reference_conflict_pixels": reference_conflict_pixels,
            }
    if before != {str(p): digest(p) for p in inputs}:
        raise ValueError("audit inputs changed during local diagnosis")
    unresolved = []
    if identity_issues or any(
        v["native_camera_pose"] != "native_sdk"
        or not v["full_inventory"]
        or v["clock_error_max_s"] is None
        or v["clock_error_max_s"] > scene.physics_dt_s
        for v in views.values()
    ):
        unresolved.append(
            "geometry/calibration: identity, capture, clock or native pose binding unresolved"
        )
    unresolved.append(
        "geometry/calibration: RGB and source masks do not independently validate metric geometry"
    )
    has_regions = all(
        g["regions"][r]["frames"] == len(g["matching_frame_ids"])
        and len(g["matching_frame_ids"]) > 0
        for v in views.values()
        for g in v["phases"].values()
        for r in ("foreground", "background", "boundary")
    )
    overlaps = [
        g["regions"]["foreground"]["native_static_overlap"]
        for v in views.values()
        for g in v["phases"].values()
    ]
    unresolved.append(
        "source mask contamination: "
        + (
            "source/native disagreement; inspect registration before masks"
            if any(x and x["max"] > 0 for x in overlaps)
            else "inspect fitting foreground overlap; unreferenced support remains unknown"
            if support is not None
            else "no fitting-mask reference; contamination remains unknown"
        )
    )
    return {
        "version": "appearance-audit-1",
        "episode": bundle.episode,
        "scope": "local offline fitting diagnosis; no physics, scoring or policy acceptance",
        "target": "offline_composite" if composite is not None else "native_only_composite_missing",
        "identity_issues": identity_issues,
        "inputs_sha256": before,
        "gaussian_field": {
            "world_frame": cloud.world_frame,
            "units": "metres",
            "count": len(cloud.means_m),
            "support_truth": "appearance estimates; interpolation/observation origin unknown",
        },
        "views": views,
        "independent_semantic_reference": plan.mask_provenance.model_dump(mode="json")
        if plan.mask_provenance
        else None,
        "complete_region_reference_coverage": has_regions,
        "earliest_unresolved": unresolved[0],
        "diagnosis": unresolved
        + [
            "camera radiometry: residual RGB error only; exposure/BRDF/light are not identified",
            "rendering/composition: inspect foreground changes and boundary error; "
            "same-camera depth reference missing",
        ],
        "protected_physical_trace": {
            "sha256": before[str((recipe.native / "replay.npz").resolve())],
            "mode": physical.get("mode"),
            "target_sources": physical.get("target_sources"),
            "modified": False,
        },
        "limitations": [
            "Masks may be estimated; native labels diagnose disagreement and preservation.",
            "Usable coverage is source pixel support, not geometry, alpha or interpolated support.",
            "Metric depth, radiometric calibration and temporal metrics remain unknown.",
            "Declared task phases are diagnostic intervals, not frozen predicate results.",
            "Composites preserve old transparent transport; policy cameras need certification.",
        ],
    }


def audit_summary(report: dict) -> dict:
    """Keep model feedback compact; exact frame IDs and hashes remain in the saved report."""
    result = {k: v for k, v in report.items() if k not in {"inputs_sha256", "views"}}
    result["input_resource_count"] = len(report["inputs_sha256"])
    result["views"] = {}
    for name, view in report["views"].items():
        compact = {
            k: v
            for k, v in view.items()
            if k not in {"native_frame_ids", "matching_frame_ids", "phases"}
        }
        compact["native_frame_count"] = len(view["native_frame_ids"])
        compact["matching_frame_count"] = len(view["matching_frame_ids"])
        compact["phases"] = {
            phase: {
                **{k: v for k, v in values.items() if k != "matching_frame_ids"},
                "matching_frame_count": len(values["matching_frame_ids"]),
            }
            for phase, values in view["phases"].items()
        }
        result["views"][name] = compact
    return result
