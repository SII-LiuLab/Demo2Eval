"""Managed CPU tool worker. Results contain summaries and references, never hidden scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from arise.adapters.datasets import frame, read_bindings, read_episode
from arise.domain.contracts import SceneSpec, read_contract
from arise.rsi.tools import ARGUMENTS, ToolCall
from arise.runtime.artifacts import referenced_files
from arise.runtime.provenance import digest


def inspect_recording(
    source: Path,
    bindings: Path | None = None,
    preview: Path | None = None,
    cameras: tuple[str, ...] = (),
):
    bound = read_bindings(source, bindings) if bindings else None
    evidence = read_episode(source, bindings=bound)
    selected = set(cameras) if cameras else {s.name for s in evidence.sensors}
    if not selected <= {s.name for s in evidence.sensors} or len(selected) != len(
        cameras or selected
    ):
        raise ValueError("review cameras must be distinct source identities")
    streams = []
    for stream in evidence.streams:
        streams.append(
            {
                "name": stream.name,
                "kind": stream.kind,
                "samples": stream.samples,
                "channels": list(stream.channels),
                "unit": stream.unit,
                "clock": stream.clock.model_dump(mode="json") if stream.clock else None,
            }
        )
        if stream.kind != "rgb":
            if stream.dataset_key is not None:
                import h5py

                with h5py.File(stream.resource, "r") as data:
                    values = np.asarray(data[stream.dataset_key][()])
            elif stream.resource.suffix == ".npy":
                values = np.load(stream.resource, allow_pickle=False)
            else:
                continue
            if np.issubdtype(values.dtype, np.number):
                finite = np.isfinite(values)
                streams[-1]["numeric"] = {
                    "finite": bool(finite.all()),
                    "nonfinite_values": int((~finite).sum()),
                    "min": float(values[finite].min()) if finite.any() else None,
                    "max": float(values[finite].max()) if finite.any() else None,
                }
    images, review_files, review_indices = [], [], []
    for sensor in evidence.sensors:
        if sensor.name not in selected:
            continue
        stream = next(s for s in evidence.streams if s.name == sensor.name and s.kind == "rgb")
        # Keep local sample-decode diagnostics; only frame zero may enter review images.
        decoded = [
            frame(evidence, sensor.name, i) for i in (0, stream.samples // 2, stream.samples - 1)
        ]
        review_indices.append({"sensor": sensor.name, "source_indices": [0]})
        if preview is not None and cameras:
            path = preview.with_name(f"preview-camera-{len(images):02d}.png")
            Image.fromarray(decoded[0]).save(path)
            review_files.append({"sensor": sensor.name, "source_frame": 0, "path": str(path)})
        images.append([ImageOps.pad(Image.fromarray(decoded[0]), (480, 270), color="white")])
    if preview is not None:
        sheet = Image.new("RGB", (480, 270 * len(images)))
        for row, views in enumerate(images):
            for col, image in enumerate(views):
                sheet.paste(image, (480 * col, 270 * row))
        sheet.save(preview, quality=92)
    return {
        "episode": evidence.episode,
        "adapter": evidence.adapter,
        "instruction": evidence.task_description,
        "arms": list(evidence.arms),
        "cameras": {s.name: list(s.resolution) for s in evidence.sensors if s.name in selected},
        "streams": streams,
        "missing": list(evidence.missing),
        "source_relations": {
            k: v.model_dump(mode="json") for k, v in evidence.source_relations.items()
        },
        "adapter_bindings": bound.model_dump(mode="json") if bound else None,
        "source_sha256": {str(p): digest(p) for p in evidence.input_files},
        "sample_decodes_per_camera": 3,
        "review_files": review_files,
        "review_sheet": {
            "camera_rows": review_indices,
            "time_columns": ["first"],
        }
        if preview is not None
        else None,
        "scope": "source audit only; calibration, replay and fidelity have not been established",
    }


def execute(call: ToolCall, output: Path, audit_inputs: Path | None = None):
    if call.name not in ARGUMENTS:
        raise ValueError("unregistered tool")
    args = ARGUMENTS[call.name].model_validate(call.arguments)
    if call.name in {"asset.preview", "asset.retrieve"}:
        raise ValueError("preview/retrieval require their registered tool process, not CPU worker")
    if call.name == "calibration.observability":
        from arise.reconstruction.observability import analyze

        with np.load(args.source, allow_pickle=False) as packet:
            result = analyze(
                packet["points_camera_m"],
                packet["intrinsics"],
                args.pixel_sigma,
                args.translation_scale_m,
                args.rotation_scale_rad,
            )
    elif call.name == "asset.surface_patch":
        from arise.reconstruction.texturing import surface_patch

        result = surface_patch(args.source, args.destination, args.corners, args.resolution)
    elif call.name.startswith("asset."):
        from arise.adapters.geometry.materials import MaterialEdit, compare, edit_material
        from arise.adapters.geometry.visual import load_visual, prepare

        if call.name == "asset.edit_material":
            edit = MaterialEdit.model_validate(args.model_dump(exclude={"source", "destination"}))
            result = edit_material(args.source, args.destination, edit)
        elif call.name == "asset.compare":
            result = compare(args.source, args.reference)
        elif call.name == "asset.prepare":
            result = prepare(args.source, args.destination, args.dimensions_m)
        else:
            result = load_visual(args.source).report()
    elif call.name == "recording.inspect":
        result = inspect_recording(
            args.source,
            args.bindings,
            output.with_name("preview.jpg") if args.preview else None,
            args.cameras,
        )
    elif call.name == "appearance.audit":
        from arise.rendering.audit import audit

        if audit_inputs is None:
            raise ValueError("appearance audit requires the host-frozen input manifest")
        frozen = yaml.safe_load(audit_inputs.read_text())
        result = audit(args.source, frozen["sha256"], Path(frozen["recording"]))
    elif call.name == "scene.validate":
        from arise.adapters.geometry.visual import scene_visual_diagnostics

        scene = read_contract(args.source, SceneSpec)
        result = {
            "contract_valid": True,
            "visual_geometry": scene_visual_diagnostics(scene),
            "scene_sha256": digest(args.source),
            "case": scene.case,
            "robots": [r.model for r in scene.robots],
            "cameras": [s.name for s in scene.sensors],
            "resources_sha256": {str(p): digest(p) for p in referenced_files(scene)},
            "scope": "schema/resource checks only; no native or fidelity acceptance",
        }
    elif call.name == "replay.diagnose":
        from arise.simulation.diagnostics import diagnose

        result = diagnose(args.rollout / "scene.yaml", args.rollout)
    else:
        raise ValueError("native phase operations must be dispatched by the host benchmark")
    output.write_text(yaml.safe_dump(result, sort_keys=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-inputs", type=Path)
    args = parser.parse_args()
    execute(read_contract(args.request, ToolCall), args.output, args.audit_inputs)


if __name__ == "__main__":
    main()
