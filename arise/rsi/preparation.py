"""Source-only preparation and explicitly authorized CLI observation sessions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from PIL import Image, ImageDraw

from arise.rsi.config import load_loop_config
from arise.runtime.config import resolve_document, write_snapshot
from arise.runtime.store import Store

if TYPE_CHECKING:
    from arise.rsi.study import StudyConfig


def prepare_study(config: StudyConfig, workbench: Path, output: Path, recordings: Path, frames=8):
    """Stage source views for every split, exposing decoded images only for fitting."""
    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
    from arise.reconstruction.evidence import sample_recording

    if frames < 4:
        raise ValueError("source preparation needs at least four candidate times")
    if output.exists() or recordings.exists():
        raise ValueError("preparation requires fresh output and recording directories")
    output.mkdir(parents=True)
    adapter = NpyMp4Adapter()
    prepared = {}
    for group in config.groups:
        started = time.time()
        case = load_loop_config(config.harness, group)
        batch, _ = resolve_document(case.batch)
        split = batch["groups"][group]
        selected, packets = {}, []
        for role in ("fit", "validation", "test"):
            for identity in split.get(role, []):
                source = case.recordings.get(identity)
                if source is None:
                    source = adapter.select_episode(Path(batch["raw_root"]), identity)
                destination = recordings / source.parent.name / identity
                projection = adapter.stage_views(source, destination, config.cameras)
                selected[identity] = str(destination.resolve())
                if role == "fit":
                    packets.extend(
                        sample_recording(destination, output / group, group, config.cameras, frames)
                    )
                with Store(workbench / "ledger.sqlite") as store:
                    store.event(output.name, "source_views_prepared", {**projection, "role": role})
        prepared[group] = {
            "recordings": selected,
            "fitting_packets": [str(p.resolve()) for p in packets],
            "elapsed_s": time.time() - started,
        }
    result = {
        "version": "study-source-preparation-1",
        "cameras": list(config.cameras),
        "groups": prepared,
        "prior_exposure": config.prior_exposure,
        "scope": "source preparation only; no reconstruction or new calibration claim",
    }
    write_snapshot(output / "prepared.yaml", result)
    with Store(workbench / "ledger.sqlite") as store:
        store.event(output.name, "source_preparation_completed", result)
    return result


def annotation_schema(cameras):
    fields = {
        "object": {"type": "string"},
        "sensor": {"type": "string", "enum": list(cameras)},
        "frame": {"type": "integer", "enum": [0]},
        "bbox_xyxy": {
            "anyOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                {"type": "null"},
            ]
        },
        "visibility": {"type": "string", "enum": ["visible", "partial", "unknown"]},
        "uncertainty_px": {"type": "number", "minimum": 1},
        "note": {"type": "string"},
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["annotations"],
        "properties": {
            "annotations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": fields,
                    "required": list(fields),
                },
            }
        },
    }


def observe_prepared(
    workbench,
    prepared_path,
    objects_path,
    agent_path,
    experiment,
    *,
    allow_image_review=False,
    temporal_review=True,
):
    """One source-only session per case; a caller flag never substitutes for user authorization."""
    if not allow_image_review:
        raise ValueError("explicit authorization is required for fitting RGB review by Codex CLI")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not experiment or any(c not in allowed for c in experiment):
        raise ValueError("source observation experiment must be a simple run identifier")
    from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images

    prepared = yaml.safe_load(prepared_path.read_text())
    objects = yaml.safe_load(objects_path.read_text())["groups"]
    config = CodexConfig.model_validate(resolve_document(agent_path)[0])
    config = config.model_copy(update={"timeout_s": min(config.timeout_s, 180), "max_turns": 1})
    repository = Path(__file__).resolve().parents[2]
    prompt_path = repository / "arise/rsi/prompts/source-observation.txt"
    result = {}
    for group, case in prepared["groups"].items():
        if not group or any(c not in allowed for c in group):
            raise ValueError("source observation groups must use simple case identifiers")
        name = f"{experiment}-{group}"
        directory = workbench.resolve() / "agents" / name
        directory.mkdir(parents=True, exist_ok=True)
        sources, sizes, sequences = {}, {}, {}
        for packet_path in case["fitting_packets"]:
            with np.load(packet_path, allow_pickle=False) as packet:
                times = packet["time_s"] if "time_s" in packet else [None] * len(packet["names"])
                for rgb, identity, timestamp in zip(
                    packet["images"], packet["names"], times, strict=True
                ):
                    _, _, sensor, frame = str(identity).split("/")
                    if temporal_review:
                        sequences.setdefault(sensor, []).append((int(frame), timestamp, rgb.copy()))
                    if frame != "0":
                        continue
                    if sensor in sources:
                        raise ValueError("ambiguous source frame-zero identity")
                    path = directory / "source" / f"frame0-{len(sources):02d}.png"
                    path.parent.mkdir(exist_ok=True)
                    Image.fromarray(rgb).save(path)
                    sources[sensor], sizes[sensor] = path, rgb.shape[:2]
        if set(sources) != set(prepared["cameras"]):
            raise ValueError("source review must expose exactly the prepared camera identities")
        delivered, inventory = [], []
        for camera in prepared["cameras"]:
            delivered.append(sources[camera])
            inventory.append({"camera": camera, "role": "initial", "frame": 0})
            rows = sorted(sequences.get(camera, ()), key=lambda r: r[0])[:8]
            if len(rows) > 1:
                h, w = sizes[camera]
                sheet = Image.new("RGB", (2 * w, ((len(rows) + 1) // 2) * (h + 24)), "white")
                draw = ImageDraw.Draw(sheet)
                for index, (frame_id, timestamp, rgb) in enumerate(rows):
                    x, y = (index % 2) * w, (index // 2) * (h + 24)
                    sheet.paste(Image.fromarray(rgb), (x, y + 24))
                    draw.text(
                        (x + 4, y + 4),
                        f"{camera} frame={frame_id} time_s={timestamp}",
                        fill="black",
                    )
                path = directory / "source" / f"{camera}-sequence.jpg"
                sheet.save(path, quality=92)
                delivered.append(path)
                inventory.append(
                    {
                        "camera": camera,
                        "role": "temporal-context",
                        "frames": [r[0] for r in rows],
                        "time_s": [float(r[1]) if r[1] is not None else None for r in rows],
                    }
                )
        images = stage_review_images(tuple(delivered), directory)
        schema = directory / "annotations.schema.json"
        schema.write_text(json.dumps(annotation_schema(prepared["cameras"])))
        output = directory / "annotations.json"
        prompt = prompt_path.read_text() + "\nCurrent fitting case: " + group
        prompt += "\nAttached image order and source identities: " + json.dumps(inventory)
        prompt += "\nNative pixel dimensions [height,width]: " + json.dumps(sizes)
        prompt += "\nRequired source identities and descriptions: " + json.dumps(objects[group])
        session = CodexSession(workbench, config).run(
            name,
            directory,
            prompt,
            (repository / "AGENTS.md", prompt_path, objects_path, prepared_path),
            images=images,
            output=output,
            schema=schema,
        )
        accepted = False
        if session["completed"]:
            annotations = json.loads(output.read_text())["annotations"]
            expected = {(name, camera) for name in objects[group] for camera in prepared["cameras"]}
            pairs = {(a["object"], a["sensor"]) for a in annotations}
            if len(annotations) != len(expected) or pairs != expected:
                raise ValueError("source annotations must cover each object/camera exactly once")
            for row in annotations:
                box = row["bbox_xyxy"]
                if box is None:
                    if row["visibility"] != "unknown":
                        raise ValueError("missing source box must remain unknown")
                    continue
                h, w = sizes[row["sensor"]]
                x0, y0, x1, y1 = box
                if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
                    raise ValueError("source annotation exceeds native pixel bounds")
            accepted = all(
                any(a["object"] == name and a["visibility"] != "unknown" for a in annotations)
                for name in objects[group]
            )
        result[group] = {
            "experiment": name,
            "state": session["state"],
            "completed": session["completed"],
            "source_inventory_observed": accepted,
            "output": str(output),
            "elapsed_s": session["elapsed_s"],
            "delivered_frames": inventory,
            "observed_views": {
                name: sum(a["object"] == name and a["visibility"] != "unknown" for a in annotations)
                for name in objects[group]
            }
            if session["completed"]
            else {},
            "scope": "estimated source pixels only; no pose, calibration or task acceptance",
        }
        with Store(workbench / "ledger.sqlite") as store:
            store.event(name, "source_annotations_reviewed", result[group])
    return {"complete": all(c["completed"] for c in result.values()), "cases": result}
