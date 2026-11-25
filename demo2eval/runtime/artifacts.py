"""Verified executable archives and canonical inspector identities."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Protocol

import yaml

from demo2eval.domain.contracts import SceneSpec
from demo2eval.runtime.provenance import digest


def referenced_files(scene: SceneSpec) -> tuple[Path, ...]:
    """Concrete visual, collision and material dependencies shared by host tools."""
    resources = [r.description for r in scene.robots if r.description]
    if scene.render and scene.render.environment_light and scene.render.environment_light.texture:
        resources.append(scene.render.environment_light.texture)
    for asset in scene.assets:
        resources += [
            p for p in (asset.visual_source, asset.visual_asset, asset.collision_source) if p
        ]
        resources += list(asset.collision_sources)
        for material in (
            asset.material,
            *(b.material for b in asset.surface_bands),
            *asset.visual_materials.values(),
        ):
            if material:
                resources += [p for p in (material.texture, material.transmission_texture) if p]
    background = scene.render.neural_background if scene.render else None
    if background:
        if not background.asset.is_file() or digest(background.asset) != background.sha256:
            raise ValueError("neural background asset is missing or its SHA256 differs")
        resources.append(background.asset)
        if background.backend == "isolated-official":
            from demo2eval.rendering.gaussian.sensor import render_inputs

            resources.extend(render_inputs(background.render_recipe, background))
        elif background.backend == "isolated-gsplat":
            from demo2eval.rendering.gaussian.raster_sensor import render_inputs

            resources.extend(render_inputs(background.render_recipe, background))
    missing = [str(p) for p in resources if not p.is_file()]
    if missing:
        raise ValueError("missing scene resources: " + ", ".join(missing))
    return tuple(dict.fromkeys(p.resolve() for p in resources))


class _LedgerReader(Protocol):
    db: sqlite3.Connection


def reference_identity(
    store: _LedgerReader,
    root: Path,
    run_id: str,
    evidence_path: Path,
    *,
    modes: tuple[str, ...] = ("inspect",),
    include_scene: bool = False,
) -> dict:
    """Bind a benchmark case to the archived inspector input, never a caller's alias."""
    row = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None or row["state"] != "completed":
        raise ValueError("validation needs a completed independent SDK evidence job")
    definition, result = json.loads(row["definition"]), json.loads(row["result"])
    argv = definition["argv"]
    if (
        argv[1:3] != ["-u", "-m"]
        or argv[3] not in {"demo2eval.simulation.worker", "demo2eval.sim.worker"}
        or argv[4] not in modes
        or "--source" not in argv
    ):
        raise ValueError("reference data must come from the registered native inspector")
    expected = result["outputs"].get(str(evidence_path.resolve()))
    if expected is None or digest(evidence_path) != expected:
        raise ValueError("SDK reference bytes changed or lack recorded provenance")
    source = Path(argv[argv.index("--source") + 1]).resolve()
    inputs = [str(Path(p).resolve()) for p in definition.get("inputs", [])]
    if str(source) not in inputs:
        raise ValueError("inspector scene lacks recorded input provenance")
    archive = root / "runs" / run_id / "source.zip"
    if not archive.is_file() or digest(archive) != result.get("source_archive_sha256"):
        raise ValueError("inspector source archive failed verification")
    with zipfile.ZipFile(archive) as zipped:
        raw = zipped.read(f"inputs/{inputs.index(str(source))}_{source.name}")
    version = hashlib.sha256(raw).hexdigest()
    if result.get("inputs", {}).get(str(source)) != version:
        raise ValueError("archived inspector scene differs from its executed input")
    scene = SceneSpec.model_validate(yaml.safe_load(raw))
    return {
        "case": scene.case,
        "task": scene.task.name,
        "scene_sha256": version,
        "evidence_sha256": expected,
        "evidence_run": run_id,
        **({"scene": scene.model_dump(mode="json")} if include_scene else {}),
    }
