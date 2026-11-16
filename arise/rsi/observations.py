"""Cheap source-clock scoring of a completed owned capture, with no simulator launch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from arise.adapters.datasets import read_episode
from arise.domain.contracts import SceneSpec, read_contract
from arise.rsi.config import LoopConfig
from arise.runtime.jobs import JobSpec, Runner
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def score_capture(root: Path, experiment: str, run: str):
    root = root.resolve()
    resolved = root / "experiments" / experiment / "resolved.yaml"
    config = LoopConfig.model_validate(yaml.safe_load(resolved.read_text())["case"])
    scene = read_contract(config.scene, SceneSpec)
    with Store(root / "ledger.sqlite") as store:
        row = store.db.execute(
            "SELECT state,result FROM runs WHERE id=? AND capability='isaac'", (run,)
        ).fetchone()
        if row is None or row["state"] != "completed":
            raise ValueError("offline scoring requires a completed Isaac job")
        saved = json.loads(row["result"])
        reports = [Path(p) for p in saved["outputs"] if p.endswith("/replay.yaml")]
        if len(reports) != 1:
            raise ValueError("job has no unambiguous replay report")
        report = reports[0]
        allowed = (root / "agents" / experiment, root / "assessments" / experiment)
        if not any(report.is_relative_to(p) for p in allowed):
            raise ValueError("capture belongs to another scene owner")
        if any(digest(Path(p)) != sha for p, sha in saved["outputs"].items()):
            raise ValueError("completed capture evidence changed")
        native = yaml.safe_load(report.read_text())
        batch = yaml.safe_load(config.batch.read_text())["groups"][config.group]
        if native["episode"] != scene.case or native["episode"] not in batch["fit"]:
            raise ValueError("only this owner's permitted fitting capture can be scored")
        prior = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='capture_scored' "
            "AND json_extract(detail,'$.run')=? ORDER BY id DESC LIMIT 1",
            (experiment, run),
        ).fetchone()
        if prior:
            return json.loads(prior[0])
    capture = report.parent
    if not (capture / "frames.npz").is_file():
        raise ValueError(
            "this capture has no sparse RGB buffer; do not rerun physics to fill a chart"
        )
    episode = config.recordings[scene.case]
    bundle = read_episode(episode, bindings=config.recording_bindings.get(scene.case))
    output = root / "observations" / run / "rgb-sampled.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        "-m",
        "arise.rendering.metrics",
        "--episode",
        str(episode),
        "--rollout",
        str(capture),
        "--output",
        str(output),
        "--diagnostic",
        "--views",
        *(s.name for s in scene.sensors),
    ]
    if scene.case in config.recording_bindings:
        argv += ["--bindings", str(config.recording_bindings[scene.case])]
    inputs = (*bundle.input_files, capture / "frames.npz", capture / "replay.npz", report)
    if (capture / "semantic.npz").is_file():
        inputs += (capture / "semantic.npz",)
    job = Runner(root).run(
        JobSpec(
            capability="python",
            version="owned-sparse-rgb-1",
            argv=tuple(argv),
            inputs=tuple(dict.fromkeys(inputs)),
            outputs=(output, output.with_suffix(".npz")),
            timeout_s=300,
        )
    )
    if job["state"] != "completed":
        return {"state": job["state"], "error": job.get("error"), "scoring_run": job["id"]}
    value = {
        "run": run,
        "scoring_run": job["id"],
        "native_scene_sha256": native["scene_sha256"],
        "visual": yaml.safe_load(output.read_text()),
        "report": str(output),
        "report_sha256": digest(output),
        "charged_wall_s": job["elapsed_s"],
        "scope": "Offline RGB scoring of this exact capture; no new physics, task or method gain",
    }
    with Store(root / "ledger.sqlite") as store:
        store.event(experiment, "capture_scored", value)
    return value
