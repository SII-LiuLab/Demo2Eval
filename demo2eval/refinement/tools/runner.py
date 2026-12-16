"""Run a registered operation and bind its result to the exact inputs."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.refinement.config import load_case
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.process import run_worker
from demo2eval.runtime.provenance import digest

from .catalog import MEASUREMENT_FILES, MEASUREMENT_TOOLS, OPERATIONS, POINT_READBACKS, Action


def tool_request(review):
    return {
        key: review[key]
        for key in ("assessment", "evidence", "priority", "plan", "contact_window")
        if key in review
    }


def prepare_tool(
    case_path: Path,
    scene_path: Path,
    action: Action,
    directory: Path,
    review: dict,
    *,
    rollout: Path | None = None,
    workbench: Path | None = None,
    readback=None,
) -> dict:
    directory = directory.resolve()
    case_path, scene_path = case_path.resolve(), scene_path.resolve()
    if rollout:
        rollout = rollout.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    parent_version = digest(scene_path)
    if action.parent_sha256 is not None and action.parent_sha256 != parent_version:
        raise ValueError("declared tool parent differs from the selected scene")
    result = directory / "receipt.json"
    request = json.loads(json.dumps(tool_request(review), allow_nan=False))
    inputs = measurement_inputs(action, rollout)
    if case_path.is_file():
        inputs[str(case_path)] = digest(case_path)
    if action.operation == "camera-registration":
        from demo2eval.adapters.backends.robodojo import scene_inputs
        from demo2eval.adapters.datasets import read_episode

        case = load_case(case_path)
        bundle = read_episode(case.recording, bindings=case.bindings)
        files = scene_inputs(read_contract(scene_path, SceneSpec), case.robot_asset)
        inputs.update({str(p): digest(p) for p in (*bundle.input_files, *files)})
    blender = None
    if OPERATIONS[action.operation].capability == "blender":
        from .catalog import case_toolbox

        case = load_case(case_path)
        profile = case_toolbox(case)
        if not profile.blender or action not in profile.actions:
            raise ValueError("Blender needs a registered executable and action")
        blender = profile.blender.resolve(strict=True)
        inputs[str(blender)] = digest(blender)
        if case.tool_profile:
            inputs[str(case.tool_profile)] = digest(case.tool_profile)
    binding = action.model_dump(mode="json", exclude_none=True)
    if result.is_file():
        receipt = json.loads(result.read_text())
        if (
            receipt.get("scene_sha256")
            and digest(directory / "scene.yaml") != receipt["scene_sha256"]
        ):
            raise ValueError("prepared scene bytes changed")
        if any(digest(Path(p)) != sha for p, sha in receipt.get("outputs", {}).items()):
            raise ValueError("prepared asset bytes changed")
        prior = directory / "request.json"
        if (
            receipt["parent_sha256"] != parent_version
            or not prior.is_file()
            or receipt["request_sha256"] != digest(prior)
            or json.loads(prior.read_text()) != request
            or receipt.get("measurement_inputs") != inputs
            or receipt.get("binding") != binding
        ):
            raise ValueError("saved tool receipt belongs to a different parent or request")
        if "measurement_sha256" in receipt:
            artifact = directory / "measurement.json"
            if digest(artifact) != receipt["measurement_sha256"]:
                raise ValueError("saved measurement bytes changed")
            receipt["measurement"] = json.loads(artifact.read_bytes())
        return receipt
    atomic_json(directory / "request.json", request)
    argv = [
        sys.executable,
        "-m",
        "demo2eval.refinement.tools",
        str(case_path),
        str(scene_path),
        action.id,
        str(directory),
    ]
    if rollout is not None:
        argv += ["--rollout", str(rollout)]
    if workbench is not None:
        argv += ["--workbench", str(workbench)]
    receipt = {
        "id": action.id,
        "operation": action.operation,
        "parent_sha256": parent_version,
        "request_sha256": digest(directory / "request.json"),
        "argv": argv,
    }
    receipt.update(measurement_inputs=inputs, binding=binding)
    started = time.monotonic()
    try:
        deadline = {"imagegen-surface": 470, "pad-surface": 240}.get(action.operation, 180)
        if action.operation == "flashworld":
            from demo2eval.adapters.models.flashworld import read_profile

            if workbench is None or action.environment is None:
                raise ValueError("FlashWorld needs a local workbench and model environment")
            deadline = int(read_profile(action.environment).timeout_s) + 900
        if readback is not None:
            report = {"measurement": readback()}
        elif action.operation in POINT_READBACKS | {"control-audit"}:
            from .catalog import Toolbox
            from .worker import execute

            _, report = execute(
                load_case(case_path),
                read_contract(scene_path, SceneSpec),
                action,
                Toolbox(actions=(action,)),
                directory,
                rollout=rollout,
            )
        else:
            if action.isolated:
                from .isolation import isolate

                argv = isolate(
                    argv, action, scene_path, case_path, directory, rollout, blender=blender
                )
                receipt["isolation"] = "bubblewrap"
            run_worker(argv, directory / "tool.log", deadline)
            report = json.loads((directory / "output.json").read_text())
        if digest(scene_path) != parent_version or any(
            digest(Path(p)) != version for p, version in inputs.items()
        ):
            raise ValueError("measurement inputs changed while the tool was running")
        receipt.update(report)
        receipt["status"] = (
            "measured"
            if receipt.get("measurement")
            else "completed"
            if (directory / "scene.yaml").is_file()
            else "rejected"
        )
        if receipt["status"] == "completed":
            prepared = directory / "scene.yaml"
            receipt["scene_sha256"] = digest(prepared)
            files = referenced_files(read_contract(prepared, SceneSpec))
            receipt["outputs"] = {str(p): digest(p) for p in files if p.is_relative_to(directory)}
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as error:
        receipt.update(status="failed", reason=str(error))
    receipt["elapsed_s"] = round(time.monotonic() - started, 3)
    if receipt.get("status") == "measured":
        artifact = directory / "measurement.json"
        atomic_json(artifact, receipt["measurement"], compact=True)
        receipt["measurement_sha256"] = digest(artifact)
    atomic_json(result, {k: v for k, v in receipt.items() if k != "measurement"})
    return receipt


class _Trace(Mapping):
    """NPZ re-inflates a column on every lookup. Share it only for this batch."""

    def __init__(self, archive):
        self.archive = archive
        self.columns = {}

    def __getitem__(self, key):
        if key not in self.columns:
            self.columns[key] = self.archive[key]
        return self.columns[key]

    def __iter__(self):
        return iter(self.archive.files)

    def __len__(self):
        return len(self.archive.files)


def contact_readbacks(scene, rollout, requests):
    """Project verified CPU windows from one scan, keeping errors local to each request."""
    from demo2eval.refinement.tools.contact_fit import (
        contact_window_readback,
        loaded_surface_clearance,
        read_contact_windows,
    )

    archive = rollout / "contacts.npz"
    if not archive.is_file():
        raise ValueError("signed contact windows need the recorded point-impulse archive")
    results = {}
    with np.load(rollout / "replay.npz", allow_pickle=False) as replay:
        trace = _Trace(replay)
        values = requests.values()
        fields = ("normal_impulses", "friction_impulses")
        if all(operation == "collision-readback" for operation, _ in values):
            fields = fields[:1]
        clips = read_contact_windows(archive, trace, (req for _, req in values), components=fields)
        for (key, (operation, req)), clip in zip(requests.items(), clips, strict=True):
            if isinstance(clip, ValueError):
                results[key] = clip
                continue
            try:
                results[key] = (
                    {
                        "contact_window": contact_window_readback(
                            scene, trace, clip, req, rollout=rollout
                        )
                    }
                    if operation == "contact-audit"
                    else {
                        "loaded_surface_clearance": loaded_surface_clearance(
                            scene, trace, clip, rollout, req
                        )
                    }
                )
            except (OSError, ValueError, KeyError, IndexError) as error:
                results[key] = error
    return results


def measurement_inputs(action, rollout):
    module = Path(__file__)
    paths = [
        module,
        module.with_name("catalog.py"),
        module.with_name("worker.py"),
        module.with_name("readback.py"),
        module.with_name("isolation.py"),
        (module.parent / (OPERATIONS[action.operation].module + ".py")).resolve(),
        *action.inputs(),
    ]
    if action.operation == "camera-registration":
        paths.append(module.parents[2] / "reconstruction/calibration.py")
    if action.operation == "pad-surface":
        paths.append(module.with_name("contact_fit.py"))
    if action.operation in POINT_READBACKS:
        paths.append(module.parent.parent.parent / "simulation/diagnostics.py")
    if action.operation == "imagegen-surface":
        paths.append(module.parent.parent / "prompts/texture.md")
    if rollout is not None and action.operation in MEASUREMENT_TOOLS:
        paths.extend(p for name in MEASUREMENT_FILES if (p := rollout / name).is_file())
    return {str(p): digest(p) for p in paths}


def measurement_directory(case_path, action, rollout, request):
    binding = [action.model_dump(mode="json"), digest(case_path), digest(rollout / "scene.yaml")]
    binding.extend((measurement_inputs(action, rollout), request))
    version = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:16]
    return case_path.parent / "measurements" / action.id / version
