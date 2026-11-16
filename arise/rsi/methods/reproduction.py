"""Bind a warmup failure and explicit fitting context to both arms of its comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from arise.domain.contracts import SceneSpec, read_contract, write_contract
from arise.domain.protocol import EpisodeState
from arise.reconstruction.state import apply_episode_state
from arise.runtime.artifacts import referenced_files
from arise.runtime.provenance import digest

from .config import MethodSuite


def bind_reproduction(loop, config, config_path, workspace, value):
    if isinstance(value, dict) and value.get("version") == "repair-reproduction-1":
        value = {k: v for k, v in value.items() if k != "version"}
        if not isinstance(value.get("fitting", {}), dict):
            raise ValueError("fitting context must be a mapping")
        value["fitting"] = {**value.get("fitting", {}),
                            "reproduction_version": "repair-reproduction-1"}
    if not isinstance(value, dict) or set(value) - {"scene", "initial_state", "fitting"}:
        raise ValueError("repair reproduction needs scene/reset and fitting context only")
    if any(not isinstance(value.get(k), (str, Path)) for k in ("scene", "initial_state")):
        raise ValueError("repair reproduction needs an explicit owned scene and bound reset")
    source, state = (Path(value[k]).resolve() for k in ("scene", "initial_state"))
    admitted_states = {Path(p).resolve() for p in loop.assess.config.initial_states.values()}
    if (
        not source.is_relative_to(workspace.resolve())
        or not source.is_file()
        or not state.is_file()
        or not (state.is_relative_to(workspace.resolve()) or state in admitted_states)
    ):
        raise ValueError("repair source/reset must belong to the continuing scene owner")
    scene = read_contract(source, SceneSpec)
    loop.assess.guard(scene)
    apply_episode_state(scene, read_contract(state, EpisodeState))
    extra = value.get("fitting", {})
    if not isinstance(extra, dict) or {"scene", "initial_state"} & extra.keys():
        raise ValueError("fitting context cannot replace the explicit reproduction")
    files = {source, state, *referenced_files(scene)}
    from arise.rsi.input_admission import fitting_read_access

    roots, admitted = fitting_read_access(loop.root, workspace, loop.assess.config)
    profile = getattr(loop.assess.config, "execution_profiles", None)
    if profile:
        files.add(Path(profile).resolve())

    def pin(node):
        if isinstance(node, dict):
            for item in node.values():
                pin(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                pin(item)
        elif isinstance(node, str) and Path(node).is_absolute():
            path = Path(node).resolve()
            if not path.is_file() or not (
                any(path.is_relative_to(root) for root in roots) or path in admitted
            ):
                raise ValueError(
                    "repair context files must be owned or already admitted: " + str(path)
                )
            files.add(path)

    pin(extra)
    from arise.rsi.expert import snapshot_review_inputs

    snapshot = snapshot_review_inputs(
        loop.root,
        {
            "experiment": workspace.name,
            "files": {str(p): digest(p) for p in sorted(files)},
            "context": extra,
        },
    )
    mapping = {}
    if snapshot.get("input_snapshot"):
        index = snapshot["input_snapshot"]["index"]["path"]
        mapping = {p: v["snapshot"] for p, v in json.loads(Path(index).read_text()).items()}

    def captured(node):
        if isinstance(node, dict):
            return {k: captured(v) for k, v in node.items()}
        if isinstance(node, list):
            return [captured(v) for v in node]
        return mapping.get(node, node) if isinstance(node, str) else node

    extra = captured(extra)
    files = {Path(p) for p in snapshot["files"]}
    files.difference_update({source, state})
    key = hashlib.sha256(
        json.dumps(
            {
                "config": digest(config_path),
                "context": value,
                "files": {str(p): digest(p) for p in sorted(files)},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:24]
    folder = loop.root / "repairs/reproductions" / key
    path = folder / "development.yaml"
    if path.exists():
        return path
    suite = read_contract(config.suite, MethodSuite)
    if suite.pipeline_validator is None:
        raise ValueError("constructive repair reproduction requires a native pipeline comparison")
    folder.mkdir(parents=True, exist_ok=True)
    copied_scene, copied_state = folder / "source.yaml", folder / "initial-state.yaml"
    copied_scene.write_bytes(source.read_bytes())
    copied_state.write_bytes(state.read_bytes())
    changed, resources, fitting = [], set(files), []
    for case in suite.cases:
        if case.split != "regression" or case.source_identity != scene.case:
            changed.append(case)
            continue
        original = yaml.safe_load(case.evidence.read_text())
        reference = yaml.safe_load(case.reference.read_text())
        if not isinstance(reference, dict) or not {"harness", "group"} <= reference.keys():
            raise ValueError("native reproduction requires an explicit case/harness reference")
        payload = folder / (case.name + "-input.yaml")
        payload.write_text(
            yaml.safe_dump(
                {
                    **original,
                    **extra,
                    "scene": str(copied_scene),
                    "initial_state": str(copied_state),
                }
            )
        )
        from arise.rsi.config import load_loop_config

        bound = load_loop_config(Path(reference["harness"]), reference["group"])
        bound = bound.model_copy(
            update={
                "scene": copied_scene,
                "initial_states": {**bound.initial_states, scene.case: copied_state},
                "execution_profiles": getattr(
                    loop.assess.config, "execution_profiles", bound.execution_profiles
                ),
                "replay_source": getattr(loop.assess.config, "replay_source", bound.replay_source),
                "gripper_source": getattr(
                    loop.assess.config, "gripper_source", bound.gripper_source
                ),
                "resources": {**bound.resources, "input_geometry_method": payload},
                "method_inputs": tuple(dict.fromkeys((*bound.method_inputs, *files, payload))),
            }
        )
        harness = folder / (case.name + "-harness.yaml")
        harness.write_text(
            yaml.safe_dump(
                {
                    "runtime": {},
                    "groups": {
                        reference["group"]: bound.model_dump(mode="json", exclude={"group"})
                    },
                }
            )
        )
        reference_path = folder / (case.name + "-reference.yaml")
        reference_path.write_text(yaml.safe_dump({**reference, "harness": str(harness)}))
        inputs = tuple(dict.fromkeys((*case.source_files, copied_scene, copied_state, *files)))
        changed.append(
            case.model_copy(
                update={"evidence": payload, "reference": reference_path, "source_files": inputs}
            )
        )
        resources.update((payload, harness, reference_path, copied_scene, copied_state))
        fitting += [payload, copied_scene, copied_state, *files]
    if not fitting:
        raise ValueError("no matching fitting source exists in the repair suite")
    validator = suite.pipeline_validator.model_copy(
        update={
            "resource_inputs": tuple(
                sorted(set(suite.pipeline_validator.resource_inputs) | resources)
            )
        }
    )
    suite_path = folder / "suite.yaml"
    write_contract(
        suite_path,
        suite.model_copy(update={"cases": tuple(changed), "pipeline_validator": validator}),
    )
    write_contract(
        path,
        config.model_copy(
            update={
                "suite": suite_path,
                "fitting_inputs": tuple(dict.fromkeys((*config.fitting_inputs, *fitting))),
            }
        ),
    )
    (folder / "binding.json").write_text(
        json.dumps(
            {
                "source_config": str(config_path),
                "source_config_sha256": digest(config_path),
                "context": value,
                "scope": "Matched fitting frontier for A0/A1. Independent sources, original "
                "clocks/costs/actions/criteria and published parent stay unchanged.",
            },
            indent=2,
        )
    )
    return path
