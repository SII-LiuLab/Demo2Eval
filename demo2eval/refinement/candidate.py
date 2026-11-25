"""Apply a small edit packet to a versioned parent scene."""

from __future__ import annotations

import json
from pathlib import Path

from demo2eval.domain.contracts import RenderSpec, SceneSpec
from demo2eval.refinement.agent import Proposal
from demo2eval.runtime.artifacts import referenced_files

KEYED = ("assets", "instances", "sensors")
RENDER_FIELDS = RenderSpec.model_fields.keys() - {"neural_background"}
ASSET_LOCKS = {"name", "semantic_class", "dynamic", "kinematic", "enable_ccd"}
PREDICATE_GEOMETRY = {"shape", "dimensions_m", "parameters", "visual_source"}
EDITABLE = {
    "instances": {"pose"},
    "sensors": {"pose", "intrinsics", "distortion"},
}


def scene_packet(scene: SceneSpec) -> dict:
    data = scene.model_dump(mode="json")
    for name in KEYED:
        data[name] = {item["name"]: item for item in data[name]}
    return data


def replay_parameters(scene: SceneSpec) -> dict:
    """Compare replay inputs even when two candidates carry different evidence notes."""

    def strip_claims(value):
        if isinstance(value, dict):
            return {
                k: strip_claims(v)
                for k, v in value.items()
                if not (
                    k == "provenance" and isinstance(v, dict) and {"kind", "source"} <= v.keys()
                )
            }
        if isinstance(value, list):
            return [strip_claims(item) for item in value]
        return value

    return strip_claims(scene.model_dump(mode="json"))


def apply_edits(parent: SceneSpec, proposal: Proposal, allowed_paths: set[Path]) -> SceneSpec:
    data = scene_packet(parent)
    judge_instances = {*parent.task.objects, parent.task.container}
    judge_assets = {i.asset for i in parent.instances if i.name in judge_instances}
    for edit in proposal.edits:
        parts = edit.path.split("/")
        if parts[0] or len(parts) < 3 or any(not key for key in parts[1:]):
            raise ValueError(f"invalid edit path {edit.path!r}")
        category, *keys = parts[1:]
        if category == "render":
            allowed = keys[0] in RENDER_FIELDS or (
                keys == ["neural_background"] and json.loads(edit.value_json) is None
            )
            if data["render"] is None:
                data["render"] = {"renderer": "RayTracedLighting"}
        else:
            allowed = category in KEYED and len(keys) >= 2 and keys[0] in data[category]
            if allowed:
                identity, field = keys[:2]
                if category == "assets":
                    locked = ASSET_LOCKS | (
                        PREDICATE_GEOMETRY if identity in judge_assets else set()
                    )
                    allowed = field not in locked
                else:
                    allowed = field in EDITABLE[category]
                if category == "instances" and field == "motion":
                    allowed = (
                        len(keys) == 3
                        and keys[2] in {"velocity", "start_s", "end_s"}
                        and data["instances"][identity]["motion"] is not None
                    )
        if not allowed:
            raise ValueError(f"protected or unknown scene field: {edit.path}")
        node = data[category]
        for key in keys[:-1]:
            if not isinstance(node, dict) or key not in node:
                raise ValueError(f"missing parent in {edit.path}; set its full JSON object")
            node = node[key]
        if not isinstance(node, dict):
            raise ValueError(f"set the entire field for array or null parents: {edit.path}")
        node[keys[-1]] = json.loads(edit.value_json)
    for name in KEYED:
        data[name] = list(data[name].values())
    candidate = SceneSpec.model_validate(data)
    check_collision_roles(candidate, parent)
    resources = set(referenced_files(candidate))
    if resources - allowed_paths:
        raise ValueError("candidate referenced assets outside the declared local inputs")
    if candidate == parent:
        raise ValueError("candidate scene is identical to its parent")
    return candidate


def check_collision_roles(candidate: SceneSpec, baseline: SceneSpec):
    # An analytic curtain has a render mesh but deliberately spawns no collider.
    before = {asset.name for asset in baseline.assets if asset.shape == "curtain"}
    after = {asset.name for asset in candidate.assets if asset.shape == "curtain"}
    if before != after:
        raise ValueError("a candidate cannot switch an asset's collision participation")
