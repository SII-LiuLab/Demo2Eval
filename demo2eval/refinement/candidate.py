from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from demo2eval.domain.contracts import PhysicsSpec, RenderSpec, SceneSpec, read_contract
from demo2eval.refinement.agent import Proposal
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.provenance import digest

KEYED = ("assets", "instances", "sensors")
RENDER_FIELDS = RenderSpec.model_fields.keys() - {"neural_background"}
ASSET_LOCKS = {"name", "semantic_class", "dynamic", "kinematic", "enable_ccd"}
PREDICATE_GEOMETRY = {
    "shape",
    "dimensions_m",
    "parameters",
    "visual_source",
    "collision_dimensions_m",
    "collision",
    "collision_source",
    "collision_sources",
    "collision_cooking",
}
EDITABLE = {
    "instances": {"pose"},
    "sensors": {"pose", "intrinsics", "distortion"},
}


def scene_packet(scene: SceneSpec) -> dict:
    data = scene.model_dump(mode="json")
    for name in KEYED:
        data[name] = {item["name"]: item for item in data[name]}
    return data


def replace_asset(scene: SceneSpec, asset, **updates) -> SceneSpec:
    document = scene.model_dump(mode="python")
    next(item for item in document["assets"] if item["name"] == asset.name).update(updates)
    return SceneSpec.model_validate(document)


@lru_cache(maxsize=12)
def _measured_scene(path: Path, version: str) -> SceneSpec:
    scene = read_contract(path, SceneSpec)
    if digest(path) != version:
        raise ValueError(f"scene changed while reading {path}")
    return scene


def measured_scene(path: Path, expected: str) -> SceneSpec:
    path = path.resolve()
    if digest(path) != expected:
        raise ValueError(f"saved scene changed: {path}")
    return _measured_scene(path, expected)


def repeated_scene(keys, rows, *, dynamics=False, diagnostic_until_s=None):
    for row in rows:
        if row.get("diagnostic_until_s") != diagnostic_until_s:
            continue
        if row.get("fingerprint") == keys["fingerprint"] or (
            dynamics and row.get("dynamics_sha256") == keys["dynamics_sha256"]
        ):
            return row
    return None


def scene_keys(scene: SceneSpec) -> dict[str, str]:
    """Identify the whole scene and its open-loop dynamics in one resource pass."""
    resources = {str(p): digest(p) for p in referenced_files(scene)}

    def bind(value):
        if isinstance(value, dict):
            return {
                k: bind(v)
                for k, v in value.items()
                if not (
                    k == "provenance" and isinstance(v, dict) and {"kind", "source"} <= v.keys()
                )
            }
        if isinstance(value, list):
            return [bind(v) for v in value]
        return resources.get(value, value) if isinstance(value, str) else value

    data = bind(scene.model_dump(mode="json"))

    def key():
        payload = json.dumps(data, sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    full = key()
    data.pop("sensors", None)
    data.pop("render", None)
    for asset in data["assets"]:
        if asset.get("collision_sources") or asset.get("collision_source"):
            asset.pop("visual_source", None)
        for field in ("color_rgb", "material", "surface_bands", "visual_materials", "visual_asset"):
            asset.pop(field, None)
    return {"fingerprint": full, "dynamics_sha256": key()}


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


def apply_edits(
    parent: SceneSpec, proposal: Proposal, allowed_paths: set[Path], *, allow_equivalent=False
) -> SceneSpec:
    data = scene_packet(parent)
    judge_instances = {*parent.task.objects, *parent.task.containers}
    judge_assets = {i.asset for i in parent.instances if i.name in judge_instances}
    for edit in proposal.edits:
        parts = edit.path.split("/")
        if parts[0] or len(parts) < 3 or any(not key for key in parts[1:]):
            raise ValueError(f"invalid edit path {edit.path!r}")
        category, *keys = parts[1:]
        if category == "instances" and len(keys) > 2 and keys[1] == "physics":
            if keys[0] not in data["instances"]:
                raise ValueError(f"unknown instance in {edit.path}")
            instance = data["instances"][keys[0]]
            name = instance["asset"]
            asset = data["assets"][name]
            if not asset["physics"]:
                raise ValueError(f"{edit.path} needs declared physics on the source asset")
            if len(keys) == 3 and keys[2] in PhysicsSpec.model_fields:
                if asset["physics"].get(keys[2]) == json.loads(edit.value_json):
                    continue
            if sum(i["asset"] == name for i in data["instances"].values()) > 1:
                derived = f"{keys[0]}_physics"
                while derived in data["assets"]:
                    derived += "_"
                data["assets"][derived] = deepcopy(asset)
                data["assets"][derived].update(
                    name=derived, semantic_class=asset.get("semantic_class") or name
                )
                instance["asset"] = derived
                if keys[0] in judge_instances:
                    judge_assets.add(derived)
                name = derived
            category, keys = "assets", [name, *keys[1:]]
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
                    if (
                        field == "physics"
                        and len(keys) >= 3
                        and keys[2] not in PhysicsSpec.model_fields
                    ):
                        fields = ", ".join(sorted(PhysicsSpec.model_fields.keys() - {"provenance"}))
                        raise ValueError(
                            f"{edit.path}: unknown physics field. Valid keys: {fields}"
                        )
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
    if candidate == parent and not allow_equivalent:
        raise ValueError("candidate scene is identical to its parent")
    return candidate


def check_collision_roles(candidate: SceneSpec, baseline: SceneSpec):
    before = {asset.name for asset in baseline.assets if asset.shape == "curtain"}
    after = {asset.name for asset in candidate.assets if asset.shape == "curtain"}
    if before != after:
        raise ValueError("a candidate cannot switch an asset's collision participation")


def check_mass_properties(parent: SceneSpec, candidate: SceneSpec):
    """Reject new explicit inertias that exceed any possible density in the body envelope."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from demo2eval.reconstruction.geometry import geometry, mass_properties

    fields = {"mass_kg", "inertia_kg_m2", "principal_axes_xyzw", "center_of_mass_m"}
    before = {a.name: a for a in parent.assets}
    after = {a.name: a for a in candidate.assets}
    old_instances = {i.name: i.asset for i in parent.instances}
    checked = set()
    for instance in candidate.instances:
        asset = after[instance.asset]
        old = before.get(old_instances.get(instance.name))
        physics = asset.physics
        if not asset.dynamic or not physics or physics.inertia_kg_m2 is None:
            continue
        if (
            old
            and old.physics
            and physics.model_dump(include=fields) == old.physics.model_dump(include=fields)
        ):
            continue
        if asset.name in checked:
            continue
        checked.add(asset.name)
        visual, parts = geometry(asset)
        vertices = np.vstack([mesh.vertices for mesh in (visual, *parts)])
        low, high = vertices.min(0), vertices.max(0)
        path = f"/instances/{instance.name}/physics"
        props = mass_properties(asset)
        if np.any(props.center_m < low - 1e-7) or np.any(props.center_m > high + 1e-7):
            raise ValueError(f"{path}/center_of_mass_m outside metric envelope {low} to {high}")
        corners = np.stack(np.meshgrid(*zip(low, high, strict=True)), axis=-1).reshape(-1, 3)
        axes = Rotation.from_quat(props.principal_axes_xyzw).inv()
        squared = axes.apply(corners - props.center_m) ** 2
        lever_squared = (squared.sum(axis=1, keepdims=True) - squared).max(axis=0)
        bound = physics.mass_kg * lever_squared
        if np.any(props.inertia_kg_m2 > bound * (1 + 1e-6) + 1e-12):
            minimum_mass = np.max(props.inertia_kg_m2 / np.maximum(lever_squared, 1e-30))
            raise ValueError(
                f"{path}/inertia_kg_m2 exceeds the geometry upper bound {bound.tolist()} kg m² "
                f"at {physics.mass_kg:g} kg. Keeping these moments requires at least "
                f"{minimum_mass:.6g} kg. Revise mass and inertia together "
                "or declare a density prior."
            )
