"""Prepare and verify one candidate against an immutable measured parent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from demo2eval.domain.contracts import (
    SceneSpec,
    read_contract,
)
from demo2eval.refinement.agent import Proposal
from demo2eval.refinement.candidate import (
    apply_edits,
    check_collision_roles,
    check_mass_properties,
    measured_scene,
    repeated_scene,
    scene_keys,
)
from demo2eval.refinement.config import Case
from demo2eval.refinement.optics import check_camera_clearance
from demo2eval.refinement.selection import _score_reference, _untried_tools, candidate_parents
from demo2eval.refinement.tools import (
    GEOMETRY_TOOLS,
    MEASUREMENT_TOOLS,
    before_success,
    prepare_tool,
    tool_request,
)
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import atomic_json, saved
from demo2eval.runtime.provenance import digest


class NeedsEvidence(Exception):
    """The next action needs new information, not another native launch."""


def _prepare(case, root, state, directory, row, parent, action, review):
    pending = state["pending"]
    pending["stage"] = "tools"
    rollout = root / row["directory"]
    request = tool_request(review)
    payload = [row["scene_sha256"], action.model_dump(mode="json"), request]
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    folder = directory / "tools" / action.id / key
    receipt = prepare_tool(
        root / "case.yaml",
        rollout / "scene.yaml",
        action,
        folder,
        request,
        rollout=rollout,
        workbench=Path(saved(root / "inputs.json")["ledger"]).parent,
    )
    pending.setdefault("tool_attempts", []).extend(
        [
            dict(
                id=action.id,
                operation=action.operation,
                status=receipt["status"],
                receipt=str(folder / "receipt.json"),
                reason=receipt.get("reason"),
                input=row.get("fingerprint"),
                methods=[
                    m["name"]
                    for m in state["plan"].get("methods", [])
                    if m["operation"] == action.operation and m["trigger"] == row["task"]["status"]
                ],
            )
        ]
    )
    if receipt["status"] != "completed":
        raise ValueError(receipt.get("reason") or f"{action.id} produced no scene")
    candidate = measured_scene(folder / "scene.yaml", receipt["scene_sha256"])
    if action.operation in GEOMETRY_TOOLS:
        check_collision_roles(candidate, parent)
    else:
        check_visual_candidate(parent, candidate)
    return candidate


def _propose(
    case: Case,
    root: Path,
    state: dict,
    allowed: set[Path],
    directory: Path,
    proposal: Path | None = None,
    tool: str | None = None,
    *,
    bundle=None,
):
    rows = state["rounds"]
    latest = rows[-1]
    review = latest["review"]
    profile, choices = _untried_tools(case, state, root=root)
    parents = candidate_parents(case, state, latest, choices)
    if score := _score_reference(rows):
        parents[score["number"]] = score
    available = {c["id"]: c for c in choices if c["operation"] not in MEASUREMENT_TOOLS}
    preferred = state.get("best_round") or state.get("best_diagnostic_round") or latest["number"]
    pending = state["pending"]
    if proposal:
        edit = Proposal.model_validate_json(proposal.read_bytes())
        if edit.tool_id:
            raise ValueError("use --tool for an operator preparation")
        atomic_json(directory / "operator-proposal.json", edit.model_dump(mode="json"))
        pending["operator_proposal"] = True
    elif tool:
        parent = available.get(tool, {}).get("bound_parent_round", preferred)
        edit = Proposal(
            parent=parent, change=f"Prepare {tool}", evidence="Local tool request", edits=()
        )
    elif exp := review.get("experiment"):
        tool = exp.get("tool_id")
        edit = Proposal(
            parent=exp["parent"],
            change=exp["change"],
            edits=exp["edits"],
            evidence=review["assessment"],
        )
        pending["applied_plan"] = dict(
            candidate_parent=edit.parent,
            hypothesis=edit.change,
            check=exp["prediction"],
            if_rejected=exp["veto"],
        )
    else:
        raise NeedsEvidence(review.get("reason", "No actionable decision"))
    if edit.parent not in parents:
        raise ValueError("select a measured or retained parent")
    row = parents[edit.parent]
    resources = row.get("candidate_resources", {})
    if ref := row.get("resources"):
        file = root / "resources" / (ref + ".json")
        if digest(file) != ref:
            raise ValueError("candidate manifest changed")
        resources = saved(file)
    if any(digest(Path(path)) != sha for path, sha in resources.items()):
        raise ValueError("parent resources changed")
    parent = measured_scene(root / row["directory"] / "scene.yaml", row["scene_sha256"])
    baseline = read_contract(case.scene, SceneSpec)
    if row.get("seed_evidence") and case.seed_round is not None:
        from demo2eval.refinement.session import _replay_scene

        parent, _ = _replay_scene(case, baseline)
    base = parent
    if tool:
        choice = available.get(tool)
        if not choice or edit.parent not in choice.get(
            "allowed_parent_rounds", [choice.get("bound_parent_round", edit.parent)]
        ):
            raise ValueError(f"{tool} unavailable on selected parent")
        action = next(a for a in profile.actions if a.id == tool)
        if not state.get("best_round") and not before_success(action.operation):
            raise ValueError("appearance preparation requires a successful replay")
        base = _prepare(case, root, state, directory, row, parent, action, review)
    if base.task != parent.task or base.robots != parent.robots:
        raise ValueError("preparation changed frozen task or robot")
    candidate = (
        apply_edits(base, edit, allowed | set(referenced_files(base))) if edit.edits else base
    )
    if state.get("best_round") and pending.get("applied_plan"):
        if row["task"]["status"] != "success":
            raise ValueError("appearance edits require a successful parent")
        check_visual_candidate(parent, candidate)
    _preflight(parent, candidate, case.robot_asset)
    check_mass_properties(baseline, candidate)
    if case.support_instance and not (case.diagnostic or case.diagnostic_until_s):
        from demo2eval.refinement.session import clearance_plan

        def surface(scene):
            i = next(i for i in scene.instances if i.name == case.support_instance)
            asset = next(a for a in scene.assets if a.name == i.asset)
            return i.pose, asset.collision_dimensions_m or asset.dimensions_m

        if (
            surface(candidate) != surface(baseline)
            and clearance_plan(case, candidate, bundle)["registration_conflict"]
        ):
            raise ValueError("support crosses recorded fingertip path")
    keys = scene_keys(candidate)
    dynamics = not state.get("best_round") and not (case.diagnostic or case.diagnostic_until_s)
    if keys["fingerprint"] in state.get("rejected_drafts", {}) or (
        dynamics and keys["dynamics_sha256"] in state.get("rejected_dynamics", {})
    ):
        raise ValueError("previously rejected draft")
    measured = [r for r in rows if r.get("native_state") == "completed"]
    if repeated_scene(
        keys,
        [*measured, *state.get("recorded_candidates", {}).values()],
        dynamics=dynamics,
        diagnostic_until_s=case.diagnostic_until_s,
    ):
        raise ValueError("scene already has a measured replay")
    pending.update(keys)
    return candidate, edit


def _preflight(parent: SceneSpec, candidate: SceneSpec, robot_asset: Path):
    from demo2eval.adapters.geometry.visual import load_visual

    check_camera_clearance(parent, candidate, robot_asset)
    previous = {asset.name: asset for asset in parent.assets}
    for asset in candidate.assets:
        if not asset.visual_asset:
            continue
        old = previous.get(asset.name)
        if (
            old
            and asset.visual_asset == old.visual_asset
            and asset.visual_materials == old.visual_materials
        ):
            continue
        try:
            load_visual(asset.visual_asset, overrides=asset.visual_materials)
        except (OSError, ValueError) as error:
            raise ValueError(f"{asset.name}: visual import preflight failed: {error}") from error


def check_visual_candidate(parent: SceneSpec, candidate: SceneSpec):
    if parent.model_dump(exclude={"assets", "render"}) != candidate.model_dump(
        exclude={"assets", "render"}
    ):
        raise ValueError("local visual operation edited a nonvisual scene field")
    keep = {"material", "color_rgb", "surface_bands", "visual_asset", "visual_materials"}
    if [a.model_dump(exclude=keep) for a in parent.assets] != [
        a.model_dump(exclude=keep) for a in candidate.assets
    ]:
        raise ValueError("local visual operation edited task geometry or physics")
