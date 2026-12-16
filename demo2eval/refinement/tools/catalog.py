"""Registered observations and scene preparations for the Scene Architect."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from yaml import YAMLError

from demo2eval.domain.contracts import (
    Contract,
    NeuralBackgroundSpec,
    read_contract,
)
from demo2eval.runtime.config import resolve_document


@dataclass(frozen=True)
class Operation:
    kind: Literal["measure", "geometry", "appearance"]
    module: str
    required: tuple[str, ...] = ()
    window: bool = False
    capability: str = "cpu"
    fit: str | None = None
    source: str = "source"


TRACE = ("replay.npz",)
POINT_READBACKS = {"contact-audit", "collision-readback"}
MEASUREMENT_FILES = (
    "replay.yaml",
    "replay.npz",
    "contacts.npz",
    "interaction-colliders.json",
    "interaction-colliders.npz",
)
OPERATIONS = {
    "control-audit": Operation("measure", "control_audit", TRACE, True),
    "contact-audit": Operation("measure", "contact_fit", ("replay.yaml", *TRACE), True),
    "collision-readback": Operation("measure", "contact_fit", ("replay.yaml",), True),
    "atlas-plan": Operation("measure", "../../adapters/atlas"),
    "source-lines": Operation("measure", "line_fit"),
    "camera-registration": Operation("measure", "../../reconstruction/camera_evidence"),
    "planar-registration": Operation("measure", "station", TRACE),
    "pad-surface": Operation("measure", "pad_probe", (*TRACE, "contacts.npz"), True, "gpu"),
    "merge-prism-parts": Operation(
        "geometry", "fixture_fit", fit="merge_prism_parts", source="bound"
    ),
    "fit-axial-collider": Operation(
        "geometry", "foreground", fit="fit_axial_collider", source="bound"
    ),
    "scale-matched-envelope": Operation(
        "geometry", "foreground", fit="scale_matched_envelope", source="rollout"
    ),
    "scale-matching-parts": Operation(
        "geometry", "foreground", fit="scale_matching_parts", source="rollout"
    ),
    "mask-fit": Operation("geometry", "../../reconstruction/layout"),
    "support-fit": Operation("geometry", "station", TRACE),
    "wrist-fit": Operation("geometry", "station", TRACE),
    "scene-edits": Operation("geometry", "../candidate"),
    "blender-shell": Operation("appearance", "blender_shell", capability="blender"),
    "blender-form": Operation("appearance", "blender_shell", capability="blender"),
    "flashworld": Operation("appearance", "../background", capability="gpu"),
    "imagegen-surface": Operation("appearance", "surface", capability="image_generation"),
    "catalog-match": Operation("appearance", "worker"),
    "surface": Operation("appearance", "surface"),
    "background-artifact": Operation("appearance", "fields"),
    "fitted-visual": Operation("appearance", "foreground"),
}
MEASUREMENT_TOOLS = {name for name, op in OPERATIONS.items() if op.kind == "measure"}
GEOMETRY_TOOLS = {name for name, op in OPERATIONS.items() if op.kind == "geometry"}
WINDOW_MEASUREMENTS = {name for name, op in OPERATIONS.items() if op.window}


def before_success(operation):
    return operation in GEOMETRY_TOOLS | {
        "fitted-visual",
        "blender-shell",
        "blender-form",
        "catalog-match",
    }


class Action(Contract):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    operation: Literal[*OPERATIONS]
    target: str
    parent_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    yaw_deg: float = Field(default=0, ge=0, le=30)
    camera: str = "top"
    max_rmse_px: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    texture: Path | None = None
    reference: Path | None = None
    environment: Path | None = None
    registration: Path | None = None
    mesh: Path | None = None
    anchor: str | None = None
    members: tuple[str, ...] = ()
    aim: str = Field(default="", max_length=350)
    auto: bool = True
    local_contact_rays: bool = False
    isolated: bool = False

    @model_validator(mode="after")
    def operation_scope(self):
        op = OPERATIONS[self.operation]
        if self.isolated and not (
            op.fit
            or op.capability == "blender"
            or self.operation in {"scene-edits", "support-fit", "mask-fit", "fitted-visual"}
        ):
            raise ValueError("isolated mode requires a file-only scene preparation")
        if self.local_contact_rays and self.operation != "pad-surface":
            raise ValueError("local contact rays require a pad-surface action")
        return self

    def inputs(self):
        files = [self.texture, self.reference, self.registration, self.mesh, self.environment]
        if self.reference and self.operation == "flashworld":
            from demo2eval.refinement.background import packet_inputs

            files.extend(packet_inputs(self.reference))
        if self.reference and self.operation == "background-artifact":
            field = read_contract(self.reference, NeuralBackgroundSpec)
            files.extend((field.asset, field.render_recipe))
        if self.reference and self.operation == "atlas-plan":
            packet = json.loads(self.reference.read_text())
            files.append(Path(packet["selected_scene"]))
            for row in packet["observations"]:
                files.extend(Path(f["file"]) for f in [*row["images"].values(), row["depth"]])
        return tuple(dict.fromkeys(p for p in files if p))


class Toolbox(Contract):
    actions: tuple[Action, ...]
    blender: Path | None = None
    raster_profile: Path | None = None
    catalog_index: Path | None = None
    catalog_root: Path | None = None


def toolbox(path: Path | None, additions=()) -> Toolbox:
    profile = Toolbox.model_validate(resolve_document(path)[0]) if path else Toolbox(actions=())
    actions = (*profile.actions, *additions)
    if len({a.id for a in actions}) != len(actions):
        raise ValueError("duplicate tool action ID")
    return profile.model_copy(update={"actions": actions}) if additions else profile


def case_toolbox(case) -> Toolbox:
    declared = {p.resolve() for p in case.assets}
    additions = []
    for path in sorted(p for p in declared if p.name.endswith(".review-tool.yaml")):
        action = Action.model_validate(resolve_document(path)[0])
        for resource in action.inputs():
            if resource.resolve() not in declared:
                raise ValueError(f"review tool requires a declared local input: {resource}")
        additions.append(action)
    profile = toolbox(case.tool_profile, additions)
    if not case.agents or case.agents.transport != "cli":
        profile = profile.model_copy(
            update={
                "actions": tuple(a for a in profile.actions if a.operation != "imagegen-surface")
            }
        )
    if case.agents:
        builtins = {
            "control-audit": (
                "Compare recorded state, applied targets and readbacks on the native clock."
            ),
            "contact-audit": (
                "Measure pickup, carry drift, first support contact and release "
                "from the saved force and pose trace."
            ),
            "collision-readback": (
                "Check cooked shapes and collision boundaries from the saved PhysX replay."
            ),
            "pad-surface": (
                "Sample synchronized native pad solids once and compare the actual loaded faces. "
                "Supply contact_window with a rigid subject and finger partners. Uses local GPU."
            ),
        }
        existing = {a.id for a in profile.actions}
        actions = (
            Action(id=name, operation=name, target="task", aim=aim, auto=False)
            for name, aim in builtins.items()
            if name not in existing and (case.capture_contacts or name == "control-audit")
        )
        actions = (*profile.actions, *actions)
        if not case.engineering:
            actions = tuple(a for a in actions if not OPERATIONS[a.operation].fit)
        return profile.model_copy(update={"actions": actions})
    return profile


def scene_edit_proposal(reference, episode):
    from demo2eval.refinement.agent import Proposal

    if not reference:
        raise ValueError("scene edit tool needs a source-bound proposal")
    document, _ = resolve_document(reference)
    if document.pop("episode", None) != episode:
        raise ValueError("prepared proposal episode differs from the recording")
    return Proposal.model_validate(document)


def scene_edit_errors(profile, episode):
    errors = {}
    if episode:
        for action in profile.actions:
            if action.operation == "scene-edits":
                try:
                    scene_edit_proposal(action.reference, episode)
                except (OSError, ValueError, YAMLError) as error:
                    errors[action.id] = str(error)[:350]
    return errors


def profile_inputs(path: Path) -> tuple[Path, ...]:
    profile = toolbox(path)
    files = [path]
    for action in profile.actions:
        files.extend(action.inputs())
    files.extend(p for p in (profile.blender, profile.catalog_index) if p)
    if profile.catalog_root:
        manifest = profile.catalog_root / "manifest.json"
        files.append(manifest)
        files.extend(
            profile.catalog_root / item["path"]
            for item in json.loads(manifest.read_text())["files"]
        )
    if profile.raster_profile:
        _, aliases = resolve_document(profile.raster_profile)
        files.extend(aliases)
    return tuple(dict.fromkeys(files))


def actions_for(
    profile: Toolbox, tried: set[str], artifacts=None, *, measurements=None
) -> list[dict]:
    artifacts = artifacts or {}
    measurements = artifacts if measurements is None else measurements
    return [
        a.model_dump(
            mode="json",
            exclude={"texture", "environment", "registration", "mesh"},
            exclude_defaults=True,
        )
        for a in profile.actions
        if a.id not in tried
        and has_capture(a, measurements if a.operation in MEASUREMENT_TOOLS else artifacts)
    ]


def has_capture(action, artifacts):
    return set(OPERATIONS[action.operation].required) <= (artifacts or {}).keys()


def tool_cards(choices):
    fields = (
        "id",
        "operation",
        "target",
        "camera",
        "max_rmse_px",
        "aim",
        "bound_parent_round",
        "allowed_parent_rounds",
        "local_contact_rays",
        "isolated",
    )
    cards = []
    for item in choices:
        op = OPERATIONS[item["operation"]]
        data = {k: item[k] for k in fields if k in item}
        cards.append(dict(data, kind=op.kind, capability=op.capability, window=op.window))
    return cards
