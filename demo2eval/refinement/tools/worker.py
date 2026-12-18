"""Dispatch one declared action to its local implementation."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from demo2eval.adapters.datasets import read_episode
from demo2eval.domain.contracts import (
    Claim,
    MaterialSpec,
    SceneSpec,
    read_contract,
    write_contract,
)
from demo2eval.refinement.candidate import replace_asset
from demo2eval.refinement.tools.fields import (
    bind_background,
)
from demo2eval.refinement.tools.surface import generate_surface, project_surface
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.process import run_worker
from demo2eval.runtime.provenance import digest

from .catalog import OPERATIONS, POINT_READBACKS, Action, Toolbox, case_toolbox, scene_edit_proposal
from .runner import contact_readbacks


def _catalog(profile, asset, directory):
    from demo2eval.adapters.assets import AffordCraftLibrary
    from demo2eval.adapters.geometry.visual import load_visual, prepare

    library = AffordCraftLibrary(
        profile.catalog_index, profile.catalog_root, cache=directory / "mesh"
    )
    hits = library.search(asset.shape, limit=5)
    documents = []
    accepted = []
    target = np.sort(asset.dimensions_m) / max(asset.dimensions_m)
    for hit in hits:
        record = library.resolve(hit["candidate_id"])
        report = load_visual(Path(record["source"]), up_axis=record.get("up_axis")).report()
        dims = np.sort(report["dimensions"])
        error = float(np.max(abs(dims / max(dims) - target)))
        name = record["source_object"].casefold()
        drink = any(word in name for word in ("water", "beverage", "juice", "soda", "tea"))
        match = error < 0.16 and asset.shape == "bottle" and drink
        documents.append(
            {
                "candidate": record,
                "geometry": report,
                "relative_aspect_error": error,
                "decision": "candidate drink vessel" if match else "instance or geometry mismatch",
            }
        )
        if match:
            accepted.append((error, record))
    receipt = {
        "shortlist": documents,
        "reason": "local catalog inspected; no accepted source-instance material match",
    }
    if not accepted:
        return None, receipt
    _, match = min(accepted, key=lambda pair: pair[0])
    output = directory / "matched-visual.glb"
    prepare(Path(match["source"]), output, asset.dimensions_m, up_axis=match.get("up_axis"))
    receipt.update(reason="visual catalog candidate", sha256=digest(output))
    return output, receipt


def execute(
    case,
    scene,
    action: Action,
    profile: Toolbox,
    directory: Path,
    *,
    rollout: Path | None = None,
    workbench: Path | None = None,
):
    operation = action.operation
    op = OPERATIONS[operation]
    if op.fit:
        module, name, source = op.module, op.fit, op.source
        if not case.engineering or action.reference is None:
            raise ValueError(f"{operation} requires an engineering case and declared evidence")
        if source == "bound" and action.parent_sha256 is None:
            raise ValueError(f"{operation} requires a bound measured parent")
        fit = getattr(import_module(f"demo2eval.refinement.tools.{module}"), name)
        if source == "rollout":
            if rollout is None:
                raise ValueError(f"{operation} requires a measured rollout")
            return fit(scene, action, directory, rollout / "scene.yaml")
        return fit(scene, action, directory)
    if operation == "control-audit":
        from demo2eval.refinement.tools.control_audit import audit_control

        if rollout is None:
            raise ValueError("control audit requires a measured native rollout")
        request = json.loads((directory / "request.json").read_text()).get("contact_window")
        return None, {"measurement": audit_control(case, scene, rollout, request)}
    if operation == "pad-surface":
        from demo2eval.refinement.tools import pad_probe
        from demo2eval.refinement.tools.contact_fit import (
            pad_contact_sites,
            read_window_impulses,
            resolve_contact_window,
            sampled_pad_offsets,
        )

        if rollout is None or workbench is None:
            raise ValueError("pad surface comparison needs a captured replay and its GPU ledger")
        request = json.loads((directory / "request.json").read_text()).get("contact_window")
        if request is None:
            raise ValueError("pad surface comparison needs a named acquisition window")
        archive = rollout / "contacts.npz"
        with (
            np.load(rollout / "replay.npz", allow_pickle=False) as trace,
            np.load(archive, allow_pickle=False) as impulses,
        ):
            window, resolved = resolve_contact_window(trace, impulses, request)
            links = trace["link_names"].tolist()
            filters = [name for name in impulses["filters"].tolist() if name in links]
            subjects = impulses["subjects"].tolist()
            if window.subject not in subjects or set(window.partners) - set(filters):
                raise ValueError(
                    f"pad probe requires a subject from {subjects} and native links from {filters}"
                )
            impulses_window = read_window_impulses(
                archive, trace, window, components=("normal_impulses",)
            )
            arms = {n.partition("/")[0] for n in window.partners if "/" in n}
            if len(arms) != 1:
                raise ValueError("name physical links of one acting gripper")
            sites = pad_contact_sites(trace, impulses_window, window)
        if not sites:
            return None, {
                "measurement": {
                    "sampled_active_pad_faces": {
                        "subject": window.subject,
                        "pads": {},
                        "reason": "no attributed point impulses in the requested window",
                    }
                }
            }
        scene_path = rollout / "scene.yaml"
        run_root = rollout.parents[1]
        queries = sites if action.local_contact_rays else dict.fromkeys(sites)
        scope = [digest(scene_path), digest(Path(pad_probe.__file__)), queries]
        key = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:24]
        probe = run_root / "pad-probes" / key
        receipt = probe / "receipt.json"
        if receipt.is_file():
            result = json.loads(receipt.read_text())
        else:
            result = pad_probe.sample_pads(case, scene, scene_path, probe, workbench, queries)
            atomic_json(receipt, result)
        if result["state"] != "completed":
            raise RuntimeError(result["error"])
        if action.local_contact_rays:
            path = probe / "pad-surfaces.json"
            if result["outputs"].get(str(path)) != digest(path):
                raise ValueError("contact-ray readback changed")
            observation = json.loads(path.read_text())
            report = {
                "scope": "Direct rays along saved local load normals after synchronized reset.",
                "probe": result["id"],
                "subject": window.subject,
                "control_ray": observation["control_ray"],
                "physics_ticks_after_reset": observation["physics_ticks_after_reset"],
                "pads": observation["pads"],
                "loaded_articulation_contact_springs": observation[
                    "loaded_articulation_contact_springs"
                ],
            }
            if not any(row["matched_points"] for row in report["pads"].values()):
                report["reason"] = "no aligned native pad face on the recorded load rays"
            if resolved:
                report["link_resolution"] = resolved
            return None, {"measurement": {"sampled_active_pad_faces": report}}
        binding = action.model_copy(
            update={
                "target": window.subject,
                "reference": receipt,
                "registration": probe / "pad-surfaces.npz",
            }
        )
        with np.load(rollout / "replay.npz", allow_pickle=False) as trace:
            report = sampled_pad_offsets(
                rollout,
                scene,
                case.robot_asset,
                trace,
                impulses_window,
                binding,
                window,
            )
        if not any(p.get("matched_points") for p in report["pads"].values()):
            report["reason"] = "no synchronized surface samples close to the named load"
        if resolved:
            report["resolved_native_names"] = resolved
        return None, {"measurement": {"sampled_active_pad_faces": report}}
    if operation == "atlas-plan":
        from demo2eval.adapters.atlas import packet_plan

        if not action.reference:
            raise ValueError("Atlas needs a local RGBD packet")
        plan = packet_plan(action.reference)
        if read_contract(Path(plan["scene"]["file"]), SceneSpec) != scene:
            raise ValueError("Atlas packet does not match the measured scene")
        return None, {
            "measurement": {
                "submitted": False,
                "views": len(plan["views"]),
                "upload_bytes": sum(a["bytes"] for a in plan["assets"].values()),
                "depth_fraction": [v["screened_depth_fraction"] for v in plan["views"]],
            }
        }
    if operation == "camera-registration":
        from demo2eval.reconstruction.camera_evidence import registration

        return None, {"measurement": registration(case, scene, action, directory)}
    if operation == "source-lines":
        from demo2eval.refinement.tools.line_fit import fit_body_lines

        if action.reference is None:
            raise ValueError("source lines need declared original-image observations")
        return None, {
            "measurement": fit_body_lines(
                scene, case, action.reference, directory, action.environment
            )
        }
    if operation == "planar-registration":
        from demo2eval.refinement.tools.station import measure_planar_pose

        if action.reference is None or rollout is None:
            raise ValueError(
                "planar registration requires source landmarks and matched camera poses"
            )
        return None, {
            "measurement": measure_planar_pose(
                case, scene, action.reference, rollout / "replay.npz", action.target
            )
        }
    if operation in POINT_READBACKS:
        from demo2eval.refinement.verify import read_report

        if rollout is None:
            raise ValueError("measurement needs a saved native replay")
        window = json.loads((directory / "request.json").read_text()).get("contact_window")
        if window is not None:
            measurement = contact_readbacks(scene, rollout, {0: (operation, window)})[0]
            if isinstance(measurement, Exception):
                raise measurement
        elif operation == "contact-audit":
            from demo2eval.simulation.diagnostics import diagnose

            detail = diagnose(rollout / "scene.yaml", rollout, limit=3)
            components = detail["task_components"]
            if components.get("available") is False:
                raise ValueError(components["reason"])
            measurement = {
                "events": components.get("actor_contacts", {}).get("events", ())[:8],
                "peaks": detail["contact_peaks"],
                "motion_window": components.get("motion_window"),
                "stages": components.get("failure_components"),
            }
        else:
            report = read_report(rollout / "replay.yaml")
            cooking = report.get("collision_cooking") or {}
            if not cooking.get("instances"):
                raise ValueError("no native collision readback")
            measurement = {
                "cooking_valid": cooking.get("valid"),
                "bodies": list(cooking["instances"]),
                "asset_boundaries": report.get("asset_collision_boundaries"),
            }
            atomic_json(directory / "cooked-shapes.json", cooking)
        return None, {"measurement": measurement}
    if operation == "mask-fit":
        from demo2eval.reconstruction.layout import fit_masks

        if not action.reference or not action.members:
            raise ValueError("supply a mask packet and target instance names")
        return fit_masks(
            scene,
            action.reference,
            action.camera,
            action.target,
            action.members,
            yaw_deg=action.yaw_deg,
        )
    if operation == "flashworld":
        from demo2eval.refinement.background import prepare_flashworld
        from demo2eval.runtime.jobs import Runner

        parent = scene.render.neural_background if scene.render else None
        raster_profile = profile.raster_profile or (parent.render_recipe if parent else None)
        if not all((action.reference, action.environment, raster_profile, workbench)):
            raise ValueError(
                "FlashWorld needs a packet, model environment, raster profile and workbench"
            )
        return prepare_flashworld(
            scene,
            action.reference,
            action.environment,
            raster_profile,
            directory,
            Runner(workbench, budget_path=case.budget),
        )
    if operation == "background-artifact":
        if not action.reference:
            raise ValueError("room artifact preparation needs a local background manifest")
        candidate = bind_background(scene, action.reference)
        report = {
            "artifact": str(action.reference),
            "artifact_sha256": digest(action.reference),
        }
        if action.registration:
            audit = json.loads(action.registration.read_text())
            field = candidate.render.neural_background
            if (
                not isinstance(audit, dict)
                or audit.get("raster_sha256") != digest(field.render_recipe)
                or audit.get("field_sha256") != field.sha256
                or audit.get("episode") != scene.case
                or audit.get("world_frame") != scene.world_frame
            ):
                raise ValueError("camera diagnostic receipt does not describe this background")
            report["metric_audit"] = str(action.registration)
        if action.mesh:
            target = next((a for a in scene.assets if a.name == action.target), None)
            if target is None or target.shape != "curtain" or target.dynamic:
                raise ValueError("background proxy mesh requires a designated static curtain")
            candidate = replace_asset(candidate, target, visual_asset=action.mesh)
            report["visual_assets"] = {str(action.mesh): digest(action.mesh)}
        return candidate, report
    if operation == "scene-edits":
        from demo2eval.refinement.candidate import apply_edits
        from demo2eval.runtime.artifacts import referenced_files

        proposal = scene_edit_proposal(action.reference, scene.case)
        allowed = set(referenced_files(scene)) | {p.resolve() for p in case.assets}
        candidate = apply_edits(scene, proposal, allowed)
        return candidate, {
            "source_sha256": digest(action.reference),
            "change": proposal.change,
            "evidence": proposal.evidence,
            "edited_paths": [entry.path for entry in proposal.edits],
        }
    asset = next(a for a in scene.assets if a.name == action.target)
    instance = next(i for i in scene.instances if i.asset == asset.name)
    evidence = Claim(
        kind="estimated",
        source=str(case.recording),
        note="Local visual candidate; collision shapes and task geometry retained.",
    )
    if operation == "support-fit":
        from demo2eval.refinement.tools.station import fit_support

        if not action.reference or rollout is None:
            raise ValueError(
                "support fit needs declared source landmarks and an accepted native replay"
            )
        return fit_support(scene, asset, instance, action.reference, rollout / "replay.npz")
    if operation == "wrist-fit":
        from demo2eval.refinement.tools.station import fit_wrist_edges

        if rollout is None:
            raise ValueError("wrist fitting needs a measured native replay")
        measured = read_contract(rollout / "scene.yaml", SceneSpec)
        camera = next(s for s in scene.sensors if s.name == action.camera)
        if camera not in measured.sensors:
            raise ValueError("wrist fit needs the matching measured parent calibration")
        return fit_wrist_edges(
            scene,
            asset,
            instance,
            camera,
            read_episode(case.recording, bindings=case.bindings),
            rollout / "replay.npz",
        )
    if operation == "fitted-visual":
        from demo2eval.refinement.tools.foreground import fitted_visual

        visual, report = fitted_visual(asset, action.mesh, action.anchor, directory)
        updates = {"visual_asset": visual}
    elif operation == "imagegen-surface":
        material, report = generate_surface(case, action, asset, evidence, directory)
        updates = {"material": material}
    elif operation == "catalog-match":
        visual, report = _catalog(profile, asset, directory)
        if visual is None:
            return None, report
        updates = {"visual_asset": visual}
    elif operation == "surface":
        projection = project_surface(
            scene, case, action, asset, instance, directory, rollout=rollout
        )
        axes, extent, _, _, _, report = projection
        material = MaterialSpec(
            texture=directory / "projected-rgb.png",
            uv_axes=axes,
            uv_extent_m=extent,
            roughness=0.76,
            provenance=evidence,
        )
        updates = {"material": material}
    elif operation in {"blender-shell", "blender-form"}:
        form = operation == "blender-form"
        resource = action.reference if form else action.texture
        if not profile.blender or not resource or (not form and asset.shape != "box"):
            raise ValueError("Blender requires a form recipe or a box and roof texture")
        mesh = directory / "visual.glb"
        argv = [
            str(profile.blender),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "2",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("blender_shell.py")),
            "--",
            str(mesh),
            "--form" if form else str(resource),
            *map(str, asset.dimensions_m),
        ]
        if form:
            spec = json.loads(resource.read_text())
            if spec["form"] == "finish":
                if not asset.visual_source or action.mesh != asset.visual_source:
                    raise ValueError("finish requires the declared visual mesh")
                if not (
                    0 <= spec["roughness"] <= 1
                    and 0 < spec["bevel_m"] <= min(asset.dimensions_m) / 20
                ):
                    raise ValueError("invalid surface finish")
            if spec["form"] in {"filaments", "finish"}:
                if not action.mesh or action.mesh.suffix.lower() != ".stl":
                    raise ValueError("declare the source STL for this form")
                spec["backing"] = str(action.mesh)
            argv.append(json.dumps({**spec, "color": asset.color_rgb}, allow_nan=False))
        run_worker(argv, directory / "blender.log", 60)
        from demo2eval.adapters.geometry.visual import load_visual

        loaded = load_visual(mesh)
        bounds = np.stack([m.bounds for _, m in loaded.pieces()])
        span = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
        if form and not np.allclose(span, asset.dimensions_m, atol=0.0005):
            raise ValueError("Blender visual dimensions disagree with physical envelope")
        report = {
            "blender_argv": argv,
            "geometry": loaded.report(),
            "source_sha256" if form else "texture_sha256": digest(resource),
            "visual_sha256": digest(mesh),
        }
        updates = {"visual_asset": mesh}
    else:
        raise ValueError(f"No handler registered for {operation}")
    return replace_asset(scene, asset, **updates), report


def main():
    from demo2eval.refinement.config import load_case

    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("action")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rollout", type=Path)
    parser.add_argument("--workbench", type=Path)
    parser.add_argument("--action-file", type=Path)
    args = parser.parse_args()
    case = load_case(args.case)
    profile = (
        Toolbox.model_validate_json(args.action_file.read_bytes())
        if args.action_file
        else case_toolbox(case)
    )
    action = next(a for a in profile.actions if a.id == args.action)
    scene = read_contract(args.scene, SceneSpec)
    result, report = execute(
        case,
        scene,
        action,
        profile,
        args.output.resolve(),
        rollout=args.rollout or args.scene.parent,
        workbench=args.workbench,
    )
    if result is not None:
        write_contract(args.output / "scene.yaml", result)
    atomic_json(args.output / "output.json", report)
