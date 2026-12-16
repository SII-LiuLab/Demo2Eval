"""Frozen inputs and compatibility checks for starting and resuming an episode."""

from __future__ import annotations

import re
from pathlib import Path

from demo2eval.adapters.backends.robodojo import scene_inputs
from demo2eval.adapters.datasets import command_timeline
from demo2eval.domain.contracts import (
    ExecutionProfiles,
    SceneSpec,
    apply_execution_profile,
    bind_replay_profile,
    read_contract,
)
from demo2eval.refinement.config import Case, SourceStart
from demo2eval.refinement.tools import profile_inputs
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import package_root, source_files
from demo2eval.runtime.provenance import digest


def _source_start(case: Case, scene: SceneSpec, bundle) -> tuple[Path, ...]:
    if case.source_start is None:
        return ()
    receipt = read_contract(case.source_start, SourceStart)
    if receipt.episode != scene.case or receipt.scene_sha256 != digest(case.scene):
        raise ValueError("source-start receipt does not bind this baseline scene and episode")
    originals = {p.resolve() for p in bundle.input_files}
    inputs = {
        (case.source_start.parent / p).resolve(): version for p, version in receipt.inputs.items()
    }
    if not originals & inputs.keys():
        raise ValueError("source-start receipt needs direct recording evidence")
    if set(referenced_files(scene)) - inputs.keys():
        raise ValueError("initial appearance references files absent from the source-start receipt")
    if any(not p.is_file() or digest(p) != version for p, version in inputs.items()):
        raise ValueError("a direct source-start input is missing or changed")
    return (case.source_start, *inputs)


def _manifest(case: Case, scene: SceneSpec, bundle, backend: Path) -> dict:
    package = package_root()
    code = (
        p
        for p in source_files(package)
        if p.suffix == ".py"
        and (p.parent.name != "refinement" or p.name != "dashboard.py")
        and p.is_relative_to(package)
        and p.relative_to(package).parts[0]
        in {
            "adapters",
            "domain",
            "reconstruction",
            "refinement",
            "rendering",
            "runtime",
            "simulation",
        }
    )
    paths = (
        case.scene,
        case.budget,
        *((case.agents.executable,) if case.agents and case.agents.executable else ()),
        case.isaac_python,
        *_source_start(case, scene, bundle),
        *case.assets,
        *case.methods,
        *(case.review_reference.images if case.review_reference else ()),
        *(case.visual_evidence.inputs() if case.visual_evidence else ()),
        *bundle.input_files,
        *scene_inputs(scene, case.robot_asset),
        *source_files(backend),
        *code,
        *source_files(package / "refinement/prompts"),
        *(profile_inputs(case.tool_profile) if case.tool_profile else ()),
        *(p for p in (case.bindings, case.execution_profiles) if p is not None),
    )
    return {str(p): digest(p) for p in dict.fromkeys(paths)}


def _controller_versions(versions: dict) -> dict:
    code = package_root() / "refinement"
    return {
        p: h
        for p, h in versions.items()
        if Path(p).is_relative_to(code) and Path(p).name != "evaluation.py"
    }


def _verify_resume(config: dict, versions: dict, frozen: dict, state: dict, ledger: Path):
    previous_config = dict(frozen["config"])
    for extension in state.get("replay_budget_extensions", ()):
        previous_config["max_rounds"] = extension["to"]
    for revision in state.get("binding_repairs", []):
        if "values" in revision:
            previous_config.update(revision["values"])
        else:
            previous_config["gripper_source"] = revision["gripper_source"]
    changed = {
        k
        for k in previous_config.keys() | config.keys()
        if k != "assets" and previous_config.get(k) != config.get(k)
    }
    repair = (
        bool(changed)
        and changed <= {"gripper_source", "contact_subjects"}
        and not state.get("pending")
        and bool(state.get("rounds"))
        and all(
            r["task"]["status"] == "unavailable" and "replay.npz" not in r.get("artifacts", {})
            for r in state["rounds"]
        )
    )
    extend = (
        changed == {"max_rounds"}
        and config.get("engineering")
        and previous_config.get("max_rounds") is not None
        and (
            config["max_rounds"] is None
            or (
                config.get("recording_max_starts") is not None
                and config["max_rounds"] > previous_config["max_rounds"]
            )
        )
        and not state.get("pending")
        and (state.get("stop") or {}).get("reason") in {"checkpoint", "replay_budget"}
    )
    if (changed and not (repair or extend)) or frozen["ledger"] != str(ledger):
        raise ValueError("run configuration or ledger changed; use a new output directory")
    previous = frozen["sha256"]
    controller = _controller_versions(versions)
    prior_controller = _controller_versions(previous)
    old_assets = state.get(
        "admitted_assets", {p: previous[p] for p in frozen["config"].get("assets", [])}
    )
    new_assets = set(config["assets"]) - old_assets.keys()
    if any(p not in config["assets"] or versions.get(p) != h for p, h in old_assets.items()):
        raise ValueError("a previously admitted candidate asset changed or was removed")
    additions = new_assets - previous.keys()
    if any(Path(p).is_relative_to(package_root()) for p in additions):
        raise ValueError("additional candidate assets must be outside the runtime package")
    fixed = {p: h for p, h in previous.items() if p not in prior_controller}
    current = {
        p: h
        for p, h in versions.items()
        if p not in controller and p not in additions and p not in old_assets.keys() - fixed.keys()
    }
    if fixed != current:
        raise ValueError("frozen replay/scoring inputs changed; use a new output directory")
    if repair:
        state.setdefault("binding_repairs", []).append(
            {
                "after_round": len(state["rounds"]),
                "values": {key: config[key] for key in sorted(changed)},
                "previous": {key: previous_config[key] for key in sorted(changed)},
            }
        )
    if extend:
        state.setdefault("replay_budget_extensions", []).append(
            {
                "after_round": len(state["rounds"]),
                "from": previous_config["max_rounds"],
                "to": config["max_rounds"],
            }
        )
    return prior_controller


def _check_recorded_controls(case: Case, scene: SceneSpec, bundle, arm_source: str):
    import numpy as np

    from demo2eval.adapters.robots.description import describe

    gripper = case.gripper_source or ("state" if arm_source == "state-trajectory" else arm_source)
    selected = {"state" if arm_source == "state-trajectory" else arm_source, gripper}
    for robot in scene.robots:
        for stream in sorted(selected):
            try:
                timeline = command_timeline(bundle, robot.name, stream)
                if len(timeline.units) != len(robot.joints) + len(robot.gripper_channels):
                    raise ValueError("recorded channel count differs from the embodiment")
                if stream == gripper and robot.description and robot.gripper_channels:
                    hardware = describe(robot, case.robot_asset)
                    if timeline.units[-1] != "normalized_opening":
                        raise ValueError("gripper needs a source-backed normalized opening map")
                    values = timeline.positions[:, -1]
                    lo, hi = hardware.opening_command_range
                    bad = np.flatnonzero((values < lo) | (values > hi))
                    if bad.size:
                        raise ValueError(
                            f"frame {bad[0]} opening {values[bad[0]]:.6g} outside "
                            f"[{lo}, {hi}] ({bad.size} samples)"
                        )
            except (ValueError, OSError, KeyError) as error:
                raise ValueError(
                    f"{scene.case}/{robot.name}: unavailable {stream} recording controls. "
                    "Bind the actual original action or state stream explicitly before replay. "
                    f"{error}"
                ) from error


def _replay_scene(case: Case, scene: SceneSpec) -> tuple[SceneSpec, str]:
    if not case.execution_profiles:
        return scene, case.replay_source
    profiles = read_contract(case.execution_profiles, ExecutionProfiles)
    profile = next((p for p in profiles.profiles if p.name == "replay"), None)
    if profile is None:
        raise ValueError("the declared execution profiles lack a replay profile")
    return apply_execution_profile(
        scene, bind_replay_profile(scene, profile)
    ), profile.replay_source


def _cameras(scene: SceneSpec, bundle) -> dict:
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    if not streams or set(streams) != {s.name for s in scene.sensors}:
        raise ValueError("scene cameras must match the recording's RGB stream identities")
    if any(
        not re.fullmatch(r"[A-Za-z0-9_]+", s.name) or s.resolution is None for s in scene.sensors
    ):
        raise ValueError("native cameras need alphanumeric/underscore names and explicit sizes")
    return {
        n: {
            "frames": stream.samples,
            "video": str(stream.resource) if stream.resource.suffix.lower() == ".mp4" else None,
        }
        for n, stream in streams.items()
    }


def clearance_plan(case, scene, bundle):
    """Check feedback FK throughout the capture. Do not clip, retime or move the robot."""
    from tempfile import TemporaryDirectory

    import numpy as np

    from demo2eval.adapters.robots.description import geometry_models
    from demo2eval.reconstruction.calibration import mounted_camera_clearance
    from demo2eval.simulation.diagnostics import support_clearance

    boxes = {a.name for a in scene.assets if a.shape == "box" and not a.dynamic}
    supports = [
        i
        for i in scene.instances
        if i.asset in boxes and i.name == (case.support_instance or "table")
    ]
    if case.support_instance and not supports:
        raise ValueError("support_instance must identify a static box")
    report = {"registration_conflict": False, "nominal_finger_clearance": {}, "unobserved": {}}
    skipped = report["unobserved"]
    if not scene.robots or not all(r.description for r in scene.robots):
        skipped["description"] = "no explicit description for every robot"
        return report
    with TemporaryDirectory() as tmp:
        cache = Path(tmp)
        models = geometry_models(scene, case.robot_asset, cache, cache / "geometry")
        report["mesh_counts"] = {k: len(v.meshes) for k, v in models.items()}
        if not supports:
            skipped["support"] = "no static support box identified"
            return report
        for arm in scene.robots:
            model = models[arm.name]
            if not model.finger_links:
                skipped[arm.name] = "no gripper collision geometry"
                continue
            try:
                trace = command_timeline(bundle, arm.name, "state")
            except (KeyError, ValueError) as error:
                skipped[arm.name] = str(error)
                continue
            if trace.units != ("rad",) * len(arm.joints) + ("normalized_opening",) or not np.all(
                trace.times_s == trace.times_s[:, [0]]
            ):
                skipped[arm.name] = "needs synchronized joint and opening feedback"
                continue
            joints = model.state_map(arm.joints, arm.initial_joint_rad, arm.initial_gripper[0])
            for sensor in scene.sensors:
                if sensor.mount and sensor.mount.startswith(arm.name + "/") and sensor.intrinsics:
                    report.setdefault("nominal_wrist_optics", {})[sensor.name] = (
                        mounted_camera_clearance(sensor, model, joints)
                    )
            audit = support_clearance(
                scene,
                arm.name,
                model,
                trace.times_s[:, 0],
                trace.positions,
                model.finger_links,
                supports[0].name,
                targets=scene.task.objects + scene.task.containers,
            )
            if audit["reset_reach"]:
                report.setdefault("nominal_reset_reach", {})[arm.name] = audit["reset_reach"]
            report["nominal_finger_clearance"][arm.name] = audit["links"]
            if any(link.get("minimum_clearance_m", 0) < -0.001 for link in audit["links"].values()):
                report["registration_conflict"] = True
    return report


def checkpoint_state(path, state):
    from demo2eval.runtime.layout import atomic_json

    atomic_json(path, {k: v for k, v in state.items() if k != "recorded_candidates"}, compact=True)
