"""Bind source-only response identification to original arrays and admitted arm bounds."""

from pathlib import Path

import numpy as np

from arise.adapters.datasets import command_timeline, measured_states, recording_origin
from arise.domain.contracts import (
    Claim,
    ReplayDrive,
    ReplayResponse,
    SceneSpec,
    read_contract,
    write_contract,
)
from arise.domain.control_alignment import ControlAlignment, ControlEpisode, ControlParameter
from arise.runtime.provenance import digest


def prepare(benchmark, args, directory: Path):
    scene = read_contract(args.source, SceneSpec)
    benchmark.guard(scene)
    if scene.case not in benchmark.frozen.batch["groups"][benchmark.config.group]["fit"]:
        raise ValueError("control identification accepts this fitting source only")
    if getattr(args, "target_profile", "plant") == "replay":
        _, reference = benchmark.frozen.evaluate._replay_configuration(scene)
        if reference == "state-trajectory":
            raise ValueError(
                "Measured-demo R tracks original measured trajectories. Wire-to-feedback "
                "identification belongs to target_profile=plant; it cannot revise this R "
                "from a different command reference. Inspect source registration/contact "
                "geometry when measured tracking is already accurate."
            )
    bundle = benchmark.frozen.evaluate.recording(benchmark.episodes[scene.case], scene.case)
    selected = getattr(args, "robots", ()) or tuple(bundle.arms)
    if not set(selected) <= set(bundle.arms) & {r.name for r in scene.robots}:
        raise ValueError("response robot selection is outside this fitting source")
    mode = benchmark.config.replay_source
    if mode not in {"wire", "action"}:
        raise ValueError("fit original commands, not measured-state diagnostics")
    timelines = {a: command_timeline(bundle, a, mode) for a in bundle.arms}
    origin = recording_origin(bundle, timelines.values())
    states = {a: measured_states(bundle, a, origin) for a in bundle.arms}
    clocks = {
        a: t.times_s.reshape(-1) + (t.origin_ns - origin) * 1e-9 for a, t in timelines.items()
    }
    low = max([v[0][0] for v in states.values()] + [v[0] for v in clocks.values()])
    high = min(v[0][-1] for v in states.values())
    times = np.unique(np.concatenate([v[0] for v in states.values()]))
    times = times[(times >= low) & (times <= high)]
    commands = np.unique(np.concatenate(list(clocks.values())))
    commands = np.r_[low, commands[(commands > low) & (commands <= high)]]
    robots = {r.name: r for r in scene.robots}
    measured = np.column_stack(
        [
            np.interp(times, states[a][0], states[a][1][:, j])
            for a in bundle.arms
            for j in range(len(robots[a].joints))
        ]
    )
    openings = np.column_stack(
        [np.interp(times, states[a][0], states[a][2][:, 0]) for a in bundle.arms]
    )
    q, g = [], []
    for t in commands:
        values = [
            timelines[a].sample(
                float(t + (origin - timelines[a].origin_ns) * 1e-9),
                initial=np.r_[robots[a].initial_joint_rad, robots[a].initial_gripper],
            )
            for a in bundle.arms
        ]
        q.append(
            np.concatenate(
                [v[: len(robots[a].joints)] for a, v in zip(bundle.arms, values, strict=True)]
            )
        )
        g.append([v[-1] for v in values])
    directory.mkdir(parents=True, exist_ok=False)
    write_contract(directory / "original-scene.yaml", scene)
    recipe_source = args.source
    if getattr(args, "target_profile", "plant") == "replay":
        effective, _ = benchmark.frozen.evaluate._replay_configuration(scene)
        scene = effective.model_copy(update={"execution_profile": "plant"})
        recipe_source = directory / "replay-prior.yaml"
        write_contract(recipe_source, scene)
    trajectory = directory / "source.npz"
    velocity = np.gradient(measured, times, axis=0)
    phase = np.sign(velocity).astype("int8")
    phase[abs(velocity) < 0.02] = 0
    np.savez_compressed(
        trajectory,
        time_s=times,
        measured_position_rad=measured,
        command_time_s=commands,
        command_position_rad=q,
        joint_names=[f"{a}/{j}" for a in bundle.arms for j in robots[a].joints],
        valid=np.ones_like(measured, bool),
        phase=phase,
        initial_opening=openings[0],
        command_gripper_opening=g,
        gripper_names=bundle.arms,
        measured_velocity_rad_s=velocity,
        measured_gripper_opening=openings,
    )
    source = next(
        (p for p in bundle.input_files if p.name == "metadata.json"), bundle.input_files[0]
    )
    import json

    (directory / "source-provenance.json").write_text(
        json.dumps(
            {
                "source_episode": scene.case,
                "target_profile": getattr(args, "target_profile", "plant"),
                "response_robots": list(selected),
                "response_actuators": list(getattr(args, "actuators", ())),
                "objective_joints": list(getattr(args, "objective_joints", ())),
                "original_scene_sha256": digest(directory / "original-scene.yaml"),
                "fit_scene_sha256": digest(recipe_source),
                "command_source": mode,
                "source_sha256": {str(p): digest(p) for p in bundle.input_files},
                "trajectory_sha256": digest(trajectory),
                "scope": "Host export of original arrays; fitting windows "
                "do not use task-success labels",
            },
            indent=2,
        )
    )
    claim = Claim(
        kind="estimated",
        source=str(source),
        note=args.basis
        + "; source-response fit only, no task score objective; non-contact support "
        "is a source hypothesis, not hardware metrology",
    )
    episodes = tuple(
        ControlEpisode(
            name=role,
            trajectory=trajectory,
            split=role,
            command_stage="post_sdk" if mode == "wire" else "upstream",
            data_role="task-demo",
            window_s=window,
            warmup_s=min(0.1, (window[1] - window[0]) / 4),
            provenance=claim,
            source_record={"path": source, "sha256": digest(source)},
        )
        for role, window in [("fit", args.fit_window_s), ("validation", args.check_window_s)]
    )
    selected_robots = [r for r in scene.robots if r.name in selected]
    groups = {
        a.name: a
        for a in selected_robots[0].actuators
        if set(a.joints) <= set(selected_robots[0].joints)
    }
    chosen_groups = getattr(args, "actuators", ())
    if chosen_groups:
        if not set(chosen_groups) <= set(groups):
            raise ValueError("response selection references an unknown arm actuator")
        groups = {k: v for k, v in groups.items() if k in chosen_groups}
    objective = getattr(args, "objective_joints", ())
    permitted = {
        f"{r.name}/{j}" for r in selected_robots for g in groups.values() for j in g.joints
    }
    if not set(objective) <= permitted:
        raise ValueError("response objective must belong to selected robot/actuator channels")
    permissions = {(p.robot, p.actuator): p for p in benchmark.config.actuator_search}
    parameters = []
    for name, group in groups.items():
        for field in ["stiffness", "damping"]:
            base = getattr(group, field)
            bounds = [
                getattr(permissions.get((r.name, name)), field, None) for r in selected_robots
            ]
            if base <= 0 or not all(bounds):
                continue
            lower = max(
                b[0] / getattr(next(a for a in r.actuators if a.name == name), field)
                for r, b in zip(selected_robots, bounds, strict=True)
            )
            upper = min(
                b[1] / getattr(next(a for a in r.actuators if a.name == name), field)
                for r, b in zip(selected_robots, bounds, strict=True)
            )
            parameters.append(
                ControlParameter(
                    name=name + "_" + field,
                    robots=tuple(selected),
                    joints=group.joints,
                    field=field + "_scale",
                    lower=lower,
                    upper=upper,
                    prior=1,
                    provenance=claim,
                )
            )
    recipe = directory / "protocol.yaml"
    spec = ControlAlignment(
        scene=recipe_source,
        episodes=episodes,
        parameters=parameters,
        timing_basis=claim,
        anchors=claim,
        objective_joints=objective,
        require_each_objective_improve=getattr(args, "require_each_objective_improve", False),
        validation_scope="within-record",
        evaluations=args.evaluations,
        timeout_s=1800,
    )
    write_contract(recipe, spec)
    return recipe


def replay_candidate(source: Path, result: dict, output: Path) -> dict:
    """Adopt only a source-validated R proposal, leaving the original C world untouched."""
    original = read_contract(source, SceneSpec)
    report = result.get("report") or {}
    candidate = original
    adopted = report.get("recommendation") == "candidate"
    if adopted:
        fitted = read_contract(Path(result["candidate_scene"]), SceneSpec)
        drives = {
            name: dict(groups)
            for name, groups in (
                original.replay_response.drives if original.replay_response else {}
            ).items()
        }
        for r in fitted.robots:
            drives.setdefault(r.name, {}).update(
                {
                    g.name: ReplayDrive(
                        stiffness=g.stiffness, damping=g.damping, command_delay_s=g.command_delay_s
                    )
                    for g in r.actuators
                    if set(g.joints) <= set(r.joints)
                }
            )
        response = ReplayResponse(
            drives=drives,
            basis=Claim(
                kind="derived",
                source=result["report_path"],
                note="Explicit R revision from original command/feedback fit with a separate "
                "source check window. Non-arm R overrides retained. No task-success objective; "
                "C and hardware ceilings unchanged.",
            ),
        )
        candidate = original.model_copy(update={"replay_response": response})
    target = output / "replay-candidate.yaml"
    write_contract(target, candidate)
    return {
        **result,
        "candidate_scene": str(target),
        "target_profile": "replay",
        "replay_revision_adopted": adopted,
        "scope": "Explicit source-response R proposal; C unchanged. Task success and "
        "complete replay still require native verification.",
    }
