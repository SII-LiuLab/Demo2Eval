"""Native free responses for the generic source-only control optimizer."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

from demo2eval.domain.contracts import SceneSpec, read_contract, write_contract
from demo2eval.domain.control_alignment import read_alignment
from demo2eval.reconstruction.control_alignment import fit_controls
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store


def _load_parameters(environment, candidate):
    """Write the declared mechanics before reset and check actual native values."""
    environment.episode_active = False
    for robot, key in zip(candidate.robots, environment.robot_manager.robot_key, strict=True):
        for group in robot.actuators:
            actuator = key.actuators[group.name]
            ids = actuator.joint_indices
            for field in ("stiffness", "damping"):
                getattr(actuator, field)[:] = getattr(group, field)
                getattr(key, f"write_joint_{field}_to_sim")(getattr(group, field), joint_ids=ids)
            if group.armature is not None:
                key.write_joint_armature_to_sim(group.armature, joint_ids=ids)
            if group.static_friction_effort is not None:
                key.write_joint_friction_coefficient_to_sim(
                    group.static_friction_effort,
                    joint_dynamic_friction_coeff=group.dynamic_friction_effort,
                    joint_ids=ids,
                )
    environment.spec = candidate


def replay_episode(environment, candidate, episode, source):
    """Free-response window; reference positions never become later commands."""
    from demo2eval.simulation.audit import PhysicsAudit
    from demo2eval.simulation.source_inputs import (
        arm_feedback_sample,
        command_input_stages,
        input_stage_report,
    )

    start, end = episode.window_s
    if start < source.time[0] or end > source.time[-1] + 1e-9:
        raise ValueError("identification window lies outside recorded feedback")
    if len(source.initial_opening) != len(candidate.robots):
        raise ValueError("source initial opening does not match robot count")
    if source.opening_names and set(source.opening_names) != {r.name for r in candidate.robots}:
        raise ValueError("source gripper identities differ from the declared robots")
    opening_columns = {
        r.name: source.opening_names.index(r.name) if source.opening_names else i
        for i, r in enumerate(candidate.robots)
    }
    robots = []
    for robot in candidate.robots:
        columns = [source.names.index(f"{robot.name}/{j}") for j in robot.joints]
        initial = [float(np.interp(start, source.time, source.measured[:, j])) for j in columns]
        opening_column = opening_columns[robot.name]
        opening = (
            float(np.interp(start, source.time, source.measured_opening[:, opening_column]))
            if source.measured_opening is not None
            else float(source.initial_opening[opening_column])
        )
        robots.append(
            robot.model_copy(
                update={
                    "initial_joint_rad": tuple(initial),
                    "initial_gripper": (opening,),
                }
            )
        )
    window_scene = candidate.model_copy(update={"robots": tuple(robots)})
    _load_parameters(environment, window_scene)
    with command_input_stages(
        environment, arm=episode.command_stage, gripper=episode.command_stage
    ):
        environment.reset(seed=[0])
        readback = environment.drive_contract()
        if not all(r["valid"] for r in readback.values()):
            raise RuntimeError("native parameter readback failed")
        # A short source window may begin in motion. Initialize its measured
        # velocity once at the legal reset boundary, before PhysicsAudit starts.
        import torch

        velocity = (
            source.measured_velocity
            if source.measured_velocity is not None
            else np.gradient(source.measured, source.time, axis=0)
        )
        for robot, key, native in zip(
            robots,
            environment.robot_manager.robot_key,
            environment.robot_manager.robot_list,
            strict=True,
        ):
            ids = [source.names.index(f"{robot.name}/{j}") for j in robot.joints]
            initial = [float(np.interp(start, source.time, velocity[:, j])) for j in ids]
            q = key.data.joint_pos.clone()
            v = torch.zeros_like(q)
            v[:, native.arm_joint_indices] = v.new_tensor(initial)
            key.write_joint_state_to_sim(q, v)
        audit = PhysicsAudit(environment)
        times, positions, physical_positions = [], [], []
        duration = end - start
        # Read at physical ticks adjacent to recorded sample times. Integration
        # always uses the full physics clock; cameras add no physical steps.
        sample_times = source.time[(source.time >= start) & (source.time <= end)] - start
        sample_index = 0
        last_command = -1
        while environment.elapsed_s < duration - 1e-9:
            timestamp = start + environment.elapsed_s
            command_index = int(
                np.searchsorted(source.command_time, timestamp + 1e-9, side="right") - 1
            )
            if command_index < 0:
                raise ValueError("source command history does not cover the reset")
            if command_index != last_command:
                command = source.command[command_index]
                actions = {
                    robot.name: np.r_[
                        [command[source.names.index(f"{robot.name}/{j}")] for j in robot.joints],
                        (
                            float(
                                np.clip(
                                    source.command_opening[
                                        command_index, opening_columns[robot.name]
                                    ],
                                    0,
                                    1,
                                )
                            )
                            if source.command_opening is not None
                            else source.initial_opening[opening_columns[robot.name]]
                        ),
                    ]
                    for robot in robots
                }
                environment.apply_targets(actions)
                last_command = command_index
            if (
                sample_index < len(sample_times)
                and environment.elapsed_s + 1e-9 >= sample_times[sample_index]
            ):
                times.append(timestamp)
                row, physical = arm_feedback_sample(environment, robots, source.names, "physical")
                positions.append(row)
                physical_positions.append(physical)
                while (
                    sample_index < len(sample_times)
                    and sample_times[sample_index] <= environment.elapsed_s + 1e-9
                ):
                    sample_index += 1
            environment.sim_step(render=False)
        times.append(start + environment.elapsed_s)
        row, physical = arm_feedback_sample(environment, robots, source.names, "physical")
        positions.append(row)
        physical_positions.append(physical)
        if audit.writes or not audit.binding_report["valid"]:
            raise RuntimeError("calibration violated native physical-state boundary")
        result = {
            "time_s": np.asarray(times),
            "position_rad": np.asarray(positions),
            "physical_position_rad": np.asarray(physical_positions),
            "feedback_stage": "physical",
            "readback": readback,
            "pose_injections_after_reset": len(audit.writes),
            "input_stages": input_stage_report(environment),
        }
        audit.close()
        return result


def fit(environment, protocol: Path, output: Path):
    spec = read_alignment(protocol)
    base = read_contract(spec.scene, SceneSpec)
    environment.reset(seed=[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_contract(output.parent / "parent-scene.yaml", base)
    ledger = Path(os.environ["DEMO2EVAL_LEDGER"])
    run = os.environ["DEMO2EVAL_RUN_ID"]
    progress = Path(os.environ["DEMO2EVAL_CONTROL_PROGRESS"])
    step = 0

    def record(kind, detail):
        nonlocal step
        with Store(ledger) as store:
            store.event(run, kind, detail)
        if kind == "control_objective":
            step += 1
            temporary = progress.with_suffix(".new.json")
            temporary.write_text(json.dumps({"step": step}))
            temporary.replace(progress)

    progress.write_text(json.dumps({"step": 0}))
    candidate, result = fit_controls(
        base,
        spec,
        lambda scene, episode, source: replay_episode(environment, scene, episode, source),
        record,
    )
    write_contract(output.parent / "candidate-scene.yaml", candidate)
    result.update(
        protocol_sha256=digest(protocol),
        candidate_scene=str(output.parent / "candidate-scene.yaml"),
    )
    output.write_text(yaml.safe_dump(result, sort_keys=False))
    return result
