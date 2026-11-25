"""Native integration checks on an explicitly synthetic, unsolved scene.

This exercises the same robot, capture, target and contact interfaces used by replay.
It supplies no evidence about a learned policy or real hardware calibration.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def run(environment, output: Path):
    from demo2eval.simulation.audit import (
        PhysicsAudit,
        asset_collision_boundaries,
        collision_cooking_settings,
        rigid_body_dynamics,
        solver_settings,
    )
    from demo2eval.simulation.capture import capture_rgb
    from demo2eval.simulation.contacts import ContactRecorder
    from demo2eval.simulation.state import initial_errors

    spec = environment.spec
    environment.reset(seed=[0])
    reset = initial_errors(environment)
    profile = {
        "solver": solver_settings(environment.stage, spec.solver),
        "collisions": asset_collision_boundaries(environment.stage, spec),
        "cooking": collision_cooking_settings(environment),
        "dynamics": rigid_body_dynamics(environment),
    }
    drives = environment.drive_contract()
    contacts = ContactRecorder(environment)
    audit = PhysicsAudit(environment)
    times, positions, forces, errors, samples, bodies, net_forces = [], [], [], [], [], [], []
    frames = {s.name: [] for s in spec.sensors}
    next_command = next_capture = 0.0
    dt, duration = spec.physics_dt_s, 1.2
    progress_path = os.environ.get("DEMO2EVAL_PROGRESS_PATH")
    first_joint = None
    immediate_example = []
    try:
        while environment.elapsed_s < duration - 1e-9:
            if environment.elapsed_s + 1e-9 >= next_command:
                actions = {}
                for robot in spec.robots:
                    target = np.r_[robot.initial_joint_rad, robot.initial_gripper]
                    target[0] += 0.04 * np.sin(np.pi * environment.elapsed_s / duration)
                    target[-1] = 0.75 if environment.elapsed_s < 0.6 else 0.5
                    actions[robot.name] = target
                environment.apply_targets(actions)
                next_command += 0.04
            if environment.elapsed_s + 1e-9 >= next_capture:
                before_render = environment.elapsed_s
                images = capture_rgb(environment, tuple(frames))
                if environment.elapsed_s != before_render:
                    raise RuntimeError("camera capture advanced physics")
                for name, image in images.items():
                    frames[name].append(image.copy())
                next_capture += 0.3
            environment.sim_step(render=False)
            values = np.concatenate(
                [
                    environment.robot_manager.get_joint(native)[0]
                    for native in environment.robot_manager.robot_list
                ]
            )
            if first_joint is None:
                first_joint = values.copy()
            positions.append(values.copy())
            body_state = environment.bodies(spec.task.objects)
            bodies.append([body_state[name].position for name in spec.task.objects])
            times.append(environment.elapsed_s)
            forces.append(contacts.read(dt))
            net_forces.append(contacts.net_forces(dt))
            if not immediate_example:
                from omni.physx import get_physx_simulation_interface
                from pxr import PhysicsSchemaTools

                headers, points = get_physx_simulation_interface().get_contact_report()
                for header in headers:
                    if header.num_contact_data:
                        immediate_example.append(
                            {
                                key: str(PhysicsSchemaTools.intToSdfPath(getattr(header, key)))
                                for key in ("actor0", "actor1", "collider0", "collider1")
                            }
                        )
                        if len(immediate_example) >= 4:
                            break
            errors.append(
                max(
                    float(
                        np.max(
                            np.abs(
                                environment.robot_manager.get_joint(native)[0]
                                - actions[robot.name][:-1]
                            )
                        )
                    )
                    for robot, native in zip(
                        spec.robots, environment.robot_manager.robot_list, strict=True
                    )
                )
            )
            if len(times) % 25 == 0 and progress_path:
                progress = Path(progress_path)
                temporary = progress.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps({"step": len(times), "physical_time_s": environment.elapsed_s})
                )
                temporary.replace(progress)
        samples = np.asarray(positions)
        contact = np.asarray(forces)
        checks = {
            "native_physical_profile": all(v["valid"] for v in profile.values()),
            "actuator_drive_readback": all(v["valid"] for v in drives.values()),
            "finite_state_and_contacts": bool(
                np.isfinite(samples).all() and np.isfinite(contact).all()
            ),
            "command_response": bool(np.max(np.abs(samples - first_joint)) > 0.002),
            "contact_observed": bool(np.any(contact[..., -1] > 0)),
            "contact_pair_coverage": bool(
                np.allclose(
                    contact[..., :3].sum(axis=2), np.asarray(net_forces), atol=1e-4, rtol=1e-4
                )
            ),
            "complete_physics_clock": abs(environment.elapsed_s - duration) < dt * 0.1,
            "no_post_reset_writes": not audit.writes,
            "no_object_bindings": audit.binding_report["valid"],
            "camera_transforms": (
                reset["camera_position_max_m"] < 1e-5 and reset["camera_rotation_max_rad"] < 1e-5
            ),
            "all_view_capture": all(len(images) >= 4 for images in frames.values()),
        }
        np.savez_compressed(
            output.with_suffix(".npz"),
            time_s=times,
            measured_joints=samples,
            object_position_m=bodies,
            contacts=contact,
            net_contact_forces_N=net_forces,
            **{f"rgb_{name}": np.asarray(images) for name, images in frames.items()},
        )
        for name, images in frames.items():
            Image.fromarray(images[0]).save(output.parent / f"{name}-initial.png")
            Image.fromarray(images[-1]).save(output.parent / f"{name}-final.png")
        report = {
            "version": "native-conformance-1",
            "accepted": all(checks.values()),
            "scope": "synthetic integration fixture; no real calibration or policy SR claim",
            "case": spec.case,
            "embodiment": [r.model for r in spec.robots],
            "arm_dimensions": [len(r.joints) for r in spec.robots],
            "instances": len(spec.instances),
            "views": list(frames),
            "checks": checks,
            "reset": reset,
            "physical_profile": profile,
            "actuator_drives": drives,
            "contact_readback": contacts.readback,
            "immediate_contact_examples": immediate_example,
            "physics_steps": len(times),
            "physical_time_s": environment.elapsed_s,
            "tracking_max_rad": max(errors),
            "pose_injections_after_reset": len(audit.writes),
            "object_binding_audit": audit.binding_report,
            "task_result": environment.evaluate(),
            "policy_evaluation": "not_run",
        }
        output.write_text(yaml.safe_dump(report, sort_keys=False))
        if not report["accepted"]:
            raise RuntimeError(
                "native conformance failed: "
                + str([key for key, passed in checks.items() if not passed])
            )
    finally:
        audit.close()
