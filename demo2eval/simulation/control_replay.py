"""Interactive native replay of logged servo targets; objects remain under physics.

The evaluation trace samples held targets at the end of each servo interval. Replay
uses those samples from the beginning of their intervals. It is an open-loop control
diagnostic, not another policy evaluation or a playback of measured object poses.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import yaml


class TargetTrace:
    def __init__(self, source: Path):
        with np.load(source, allow_pickle=False) as data:
            self.times = data["servo_time_s"].copy()
            self.targets = data["target_joint_position"].copy()
            self.names = list(map(str, data["joint_names"]))
        if (
            self.times.ndim != 1
            or len(self.times) < 2
            or self.targets.shape != (len(self.times), len(self.names))
            or len(set(self.names)) != len(self.names)
            or not np.isfinite(self.times).all()
            or not np.isfinite(self.targets).all()
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError(
                "control replay requires finite, ordered servo targets and joint identities"
            )
        self.period = float(np.median(np.diff(self.times)))
        if not np.allclose(np.diff(self.times), self.period, rtol=1e-5, atol=1e-8):
            raise ValueError("this end-of-interval trace needs a uniform servo clock")
        self.starts = self.times - self.period
        self.duration = float(self.times[-1])

    def row(self, timestamp: float) -> np.ndarray:
        index = np.searchsorted(self.starts, timestamp + 1e-9, side="right") - 1
        return self.targets[int(np.clip(index, 0, len(self.starts) - 1))]

    def actions(self, timestamp, scene, embodiments, native_robots):
        row = self.row(timestamp)
        result = {}
        for robot, description, native in zip(
            scene.robots, embodiments, native_robots, strict=True
        ):

            def coordinate(name, prefix=native.arm_name):
                return row[self.names.index(f"{prefix}/{name}")]

            opening = float(
                description.opening(
                    [f.joint for f in description.fingers],
                    np.array([coordinate(f.joint) for f in description.fingers]),
                )
            )
            if not -1e-6 <= opening <= 1 + 1e-6:
                raise ValueError("logged gripper target lies outside its declared transmission")
            result[robot.name] = np.r_[
                [coordinate(name) for name in robot.joints], np.clip(opening, 0, 1)
            ]
        return result


def run(environment, app, source: Path, output: Path):
    import json
    import os

    if os.environ.get("DEMO2EVAL_TRACE_WINDOW_S"):
        return diagnose(
            environment, source, output, json.loads(os.environ["DEMO2EVAL_TRACE_WINDOW_S"])
        )
    import omni.ui as ui
    from isaacsim.core.utils.viewports import set_camera_view

    from demo2eval.simulation.audit import PhysicsAudit

    trace = TargetTrace(source)
    state = {"playing": False, "reset": False, "close": False}
    environment.reset(seed=[0])
    # Validate every recorded channel before inviting the user to start.
    trace.actions(
        0, environment.spec, environment.embodiments, environment.robot_manager.robot_list
    )
    points = [
        i.pose.position_m
        for i in environment.spec.instances
        if i.name in environment.spec.task.objects
    ]
    target = np.mean(points, axis=0) + [0, 0, 0.1]
    set_camera_view(eye=target + [0.9, -0.9, 0.9], target=target)
    window = ui.Window("DEMO2EVAL | Recorded control replay", width=440, height=205)
    with window.frame:
        with ui.VStack(spacing=8):
            ui.Label("Logged servo targets; physics-driven objects", height=22)
            label = ui.Label("Ready at 0.00s. Click Replay from start.", height=22)
            with ui.HStack(height=30, spacing=6):
                ui.Button("Replay from start", clicked_fn=lambda: state.update(reset=True))
                ui.Button("Pause", clicked_fn=lambda: state.update(playing=False))
                ui.Button("Continue", clicked_fn=lambda: state.update(playing=True))
            ui.Label("Free viewport: native meshes. Policy GS composite is separate.", height=22)
            ui.Button(
                "Close viewer / resume batch",
                height=28,
                clicked_fn=lambda: state.update(close=True),
            )
    audit = PhysicsAudit(environment)
    next_command = next_render = 0.0
    plays = 0
    started = time.monotonic()
    print(
        "DEMO2EVAL native control replay ready; use Replay from start in the Kit window.",
        flush=True,
    )
    try:
        while app.is_running() and not state["close"]:
            if state["reset"]:
                audit.close()
                environment.reset(seed=[0])
                audit = PhysicsAudit(environment)
                next_command = next_render = 0.0
                state.update(reset=False, playing=True)
                plays += 1
            if not state["playing"] or environment.elapsed_s >= trace.duration - 1e-9:
                if environment.elapsed_s >= trace.duration - 1e-9:
                    state["playing"] = False
                    label.text = f"Finished {trace.duration:.2f}s. Replay is available."
                environment.sim.render()  # UI update without advancing physical time.
                time.sleep(0.01)
                continue
            if environment.elapsed_s + 1e-9 >= next_command:
                environment.apply_targets(
                    trace.actions(
                        environment.elapsed_s,
                        environment.spec,
                        environment.embodiments,
                        environment.robot_manager.robot_list,
                    )
                )
                next_command += trace.period
            environment.sim_step(render=False)
            if environment.elapsed_s + 1e-9 >= next_render:
                label.text = f"Replay {environment.elapsed_s:.2f} / {trace.duration:.2f}s"
                environment.sim.render()
                next_render += 1 / 30
        if audit.writes or audit.binding_report["valid"] is False:
            raise RuntimeError("control replay violated the physical execution boundary")
        output.write_text(
            yaml.safe_dump(
                {
                    "scope": "interactive open-loop servo-target diagnostic; "
                    "excluded from policy SR",
                    "source": str(source),
                    "source_duration_s": trace.duration,
                    "servo_hz": 1 / trace.period,
                    "physical_time_s": environment.elapsed_s,
                    "wall_s": time.monotonic() - started,
                    "plays": plays,
                    "pose_injections_after_reset": len(audit.writes),
                    "object_binding_audit": audit.binding_report,
                },
                sort_keys=False,
            )
        )
        np.savez_compressed(output.with_suffix(".npz"), time_s=environment.elapsed_s)
    finally:
        audit.close()
        window.visible = False


def diagnose(environment, source: Path, output: Path, window_s):
    """Replay fixed servo targets and resolve a bounded contact window at physics rate."""
    from demo2eval.runtime.provenance import digest
    from demo2eval.simulation.audit import (
        PhysicsAudit,
        asset_collision_boundaries,
        collision_cooking_settings,
        rigid_body_dynamics,
        solver_settings,
    )
    from demo2eval.simulation.contacts import ContactRecorder

    trace = TargetTrace(source)
    window = np.asarray(window_s, dtype=float)
    if (
        window.shape != (2,)
        or not np.isfinite(window).all()
        or not 0 <= window[0] < window[1] <= trace.duration + 1e-8
    ):
        raise ValueError("trace diagnostic window must lie inside the source duration")
    environment.reset(seed=[0])
    trace.actions(
        trace.starts[0],
        environment.spec,
        environment.embodiments,
        environment.robot_manager.robot_list,
    )
    native_names = [
        f"{robot.arm_name}/{name}"
        for robot, key in zip(
            environment.robot_manager.robot_list, environment.robot_manager.robot_key, strict=True
        )
        for name in key.joint_names
    ]
    columns = [native_names.index(name) for name in trace.names]
    profile = {
        "solver": solver_settings(environment.stage, environment.spec.solver),
        "collision_cooking": collision_cooking_settings(environment),
        "asset_boundaries": asset_collision_boundaries(environment.stage, environment.spec),
        "rigid_dynamics": rigid_body_dynamics(environment),
    }
    if not all(value["valid"] for value in profile.values()):
        raise ValueError("fixed-target diagnostic failed native physical admission")
    contacts = ContactRecorder(environment)
    names = tuple(contacts.names)
    audit = PhysicsAudit(environment)
    times, poses, velocities, positions, speeds, normal, friction = [], [], [], [], [], [], []
    dt = environment.spec.physics_dt_s
    next_command = 0.0
    started = time.monotonic()

    def capture():
        states = environment.bodies(names)
        times.append(environment.elapsed_s)
        poses.append([np.r_[states[n].position, states[n].quaternion_xyzw] for n in names])
        velocities.append(
            [np.r_[states[n].linear_velocity, states[n].angular_velocity] for n in names]
        )
        positions.append(
            np.concatenate(
                [
                    key.root_physx_view.get_dof_positions()[0].cpu().numpy().copy()
                    for key in environment.robot_manager.robot_key
                ]
            )[columns]
        )
        speeds.append(
            np.concatenate(
                [
                    key.root_physx_view.get_dof_velocities()[0].cpu().numpy().copy()
                    for key in environment.robot_manager.robot_key
                ]
            )[columns]
        )

    try:
        while environment.elapsed_s < window[1] - 1e-9:
            if environment.elapsed_s + 1e-9 >= next_command:
                # Preserve a leading initialization hold, if this trace starts later.
                if environment.elapsed_s + 1e-9 >= trace.starts[0]:
                    environment.apply_targets(
                        trace.actions(
                            environment.elapsed_s,
                            environment.spec,
                            environment.embodiments,
                            environment.robot_manager.robot_list,
                        )
                    )
                next_command += trace.period
            recording = environment.elapsed_s + 1e-9 >= window[0]
            if recording:
                capture()
            environment.sim_step(render=False)
            if recording:
                points = contacts.impulses(dt)
                for key, target in (("normal", normal), ("friction", friction)):
                    if len(points[key]):
                        target.append(
                            np.column_stack(
                                (np.full(len(points[key]), environment.elapsed_s), points[key])
                            )
                        )
        capture()
        if audit.writes or not audit.binding_report["valid"]:
            raise RuntimeError("fixed-target diagnostic violated the physical execution boundary")
        np.savez_compressed(
            output.with_suffix(".npz"),
            time_s=times,
            object_names=names,
            object_pose_m_xyzw=poses,
            object_velocity_m_s_rad_s=velocities,
            measured_joint_position=positions,
            measured_joint_velocity=speeds,
            joint_names=trace.names,
            contact_subjects=contacts.names,
            contact_filters=contacts.filters,
            normal_impulses=np.concatenate(normal) if normal else np.empty((0, 10)),
            friction_impulses=np.concatenate(friction) if friction else np.empty((0, 9)),
        )
        output.write_text(
            yaml.safe_dump(
                {
                    "scope": "Open-loop fixed servo-target physics diagnostic; "
                    "excluded from policy SR",
                    "source": str(source),
                    "source_sha256": digest(source),
                    "source_duration_s": trace.duration,
                    "window_s": window.tolist(),
                    "physics_dt_s": dt,
                    "servo_hz": 1 / trace.period,
                    "physical_time_s": environment.elapsed_s,
                    "wall_s": time.monotonic() - started,
                    "pose_injections_after_reset": len(audit.writes),
                    "object_binding_audit": audit.binding_report,
                    "physical_profile": profile,
                    "normal_columns": [
                        "end_time_s",
                        "subject",
                        "filter",
                        "x_m",
                        "y_m",
                        "z_m",
                        "Jx_Ns",
                        "Jy_Ns",
                        "Jz_Ns",
                        "separation_m",
                    ],
                    "friction_columns": [
                        "end_time_s",
                        "subject",
                        "filter",
                        "x_m",
                        "y_m",
                        "z_m",
                        "Jx_Ns",
                        "Jy_Ns",
                        "Jz_Ns",
                    ],
                },
                sort_keys=False,
            )
        )
    finally:
        audit.close()
