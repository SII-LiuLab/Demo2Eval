"""Bind the evaluation-only SDK transaction to a native dual YAM plant."""

from __future__ import annotations

import numpy as np

from demo2eval.adapters.robots.yam_station import finger_transmission, mit_decode
from demo2eval.simulation.control import gravity_drive_target

from .sdk_feedback import MotorUpdateClock, SDKFeedbackCache, SDKJointSensor


class ArmTransaction:
    """Compute one host motor send at a time from the last published feedback."""

    def __init__(self, station, robot, description):
        side, groups = robot.name, robot.actuators
        from demo2eval.domain.contracts import GripperLimiterSpec
        from demo2eval.simulation.gripper import SDKGripperController

        self.station = station
        self.side = side
        self.clock = MotorUpdateClock(station.update_hz)
        self.feedback = SDKFeedbackCache()
        self.sensor = SDKJointSensor()
        self.fingers = finger_transmission(station, side, description)
        motor = getattr(station.gripper, side)
        self.closed_rad = motor.closed_rad
        self.arm_bounds = np.asarray(station.arm.command_limits_rad)
        self.gravity_scale = np.asarray(robot.gravity_compensation_scale)
        self.firmware_effort = np.asarray(station.arm.firmware_effort_nm)
        self.position_velocity = np.r_[
            mit_decode(np.zeros(6), np.asarray(station.arm.firmware_velocity_rad_s), 12),
            self.fingers.slope * mit_decode(0.0, 30.0, 12),
        ]
        self.kp = np.array([group.stiffness for group in groups])
        self.kd = np.array([group.damping for group in groups])
        self.effort_limit = np.array([group.effort_limit for group in groups])
        self.no_external_effort = np.zeros_like(self.kp)
        self.gripper = SDKGripperController(
            GripperLimiterSpec(
                motor_closed_rad=motor.closed_rad,
                motor_open_rad=motor.open_rad,
                motor_kp=station.gripper.kp,
                hold_torque_nm=motor.hold_torque_nm,
                provenance={"kind": "estimated", "source": station.name},
            )
        )
        self.trace = []

    def reset(self, joints, opening):
        self.goal = np.r_[joints, opening]
        self.clock.reset()
        self.feedback.reset()
        self.sensor.reset()
        self.gripper.reset(opening)
        self.last_drive = None
        self.trace.clear()
        self.accepted = 0
        self.clipped = 0
        self.last_request_s = 0.0

    def accept(self, goal, now):
        self.goal = goal
        self.last_request_s = now
        self.accepted += 1

    def tick(self, now, position, gravity):
        velocity, effort = self.sensor.sample(
            now, position, self.no_external_effort, drive=self.last_drive
        )
        self.feedback.begin(now, np.stack((position, velocity, effort, gravity)))
        q, dq, estimated_effort, measured_gravity = self.feedback.control
        aperture = self.fingers.opening(q[6:])
        aperture_speed = self.fingers.opening_velocity(dq[6:])
        motor_effort = self.fingers.motor_effort(estimated_effort[6:])
        delivered_opening = self.gripper.step(
            now, self.goal[-1], aperture, aperture_speed, motor_effort
        )
        motor_angle = self.closed_rad + delivered_opening * self.fingers.motor_span
        wire_angle = mit_decode(motor_angle, 12.5, 16)
        wire_opening = (wire_angle - self.closed_rad) / self.fingers.motor_span

        arm_goal = np.clip(self.goal[:6], self.arm_bounds[:, 0], self.arm_bounds[:, 1])
        self.clipped += int(np.any(arm_goal != self.goal[:6]))
        wire_arm = mit_decode(arm_goal, 12.5, 16)
        gravity_torque = mit_decode(
            measured_gravity[:6] * self.gravity_scale, self.firmware_effort, 12
        )
        arm_target = gravity_drive_target(wire_arm, gravity_torque, self.kp[:6])
        finger_target = self.fingers.closed + wire_opening * self.fingers.travel
        target = np.r_[arm_target, finger_target]
        self.last_drive = (
            target,
            self.position_velocity,
            self.no_external_effort,
            self.kp,
            self.kd,
            self.effort_limit,
        )
        self.trace.append(
            np.r_[
                now,
                self.accepted,
                self.last_request_s,
                self.feedback.trace[-1][1],
                self.goal,
                wire_arm,
                wire_opening,
                target,
                position,
                gravity_torque,
                motor_effort,
                self.gripper.clogged,
            ]
        )
        self.feedback.publish()
        self.clock.advance(now)
        return target

    @property
    def published_position(self):
        return None if self.feedback.published is None else self.feedback.published[0]


class NativeActuation:
    trace_columns = (
        "sim_s",
        "upstream_sequence",
        "upstream_s",
        "feedback_s",
        *(f"requested_q{i}" for i in range(1, 7)),
        "requested_opening",
        *(f"decoded_q{i}" for i in range(1, 7)),
        "decoded_opening",
        *(f"drive_q{i}" for i in range(1, 9)),
        *(f"physical_q{i}" for i in range(1, 9)),
        *(f"gravity_nm{i}" for i in range(1, 7)),
        "estimated_motor_effort_nm",
        "blocked",
    )

    def __init__(self, env, station, digest):
        self.env = env
        self.station = station
        self.digest = digest
        self.bindings = []
        manager = env.robot_manager
        for robot, description, key, native in zip(
            env.spec.robots, env.embodiments, manager.robot_key, manager.robot_list, strict=True
        ):
            transaction = ArmTransaction(station, robot, description)
            names = (*robot.joints, *transaction.fingers.names)
            columns = [key.joint_names.index(name) for name in names]
            if len(columns) != len(set(columns)) or key.num_instances != 1:
                raise ValueError("Expected a single native YAM with eight distinct drive channels")
            self.bindings.append((robot, transaction, key, native, columns))
        self.names = {r.name for r, *_ in self.bindings}
        self.reset()

    def reset(self):
        for robot, session, *_ in self.bindings:
            session.reset(robot.initial_joint_rad, robot.initial_gripper[0])
        self.native_verified = False

    def submit(self, action, velocity=None):
        if velocity is not None or set(action) != self.names:
            raise ValueError(
                "The YAM policy route accepts only dual-arm position and opening targets"
            )
        requests = {}
        for name, value in action.items():
            goal = np.array(value, dtype=float, copy=True)
            if goal.shape != (7,) or not np.isfinite(goal).all() or not 0 <= goal[-1] <= 1:
                raise ValueError(f"Invalid canonical position or normalized opening for {name}")
            requests[name] = goal
        for robot, session, *_ in self.bindings:
            session.accept(requests[robot.name], self.env.elapsed_s)

    def advance(self, now):
        if not self.native_verified:
            self._verify_native()
        for robot, session, key, _, columns in self.bindings:
            if not session.clock.due(now):
                continue
            view = key.root_physx_view
            position = view.get_dof_positions()[0, columns].cpu().numpy()
            gravity = view.get_gravity_compensation_forces()[0, columns].cpu().numpy()
            drive = session.tick(now, position, gravity)
            sample = key.data.joint_pos_target
            key.set_joint_position_target(sample.new_tensor(drive[None]), joint_ids=columns)
            key.set_joint_velocity_target(
                sample.new_tensor(session.position_velocity[None]), joint_ids=columns
            )
            key.set_joint_effort_target(sample.new_zeros((1, 8)), joint_ids=columns)
            requested = self.env.commanded_joint_position[robot.name]
            requested[:, columns] = sample.new_tensor(
                np.r_[
                    session.goal[:6],
                    session.fingers.closed + session.goal[-1] * session.fingers.travel,
                ][None]
            )

    def _verify_native(self):
        for robot, session, key, _, cols in self.bindings:
            view = key.root_physx_view
            getter_pairs = (
                (view.get_drive_types, np.ones(8)),
                (view.get_dof_stiffnesses, session.kp),
                (view.get_dof_dampings, session.kd),
                (view.get_dof_max_forces, session.effort_limit),
            )
            for getter, expected in getter_pairs:
                actual = getter()[0, cols].cpu().numpy()
                if not np.allclose(actual, expected, rtol=2e-5, atol=1e-6):
                    raise ValueError(
                        f"{robot.name}: native {getter.__name__} differs from the station profile"
                    )
        self.native_verified = True

    def observe(self, protocol):
        state = {}
        name = self.env.robot_manager.process_name
        for _, session, key, native, columns in self.bindings:
            position = session.published_position
            if position is None:
                position = key.root_physx_view.get_dof_positions()[0, columns].cpu().numpy()
            if "joint_state" in protocol:
                state[name(native.arm_name)] = position[:6].tolist()
            if "gripper_state" in protocol:
                state[name(native.gripper_name)] = [session.fingers.opening(position[6:])]
        return state

    def save(self, output):
        path = output.with_name("policy-actuation.npz")
        payload = {"columns": np.asarray(self.trace_columns)}
        status = {}
        for robot, session, *_ in self.bindings:
            payload[robot.name] = np.asarray(session.trace).reshape(-1, len(self.trace_columns))
            status[robot.name] = {
                **session.clock.report(),
                "upstream_commands": session.accepted,
                "clipped_positions": session.clipped,
                "blocked_ticks": session.gripper.clogged_samples,
            }
        np.savez_compressed(path, **payload)
        return {
            "profile_sha256": self.digest,
            "profile": self.station.name,
            "native_verified": self.native_verified,
            "trace": path.name,
            "arms": status,
        }
