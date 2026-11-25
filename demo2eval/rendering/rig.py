"""Camera poses from native capture readbacks or explicitly validated state-trace FK."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.adapters.robots.model import RobotKinematics
from demo2eval.domain.contracts import Pose, SceneSpec
from demo2eval.reconstruction.handeye import matrix


class NativeTraceRig:
    def __init__(
        self, scene: SceneSpec, trace: Path, models: dict[str, RobotKinematics], *, allow_fk=False
    ):
        self.scene, self.models = scene, models
        with np.load(trace, allow_pickle=False) as data:
            self.times, self.joints = data["time_s"], data["joint_rad"]
            self.channels = list(map(str, data["joint_channels"]))
            self.captures = {s.name: data[f"capture_{s.name}_s"] for s in scene.sensors}
            self.indices = {
                s.name: data[f"capture_{s.name}_indices"]
                for s in scene.sensors
                if f"capture_{s.name}_indices" in data
            }
            self.poses = {
                s.name: data[f"capture_pose_{s.name}_m_xyzw"]
                for s in scene.sensors
                if f"capture_pose_{s.name}_m_xyzw" in data
            }
            if self.poses and (
                str(data["capture_pose_frame"]) != scene.world_frame
                or str(data["capture_pose_axes"]) != "opencv_right_down_forward"
            ):
                raise ValueError("native capture pose frame or axes differ from the scene")
        if (
            self.times.ndim != 1
            or not len(self.times)
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) <= 0)
            or len(self.channels) != len(set(self.channels))
            or self.joints.shape != (len(self.times), len(self.channels))
            or not np.isfinite(self.joints).all()
        ):
            raise ValueError("native state trace has invalid clocks or named joint channels")
        self.source = {}
        for sensor in scene.sensors:
            stamps = self.captures[sensor.name]
            if stamps.ndim != 1 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) < 0):
                raise ValueError("native capture timestamps must be finite and ordered")
            repeated = np.flatnonzero(np.diff(stamps) == 0)
            indices = self.indices.get(sensor.name)
            if indices is not None and (
                indices.shape != stamps.shape
                or not np.issubdtype(indices.dtype, np.integer)
                or np.any(np.diff(indices) <= 0)
            ):
                raise ValueError("native capture frame identities must be unique and ordered")
            if len(repeated) and indices is None:
                raise ValueError("repeated capture times need distinct recorded frame identities")
            if sensor.name in self.poses:
                pose = self.poses[sensor.name]
                if (
                    pose.shape != (len(stamps), 7)
                    or not np.isfinite(pose).all()
                    or not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, atol=1e-5)
                ):
                    raise ValueError("native capture readback has invalid pose identities")
                if len(repeated):
                    positions_match = np.allclose(
                        pose[repeated, :3], pose[repeated + 1, :3], atol=1e-8, rtol=0
                    )
                    rotations = Rotation.from_quat(pose[:, 3:]).as_matrix()
                    rotations_match = np.allclose(
                        rotations[repeated], rotations[repeated + 1], atol=1e-7, rtol=0
                    )
                    if not positions_match or not rotations_match:
                        raise ValueError(
                            "same-time capture poses conflict; rendering advanced state"
                        )
                self.source[sensor.name] = "native_sdk"
            elif sensor.motion == "fixed":
                self.source[sensor.name] = "fixed_scene_calibration"
            else:
                if not allow_fk:
                    raise ValueError(
                        "native camera readback missing; explicit FK reconstruction needed"
                    )
                robot_name, link = sensor.mount.split("/", 1)
                robot = next(r for r in scene.robots if r.name == robot_name)
                model = models[robot_name]
                q = robot.initial_joint_rad
                closed, _ = model.fk(model.state_map(robot.joints, q, 0))
                opened, _ = model.fk(model.state_map(robot.joints, q, 1))
                if link not in closed or not np.allclose(
                    closed[link], opened[link], atol=1e-10, rtol=0
                ):
                    raise ValueError(
                        "camera mount needs explicitly named native finger-state channels"
                    )
                if not all(f"{robot.name}/{j}" in self.channels for j in robot.joints):
                    raise ValueError("native trace lacks a camera robot joint channel")
                self.source[sensor.name] = "reconstructed_native_joint_state"

    def camera(self, name: str, capture_index: int) -> Pose:
        sensor = next((s for s in self.scene.sensors if s.name == name), None)
        if (
            sensor is None
            or isinstance(capture_index, bool)
            or not isinstance(capture_index, (int, np.integer))
            or not 0 <= capture_index < len(self.captures[name])
        ):
            raise ValueError("camera capture identity is outside the native trace")
        if name in self.poses:
            value = self.poses[name][capture_index]
            return Pose(position_m=tuple(value[:3]), quaternion_xyzw=tuple(value[3:]))
        if sensor.motion == "fixed":
            return sensor.pose
        stamp = self.captures[name][capture_index]
        row = int(np.argmin(abs(self.times - stamp)))
        initial_reset = abs(stamp) <= 1e-10 and self.times[0] <= self.scene.physics_dt_s + 1e-8
        if abs(self.times[row] - stamp) > 1e-8 and not initial_reset:
            raise ValueError("native capture time is not represented by a recorded physical state")
        robot_name, link = sensor.mount.split("/", 1)
        robot = next(r for r in self.scene.robots if r.name == robot_name)
        model = self.models[robot_name]
        # Replay captures may include t=0 before the first post-step state. This is the
        # declared legal reset, never a backwards interpolation from a later sample.
        q = (
            np.asarray(robot.initial_joint_rad)
            if initial_reset
            else self.joints[row, [self.channels.index(f"{robot_name}/{j}") for j in robot.joints]]
        )
        poses, _ = model.fk(model.state_map(robot.joints, q, 0))
        world = matrix(robot.pose) @ poses[link] @ matrix(sensor.pose)
        return Pose(
            position_m=tuple(world[:3, 3]),
            quaternion_xyzw=tuple(Rotation.from_matrix(world[:3, :3]).as_quat()),
        )
