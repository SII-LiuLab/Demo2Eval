from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.simulation.links import body_paths
from demo2eval.simulation.predicates import BodyState


def read_bodies(manager, names: tuple[str, ...] | None = None) -> dict[str, BodyState]:
    objects = [
        *manager._rigid_and_dynamic_objects[0].values(),
        *manager._geometry_objects[0].values(),
    ]
    inventory = {obj.instance_config["label"]: obj for obj in objects}
    if len(inventory) != len(objects):
        raise ValueError("native body labels are not unique")
    selected = tuple(inventory) if names is None else names
    if len(set(selected)) != len(selected) or not set(selected) <= set(inventory):
        raise ValueError("live state selection has duplicate or unknown body identities")
    result = {}
    for name in selected:
        obj = inventory[name]
        position, orientation = obj.get_world_pose()
        linear = (
            np.asarray(obj.get_linear_velocity())
            if hasattr(obj, "get_linear_velocity")
            else np.zeros(3)
        )
        angular = (
            np.asarray(obj.get_angular_velocity())
            if hasattr(obj, "get_angular_velocity")
            else np.zeros(3)
        )
        result[name] = BodyState(
            np.asarray(position), np.asarray(orientation)[[1, 2, 3, 0]], linear, angular
        )
    return result


def _usd_mount_pose(stage, path: str):
    """Read a non-articulation frame after the reset has synchronized the stage."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not UsdGeom.Xformable(prim):
        raise ValueError(f"mounted camera frame is unavailable at reset: {path}")
    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    position = np.asarray(world.ExtractTranslation()) * UsdGeom.GetStageMetersPerUnit(stage)
    quat = world.RemoveScaleShear().ExtractRotationQuat()
    return position, Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])


def initial_errors(environment):
    """Check initial state and optical transforms against the declared reset contract."""
    joint, finger, camera_position, camera_rotation = [], [], [], []
    parents = {}
    mounts = environment.camera_mount_paths
    for index, robot in enumerate(environment.spec.robots):
        key = environment.robot_manager.robot_key[index]
        native = environment.robot_manager.robot_list[index]
        values = key.data.joint_pos[0].cpu().numpy()
        joint.extend(
            abs(values[key.joint_names.index(name)] - q)
            for name, q in zip(robot.joints, robot.initial_joint_rad, strict=True)
        )
        expected, _ = environment.embodiments[index].targets(robot.initial_gripper[0])
        finger.extend(
            abs(values[int(i)] - expected[key.joint_names[int(i)]])
            for i in native.gripper_joint_indices
        )
        if not mounts:
            continue
        paths = body_paths(key)
        for i, name in enumerate(key.body_names):
            if paths[name] not in mounts.values():
                continue
            p = key.data.body_pos_w[0, i].cpu().numpy()
            q = key.data.body_quat_w[0, i].cpu().numpy()
            parents[paths[name]] = (p, Rotation.from_quat(q[[1, 2, 3, 0]]))
    for index, sensor in enumerate(environment.spec.sensors):
        p = np.asarray(sensor.pose.position_m)
        rotation = Rotation.from_quat(sensor.pose.quaternion_xyzw)
        if sensor.motion == "mounted":
            camera_name = environment.camera_manager.camera_names[0][index]
            path = mounts[camera_name]
            if path not in parents:
                parents[path] = _usd_mount_pose(environment.stage, path)
            parent_p, parent_rotation = parents[path]
            p = parent_p + parent_rotation.apply(p)
            rotation = parent_rotation * rotation
        actual_p, actual_q = environment.camera_manager.cameras[0][index].get_world_pose(
            camera_axes="ros"
        )
        actual_p, actual_q = [
            np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
            for value in (actual_p, actual_q)
        ]
        camera_position.append(float(np.linalg.norm(p - actual_p)))
        camera_rotation.append(
            float((rotation.inv() * Rotation.from_quat(actual_q[[1, 2, 3, 0]])).magnitude())
        )
    return {
        "reset_joint_max_rad": float(max(joint)),
        "reset_gripper_max_si": float(max(finger)),
        **(
            {"reset_gripper_max_m": float(max(finger))}
            if all(f.unit == "m" for d in environment.embodiments for f in d.fingers)
            else {}
        ),
        "camera_position_max_m": max(camera_position) if camera_position else None,
        "camera_rotation_max_rad": max(camera_rotation) if camera_rotation else None,
    }
