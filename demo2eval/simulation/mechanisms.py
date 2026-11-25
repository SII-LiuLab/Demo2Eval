"""Declare intrinsic spring joints before simulation and attest their native bindings."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def create_mechanisms(environment):
    from pxr import Gf, Sdf, UsdPhysics

    if environment.spec.joints and environment.num_envs != 1:
        raise ValueError("intrinsic mechanism adapter currently owns one environment")
    objects = [
        *environment.scene_manager._rigid_and_dynamic_objects[0].values(),
        *environment.scene_manager._geometry_objects[0].values(),
    ]
    paths = {o.instance_config["label"]: o._prim_path for o in objects}
    readback = {}
    for spec in environment.spec.joints:
        path = "/World/Demo2EvalIntrinsicJoints/" + spec.name
        joint = (
            UsdPhysics.FixedJoint.Define(environment.stage, path)
            if spec.locked
            else UsdPhysics.PrismaticJoint.Define(environment.stage, path)
        )
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[spec.parent])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[spec.child])])
        if not spec.locked:
            joint.CreateAxisAttr(spec.axis)
        joint.CreateLocalPos0Attr(Gf.Vec3f(*spec.parent_frame.position_m))
        x, y, z, w = spec.parent_frame.quaternion_xyzw
        joint.CreateLocalRot0Attr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1, Gf.Vec3f(0, 0, 0)))
        if not spec.locked:
            joint.CreateLowerLimitAttr(spec.limits_m[0])
            joint.CreateUpperLimitAttr(spec.limits_m[1])
        joint.CreateCollisionEnabledAttr(False)
        if not spec.locked:
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateTypeAttr("force")
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateStiffnessAttr(spec.stiffness)
            drive.CreateDampingAttr(spec.damping)
            drive.CreateMaxForceAttr(spec.max_force_n)
        actual = (
            str(joint.GetBody0Rel().GetTargets()[0]),
            str(joint.GetBody1Rel().GetTargets()[0]),
        )
        valid = actual == (paths[spec.parent], paths[spec.child]) and (
            spec.locked
            or np.allclose(
                [
                    joint.GetLowerLimitAttr().Get(),
                    joint.GetUpperLimitAttr().Get(),
                    drive.GetStiffnessAttr().Get(),
                    drive.GetDampingAttr().Get(),
                    drive.GetMaxForceAttr().Get(),
                ],
                [*spec.limits_m, spec.stiffness, spec.damping, spec.max_force_n],
                rtol=1e-6,
                atol=1e-10,
            )
        )
        if not valid:
            raise RuntimeError("intrinsic joint readback differs: " + spec.name)
        readback[path] = {
            "valid": bool(valid),
            "bodies": actual,
            "spec": spec.model_dump(mode="json"),
        }
    return readback


def press_measurements(scene, bodies, contact_forces, contact_names):
    """Measure compression and contact at declared buttons; no writes or artificial state."""
    result = []
    target = np.asarray(scene.task.target_point_m)
    for spec in scene.joints:
        if spec.name not in scene.task.press_joints:
            continue
        parent, child = bodies[spec.parent], bodies[spec.child]
        local = (
            Rotation.from_quat(parent.quaternion_xyzw).inv().apply(child.position - parent.position)
        )
        joint_rotation = Rotation.from_quat(spec.parent_frame.quaternion_xyzw)
        displacement = joint_rotation.inv().apply(local - spec.parent_frame.position_m)
        axis = "XYZ".index(spec.axis)
        off_axis = np.delete(displacement, axis)
        if (
            np.linalg.norm(off_axis) > 0.0005
            or displacement[axis] < spec.limits_m[0] - 0.0005
            or displacement[axis] > spec.limits_m[1] + 0.0005
        ):
            raise RuntimeError("native slide escaped its declared mechanical constraint")
        travel = max(0.0, -float(displacement[axis]))
        force = contact_forces[contact_names.index(spec.child)]
        result.append(
            {
                "joint": spec.name,
                "travel_m": travel,
                "robot_contact_n": float(force),
                "target_distance_m": float(
                    np.linalg.norm(np.asarray(spec.parent_frame.position_m) - target)
                ),
            }
        )
    return result
