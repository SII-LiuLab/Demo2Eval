"""Explicit external surface drives; manipulated objects remain contact-driven."""

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Pose


def driven_pose(instance, timestamp: float) -> Pose:
    motion = instance.motion
    if motion is None or not np.isfinite(timestamp) or timestamp < 0:
        raise ValueError("external drive needs a declared surface and finite physical time")
    elapsed = max(0.0, min(timestamp, motion.end_s or timestamp) - motion.start_s)
    position = np.asarray(instance.pose.position_m)
    rotation = Rotation.from_quat(instance.pose.quaternion_xyzw)
    if motion.driver == "linear_velocity":
        position = position + elapsed * np.asarray(motion.velocity)
    elif motion.driver == "angular_velocity":
        rotation = Rotation.from_rotvec(elapsed * np.asarray(motion.velocity)) * rotation
    return Pose(position_m=tuple(position), quaternion_xyzw=tuple(rotation.as_quat()))


class DrivenSurfaces:
    def __init__(self, environment):
        self.drivers = []
        self.readback = {}
        self.surface_apis = {}
        selected = [i for i in environment.spec.instances if i.motion]
        if not selected:
            return
        if environment.num_envs != 1:
            raise ValueError("external-motion adapter currently owns one metric environment")
        import omni.physics.tensors as tensors
        from pxr import Gf, PhysxSchema, UsdPhysics

        self.simulation = tensors.create_simulation_view("numpy")
        self.simulation.set_subspace_roots("/")
        objects = {
            o.instance_config["label"]: o
            for o in environment.scene_manager._rigid_and_dynamic_objects[0].values()
        }
        for instance in selected:
            obj = objects[instance.name]
            prim = environment.stage.GetPrimAtPath(obj._prim_path)
            enabled = UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True
            if not enabled:
                raise ValueError("native external surface is not kinematic: " + instance.name)
            if instance.motion.driver == "surface_velocity":
                api = PhysxSchema.PhysxSurfaceVelocityAPI(prim)
                if not api:
                    raise ValueError("conveyor velocity was not declared before physics startup")
                api.GetSurfaceVelocityLocalSpaceAttr().Set(False)
                api.GetSurfaceVelocityAttr().Set(Gf.Vec3f(0, 0, 0))
                self.surface_apis[instance.name] = api
            view = self.simulation.create_rigid_body_view(obj._prim_path)
            if view.count != 1:
                raise ValueError("external driver must bind exactly one declared surface")
            self.drivers.append((instance, view))
            self.readback[instance.name] = {
                "kinematic": enabled,
                "motion": instance.motion.model_dump(mode="json"),
                "path": obj._prim_path,
                "interface": "PhysX contact surface velocity; stationary actor"
                if instance.motion.driver == "surface_velocity"
                else "PhysX kinematic target; no pose teleport",
            }

    def step(self, next_time_s):
        for instance, view in self.drivers:
            if instance.name in self.surface_apis:
                from pxr import Gf

                motion = instance.motion
                active = next_time_s >= motion.start_s and (
                    motion.end_s is None or next_time_s <= motion.end_s
                )
                api = self.surface_apis[instance.name]
                api.GetSurfaceVelocityEnabledAttr().Set(active)
                velocity = motion.velocity if active else (0, 0, 0)
                api.GetSurfaceVelocityAttr().Set(Gf.Vec3f(*velocity))
            pose = driven_pose(instance, next_time_s)
            target = np.asarray([[*pose.position_m, *pose.quaternion_xyzw]], dtype=np.float32)
            view.set_kinematic_targets(target, np.array([0], dtype=np.uint32))


def declare_surface_velocities(environment):
    """Declare conveyor contact behavior before actors enter their first settling step."""
    from pxr import Gf, PhysxSchema

    objects = environment.scene_manager._rigid_and_dynamic_objects[0].values()
    paths = {o.instance_config["label"]: o._prim_path for o in objects}
    for instance in environment.spec.instances:
        if instance.motion and instance.motion.driver == "surface_velocity":
            api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(
                environment.stage.GetPrimAtPath(paths[instance.name])
            )
            api.CreateSurfaceVelocityEnabledAttr(False)
            api.CreateSurfaceVelocityLocalSpaceAttr(False)
            api.CreateSurfaceVelocityAttr(Gf.Vec3f(0, 0, 0))
