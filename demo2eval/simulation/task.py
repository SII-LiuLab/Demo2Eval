"""A real RoboDojo TaskEnv with explicit reset, action and predicate semantics."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from env.environment.task_env import TaskEnv
from env.observation_manager.obs_manager import ObsManager
from env.robot_manager.control_manager import MetaControl

from demo2eval.adapters.robots.description import describe
from demo2eval.adapters.robots.gripper import gripper_adapter
from demo2eval.simulation.gripper import SDKGripperController
from demo2eval.simulation.predicates import TaskEvaluator
from demo2eval.simulation.registration import scene


class RecordedJointTargets(MetaControl):
    """Native joint targets bypass the generic teleoperation gripper step limiter."""

    def get_action(self, robot_manager, env_idx):
        return {
            name: {"position": value["position"], "velocity": value.get("velocity", 0)}
            for name, value in self.control_info_dict.items()
        }


class Demo2EvalTask(TaskEnv):
    # reset() already restores and settles the owned layout before writing robot state.
    reset_prepares_layout = True

    def __init__(self, config, app, **kwargs):
        self.spec = scene()
        self.embodiments = tuple(describe(r) for r in self.spec.robots)
        self.gripper_adapters = tuple(gripper_adapter(d) for d in self.embodiments)
        self.gripper_limiters = tuple(
            SDKGripperController(r.gripper_limiter) if r.gripper_limiter else None
            for r in self.spec.robots
        )
        for controller, description in zip(self.gripper_limiters, self.embodiments, strict=True):
            if controller and any(f.curve for f in description.fingers):
                raise ValueError("motor effort limiter requires an affine finger transmission")
        self.evaluator = TaskEvaluator(self.spec)
        self.visual_context_attachment = None
        self._neural_background_binding = None
        self.elapsed_s = 0.0
        self.commanded_joint_position = {}
        self.policy_actuation_profile = None
        self.policy_actuation = None
        self.episode_active = False
        self.source_arm_targets_post_sdk = False
        self.source_gripper_targets_post_sdk = False
        super().__init__(config, app, **kwargs)
        from env.seed_manager.seed_manager import SeedManager

        self.seed_manager = SeedManager(config.eval_cfg)
        self.seed_manager.init_eval()
        for i in range(self.num_envs):
            self.scene_manager.layout_manager.set_saved_layout(
                i, self.seed_manager.get_seed_scene_info(0)
            )
        self.obs_manager = ObsManager(
            config.eval_cfg.observation,
            self.num_envs,
            self.dt,
            self.spec.task.name,
            {},
            self.env_seed_list,
        )
        self.reward_manager = PredicateReward(self)
        frequency = self.obs_manager.collect_freq
        if frequency <= 0:
            raise ValueError("the native evaluation adapter needs an explicit policy frequency")
        self.step_lim = int(np.ceil(self.spec.task.timeout_s * frequency))

    def drive_contract(self):
        names = {0: "none", 1: "force", 2: "acceleration"}
        report = {}
        for spec, key, native in zip(
            self.spec.robots,
            self.robot_manager.robot_key,
            self.robot_manager.robot_list,
            strict=True,
        ):
            actual = key.root_physx_view.get_drive_types()[0].cpu().numpy()
            requested = next(iter({group.drive_type for group in spec.actuators}))
            wanted = 1 if requested == "force" else 2
            arm_valid = bool(np.all(actual[native.arm_joint_indices] == wanted))
            finger = actual[native.gripper_joint_indices]
            # A mimic follower may have no independent drive.
            valid = arm_valid and bool(
                np.any(finger == wanted) and np.isin(finger, [0, wanted]).all()
            )
            groups = {}
            for group in spec.actuators:
                actuator = key.actuators[group.name]
                indices = actuator.joint_indices
                stiffness = key.root_physx_view.get_dof_stiffnesses()[0, indices].cpu().numpy()
                damping = key.root_physx_view.get_dof_dampings()[0, indices].cpu().numpy()
                velocity = key.root_physx_view.get_dof_max_velocities()[0, indices].cpu().numpy()
                friction = (
                    key.root_physx_view.get_dof_friction_properties()[0, indices].cpu().numpy()
                    if group.static_friction_effort is not None
                    or group.dynamic_friction_effort is not None
                    else None
                )
                matches = bool(
                    actuator.is_implicit_model
                    and np.allclose(actuator.stiffness.cpu().numpy(), group.stiffness)
                    and np.allclose(actuator.damping.cpu().numpy(), group.damping)
                    and np.allclose(actuator.effort_limit.cpu().numpy(), group.effort_limit)
                    and np.allclose(stiffness, group.stiffness)
                    and np.allclose(damping, group.damping)
                    and np.allclose(velocity, group.velocity_limit)
                    and (
                        group.static_friction_effort is None
                        or np.allclose(friction[:, 0], group.static_friction_effort)
                    )
                    and (
                        group.dynamic_friction_effort is None
                        or np.allclose(friction[:, 1], group.dynamic_friction_effort)
                    )
                )
                groups[group.name] = {
                    "model": type(actuator).__name__,
                    "stiffness": actuator.stiffness[0].cpu().tolist(),
                    "damping": actuator.damping[0].cpu().tolist(),
                    "effort_limit": actuator.effort_limit[0].cpu().tolist(),
                    "physx_stiffness": stiffness.tolist(),
                    "physx_damping": damping.tolist(),
                    "physx_velocity_limit": velocity.tolist(),
                    "physx_friction_efforts": friction.tolist() if friction is not None else None,
                    "valid": matches,
                }
                valid &= matches
            report[spec.name] = {
                "requested": requested,
                "loaded": {
                    name: names[int(value)]
                    for name, value in zip(key.joint_names, actual, strict=True)
                },
                "valid": valid,
                "groups": groups,
                "gravity_compensation_mode": spec.gravity_compensation_mode,
                "gravity_compensation_scale": list(spec.gravity_compensation_scale),
            }
        return report

    def _post_setup_scene(self, sim):
        import carb

        # IsaacLab disables reporting when creating the simulation context. Enable
        # it before our rigid bodies enter PhysX; enabling it only when reading
        # contacts can leave a valid-looking tensor full of zeros.
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        super()._post_setup_scene(sim)
        self.mechanism_readback = {}
        self._surface_velocity_declared = False
        from pxr import UsdLux

        light = UsdLux.DomeLight.Define(self.stage, "/World/Demo2EvalLight")
        light.CreateIntensityAttr(800)
        if self.spec.render and self.spec.render.environment_light:
            from pxr import Gf, Sdf

            settings = self.spec.render.environment_light
            if settings.texture:
                light.CreateTextureFileAttr(Sdf.AssetPath(str(settings.texture.resolve())))
                light.CreateTextureFormatAttr("latlong")
            light.CreateIntensityAttr(settings.intensity)
            light.AddRotateXYZOp().Set(Gf.Vec3f(*settings.rotation_xyz_deg))
        for index, settings in enumerate(self.spec.render.area_lights if self.spec.render else ()):
            from pxr import Gf

            panel = UsdLux.RectLight.Define(self.stage, f"/World/Demo2EvalAreaLight_{index}")
            panel.CreateIntensityAttr(settings.intensity)
            panel.CreateWidthAttr(settings.width_m)
            panel.CreateHeightAttr(settings.height_m)
            panel.AddTranslateOp().Set(Gf.Vec3d(*settings.pose.position_m))
            x, y, z, w = settings.pose.quaternion_xyzw
            panel.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        if self.spec.render and self.spec.render.neural_background:
            from demo2eval.simulation.visual_context import prepare_neural_background

            self._neural_background_binding = prepare_neural_background(self.stage, self.spec)
            self.visual_context_attachment = self._neural_background_binding.report

    def gen_instruction(self, env_idx):
        if self.spec.task.kind == "diagnostic":
            return ["Robot model admission only; no reconstructed task."]
        if self.spec.task.kind == "nest":
            return ["Stack the three bowls together and return both arms home."]
        if self.spec.task.kind == "extract":
            return ["Remove the objects from the container and release them on the support."]
        return [
            "Stack the objects."
            if self.spec.task.kind == "stack"
            else "Place the objects inside the container."
        ]

    def reset(self, seed=None, options=None):
        self.episode_active = False
        self.policy_actuation = None
        if self.sim is None:
            super().reset(seed=seed or [0] * self.num_envs, options=options)
        else:
            # A frozen layout reuses native actors; recreating them retains stale PhysX handles.
            self.sim.reset(options=options)
            self.scene_manager.post_init()
            self.robot_manager.reset()
            self.camera_manager.reset()
            self.capture_manager.reset()
        # RoboDojo's layout restoration settles objects through physics. It must
        # precede the measured robot state write, or unpowered arms drift during reset.
        self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
        self._write_initial_robot_state()
        from demo2eval.simulation.control import TargetDelay

        self.target_delays = {}
        for index, spec in enumerate(self.spec.robots):
            key = self.robot_manager.robot_key[index]
            for group in spec.actuators:
                indices, _ = key.find_joints(list(group.joints), preserve_order=True)
                initial = key.data.joint_pos[0, indices].cpu().numpy()
                self.target_delays[index, group.name] = TargetDelay(
                    group.command_delay_s, np.r_[initial, np.zeros_like(initial)]
                )
        self.last_applied_joint = {}
        self.sim.scene.write_data_to_sim()
        import omni.physx
        from isaacsim.core.simulation_manager import SimulationManager

        # Refresh kinematics and render state without taking another physics step.
        SimulationManager.get_physics_sim_view().update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(True, True)
        self.sim.sim.forward()
        self.evaluator.reset()
        self.elapsed_s = 0.0
        self.obs_manager.initialize(self)
        self.configure_intrinsics()
        self.configure_labels()
        self.sim.scene.update(self.dt)
        if self.spec.task.kind == "nest":
            self.home_tool_poses = self._tool_poses()
        if not all(value["valid"] for value in self.drive_contract().values()):
            raise RuntimeError("loaded actuator drive types contradict their declared gain units")
        if self.spec.render and self.spec.render.neural_background:
            from demo2eval.simulation.visual_context import (
                configure_neural_color_transport,
                supersede_static_context,
            )

            if self._neural_background_binding is None:
                raise RuntimeError(
                    "neural background was not prepared before physics initialization"
                )
            self.visual_context_attachment = supersede_static_context(
                self.stage,
                self.spec,
                self.scene_manager,
                self._neural_background_binding,
                num_envs=self.num_envs,
            )
            import carb

            if getattr(self.spec.render.neural_background, "backend", "native") == "native":
                self.visual_context_attachment["registered_compositing"] = (
                    configure_neural_color_transport(carb.settings.get_settings())
                )
        from demo2eval.simulation.motion import DrivenSurfaces

        self.external_motion = DrivenSurfaces(self)
        self.episode_active = True
        if self.spec.render:
            import carb

            from demo2eval.simulation.audit import render_guard
            from demo2eval.simulation.capture import (
                apply_path_limits,
                apply_tonemap_operator,
                render_settings,
            )

            apply_path_limits(carb.settings.get_settings(), self.spec.render)

            if self.spec.render.tonemap_operator is not None:
                # Stage/reset opinions must not replace the declared native profile.
                apply_tonemap_operator(
                    carb.settings.get_settings(), self.spec.render.tonemap_operator
                )

            with render_guard(self):
                for _ in range(self.spec.render.warmup_frames):
                    self.sim.render()
            actual = render_settings()
            for name in ("path_max_bounces", "path_transmission_bounces"):
                value = getattr(self.spec.render, name)
                if value is not None and (type(actual[name]) is not int or actual[name] != value):
                    raise RuntimeError(f"{name} readback differs from the requested profile")
            if actual["renderer"].lower() != self.spec.render.renderer.lower():
                raise RuntimeError("renderer readback differs from the requested profile")
            operator = self.spec.render.tonemap_operator
            if operator is not None and (
                type(actual["tonemap_operator"]) is not int
                or actual["tonemap_operator"] != operator
            ):
                raise RuntimeError("tonemap readback differs from the requested profile")
        return self.observation()

    def _write_initial_robot_state(self):
        for index, spec in enumerate(self.spec.robots):
            key = self.robot_manager.robot_key[index]
            native = self.robot_manager.robot_list[index]
            q = key.data.default_joint_pos.clone()
            q[:, native.arm_joint_indices] = torch.tensor(spec.initial_joint_rad, device=q.device)
            limits = key.data.joint_pos_limits[:, native.gripper_joint_indices]
            names = [key.joint_names[int(j)] for j in native.gripper_joint_indices]
            self.gripper_adapters[index].initialize(
                q, native.gripper_joint_indices, names, limits, spec.initial_gripper[0]
            )
            key.write_joint_state_to_sim(q, torch.zeros_like(q))
            key.set_joint_position_target(q)
            self.commanded_joint_position[spec.name] = q.clone()
            key.set_joint_velocity_target(torch.zeros_like(q))
            key.set_joint_effort_target(torch.zeros_like(q))
            if controller := self.gripper_limiters[index]:
                controller.reset(spec.initial_gripper[0])

    def _apply_gripper_limits(self):
        """SDK target update at the physics clock; only native feedback enters it."""
        from demo2eval.simulation.gripper import motor_feedback

        for index, controller in enumerate(self.gripper_limiters):
            if controller is None:
                continue
            spec, description = self.spec.robots[index], self.embodiments[index]
            key, native = self.robot_manager.robot_key[index], self.robot_manager.robot_list[index]
            ids = native.gripper_joint_indices
            names = [key.joint_names[int(j)] for j in ids]
            # One transfer for causal measured position/velocity and the last drive-effort estimate.
            feedback = (
                torch.stack(
                    (
                        key.data.joint_pos[0, ids],
                        key.data.joint_vel[0, ids],
                        key.data.applied_torque[0, ids],
                        self.commanded_joint_position[spec.name][0, ids],
                    )
                )
                .cpu()
                .numpy()
            )
            opening, speed, effort = motor_feedback(
                description, names, *feedback[:3], spec.gripper_limiter
            )
            requested = float(description.opening(names, feedback[3]))
            delivered = controller.step(self.elapsed_s, requested, opening, speed, effort)
            targets, _ = description.targets(delivered)
            key.set_joint_position_target(
                key.data.joint_pos_target.new_tensor([[targets[name] for name in names]]),
                joint_ids=ids,
            )

    def _apply_compensation(self):
        from demo2eval.simulation.control import gravity_drive_target

        for index, spec in enumerate(self.spec.robots):
            if spec.gravity_compensation:
                key = self.robot_manager.robot_key[index]
                native = self.robot_manager.robot_list[index]
                compensation = key.root_physx_view.get_gravity_compensation_forces()
                if spec.gravity_compensation_scale:
                    compensation = compensation.clone()
                    compensation[:, native.arm_joint_indices] *= compensation.new_tensor(
                        spec.gravity_compensation_scale
                    )
                if spec.gravity_compensation_mode == "drive_bias":
                    arm = native.arm_joint_indices
                    key.set_joint_position_target(
                        gravity_drive_target(
                            self.commanded_joint_position[spec.name][:, arm],
                            compensation[:, arm],
                            key.data.joint_stiffness[:, arm],
                        ),
                        joint_ids=arm,
                    )
                    key.set_joint_effort_target(
                        torch.zeros_like(compensation[:, arm]), joint_ids=arm
                    )
                    continue
                limit = torch.zeros_like(compensation)
                for group in spec.actuators:
                    indices, _ = key.find_joints(list(group.joints))
                    limit[:, indices] = group.effort_limit
                feedforward = torch.clamp(compensation, -limit, limit)
                drive = key.root_physx_view.get_dof_max_forces().clone()
                drive[:, native.arm_joint_indices] = (
                    limit[:, native.arm_joint_indices]
                    - feedforward[:, native.arm_joint_indices].abs()
                )
                # Bound the combined implicit drive and feedforward, not each term separately.
                key.root_physx_view.set_dof_max_forces(
                    drive, torch.arange(key.num_instances, dtype=torch.int32, device=key.device)
                )
                key.set_joint_effort_target(
                    feedforward[:, native.arm_joint_indices], joint_ids=native.arm_joint_indices
                )

    def sim_step(self, render=True):
        if not getattr(self, "_surface_velocity_declared", False) and any(
            i.motion and i.motion.driver == "surface_velocity" for i in self.spec.instances
        ):
            from demo2eval.simulation.motion import declare_surface_velocities

            declare_surface_velocities(self)
            self._surface_velocity_declared = True
        if self.spec.joints and not self.mechanism_readback:
            from demo2eval.simulation.mechanisms import create_mechanisms

            # Geometry actors are spawned during reload_scene, after _post_setup_scene.
            # Bind constraints before the first environment settling/episode step.
            self.mechanism_readback = create_mechanisms(self)
        if self.episode_active:
            self.external_motion.step(self.elapsed_s + self.dt)
            if self.policy_actuation is not None:
                self.policy_actuation.advance(self.elapsed_s)
            else:
                self._apply_gripper_limits()
                self._apply_compensation()
        super().sim_step(render=render)
        from demo2eval.simulation.progress import advance

        advance("physics_step")
        if self.episode_active:
            self.elapsed_s += self.dt

    def run_reward(self):
        self.reward_manager.latest = self.evaluate()

    def initial_stability_check(self):
        # This scene declares its own metric supports in place of the default fixtures.
        states = self.bodies()
        self.initial_stability_diagnostics = {
            n: {
                "position_m": states[n].position.tolist(),
                "linear_speed_m_s": float(np.linalg.norm(states[n].linear_velocity)),
                "angular_speed_rad_s": float(np.linalg.norm(states[n].angular_velocity)),
            }
            for n in self.spec.task.objects
        }
        valid = all(
            np.isfinite(
                np.r_[states[n].position, states[n].linear_velocity, states[n].angular_velocity]
            ).all()
            and np.linalg.norm(states[n].linear_velocity) <= self.spec.task.velocity_limit_m_s
            and np.linalg.norm(states[n].angular_velocity) <= self.spec.task.angular_limit_rad_s
            for n in self.spec.task.objects
        )
        return bool(valid), [] if valid else list(range(self.num_envs))

    def configure_intrinsics(self):
        for env_id in range(self.num_envs):
            for i, spec in enumerate(self.spec.sensors):
                camera = self.camera_manager.cameras[env_id][i]
                fx, fy, cx, cy = spec.intrinsics
                camera.set_opencv_pinhole_properties(
                    cx, cy, fx, fy, pinhole=list(spec.distortion) if spec.distortion else [0] * 12
                )

    def configure_labels(self):
        from isaacsim.core.utils.semantics import add_labels, remove_labels

        categories = {a.name: a.class_label for a in self.spec.assets}
        instance_assets = {i.name: categories[i.asset] for i in self.spec.instances}
        objects = list(self.scene_manager._rigid_and_dynamic_objects[0].values())
        objects += list(self.scene_manager._geometry_objects[0].values())
        for obj in objects:
            prim = self.stage.GetPrimAtPath(obj._prim_path)
            remove_labels(prim, include_descendants=True)
            identity = obj.instance_config["label"]
            add_labels(prim, [instance_assets[identity]])
            add_labels(prim, [identity], instance_name="demo2eval_instance")
        for key in self.robot_manager.robot_key:
            from demo2eval.simulation.links import body_paths

            for path in body_paths(key).values():
                prim = self.stage.GetPrimAtPath(path)
                remove_labels(prim, include_descendants=True)
                add_labels(prim, ["robot"])
        self.configure_robot_materials()

    def configure_robot_materials(self):
        import xml.etree.ElementTree as ET
        from pathlib import Path

        from pxr import Gf, Sdf, UsdShade

        finish = self.spec.render.robot_appearance if self.spec.render else None
        for key in self.robot_manager.robot_key:
            model_path = Path(key.cfg.spawn.usd_path).with_suffix(".urdf")
            if not model_path.is_file():
                raise ValueError("robot visual adapter needs the declared URDF material source")
            model = ET.parse(model_path).getroot()
            styles = {link.attrib["name"]: link.findall("visual") for link in model.findall("link")}
            from demo2eval.simulation.links import body_paths

            for name, path in body_paths(key).items():
                # The importer instances visual subtrees; material edits must target editable prims.
                visuals = self.stage.GetPrimAtPath(f"{path}/visuals")
                if visuals and visuals.IsInstance():
                    visuals.SetInstanceable(False)
                for visual in styles.get(name, []):
                    style = visual.find("material/color")
                    if style is None:
                        continue
                    visual_name = visual.get("name")
                    if visual_name is None:
                        mesh = visual.find("geometry/mesh")
                        if mesh is None:
                            raise ValueError(
                                "unnamed non-mesh robot visual needs an explicit adapter"
                            )
                        visual_name = Path(mesh.attrib["filename"]).stem
                    target = self.stage.GetPrimAtPath(f"{path}/visuals/{visual_name}")
                    if not target:
                        raise ValueError(
                            "imported visual identity differs from its material source"
                        )
                    rgb = [float(x) for x in style.attrib["rgba"].split()[:3]]
                    roughness = 0.55
                    if finish:
                        dark = max(rgb) <= finish.dark_max_source
                        rgb = (
                            finish.dark_linear_rgb
                            if dark
                            else [value * finish.light_albedo_scale for value in rgb]
                        )
                        roughness = finish.dark_roughness if dark else finish.light_roughness
                    material_path = f"{path}/Demo2EvalMaterials/{visual_name}"
                    material = UsdShade.Material.Define(self.stage, material_path)
                    shader = UsdShade.Shader.Define(self.stage, f"{material_path}/Surface")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                        Gf.Vec3f(*rgb)
                    )
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
                    material.CreateSurfaceOutput().ConnectToSource(
                        shader.ConnectableAPI(), "surface"
                    )
                    UsdShade.MaterialBindingAPI.Apply(target).Bind(
                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )

    @contextmanager
    def policy_capture_guard(self):
        from demo2eval.simulation.audit import render_guard

        with render_guard(self):
            if self.spec.render:
                for _ in range(self.spec.render.passes_per_frame - 1):
                    self.sim.render()
            yield

    def policy_observations(self, observations):
        from demo2eval.simulation.observations import camera_records, policy_records

        result = []
        for data in policy_records(observations, self.spec.task.observation):
            if "vision" in data:
                data["vision"] = camera_records(
                    data["vision"],
                    self.camera_manager.camera_names[data["env_idx"]],
                    self.spec.sensors,
                )
                for camera_index, sensor in enumerate(self.spec.sensors):
                    camera = self.camera_manager.cameras[data["env_idx"]][camera_index]
                    cx, cy, fx, fy = camera.get_opencv_pinhole_properties()[:4]
                    record = data["vision"][sensor.name]
                    record["timestamp_s"] = float(self.elapsed_s)
                    record["intrinsic_matrix"] = np.array(
                        [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64
                    )
                    record["camera_to_world_m_xyzw"] = self.capture_manager.pose(
                        camera_index, data["env_idx"]
                    )
            if "state" in data:
                data["state"] = self.policy_state(data["env_idx"])
            result.append(data)
        return result

    def policy_state(self, env_id: int):
        """Measured source-contract state, without camera rendering."""
        if self.policy_actuation is not None:
            return self.policy_actuation.observe(self.spec.task.observation)
        protocol = set(self.spec.task.observation)
        state = {}
        for index, (key, native) in enumerate(
            zip(self.robot_manager.robot_key, self.robot_manager.robot_list, strict=True)
        ):
            arm = self.robot_manager.process_name(native.arm_name)
            if "joint_state" in protocol:
                state[arm] = self.robot_manager.get_joint(native, env_idx_list=[env_id])[env_id]
            if "gripper_state" in protocol:
                indices = native.gripper_joint_indices
                positions = key.root_physx_view.get_dof_positions()[env_id, indices].cpu().numpy()
                limits = key.root_physx_view.get_dof_limits()[env_id, indices].cpu().numpy()
                names = [key.joint_names[int(j)] for j in indices]
                opening = self.gripper_adapters[index].measured(names, positions, limits)
                # Report measured opening; native bookkeeping stores previous targets.
                state[self.robot_manager.process_name(native.gripper_name)] = [float(opening)]
        return state

    def after_eval_reset(self):
        self.episode_active = False
        self._write_initial_robot_state()
        self.sim.scene.write_data_to_sim()
        import omni.physx
        from isaacsim.core.simulation_manager import SimulationManager

        SimulationManager.get_physics_sim_view().update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(True, True)
        self.sim.sim.forward()
        self.sim.scene.update(self.dt)
        self.evaluator.reset()
        self.elapsed_s = 0.0
        self.episode_active = True
        if self.policy_actuation_profile is not None:
            from demo2eval.simulation.yam_actuation import NativeActuation

            self.policy_actuation = NativeActuation(self, *self.policy_actuation_profile)

    def observation(self):
        with self.policy_capture_guard():
            self.obs_manager.render_for_capture()
            observations = self.obs_manager.get_obs()
        return self.policy_observations(observations)

    def step(self, meta_control_list):
        """Retain raw targets after either native Dojo or external control submits them."""
        TaskEnv.step(self, meta_control_list=meta_control_list)
        for spec, key in zip(self.spec.robots, self.robot_manager.robot_key, strict=True):
            if spec.gravity_compensation_mode == "drive_bias" or spec.gripper_limiter:
                self.commanded_joint_position[spec.name] = key.data.joint_pos_target.clone()

    def apply_targets(
        self,
        action: dict[str, np.ndarray],
        velocity: dict[str, np.ndarray] | None = None,
    ):
        """Apply declared targets; physics and task checks have independent clocks."""
        if self.policy_actuation is not None:
            self.policy_actuation.submit(action, velocity)
            return
        control = {}
        for index, spec in enumerate(self.spec.robots):
            key = self.robot_manager.robot_key[index]
            native = self.robot_manager.robot_list[index]
            vector = np.asarray(action[spec.name], float)
            if (
                vector.shape != (len(spec.joints) + len(spec.gripper_channels),)
                or not np.isfinite(vector).all()
            ):
                raise ValueError("external action contradicts robot channels")
            g = float(vector[-1])
            desired = dict(zip(spec.joints, vector[: len(spec.joints)], strict=True))
            speed = (
                np.zeros_like(vector)
                if velocity is None
                else np.asarray(velocity[spec.name], float)
            )
            if speed.shape != vector.shape or not np.isfinite(speed).all():
                raise ValueError("target velocities contradict the declared robot channels")
            desired_velocity = dict(zip(spec.joints, speed[: len(spec.joints)], strict=True))
            finger_names = [key.joint_names[int(i)] for i in native.gripper_joint_indices]
            finger_targets, finger_velocity = self.embodiments[index].targets(g, float(speed[-1]))
            if set(finger_names) != set(finger_targets):
                raise ValueError("native finger channels differ from the declared transmission")
            desired.update(finger_targets)
            desired_velocity.update(finger_velocity)
            applied = dict(desired)
            applied_velocity = dict(desired_velocity)
            for group in spec.actuators:
                is_arm = set(group.joints) <= set(spec.joints)
                if (
                    is_arm
                    and self.source_arm_targets_post_sdk
                    or not is_arm
                    and self.source_gripper_targets_post_sdk
                ):
                    continue
                targets = np.r_[
                    [desired[name] for name in group.joints],
                    [desired_velocity[name] for name in group.joints],
                ]
                delayed = self.target_delays[index, group.name].push(self.elapsed_s, targets)
                applied.update(zip(group.joints, delayed[: len(group.joints)], strict=True))
                applied_velocity.update(
                    zip(group.joints, delayed[len(group.joints) :], strict=True)
                )
            self.last_applied_joint[spec.name] = np.asarray([applied[n] for n in spec.joints])
            control[self.robot_manager.process_name(native.arm_name)] = {
                "position": self.last_applied_joint[spec.name],
                "velocity": np.asarray([applied_velocity[n] for n in spec.joints]),
            }
            control[self.robot_manager.process_name(native.gripper_name)] = {
                "position": [applied[n] for n in finger_names]
            }
            key.set_joint_velocity_target(
                torch.tensor(
                    [[applied_velocity[n] for n in finger_names]],
                    dtype=key.data.joint_vel_target.dtype,
                    device=key.device,
                ),
                joint_ids=native.gripper_joint_indices,
            )
        Demo2EvalTask.step(self, meta_control_list=[RecordedJointTargets(control)])

    def advance(
        self,
        action: dict[str, np.ndarray],
        render: bool = False,
        velocity: dict[str, np.ndarray] | None = None,
    ):
        self.apply_targets(action, velocity)
        self.sim_step(render=render)
        return self.evaluate()

    def bodies(self, names: tuple[str, ...] | None = None):
        from demo2eval.simulation.state import read_bodies

        return read_bodies(self.scene_manager, names)

    def evaluate(self):
        opening = []
        for index, native in enumerate(self.robot_manager.robot_list):
            position = self.robot_manager.get_end_effector_real_val(native)[0]
            key = self.robot_manager.robot_key[index]
            names = [key.joint_names[int(j)] for j in native.gripper_joint_indices]
            opening.append(self.gripper_adapters[index].predicate(names, np.asarray(position)))
        names = self.spec.task.objects + (
            (self.spec.task.container,) if self.spec.task.container else ()
        )
        press_children = tuple(
            j.child for j in self.spec.joints if j.name in self.spec.task.press_joints
        )
        names += press_children
        home = None
        if self.spec.task.kind == "nest":
            from scipy.spatial.transform import Rotation

            current = self._tool_poses()
            home = all(
                np.max(np.abs(before[:3] - after[:3])) <= 0.15
                and (
                    Rotation.from_quat(before[3:]).inv() * Rotation.from_quat(after[3:])
                ).magnitude()
                <= np.deg2rad(20)
                for before, after in zip(self.home_tool_poses, current, strict=True)
            )
        dynamic = {}
        released = min(opening) >= 0.8
        if self.spec.task.kind in {"pickup", "press"}:
            from demo2eval.simulation.contacts import ContactRecorder

            if not hasattr(self, "task_contacts"):
                self.task_contacts = ContactRecorder(self, self.spec.task.objects + press_children)
            contacts = self.task_contacts.read(self.spec.physics_dt_s)
            active = self.spec.task.active_robot
            columns = [
                i
                for i, name in enumerate(self.task_contacts.filters)
                if name.startswith(active + "/")
            ]
            index = next(i for i, robot in enumerate(self.spec.robots) if robot.name == active)
            tool_pose = self._tool_poses()[index]
            dynamic = {
                "robot_contact_n": float(np.linalg.norm(contacts[0, columns, :3], axis=1).sum()),
                "tool_position": tool_pose[:3],
                "tool_quaternion_xyzw": tool_pose[3:7],
            }
            if self.spec.task.press_joints:
                from demo2eval.simulation.mechanisms import press_measurements

                forces = np.linalg.norm(contacts[:, columns, :3], axis=-1).sum(-1)
                dynamic["button_measurements"] = press_measurements(
                    self.spec, self.bodies(names), forces, self.task_contacts.names
                )
            released = opening[index] >= 0.8
        return self.evaluator.step(
            self.elapsed_s, self.bodies(names), released, robot_home=home, **dynamic
        )

    def _tool_poses(self):
        from scipy.spatial.transform import Rotation

        result = []
        for key, description in zip(self.robot_manager.robot_key, self.embodiments, strict=True):
            index = key.body_names.index(description.tool_link)
            p = key.data.body_pos_w[0, index].cpu().numpy().copy()
            q = key.data.body_quat_w[0, index].cpu().numpy()[[1, 2, 3, 0]]
            p += Rotation.from_quat(q).apply(description.tool_offset_m)
            result.append(np.r_[p, q])
        return result


class PredicateReward:
    """Native EvalEnv reward contract backed by the frozen geometry predicates."""

    def __init__(self, environment):
        self.environment = environment
        self.reset()

    def initialize(self, *args):
        self.reset()

    def init_state(self):
        self.reset()

    def reset(self):
        self.latest = {"success": False}

    def step(self, env_idx_list=None):
        self.latest = self.environment.evaluate()

    def get_reward(self, final_check=False):
        outcome = self.environment.evaluate()
        return np.full(self.environment.num_envs, 1.0 if outcome["success"] else 0.0)
