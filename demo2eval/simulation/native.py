"""Exercise the inspected native task loader and environment implementation."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from demo2eval.domain.contracts import SceneSpec, read_contract, write_contract
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.assets import write_all
from demo2eval.simulation.registration import register
from demo2eval.simulation.state import initial_errors


def _close_resources(closers, primary_error):
    """Keep the real job failure when an invalidated SDK also fails to close."""
    cleanup_error = None
    for close in closers:
        try:
            close()
        except Exception as error:
            if primary_error is not None:
                primary_error.add_note(
                    f"Native cleanup also failed: {type(error).__name__}: {error}"
                )
            elif cleanup_error is None:
                cleanup_error = error
            else:
                cleanup_error.add_note(f"Additional cleanup failure: {error}")
    if primary_error is None and cleanup_error is not None:
        raise cleanup_error


def configuration(runtime: Path, spec: SceneSpec):
    from omegaconf import OmegaConf

    def load(path):
        return yaml.safe_load(path.read_text())

    cfg = load(runtime / "env_cfg/demo2eval.yml")
    cfg.update(task_name=spec.task.name, num_envs=1, seed=0, policy_name="none")
    return OmegaConf.create(
        {
            "sim": load(runtime / "env_cfg/sim/demo2eval.yml"),
            "scene": load(runtime / f"env_cfg/scene/{spec.task.name}.yml"),
            "camera": load(runtime / f"env_cfg/camera/{spec.task.name}.yml"),
            "robot": load(runtime / "env_cfg/robot/demo2eval.yml"),
            "task_env": load(runtime / f"task/RoboDojo/config/{spec.task.name}.yml"),
            "eval_cfg": cfg,
            "deploy_cfg": {},
        }
    )


def execute(app, mode: str, source: Path, output: Path, started: float):
    from demo2eval.simulation.progress import advance

    spec = read_contract(source, SceneSpec)
    if mode == "evaluate" and spec.task.predicate_version == "released-bucket-1":
        raise ValueError("released-bucket-1 currently requires terminal native replay evidence")
    if mode == "evaluate" and spec.execution_profile == "replay":
        raise ValueError(
            "policy evaluation cannot consume a replay-servo scene; select the plant/policy profile"
        )
    settings = station = None
    execution_scene = source
    async_config = os.environ.get("DEMO2EVAL_ASYNC_CONFIG") if mode == "evaluate" else None
    if async_config:
        from demo2eval.adapters.backends.asyncsim import read_configuration

        settings = read_configuration(Path(async_config))
        if settings.yam_station_profile is not None:
            from demo2eval.adapters.robots.description import describe
            from demo2eval.adapters.robots.yam_station import bind_profile, read_profile

            station = read_profile(settings.yam_station_profile)
            spec = bind_profile(spec, station[0], describe)
            execution_scene = output.with_name(f"{output.stem}-station-scene.yaml")
            write_contract(execution_scene, spec)
    runtime = Path(os.environ.get("DEMO2EVAL_RUNTIME_ROOT", output.parent / "runtime"))
    os.environ["DEMO2EVAL_RUNTIME_ROOT"] = str(runtime.resolve())
    os.environ["DEMO2EVAL_SCENE"] = str(execution_scene)
    sys.path.insert(0, str(runtime / "XPolicyLab"))
    sys.path.insert(0, str(runtime))
    import importlib.util

    # The local editable IsaacLab omits its existing contrib package from sys.path.
    lab_source = Path(importlib.util.find_spec("isaaclab").origin).parents[2]
    contrib = lab_source / "isaaclab_contrib"
    if contrib.is_dir():
        sys.path.insert(0, str(contrib))
    register()
    write_all(spec, runtime)
    advance("runtime_configured", force=True)
    from task.RoboDojo.task_registry import load_task_class

    name, task = load_task_class(spec.task.name)
    cfg = configuration(runtime, spec)
    if settings is not None:
        from demo2eval.adapters.backends.asyncsim import evaluate

        evaluate(
            app,
            cfg,
            runtime,
            spec,
            output,
            settings=settings,
            station=station,
            close_resources=_close_resources,
        )
        return
    server = None
    if mode == "evaluate":
        from demo2eval.simulation.policy import create_fixture_environment

        if any(group.command_delay_s for r in spec.robots for group in r.actuators):
            raise ValueError("native evaluation currently requires verified zero command delay")
        environment, server = create_fixture_environment(cfg, app, runtime, output.parent)
    elif os.environ.get("DEMO2EVAL_FACTORY_PROBE") == "1":
        import src.eval_client.eval_env as native_eval

        class ProbeClient:
            def __init__(self, **kwargs):
                pass

            def call(self, func_name, **kwargs):
                return None

            def close(self):
                pass

        native_eval.WsModelClient = ProbeClient
        cfg.eval_cfg.update({"config_name": "demo2eval", "eval_num": 1, "policy_name": "probe"})
        cfg.deploy_cfg.update({"port": 9999, "host": "127.0.0.1", "policy_name": "probe"})
        environment = native_eval.create_eval_env(cfg, app)
    else:
        environment = task(cfg, app)
    advance("environment_created", force=True)
    try:
        if mode == "control-fit":
            from demo2eval.simulation.control_alignment import fit

            fit(environment, Path(os.environ["DEMO2EVAL_CONTROL_ALIGNMENT"]), output)
            return
        if mode == "conformance":
            from demo2eval.simulation.conformance import run

            run(environment, output)
            return
        if mode == "trace":
            from demo2eval.simulation.control_replay import run

            run(environment, app, Path(os.environ["DEMO2EVAL_CONTROL_TRACE"]), output)
            return
        if mode == "evaluate":
            from demo2eval.simulation.policy import evaluate

            evaluate(environment, output)
            return
        if mode == "optics":
            from demo2eval.simulation.capture import projection_probe

            environment.reset(seed=[0])
            output.write_text(
                yaml.safe_dump(
                    projection_probe(environment, output.with_suffix(".npz")), sort_keys=False
                )
            )
            return
        if mode == "inspect":
            environment.reset(seed=[0])
            inspect(environment, output)
            return
        if mode == "replay":
            from demo2eval.simulation.replay import run

            run(
                environment,
                output,
                Path(os.environ["DEMO2EVAL_RAW_ROOT"]),
                os.environ.get("DEMO2EVAL_REPLAY_SOURCE", "wire"),
                capture=os.environ.get("DEMO2EVAL_CAPTURE", "1") == "1",
                gripper_source=os.environ.get("DEMO2EVAL_GRIPPER_SOURCE"),
                capture_buffers=os.environ.get("DEMO2EVAL_CAPTURE_BUFFERS", "0") == "1",
                diagnostic_until_s=float(os.environ["DEMO2EVAL_DIAGNOSTIC_UNTIL_S"])
                if "DEMO2EVAL_DIAGNOSTIC_UNTIL_S" in os.environ
                else None,
                frames_per_camera=int(os.environ["DEMO2EVAL_CAPTURE_FRAMES"])
                if "DEMO2EVAL_CAPTURE_FRAMES" in os.environ
                else None,
            )
            return
        initial = environment.reset(seed=[0])
        if initial is None:
            initial = environment.observation()
        print(f"DEMO2EVAL native task={name} views={list(initial[0]['vision'])}", flush=True)
        baseline = environment.bodies()
        dynamic = next(iter(environment.scene_manager._rigid_and_dynamic_objects[0].values()))
        position, orientation = dynamic.get_world_pose()
        lifted = np.asarray(position).copy()
        lifted[2] += 0.12
        dynamic.set_world_pose(lifted, orientation)
        import torch

        dynamic.set_linear_velocity(torch.zeros(3, device=environment.device))
        dynamic.set_angular_velocity(torch.zeros(3, device=environment.device))
        hold = {r.name: np.r_[r.initial_joint_rad, r.initial_gripper] for r in spec.robots}
        for _ in range(80):
            environment.advance(hold)
        settled, _ = dynamic.get_world_pose()
        dynamic_response = bool(lifted[2] - settled[2] > 0.03)
        print("DEMO2EVAL gravity probe responds", dynamic_response, flush=True)
        if not dynamic_response:
            raise RuntimeError("native rigid body did not respond to gravity")
        environment.reset(seed=[0])
        baseline = environment.bodies()
        checks = {
            "task_discovered": True,
            "assets_loaded": set(spec.task.objects).issubset(baseline),
            "cameras": set(initial[0]["vision"]) == {s.name for s in spec.sensors},
        }
        # Check targets themselves: a teleoperation limiter can otherwise silently
        # change a recorded closure even when the arm visibly responds to actions.
        closure = {r.name: np.r_[r.initial_joint_rad, 0.0] for r in spec.robots}
        velocity = {r.name: np.full(len(closure[r.name]), 0.1) for r in spec.robots}
        environment.advance(closure, velocity=velocity)
        checks["exact_joint_targets"] = True
        checks["measured_gripper_observation"] = True
        observed = environment.observation()[0]["state"]
        for key, native in zip(
            environment.robot_manager.robot_key,
            environment.robot_manager.robot_list,
            strict=True,
        ):
            checks["exact_joint_targets"] &= bool(
                np.allclose(
                    key.data.joint_pos_target[0, native.gripper_joint_indices].cpu(),
                    0.0,
                    atol=1e-7,
                )
                and np.allclose(
                    key.data.joint_vel_target[0, native.arm_joint_indices].cpu(),
                    0.1,
                    atol=1e-7,
                )
                and np.allclose(
                    key.data.joint_vel_target[0, native.gripper_joint_indices].cpu(),
                    0.00475,
                    atol=1e-7,
                )
            )
            limits = (
                key.root_physx_view.get_dof_limits()[0, native.gripper_joint_indices].cpu().numpy()
            )
            positions = (
                key.root_physx_view.get_dof_positions()[0, native.gripper_joint_indices]
                .cpu()
                .numpy()
            )
            opening = ((positions - limits[:, 0]) / (limits[:, 1] - limits[:, 0])).mean()
            name = environment.robot_manager.process_name(native.gripper_name)
            checks["measured_gripper_observation"] &= bool(
                abs(float(observed[name][0]) - opening) < 1e-6 and opening > 0.01
            )
        environment.reset(seed=[0])
        checks["velocity_targets_reset"] = all(
            bool(torch.count_nonzero(key.data.joint_vel_target) == 0)
            for key in environment.robot_manager.robot_key
        )
        actions = {r.name: np.r_[r.initial_joint_rad, r.initial_gripper] for r in spec.robots}
        moving = {k: v.copy() for k, v in actions.items()}
        moving[spec.robots[0].name][0] += 0.05
        before = environment.robot_manager.get_joint(environment.robot_manager.robot_list[0])[
            0
        ].copy()
        for _ in range(100):
            environment.advance(moving)
        after = environment.robot_manager.get_joint(environment.robot_manager.robot_list[0])[0]
        checks["external_action_steps"] = bool(np.linalg.norm(after - before) > 0.001)
        print(
            "DEMO2EVAL external action changed measured joint state",
            checks["external_action_steps"],
            flush=True,
        )
        errors = []
        state_errors = []
        reset_positions = []
        for i in range(20):
            environment.reset(seed=[0])
            state_errors.append(initial_errors(environment))
            reset_positions.append([environment.bodies()[n].position for n in spec.task.objects])
            errors.append(
                max(
                    np.linalg.norm(environment.bodies()[n].position - baseline[n].position)
                    for n in spec.task.objects
                )
            )
            for _ in range(2):
                environment.advance(actions)
            print(f"DEMO2EVAL reset {i + 1}/20 max_error={errors[-1]:.6g}", flush=True)
        checks["reset_repeatable"] = bool(
            max(errors) <= 0.001
            and max(e["reset_joint_max_rad"] for e in state_errors) <= 1e-6
            and max(e["reset_gripper_max_si"] for e in state_errors) <= 1e-6
        )
        checks["cameras"] &= all(
            e["camera_position_max_m"] <= 1e-5 and e["camera_rotation_max_rad"] <= 1e-5
            for e in state_errors
        )
        from demo2eval.simulation.audit import rigid_body_dynamics

        dynamics = rigid_body_dynamics(environment)
        properties = dynamics["bodies"]
        checks["properties_match"] = dynamics["valid"]
        drives = environment.drive_contract()
        checks["drive_types_match"] = all(item["valid"] for item in drives.values())
        from demo2eval.simulation.audit import rigid_ccd_settings, solver_settings

        rigid_ccd = rigid_ccd_settings(environment)
        solver_readback = solver_settings(environment.stage, spec.solver)
        checks["rigid_body_ccd_matches"] = rigid_ccd["valid"]
        checks["solver_settings_match"] = solver_readback["valid"]
        result = environment.evaluate()
        checks["predicates"] = set(result) == {"terminated", "truncated", "success", "reason"}
        metrics = {
            "reset_position_max_m": float(max(errors)),
            "startup_s": time.monotonic() - started,
        }
        metrics.update({name: max(e[name] for e in state_errors) for name in state_errors[0]})
        from demo2eval.simulation.predicates import FrozenScoring

        scoring = FrozenScoring(
            Path(
                os.environ.get(
                    "DEMO2EVAL_SCORING_PATH",
                    Path(__file__).with_name("scoring.yaml"),
                )
            )
        )
        report = scoring.accept(metrics, checks, "native")
        report["checks"] = checks
        report["failed_checks"] = sorted(
            set(report["failed_checks"]) | {name for name, passed in checks.items() if not passed}
        )
        report["accepted"] &= not report["failed_checks"]
        report.update(task=name, properties=properties, policy_evaluation="not_run")
        report["actuator_drive_types"] = drives
        report["rigid_body_ccd"] = rigid_ccd
        report["solver_settings"] = solver_readback
        report["dynamic_probe"] = {
            "responds": dynamic_response,
            "initial_z_m": float(lifted[2]),
            "final_z_m": float(settled[2]),
            "scope": "separate initialization diagnostic",
        }
        np.savez_compressed(
            output.with_suffix(".npz"),
            reset_positions=np.asarray(reset_positions),
            baseline_positions=np.array([baseline[n].position for n in spec.task.objects]),
            before_joint=before,
            after_joint=np.asarray(after),
        )
        output.write_text(yaml.safe_dump(report, sort_keys=False))
        if not report["accepted"]:
            raise RuntimeError(f"native checks failed: {report['failed_checks']}")
    finally:
        closers = [environment.close]
        if mode == "evaluate":
            closers.insert(0, environment.model_client.close)
        if server is not None:
            closers.append(server.close)
        _close_resources(closers, sys.exc_info()[1])


def inspect(environment, output):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    from demo2eval.simulation.capture import render_settings
    from demo2eval.simulation.links import body_paths
    from demo2eval.simulation.registration import construction_defaults_report

    observation = environment.observation()[0]
    reset_errors = initial_errors(environment)
    from demo2eval.simulation.audit import (
        asset_collision_boundaries,
        rigid_body_dynamics,
        rigid_ccd_settings,
        solver_settings,
        verify_collision_cooking,
    )

    cooking = verify_collision_cooking(environment, output)
    rigid_ccd = rigid_ccd_settings(environment)
    solver_readback = solver_settings(environment.stage, environment.spec.solver)
    if not rigid_ccd["valid"] or not solver_readback["valid"]:
        raise ValueError(f"native CCD or solver settings differ: {rigid_ccd}, {solver_readback}")
    image_time = environment.elapsed_s
    camera_world = {
        s.name: [
            x.tolist()
            for x in environment.camera_manager.cameras[0][i].get_world_pose(camera_axes="ros")
        ]
        for i, s in enumerate(environment.spec.sensors)
    }
    images = {n: o["color"][..., :3] for n, o in observation["vision"].items()}
    classes = environment.spec.semantic_classes
    for i, sensor in enumerate(environment.spec.sensors):
        images[f"labels_{sensor.name}"] = environment.capture_manager.labels(i, classes)
        images[f"instances_{sensor.name}"] = environment.capture_manager.labels(
            i, environment.spec.task.objects, semantic_type="demo2eval_instance"
        )
    np.savez_compressed(
        output.with_suffix(".npz"),
        classes=classes,
        instances=environment.spec.task.objects,
        **images,
    )
    robots = []
    for key in environment.robot_manager.robot_key:
        root = key.root_physx_view.link_paths[0][0].rsplit("/", 1)[0]
        materials = {}
        coverage = {}
        for name, body_path in body_paths(key).items():
            visual = environment.stage.GetPrimAtPath(f"{body_path}/visuals")
            collision = environment.stage.GetPrimAtPath(f"{body_path}/collisions")
            visual_count = (
                sum(
                    p.IsA(UsdGeom.Mesh)
                    for p in Usd.PrimRange(visual, Usd.TraverseInstanceProxies())
                )
                if visual
                else 0
            )
            collision_count = (
                sum(
                    p.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                    for p in Usd.PrimRange(collision, Usd.TraverseInstanceProxies())
                )
                if collision
                else 0
            )
            coverage[name] = {"visual_meshes": visual_count, "active_colliders": collision_count}
        for prim in Usd.PrimRange(
            environment.stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()
        ):
            if prim.GetTypeName() == "Mesh":
                material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                materials[str(prim.GetPath())] = str(material.GetPath()) if material else None
        robots.append(
            {
                "root": key.root_physx_view.prim_paths[0],
                "scene_root": root,
                "geometry_coverage": coverage,
                "bodies": key.body_names,
                "joint_names": key.joint_names,
                "joint_position": key.data.joint_pos[0].tolist(),
                "loaded_stiffness": key.root_physx_view.get_dof_stiffnesses()[0].tolist(),
                "loaded_damping": key.root_physx_view.get_dof_dampings()[0].tolist(),
                "loaded_effort_limits": key.root_physx_view.get_dof_max_forces()[0].tolist(),
                "loaded_body_masses_kg": key.root_physx_view.get_masses()[0].tolist(),
                "loaded_body_inertias_kg_m2": key.root_physx_view.get_inertias()[0].tolist(),
                "loaded_body_gravity_disabled": (
                    key.root_physx_view.get_disable_gravities()[0].cpu().tolist()
                ),
                "contact_material_coefficients": {
                    "columns": ["static_friction", "dynamic_friction", "restitution"],
                    "unique_shape_values": np.unique(
                        key.root_physx_view.get_material_properties()[0].cpu().numpy(), axis=0
                    ).tolist(),
                    "scope": "Native articulation shapes; repeated equal values compacted.",
                },
                "contact_offsets_m": key.root_physx_view.get_contact_offsets()[0].tolist(),
                "rest_offsets_m": key.root_physx_view.get_rest_offsets()[0].tolist(),
                "limits": key.data.joint_pos_limits[0].tolist(),
                "collision_shapes": {
                    str(p.GetPath()): {
                        "approximation": UsdPhysics.MeshCollisionAPI(p)
                        .GetApproximationAttr()
                        .Get(),
                        "sdf_resolution": p.GetAttribute(
                            "physxSDFMeshCollision:sdfResolution"
                        ).Get(),
                    }
                    for p in Usd.PrimRange(
                        environment.stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()
                    )
                    if p.HasAPI(UsdPhysics.CollisionAPI)
                },
                "materials": materials,
            }
        )
        robots[-1]["body_paths"] = key.root_physx_view.link_paths[0]
        robots[-1]["body_positions_m"] = key.data.body_pos_w[0].tolist()
        robots[-1]["body_quaternion_wxyz"] = key.data.body_quat_w[0].tolist()
    joints = {}
    for prim in environment.stage.Traverse():
        if prim.GetName() == "joint8":
            joints[str(prim.GetPath())] = {
                str(a.GetName()): str(a.Get())
                for a in prim.GetAttributes()
                if "mimic" in str(a.GetName()).lower() or "limit" in str(a.GetName()).lower()
            }
            joints[str(prim.GetPath())]["relationships"] = {
                str(r.GetName()): str(r.GetTargets()) for r in prim.GetRelationships()
            }
    from demo2eval.simulation.contacts import ContactRecorder, configured_subjects

    subjects = configured_subjects()
    contacts = (
        ContactRecorder(environment, subjects)
        if subjects is not None or environment.spec.task.objects
        else None
    )
    contact_data, net = None, []
    if contacts is not None:
        hold = {
            r.name: np.r_[r.initial_joint_rad, r.initial_gripper] for r in environment.spec.robots
        }
        for _ in range(300):
            environment.advance(hold)
        contact_data = contacts.read(environment.spec.physics_dt_s)
        print(
            "DEMO2EVAL CONTACT PATHS",
            contacts.views[0].sensor_paths,
            contacts.views[0].filter_paths,
        )
        net = [
            v.get_net_contact_forces(environment.spec.physics_dt_s).tolist() for v in contacts.views
        ]
    collision = {}
    collision_properties = {}
    asset_materials = {}
    for prim in environment.stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision[str(prim.GetPath())] = bool(
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            )
            from pxr import PhysxSchema

            api = PhysxSchema.PhysxCollisionAPI(prim)
            collision_properties[str(prim.GetPath())] = {
                "contact_offset_m": api.GetContactOffsetAttr().Get(),
                "rest_offset_m": api.GetRestOffsetAttr().Get(),
                "approximation": UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(),
            }
        if prim.GetTypeName() == "Mesh" and (
            prim.GetName() == "visual" or prim.GetName().startswith("visual_")
        ):
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            shader, _, _ = material.ComputeSurfaceSource("mdl")
            context = "mdl"
            if not shader:
                shader, _, _ = material.ComputeSurfaceSource()
                context = "universal"
            asset_materials[str(prim.GetPath())] = {
                "binding": str(material.GetPath()),
                "render_context": context,
                "native_shader": str(shader.GetPath()) if shader else None,
                "uv": str(prim.GetAttribute("primvars:st").Get())[:250],
                "inputs": {str(i.GetBaseName()): str(i.Get()) for i in shader.GetInputs()}
                if shader
                else {},
            }
    output.write_text(
        yaml.safe_dump(
            {
                "episode": environment.spec.case,
                "scene_sha256": digest(Path(os.environ["DEMO2EVAL_SCENE"])),
                "construction_joint_defaults": construction_defaults_report(),
                "robots": robots,
                "collision_cooking": cooking,
                "rigid_body_ccd": rigid_ccd,
                "solver_settings": solver_readback,
                "external_motion": environment.external_motion.readback,
                "asset_collision_boundaries": asset_collision_boundaries(
                    environment.stage, environment.spec
                ),
                "rigid_dynamics": rigid_body_dynamics(environment),
                "collision": collision,
                "collision_properties": collision_properties,
                "rigid_sleep_thresholds": {
                    obj.instance_config["label"]: float(obj.get_sleep_threshold())
                    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values()
                },
                "rigid_contact_offsets_m": {
                    obj.instance_config[
                        "label"
                    ]: obj._rigid_prim_view._physics_view.get_contact_offsets()[0].tolist()
                    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values()
                },
                "rigid_center_of_mass_and_axes": {
                    obj.instance_config["label"]: obj._rigid_prim_view._physics_view.get_coms()[
                        0
                    ].tolist()
                    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values()
                },
                "rigid_inertia_kg_m2": {
                    obj.instance_config["label"]: obj._rigid_prim_view._physics_view.get_inertias()[
                        0
                    ].tolist()
                    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values()
                },
                "body_state_at_contact_time": {
                    name: {
                        "position_m": body.position.tolist(),
                        "quaternion_xyzw": body.quaternion_xyzw.tolist(),
                        "linear_velocity_m_s": body.linear_velocity.tolist(),
                        "angular_velocity_rad_s": body.angular_velocity.tolist(),
                    }
                    for name, body in environment.bodies().items()
                },
                "contacts_count": (
                    float(contact_data[..., 4].sum()) if contacts is not None else None
                ),
                "contacts_scope": "native probe" if contacts else "not requested; no task objects",
                "net_forces_N": net,
                "mimic_joints": joints,
                "asset_materials": asset_materials,
                "physics_dt_s": environment.sim.sim.get_physics_dt(),
                "gravity": environment.sim.sim.cfg.gravity,
                "physics_scene": {
                    str(prim.GetPath()): {
                        str(attribute.GetName()): str(attribute.Get())
                        for attribute in prim.GetAttributes()
                        if str(attribute.GetName())
                        in {
                            "physxScene:solverType",
                            "physxScene:minPositionIterationCount",
                            "physxScene:maxPositionIterationCount",
                            "physxScene:minVelocityIterationCount",
                            "physxScene:maxVelocityIterationCount",
                            "physxScene:enableExternalForcesEveryIteration",
                        }
                    }
                    for prim in environment.stage.Traverse()
                    if prim.IsA(UsdPhysics.Scene)
                },
                "camera_intrinsics": {
                    s.name: list(
                        environment.camera_manager.cameras[0][i].get_opencv_pinhole_properties()[:4]
                    )
                    for i, s in enumerate(environment.spec.sensors)
                },
                "camera_world": {name: pose for name, pose in camera_world.items()},
                "image_time_s": image_time,
                "contact_time_s": environment.elapsed_s,
                "initial_state_errors": reset_errors,
                **(
                    {"neural_background": environment.visual_context_attachment}
                    if environment.spec.render and environment.spec.render.neural_background
                    else {}
                ),
                "render_settings": render_settings(),
                **(
                    {"sensor_backend": environment.capture_manager.sensor_report}
                    if getattr(environment.capture_manager, "sensor_report", None) is not None
                    else {}
                ),
                "actuator_drive_types": environment.drive_contract(),
                "render_profile": environment.spec.render.model_dump(mode="json")
                if environment.spec.render
                else None,
            },
            sort_keys=False,
        )
    )
