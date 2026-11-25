"""Thin native robot/camera registration; never pretend an X5 is a YAM."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from demo2eval.adapters.robots.description import describe
from demo2eval.domain.contracts import SceneSpec, read_contract

_CONSTRUCTION_DEFAULTS = {}


def construction_joint_defaults(spec, description, tolerance):
    """Bound only Isaac's construction defaults; episode reset retains raw observations."""
    limits = {
        j.get("name"): j.find("limit")
        for j in ET.parse(description.urdf).getroot().findall("joint")
    }
    result = {}
    for name, raw in zip(spec.joints, spec.initial_joint_rad, strict=True):
        limit = limits.get(name)
        if limit is None:
            result[name] = raw
            continue
        low, high = float(limit.get("lower")), float(limit.get("upper"))
        if not low - tolerance <= raw <= high + tolerance:
            raise ValueError("source reset exceeds the admitted nominal-limit margin")
        # Native limits and default-state buffers round independently to float32.
        # Keep the construction default just inside; episode reset is written raw later.
        inset = min(1e-5, (high - low) / 4)
        result[name] = min(high - inset, max(low + inset, raw))
    return result


def construction_defaults_report():
    return dict(_CONSTRUCTION_DEFAULTS)


def scene():
    return read_contract(Path(os.environ["DEMO2EVAL_SCENE"]), SceneSpec)


def register():
    from env.camera_manager.camera_manager import REAL_MAP
    from env.robot_manager.robot_manager import ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY

    for robot in scene().robots:
        describe(robot)
        ROBOT_CLASS_REGISTRY[robot.model] = {"module": "demo2eval", "classes": ("ConfiguredRobot",)}
        ROBOT_CONFIG_REGISTRY[robot.model] = "demo2eval"
    for sensor in scene().sensors:
        fx, fy, _, _ = sensor.intrinsics
        w, h = sensor.resolution
        REAL_MAP[f"demo2eval_{sensor.name}"] = {
            "resolution": (w, h),
            "focal_length": 10,
            "horizontal_aperture": w * 10 / fx,
            "vertical_aperture": h * 10 / fy,
            "clipping_range": sensor.clipping_range_m,
        }


class ConfiguredRobot:
    def __init__(self, cfg):
        from env.robot_manager.robot_class.x5 import X5

        # Reuse the documented configuration reader, not X5 geometry or parameters.
        configured = X5(cfg)
        self.__dict__.update(configured.__dict__)


def get_robot_config(robot_index: int = 0):
    import isaaclab.sim as sim
    from env.global_configs import ROBOTS_PATH
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    spec = scene().robots[robot_index]
    description = describe(spec)
    drive_types = {group.drive_type for group in spec.actuators}
    if len(drive_types) != 1:
        raise ValueError("the native adapter needs one declared drive type per articulation")
    if any(
        g.static_friction_effort is not None or g.dynamic_friction_effort is not None
        for g in spec.actuators
    ):
        from isaaclab.utils.version import get_isaac_sim_version

        if get_isaac_sim_version().major < 5:
            raise ValueError("SI joint friction efforts require Isaac Sim 5 or later")
    actuators = {
        g.name: ImplicitActuatorCfg(
            joint_names_expr=list(g.joints),
            stiffness=g.stiffness,
            damping=g.damping,
            effort_limit_sim=g.effort_limit,
            velocity_limit_sim=g.velocity_limit,
            friction=g.static_friction_effort,
            dynamic_friction=g.dynamic_friction_effort,
            **({"armature": g.armature} if g.armature is not None else {}),
        )
        for g in spec.actuators
    }
    runtime = Path(
        os.environ.get(
            "DEMO2EVAL_RUNTIME_ROOT",
            str(Path(os.environ.get("DEMO2EVAL_SCENE", ".")).parent / "runtime"),
        )
    )
    admission = runtime / "env_cfg/initialization-admission.json"
    tolerance = json.loads(admission.read_text())["tolerance_rad"] if admission.is_file() else 1e-6
    initial = construction_joint_defaults(spec, description, tolerance)
    _CONSTRUCTION_DEFAULTS[spec.name] = {
        "construction": initial.copy(),
        "episode_reset": dict(zip(spec.joints, spec.initial_joint_rad, strict=True)),
        "nominal_margin_rad": tolerance,
        "scope": "Construction defaults only. Raw scene/action/reset and native joint limits "
        "unchanged; reset readback authoritative",
    }
    initial.update(description.targets(spec.initial_gripper[0])[0])
    return ArticulationCfg(
        spawn=sim.UsdFileCfg(
            usd_path=f"{ROBOTS_PATH}/{spec.model}/{description.usd.name}",
            activate_contact_sensors=bool(os.environ.get("DEMO2EVAL_CONTACT_SUBJECTS")),
            joint_drive_props=sim.JointDrivePropertiesCfg(drive_type=next(iter(drive_types))),
            rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=scene().solver.position_iterations,
                solver_velocity_iteration_count=scene().solver.velocity_iterations,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial),
        actuators=actuators,
    )
