"""Explicit input-stage boundaries for source diagnostics; policies stay upstream."""

from contextlib import contextmanager

import numpy as np


def arm_feedback_sample(environment, robots, names, stage):
    if stage != "physical":
        raise ValueError("SDK-reported angles need a separately verified feedback adapter")
    physical = {}
    for robot, key, native in zip(
        robots,
        environment.robot_manager.robot_key,
        environment.robot_manager.robot_list,
        strict=True,
    ):
        values = key.root_physx_view.get_dof_positions()[0].cpu().numpy()
        physical.update(
            (f"{robot.name}/{joint}", values[int(column)])
            for joint, column in zip(robot.joints, native.arm_joint_indices, strict=True)
        )
    row = np.array([physical[name] for name in names])
    return row, row.copy()


@contextmanager
def command_input_stages(environment, *, arm="upstream", gripper="upstream"):
    if arm not in {"upstream", "post_sdk"} or gripper not in {"upstream", "post_sdk"}:
        raise ValueError("source input stage must be upstream or post_sdk")
    old_arm = getattr(environment, "source_arm_targets_post_sdk", False)
    old_gripper = getattr(environment, "source_gripper_targets_post_sdk", False)
    old_limiters = environment.gripper_limiters
    environment.source_arm_targets_post_sdk = arm == "post_sdk"
    environment.source_gripper_targets_post_sdk = gripper == "post_sdk"
    if gripper == "post_sdk":
        environment.gripper_limiters = tuple(None for _ in old_limiters)
    try:
        yield
    finally:
        environment.source_arm_targets_post_sdk = old_arm
        environment.source_gripper_targets_post_sdk = old_gripper
        environment.gripper_limiters = old_limiters


def input_stage_report(environment):
    return {
        "arm_position": "post_sdk" if environment.source_arm_targets_post_sdk else "upstream",
        "gripper_position": "post_sdk"
        if environment.source_gripper_targets_post_sdk
        else "upstream",
        "position_clock": "recorded events, quantized once by physical ticks",
        "gravity_feedforward_period_s": environment.spec.physics_dt_s,
        "scope": "physical feedback and declared template controls; original emitted feedforward "
        "and a complete hardware SDK implementation are not inferred from sampled positions",
    }
