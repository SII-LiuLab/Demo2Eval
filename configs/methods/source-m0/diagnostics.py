"""Reusable source/native decomposition; descriptions never change success criteria."""

from pathlib import Path

import numpy as np


def inspect_scene(scene_path):
    from arise.adapters.geometry.visual import scene_visual_diagnostics
    from arise.domain.contracts import SceneSpec, read_contract
    from arise.reconstruction.state import reset_mechanism_poses

    scene = read_contract(Path(scene_path), SceneSpec)
    reset = reset_mechanism_poses(scene)
    poses = {i.name: np.array(i.pose.position_m) for i in reset.instances}
    errors = {
        i.name: float(np.linalg.norm(np.array(i.pose.position_m) - poses[i.name]))
        for i in scene.instances
        if i.name in {j.child for j in scene.joints}
    }
    return {
        "scope": "CPU source hypotheses, not native or hardware acceptance",
        "physical_objects": list(scene.task.objects),
        "mechanisms": [j.name for j in scene.joints],
        "mechanism_rest_error_m": errors,
        "visual_transport": scene_visual_diagnostics(scene),
        "source_outcome": "unknown unless explicitly supported by real-source observations",
    }


def compare_trajectories(scene_path, recording, rollout, output):
    """Export aligned requested, achieved-real and achieved-native joint/hand signals."""
    from arise.adapters.datasets import command_timeline, read_episode
    from arise.adapters.robots.description import describe
    from arise.adapters.robots.gripper import gripper_adapter
    from arise.domain.contracts import SceneSpec, read_contract
    from arise.simulation.diagnostics import diagnose
    from arise.simulation.predicates import trajectory_rmse

    scene = read_contract(Path(scene_path), SceneSpec)
    bundle = read_episode(Path(recording), check_video=False)
    rollout = Path(rollout)
    result = diagnose(rollout / "scene.yaml", rollout)
    arrays = {}
    with np.load(rollout / "replay.npz", allow_pickle=False) as trace:
        t = trace["time_s"]
        origin = int(trace["origin_unix_ns"])
        arrays.update(
            time_s=t,
            requested_joint_rad=trace["command_joint_rad"],
            applied_joint_rad=trace["applied_joint_target_rad"],
            native_joint_rad=trace["joint_rad"],
            joint_channels=trace["joint_channels"],
        )
        real = []
        opening = {}
        for index, robot in enumerate(scene.robots):
            timeline = command_timeline(bundle, robot.name, "state")
            values = np.array(
                [
                    timeline.sample(
                        float(stamp + (origin - timeline.origin_ns) * 1e-9),
                        initial=np.r_[robot.initial_joint_rad, robot.initial_gripper],
                    )
                    for stamp in t
                ]
            )
            real.append(values[:, : len(robot.joints)])
            names = list(map(str, trace["gripper_joint_names"][index]))
            native = gripper_adapter(describe(robot)).measured(
                names, trace["gripper_position_si"][:, index], trace["gripper_limits_si"][index]
            )
            arrays[f"{robot.name}_real_gripper_normalized"] = values[:, -1]
            arrays[f"{robot.name}_native_gripper_normalized"] = native
            opening[robot.name] = {
                "real_native_rmse": float(trajectory_rmse(t, values[:, -1], native))
            }
        arrays["real_joint_rad"] = np.concatenate(real, axis=1)
        result["real_native_joint_rmse_rad"] = trajectory_rmse(
            t, arrays["real_joint_rad"], arrays["native_joint_rad"]
        ).tolist()
        result["real_native_gripper"] = opening
        result["clock_scope"] = (
            "Original recording origin and causal sampling. "
            "Real/native mismatch is not a cause label."
        )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    result["aligned_arrays"] = str(output.resolve())
    return result
