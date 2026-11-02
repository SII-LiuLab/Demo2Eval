"""Compact physical failure localization for an offline reconstruction evaluator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from arise.domain.contracts import SceneSpec, read_contract
from arise.runtime.provenance import digest


def support_clearance(
    scene: SceneSpec,
    robot_name: str,
    model,
    times_s: np.ndarray,
    states: np.ndarray,
    links: tuple[str, ...],
    support_name: str,
) -> dict:
    """Check sampled nominal CAD against a support before fitting contact parameters."""
    from scipy.spatial.transform import Rotation

    from arise.adapters.robots.model import transform
    from arise.reconstruction.geometry import read_stl

    robot = next(r for r in scene.robots if r.name == robot_name)
    support = next(i for i in scene.instances if i.name == support_name)
    asset = next(a for a in scene.assets if a.name == support.asset)
    if asset.shape != "box" or not np.allclose(support.pose.quaternion_xyzw, (0, 0, 0, 1)):
        raise ValueError("clearance diagnostic requires an axis-aligned box support")
    if (
        len(times_s) < 2
        or np.any(np.diff(times_s) <= 0)
        or states.shape != (len(times_s), len(robot.joints) + 1)
        or not np.isfinite(states).all()
        or not np.isfinite(times_s).all()
        or len(robot.gripper_channels) != 1
    ):
        raise ValueError("clearance samples need explicit times, joint channels and one opening")
    bodies = {b.attrib["name"]: b for b in model.bodies}
    if not links or len(set(links)) != len(links) or not set(links) <= bodies.keys():
        raise ValueError("clearance links must identify distinct source model bodies")
    meshes = {
        name: [
            (read_stl(model.meshes[g.attrib["mesh"]]), transform(g))
            for g in bodies[name].findall("geom")
            if g.get("contype") != "0"
        ]
        for name in links
    }
    if any(not items for items in meshes.values()):
        raise ValueError("clearance links lack collision source geometry")
    top_z = support.pose.position_m[2] + asset.dimensions_m[2] / 2
    footprint = np.array(asset.dimensions_m[:2]) / 2
    rotation = Rotation.from_quat(robot.pose.quaternion_xyzw)
    result = {}
    for name, parts in meshes.items():
        minima = np.full(len(times_s), np.inf)
        for i, state in enumerate(states):
            poses, _ = model.fk(model.state_map(robot.joints, state[:-1], float(state[-1])))
            for mesh, geometry_pose in parts:
                pose = poses[name] @ geometry_pose
                local = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
                world = rotation.apply(local) + robot.pose.position_m
                inside = (abs(world[:, :2] - support.pose.position_m[:2]) <= footprint).all(1)
                if inside.any():
                    minima[i] = min(minima[i], float(world[inside, 2].min()))
        if not np.isfinite(minima).any():
            result[name] = {"over_support": False}
            continue
        index = int(minima.argmin())
        result[name] = {
            "over_support": True,
            "minimum_clearance_m": float(minima[index] - top_z),
            "sampled_plane_upper_bound_m": float(minima[index]),
            "time_s": float(times_s[index]),
            "penetrating_samples": int((minima < top_z).sum()),
        }
    return {
        "robot": robot_name,
        "support": support_name,
        "support_top_m": float(top_z),
        "links": result,
        "scope": "sampled source CAD and nominal FK; not measured contact or continuous clearance",
    }


def contact_summary(trace, limit: int = 6) -> list[dict]:
    """Rank actual subject/filter pairs; zero or absent measurements stay distinct."""
    times = trace["time_s"]
    values = trace["contacts_force_xyz_N_depth_m_count"]
    subjects, filters = trace["contact_object_names"], trace["contact_filter_names"]
    if values.shape != (len(times), len(subjects), len(filters), 5):
        raise ValueError("contact identities do not match the physical trace")
    if not np.isfinite(values).all() or limit < 1:
        raise ValueError("contact diagnostics need finite measurements and a positive limit")
    result = []
    for i, subject in enumerate(subjects):
        for j, target in enumerate(filters):
            pair = values[:, i, j]
            active = pair[:, 4] > 0
            if not active.any():
                continue
            depth_index = int(pair[:, 3].argmax())
            forces = np.linalg.norm(pair[:, :3], axis=1)
            force_index = int(forces.argmax())
            edges = np.diff(np.r_[False, active, False].astype(int))
            spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))
            duration = [(float(times[a]), float(times[min(b, len(times) - 1)])) for a, b in spans]
            result.append(
                {
                    "subject": str(subject),
                    "other": str(target),
                    "penetration_max_m": float(pair[depth_index, 3]),
                    "penetration_time_s": float(times[depth_index]),
                    "normal_force_max_N": float(forces[force_index]),
                    "force_time_s": float(times[force_index]),
                    "interval_count": len(spans),
                    "longest_intervals_s": sorted(
                        duration, key=lambda p: p[1] - p[0], reverse=True
                    )[:3],
                }
            )
    return sorted(
        result, key=lambda x: (x["penetration_max_m"], x["normal_force_max_N"]), reverse=True
    )[:limit]


def camera_image_diagnostics(packet: Path, cameras: tuple[str, ...]) -> dict:
    """Summarize actual native pixels; a loaded camera is not necessarily observing the scene."""
    result = {}
    with np.load(packet, allow_pickle=False) as data:
        classes = list(map(str, data["classes"]))
        for name in cameras:
            rgb, labels = data[name], data[f"labels_{name}"]
            if rgb.dtype != np.uint8 or rgb.shape != (*labels.shape, 3):
                raise ValueError("native camera pixels and semantic dimensions disagree")
            fractions = {label: float((labels == i + 1).mean()) for i, label in enumerate(classes)}
            black = float((rgb.max(axis=-1) <= 1).mean())
            flags = []
            if black > 0.99:
                flags.append("nearly_black_view")
            if fractions.get("robot", 0) > 0.99:
                flags.append("robot_covers_view_check_mount_and_clipping")
            result[name] = {
                "resolution_wh": [rgb.shape[1], rgb.shape[0]],
                "mean_rgb": rgb.mean(axis=(0, 1)).tolist(),
                "black_fraction": black,
                "semantic_fractions": fractions,
                "flags": flags,
                "scope": "native visibility diagnostic; no real-camera calibration acceptance",
            }
    return result


def diagnose(
    scene_path: Path, rollout: Path, *, support: str | None = None, limit: int = 6
) -> dict:
    scene = read_contract(scene_path, SceneSpec)
    report = yaml.safe_load((rollout / "replay.yaml").read_text())
    trace = np.load(rollout / "replay.npz", allow_pickle=False)
    times, poses = trace["time_s"], trace["objects_pose"]
    if len(times) < 2 or np.any(np.diff(times) <= 0) or not np.isfinite(poses).all():
        raise ValueError("diagnosis needs a finite, strictly timed physical trajectory")
    if poses.shape != (len(times), len(trace["object_names"]), 7):
        raise ValueError("object identities do not match the pose trace")
    if report.get("episode", scene.case) != scene.case or report["task"] != scene.task.name:
        raise ValueError("scene and rollout refer to different tasks or episodes")
    expected = report.get("scene_sha256")
    if expected is not None and digest(scene_path) != expected:
        raise ValueError("scene changed since this physical rollout")
    support_z = None
    if support is not None:
        instance = next(i for i in scene.instances if i.name == support)
        asset = next(a for a in scene.assets if a.name == instance.asset)
        if asset.shape != "box" or not np.allclose(instance.pose.quaternion_xyzw, (0, 0, 0, 1)):
            raise ValueError("this support diagnostic needs an axis-aligned box")
        support_z = instance.pose.position_m[2] + asset.dimensions_m[2] / 2
    objects = {}
    for i, name in enumerate(trace["object_names"]):
        xyz = poses[:, i, :3]
        lifted = np.flatnonzero(xyz[:, 2] > xyz[0, 2] + 0.03)
        below = np.flatnonzero(xyz[:, 2] < support_z - 0.05) if support_z is not None else []
        objects[str(name)] = {
            "initial_m": xyz[0].tolist(),
            "final_m": xyz[-1].tolist(),
            "z_range_m": [float(xyz[:, 2].min()), float(xyz[:, 2].max())],
            "first_lift_30mm_s": float(times[lifted[0]]) if len(lifted) else None,
            "first_50mm_below_support_s": float(times[below[0]]) if len(below) else None,
        }
    tracking = np.abs(trace["command_joint_rad"] - trace["joint_rad"])
    channels = (
        trace["joint_channels"]
        if "joint_channels" in trace
        else np.array([f"{r.name}/{j}" for r in scene.robots for j in r.joints])
    )
    if tracking.shape != (len(times), len(channels)):
        raise ValueError("joint channel identities do not match the trace")
    worst = np.argsort(tracking.max(0))[::-1][:limit]
    return {
        "episode": scene.case,
        "scope": "offline diagnostics; evaluator truth must not enter policy observations",
        "scene_attestation": "verified" if expected else "legacy rollout; caller-supplied scene",
        "mode": report["mode"],
        "task_outcome": report["task_outcome"],
        "objects": objects,
        "contact_peaks": contact_summary(trace, limit),
        "largest_target_tracking_errors": [
            {
                "channel": str(channels[j]),
                "max_rad": float(tracking[:, j].max()),
                "time_s": float(times[tracking[:, j].argmax()]),
            }
            for j in worst
        ],
        "measured_joint_rmse_rad": report["joint_rmse_rad"],
        "gripper_rmse_normalized": report.get("gripper_rmse_normalized", "not recorded"),
        "interpretation": "Diagnostic thresholds never change frozen task predicates.",
    }
