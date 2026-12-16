from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.contact_analysis import contact_windows


def support_clearance(
    scene: SceneSpec,
    robot_name: str,
    model,
    times_s: np.ndarray,
    states: np.ndarray,
    links: tuple[str, ...],
    support_name: str,
    *,
    targets=(),
) -> dict:
    """Check sampled nominal CAD against a support before fitting contact parameters."""
    from scipy.spatial.transform import Rotation

    from demo2eval.adapters.robots.model import transform
    from demo2eval.reconstruction.geometry import geometry, read_stl

    robot = next(r for r in scene.robots if r.name == robot_name)
    support = next(i for i in scene.instances if i.name == support_name)
    asset = next(a for a in scene.assets if a.name == support.asset)
    plane = Rotation.from_quat(support.pose.quaternion_xyzw).inv()
    if asset.shape != "box" or not np.allclose(plane.apply([0, 0, 1]), [0, 0, 1]):
        raise ValueError("clearance diagnostic requires a horizontal box support")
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
    collision = getattr(model, "collision_geoms", {})
    meshes = {}
    for name in links:
        geoms = collision.get(name, bodies[name].findall("geom"))
        parts = []
        for geom in geoms:
            if geom.get("contype") == "0":
                continue
            matrix = transform(geom)
            points = read_stl(model.meshes[geom.attrib["mesh"]]).vertices
            parts.append(np.unique(points, axis=0) @ matrix[:3, :3].T + matrix[:3, 3])
        meshes[name] = parts
    if any(not items for items in meshes.values()):
        raise ValueError("clearance links lack collision source geometry")
    size = asset.collision_dimensions_m or asset.dimensions_m
    top_z = support.pose.position_m[2] + size[2] / 2
    footprint = np.array(size[:2]) / 2
    rotation = Rotation.from_quat(robot.pose.quaternion_xyzw).as_matrix()
    paths = {name: np.empty((len(states), 3, 4)) for name in links}
    for i, state in enumerate(states):
        poses, _ = model.fk(model.state_map(robot.joints, state[:-1], float(state[-1])))
        for name, path in paths.items():
            path[i] = rotation @ poses[name][:3]
            path[i, :, 3] += robot.pose.position_m

    result, bounds = {}, []
    for name, path in paths.items():
        vertices = np.ascontiguousarray(np.vstack(meshes[name]).T)
        minima = np.full(len(path), np.inf)
        low, high = np.empty((2, len(path), 3))
        chunk = max(1, 131072 // vertices.shape[1])
        for i in range(0, len(path), chunk):
            select = slice(i, i + chunk)
            frames = path[select]
            world = frames[:, :, :3] @ vertices + frames[:, :, 3:]
            low[select], high[select] = world.min(2), world.max(2)
            xy = plane.as_matrix()[:2] @ (world - np.asarray(support.pose.position_m)[:, None])
            minima[select] = np.min(
                world[:, 2], axis=1, where=(abs(xy) <= footprint[:, None]).all(1), initial=np.inf
            )
        bounds.append((low, high))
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
    distances, reach = {}, []
    previous = np.maximum(0, np.searchsorted(times_s, times_s - 0.10, side="right") - 1)
    closing = states[previous, -1] - states[:, -1] > 0.01
    if len(links) == 2 and targets and closing.any():
        assets = {a.name: a for a in scene.assets}
        for obj in scene.instances:
            if obj.name not in targets:
                continue
            _, parts = geometry(assets[obj.asset])
            if not parts:
                continue
            pts = (
                Rotation.from_quat(obj.pose.quaternion_xyzw).apply(
                    np.vstack([v.vertices for v in parts])
                )
                + obj.pose.position_m
            )
            a, b = pts.min(0), pts.max(0)
            distances[obj.name] = np.stack(
                [
                    np.linalg.norm(np.maximum(0, np.maximum(a - hi, lo - b)), axis=1)
                    for lo, hi in bounds
                ]
            )
    if distances:
        best = np.stack([d.max(0) for d in distances.values()])
        windows = np.flatnonzero(np.diff(np.r_[False, closing, False])).reshape(-1, 2)
        for start, end in windows[:12]:
            section = best[:, start:end]
            j, k = np.unravel_index(section.argmin(), section.shape)
            name = list(distances)[j]
            reach.append(
                dict(
                    nearest_seed_item=name,
                    time_s=round(float(times_s[start + k]), 5),
                    gap_lower_mm=(1000 * distances[name][:, start + k]).round(2).tolist(),
                )
            )
    return {
        "reset_reach": reach,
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
    dt = np.diff(np.r_[0, times])
    for i, subject in enumerate(subjects):
        for j, target in enumerate(filters):
            pair = values[:, i, j]
            active = pair[:, 4] > 0
            if not active.any():
                continue
            depth_index = int(pair[:, 3].argmax())
            forces = np.linalg.norm(pair[:, :3], axis=1)
            force_index = int(forces.argmax())
            spans = contact_windows(active)
            duration = [(float(times[a]), float(times[min(b, len(times) - 1)])) for a, b in spans]
            result.append(
                {
                    "subject": str(subject),
                    "other": str(target),
                    "penetration_max_m": float(pair[depth_index, 3]),
                    "penetration_time_s": float(times[depth_index]),
                    "penetration_p95_m": float(np.quantile(pair[active, 3], 0.95)),
                    "contact_samples": int(active.sum()),
                    "penetrating_samples": int((pair[:, 3] > 0).sum()),
                    "depth_duration_s": {
                        str(depth): float(dt[pair[:, 3] > depth].sum())
                        for depth in (0.0001, 0.0005, 0.001)
                    },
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


def execution_io(scene: SceneSpec, trace) -> dict:
    """Read-only wiring/tracking facts; contact or tracking errors are not causal labels."""
    from demo2eval.adapters.robots.description import describe
    from demo2eval.adapters.robots.gripper import gripper_adapter
    from demo2eval.simulation.predicates import trajectory_rmse

    needed = {"time_s", "joint_rad", "command_joint_rad", "applied_joint_target_rad"}
    if not needed <= set(trace):
        return {"available": False, "reason": "command/native readback arrays not recorded"}
    times = trace["time_s"]
    requested, applied, measured = (
        trace[key] for key in ("command_joint_rad", "applied_joint_target_rad", "joint_rad")
    )
    if requested.shape != applied.shape or requested.shape != measured.shape:
        raise ValueError("command/applied/readback channel dimensions differ")
    result = {
        "available": True,
        "requested_to_applied_joint_max_rad": float(np.max(np.abs(requested - applied))),
        "joint_target_readback_rmse_rad": trajectory_rmse(times, applied, measured).tolist(),
        "scope": "recorded command binding and execution deviation; "
        "no fitted parameters or causal verdict",
    }
    keys = {"robot_names", "gripper_position_si", "gripper_limits_si", "command_gripper_normalized"}
    if not keys <= set(trace):
        result["grippers"] = {"available": False, "reason": "finger trace not recorded"}
        return result
    robots = {r.name: r for r in scene.robots}
    names = list(map(str, trace["robot_names"]))
    if set(names) != set(robots):
        raise ValueError("native robot readback identities differ from scene")
    grippers = {}
    for i, name in enumerate(names):
        try:
            description = describe(robots[name])
            if "gripper_joint_names" in trace:
                joints = list(map(str, trace["gripper_joint_names"][i]))
            elif (
                not any(f.curve for f in description.fingers)
                and len({(f.closed, f.open) for f in description.fingers}) == 1
            ):
                joints = [f.joint for f in description.fingers]
            else:
                grippers[name] = {"available": False, "reason": "finger order not recorded"}
                continue
            actual = gripper_adapter(description).measured(
                joints, trace["gripper_position_si"][:, i], trace["gripper_limits_si"][i]
            )
            target = trace["command_gripper_normalized"][:, i]
            early = times <= times[0] + 1
            grippers[name] = {
                "available": True,
                "initial_target": float(target[0]),
                "initial_readback": float(actual[0]),
                "target_readback_rmse": float(trajectory_rmse(times, target, actual)),
                "first_second_target_error_max": float(
                    np.max(np.abs(target[early] - actual[early]))
                ),
                "interpretation": "requested-target tracking, not source-real agreement; "
                "contact, reset/geometry and controller response remain competing causes",
            }
        except (ValueError, OSError, KeyError) as error:
            grippers[name] = {"available": False, "reason": str(error)}
    result["grippers"] = grippers
    return result


def diagnose(
    scene_path: Path, rollout: Path, *, support: str | None = None, limit: int = 6
) -> dict:
    scene = read_contract(scene_path, SceneSpec)
    report = yaml.safe_load((rollout / "replay.yaml").read_text())
    with np.load(rollout / "replay.npz", allow_pickle=False) as data:
        trace = dict(data)
    times, poses, names = trace["time_s"], trace["objects_pose"], trace["object_names"]
    if scene.task.kind == "diagnostic" and not len(names) and "context_body_pose" in trace:
        poses, names = trace["context_body_pose"], trace["context_body_names"]
    if len(times) < 2 or np.any(np.diff(times) <= 0) or not np.isfinite(poses).all():
        raise ValueError("diagnosis needs a finite, strictly timed physical trajectory")
    if poses.shape != (len(times), len(names), 7):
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
    for i, name in enumerate(names):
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
    from demo2eval.simulation.components import _decompose

    try:
        if expected is None or report.get("episode") != scene.case:
            raise ValueError("task decomposition requires the exact captured native scene")
        components = _decompose(scene, report, trace)
    except (ValueError, KeyError, OSError) as error:
        components = {"available": False, "reason": str(error)}
    return {
        "episode": scene.case,
        "scope": "offline diagnostics; evaluator truth must not enter policy observations",
        "scene_attestation": "verified" if expected else "legacy rollout; caller-supplied scene",
        "mode": report["mode"],
        "task_outcome": report["task_outcome"],
        "objects": objects,
        "contact_peaks": contact_summary(trace, limit),
        "contact_evidence_scope": {
            "subjects": list(map(str, trace["contact_object_names"])),
            "filters": list(map(str, trace["contact_filter_names"])),
            "cooking_valid": report.get("collision_cooking", {}).get("valid"),
            "boundaries_valid": report.get("asset_collision_boundaries", {}).get("valid"),
            "task_instances_missing_from_shape_audit": sorted(
                set(report.get("task_collision_instances", {}))
                - set(report.get("collision_cooking", {}).get("instances", {}))
            ),
            "interpretation": "Positive separation is not penetration. Depth bands are "
            "diagnostic durations, not acceptance limits. Check shape equality, temporal "
            "persistence, contact images and thin-object scale together.",
            "limits": "Only recorded subject/filter pairs are observed; absent contacts "
            "do not prove absence of tunneling, self collision or visual interpenetration. "
            "Collision-model verification is distinct from contact quality and task success. "
            "The first contact cessation is not a drop or a completed grasp release; "
            "inspect per-actor finger contacts, support, pose and subsequent motion together.",
        },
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
        "execution_io": execution_io(scene, trace),
        "interpretation": "Diagnostic thresholds never change frozen task predicates.",
        "first_interaction": next(
            iter(components.get("actor_contacts", {}).get("events", ())), None
        ),
        "task_components": components,
    }
