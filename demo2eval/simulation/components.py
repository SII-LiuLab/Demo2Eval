"""Read-only task decomposition from attested native trajectories; no new success labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import OPEN_BUCKET_PROTOCOLS, SceneSpec, read_contract
from demo2eval.reconstruction.geometry import contains_points, geometry
from demo2eval.runtime.provenance import digest


def actor_contacts(scene, trace):
    """Named finger/support intervals, not a learned grasp or task-success predicate."""
    import xml.etree.ElementTree as ET

    from demo2eval.adapters.robots.description import describe

    required = {
        "contacts_force_xyz_N_depth_m_count",
        "contact_object_names",
        "contact_filter_names",
    }
    if not required <= trace.keys():
        return {"available": False, "reason": "named native contact trace missing"}
    times = trace["time_s"]
    force = trace["contacts_force_xyz_N_depth_m_count"]
    subjects = list(map(str, trace["contact_object_names"]))
    filters = list(map(str, trace["contact_filter_names"]))
    names = list(map(str, trace["object_names"]))
    fingers, unknown = {}, {}
    for robot in scene.robots:
        try:
            description = describe(robot)
            joints = {
                j.attrib["name"]: j.find("child").attrib["link"]
                for j in ET.fromstring(description.urdf.read_bytes()).findall("joint")
            }
            links = [robot.name + "/" + joints[f.joint] for f in description.fingers]
            if not links or not set(links) <= set(filters):
                raise ValueError("physical finger filters are not fully recorded")
            fingers[robot.name] = [filters.index(link) for link in links]
        except (ValueError, OSError, KeyError, ImportError) as error:
            unknown[robot.name] = str(error)

    def spans(mask):
        edges = np.diff(np.r_[False, mask, False].astype(int))
        windows = [
            {"start_s": float(times[a]), "end_s": float(times[min(b, len(times) - 1)])}
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
        ]
        return sorted(windows, key=lambda w: w["end_s"] - w["start_s"], reverse=True)[:6]

    objects = {}
    for name in scene.task.objects:
        if name not in subjects:
            continue
        i = subjects.index(name)
        observed = (force[:, i, :, 4] > 0) & (np.linalg.norm(force[:, i, :, :3], axis=-1) > 0)
        actors = {}
        for robot, indices in fingers.items():
            all_ = observed[:, indices].all(1)
            any_ = observed[:, indices].any(1)
            actors[robot] = {
                "finger_filters": [filters[k] for k in indices],
                "any_finger_contact_s": float(np.trapz(any_.astype(float), times)),
                "all_fingers_contact_s": float(np.trapz(all_.astype(float), times)),
                "all_finger_intervals": spans(all_),
                "first_contact_s": float(times[np.flatnonzero(any_)[0]]) if any_.any() else None,
                "last_contact_s": float(times[np.flatnonzero(any_)[-1]]) if any_.any() else None,
                "max_lift_during_all_finger_contact_m": float(
                    (
                        trace["objects_pose"][all_, names.index(name), 2]
                        - trace["objects_pose"][0, names.index(name), 2]
                    ).max()
                )
                if all_.any()
                else None,
            }
        supports = {
            label: spans(observed[:, j])
            for j, label in enumerate(filters)
            if label != name
            and not any(label.startswith(r.name + "/") for r in scene.robots)
            and observed[:, j].any()
        }
        objects[name] = {"actors": actors, "supports": supports}
    return {
        "available": True,
        "objects": objects,
        "unknown_robots": unknown,
        "active_task_robot": scene.task.active_robot,
        "scope": "Observed positive-force/contact-count intervals and contact-conditioned motion. "
        "No contact-duration gate or grasp/success label; compare with source images "
        "and task intent.",
    }


def task_components(scene_path: Path, rollout: Path) -> dict:
    scene = read_contract(scene_path, SceneSpec)
    report = yaml.safe_load((rollout / "replay.yaml").read_text())
    if report.get("scene_sha256") != digest(scene_path) or report.get("episode") != scene.case:
        raise ValueError("task decomposition requires the exact captured native scene")
    with np.load(rollout / "replay.npz", allow_pickle=False) as data:
        trace = {k: data[k] for k in data.files}
    names = list(map(str, trace["object_names"]))
    times, poses, velocities = trace["time_s"], trace["objects_pose"], trace["objects_velocity"]
    if len(times) < 2 or np.any(np.diff(times) <= 0) or not np.isfinite(poses).all():
        raise ValueError("task decomposition requires finite poses and ordered native times")
    body = {n: poses[:, j] for j, n in enumerate(names)}
    body.update(
        {
            str(n): trace["context_body_pose"][:, j]
            for j, n in enumerate(trace.get("context_body_names", []))
        }
    )
    definitions = {a.name: a for a in scene.assets}
    assets = {i.name: definitions[i.asset] for i in scene.instances}
    objects = {}
    for name in scene.task.objects:
        j = names.index(name)
        v, w = (
            float(np.linalg.norm(velocities[-1, j, :3])),
            float(np.linalg.norm(velocities[-1, j, 3:])),
        )
        objects[name] = {
            "max_lift_m": float((poses[:, j, 2] - poses[0, j, 2]).max()),
            "final_speed_m_s": v,
            "final_angular_speed_rad_s": w,
            "final_still": v <= scene.task.velocity_limit_m_s
            and w <= scene.task.angular_limit_rad_s,
        }
    if scene.task.kind == "contain":
        container = body[scene.task.container]
        cavity = assets[scene.task.container]
        inverse = Rotation.from_quat(container[:, 3:]).inv()
        rim = cavity.dimensions_m[2] / 2
        for name, row in objects.items():
            pose = body[name]
            centers = inverse.apply(pose[:, :3] - container[:, :3])
            if cavity.shape == "bucket":
                opening = np.linalg.norm(centers[1:, :2], axis=1) < (
                    cavity.dimensions_m[0] / 2 - cavity.parameters["wall_m"]
                )
            else:
                opening = (abs(centers[1:, 0]) < cavity.parameters["slot_length_m"] / 2) & (
                    abs(centers[1:, 1]) < cavity.parameters["slot_width_m"] / 2
                )
            crossed = (centers[:-1, 2] >= rim) & (centers[1:, 2] < rim) & opening
            vertices = (
                Rotation.from_quat(pose[-1, 3:]).apply(geometry(assets[name])[0].vertices.copy())
                + pose[-1, :3]
            )
            local = inverse[-1].apply(vertices - container[-1, :3])
            if scene.task.predicate_version in OPEN_BUCKET_PROTOCOLS:
                local = np.vstack((local[local[:, 2] <= rim], centers[-1]))
            tolerance = scene.task.boundary_tolerance_m or 0.0
            if scene.task.predicate_version == "geometry-float32-2":
                tolerance = 8 * float(np.finfo(np.float32).eps)
            inside = contains_points(cavity, local, margin_m=-tolerance)
            row.update(
                entered=bool(crossed.any()),
                contained=bool(inside.all()),
                outside_points=int((~inside).sum()),
                center_in_cavity=bool(
                    contains_points(cavity, centers[-1:], margin_m=-tolerance)[0]
                ),
            )
    joints = {}
    for joint in scene.joints:
        if joint.parent not in body or joint.child not in body:
            continue
        parent, child = body[joint.parent], body[joint.child]
        local = Rotation.from_quat(parent[:, 3:]).inv().apply(child[:, :3] - parent[:, :3])
        axis = Rotation.from_quat(joint.parent_frame.quaternion_xyzw).apply(
            np.eye(3)["XYZ".index(joint.axis)]
        )
        displacement = (local - joint.parent_frame.position_m) @ axis
        joints[joint.name] = {
            "minimum_displacement_m": float(displacement.min()),
            "maximum_displacement_m": float(displacement.max()),
            "maximum_compression_m": float((-displacement).max()),
        }
    release = None
    if {"gripper_position_si", "gripper_joint_names"} <= trace.keys():
        from demo2eval.adapters.robots.description import describe
        from demo2eval.adapters.robots.gripper import gripper_adapter

        robots = {r.name: r for r in scene.robots}
        release = all(
            gripper_adapter(describe(robots[str(name)])).predicate(
                list(map(str, trace["gripper_joint_names"][i])),
                trace["gripper_position_si"][-1, i],
            )
            >= 0.8
            for i, name in enumerate(trace["robot_names"])
        )
    placed = report.get("predicate_protocol", {}).get("placement")
    failures = [
        name + ":" + key
        for name, row in objects.items()
        for key in (("entered", "contained") if placed else ("entered", "contained", "final_still"))
        if row.get(key) is False and scene.task.kind not in {"pickup", "press"}
    ]
    if placed:
        failures.extend(
            key
            for key, value in placed["checks"].items()
            if key in {"released", "bucket_supported"} and not value
        )
    if release is False and scene.task.kind not in {"pickup", "press"}:
        failures.append("release")
    return {
        "version": "native-task-components-1",
        "episode": scene.case,
        "task_kind": scene.task.kind,
        "execution_profile": report.get("execution_profile"),
        "native_task_success": report["task_outcome"]["success"],
        "objects": objects,
        "joints": joints,
        "actor_contacts": actor_contacts(scene, trace),
        "released_at_end": release,
        "failure_components": failures,
        "stability_window_verified": False,
        "scope": "Final geometry and native trace diagnostics. Native task outcome remains "
        "authoritative; final stillness does not establish the complete stable-time window.",
    }
