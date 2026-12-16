from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import OPEN_BUCKET_PROTOCOLS, SceneSpec, read_contract
from demo2eval.reconstruction.geometry import contains_points, geometry
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.contact_analysis import contact_evidence


def actor_contacts(scene, trace, tracks=None):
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
    filters = set(map(str, trace["contact_filter_names"]))
    fingers, palms, unknown = {}, {}, {}
    for robot in scene.robots:
        try:
            description = describe(robot)
            joints = {
                j.attrib["name"]: j
                for j in ET.fromstring(description.urdf.read_bytes()).findall("joint")
            }
            digits = [joints[f.joint] for f in description.fingers]
            # A single motor can drive both pads through a linkage.
            pads = description.contact_links or [j.find("child").attrib["link"] for j in digits]
            links = [f"{robot.name}/{pad}" for pad in pads]
            if len(links) < 2:
                raise ValueError("declare contact_links for a single-driver gripper")
            if not set(links) <= filters:
                raise ValueError("physical finger filters are not fully recorded")
            fingers[robot.name] = links
            parents = {j.find("parent").attrib["link"] for j in digits}
            if len(parents) == 1:
                palms[robot.name] = robot.name + "/" + parents.pop()
        except (ValueError, OSError, KeyError, ImportError) as error:
            unknown[robot.name] = str(error)

    subjects = scene.task.objects or tuple(trace.get("contact_object_names", ()))
    return {
        "available": True,
        **contact_evidence(trace, fingers, subjects, palms, tracks),
        "unknown_robots": unknown,
        "active_task_robot": scene.task.active_robot,
        "scope": "Observed positive-force/contact-count intervals and contact-conditioned motion. "
        "No contact-duration gate or grasp/success label; compare with source images "
        "and task intent.",
    }


def rim_approach(times, poses, rack, half_length, seating, *, events=(), trace=None):
    """First descending tip sample at an opening in the moving rack frame."""
    inverse = Rotation.from_quat(rack[:, 3:]).inv()
    direction = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, :, 2]
    tip = poses[:, :3] - half_length * direction
    local = inverse.apply(tip - rack[:, :3])
    above = local[:, 2] > seating.rim_z_m
    crossings = np.flatnonzero(above[:-1] & ~above[1:])
    if not crossings.size:
        return None
    i = int(crossings[0])
    offsets = local[i, :2] - np.asarray(seating.slots_xy_m)
    idx = int(np.argmin(np.linalg.norm(offsets, axis=1)))
    result = dict(
        time_s=round(float(times[i]), 6),
        slot=idx,
        tip_offset_xy_mm=(1000 * offsets[idx]).round(3).tolist(),
        radial_mm=round(float(1000 * np.linalg.norm(offsets[idx])), 3),
    )
    anchors = [
        event["unsupported_load"]
        for event in events
        if "unsupported_load" in event
        and event["unsupported_load"]["sample"] < i
        and event["end_s"] >= times[i]
    ]
    if len(anchors) == 1 and trace is not None:
        start = anchors[0]["sample"]
        j = list(trace["link_names"]).index(anchors[0]["palm"])
        hand = trace["link_pose_m_xyzw"][[start, i], j]
        first, last = Rotation.from_quat(hand[:, 3:])
        predicted = (last * first.inv()).apply(tip[start] - hand[0, :3]) + hand[1, :3]
        drift = inverse[i].apply(tip[i] - predicted)[:2]
        result.update(
            unsupported_since_s=round(float(times[start]), 6),
            rigid_offset_xy_mm=(1000 * (offsets[idx] - drift)).round(3).tolist(),
            carry_drift_xy_mm=(1000 * drift).round(3).tolist(),
        )
    return result


def task_components(scene_path: Path, rollout: Path) -> dict:
    scene = read_contract(scene_path, SceneSpec)
    report = yaml.safe_load((rollout / "replay.yaml").read_text())
    if report.get("scene_sha256") != digest(scene_path) or report.get("episode") != scene.case:
        raise ValueError("task decomposition requires the exact captured native scene")
    with np.load(rollout / "replay.npz", allow_pickle=False) as data:
        return _decompose(scene, report, dict(data))


def _motion_window(scene, trace, poses):
    task = scene.task
    if task.kind in {"diagnostic", "pickup", "press"}:
        return None
    times = trace["time_s"]
    start = max(0, times.searchsorted(times[-1] - task.stable_s, side="right") - 1)
    clock = times[start:]
    targets = task.settling_bodies
    bodies = {}
    for names, key in (
        ("object_names", "objects_velocity"),
        ("context_body_names", "context_body_velocity"),
    ):
        if key in trace:
            bodies.update(
                zip(map(str, trace[names]), trace[key][start:].swapaxes(0, 1), strict=True)
            )
    if not targets or set(targets) - (bodies.keys() & poses.keys()):
        return None
    v = np.stack([bodies[name] for name in targets])
    if v.shape != (len(targets), len(clock), 6) or not np.isfinite(v).all():
        return None
    speeds = np.linalg.norm(v.reshape(len(targets), len(clock), 2, 3), axis=3)
    moving = (speeds > [task.velocity_limit_m_s, task.angular_limit_rad_s]).any(axis=2)
    last = {k: float(clock[r][-1]) for k, r in zip(targets, moving, strict=True) if r.any()}
    complete = clock[-1] - clock[0] >= task.stable_s and np.all(
        np.diff(clock) <= scene.physics_dt_s + 1e-9
    )
    frozen = [name for name in last if complete and np.all(poses[name][start:] == poses[name][-1])]
    return dict(
        required_s=task.stable_s,
        last_motion_s=last,
        unchanged_pose_above_limit=frozen,
        stabilization=scene.solver.stabilization,
        passed=bool(complete and not last),
    )


def _decompose(scene, report, trace):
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
    contacts = actor_contacts(scene, trace, body)
    if scene.task.kind == "hang":
        from demo2eval.simulation.hanging import approach

        approach(scene.task, body, contacts.get("events", ()), times)
    if scene.task.kind == "insert":
        for name, row in objects.items():
            row["rim_approach"] = rim_approach(
                times,
                body[name],
                body[scene.task.container],
                assets[name].dimensions_m[2] / 2,
                scene.task.seating,
                trace=trace,
                events=(e for e in contacts.get("events", ()) if e["subject"] == name),
            )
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
    if release is False and scene.task.kind not in {"pickup", "press", "diagnostic"}:
        failures.append("release")
    return {
        "version": "native-task-components-1",
        "episode": scene.case,
        "task_kind": scene.task.kind,
        "execution_profile": report.get("execution_profile"),
        "native_task_success": report["task_outcome"]["success"],
        "objects": objects,
        "joints": joints,
        "actor_contacts": contacts,
        "released_at_end": release,
        "failure_components": failures,
        "motion_window": _motion_window(scene, trace, body),
        "scope": "The motion window verifies speed only. The native task outcome also requires "
        "the task-specific conditions throughout the interval.",
    }
