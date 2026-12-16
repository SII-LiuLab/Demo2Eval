from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml

from demo2eval.adapters.datasets import (
    camera_times as recorded_camera_times,
)
from demo2eval.adapters.datasets import (
    command_timeline,
    content_fingerprint,
    measured_states,
    presentation_rate,
    read_episode,
    recording_origin,
)
from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter
from demo2eval.adapters.datasets.video import VideoWriter
from demo2eval.domain.time import MeasuredTrajectory
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.audit import (
    PhysicsAudit,
    asset_collision_boundaries,
    camera_clipping_settings,
    rigid_body_dynamics,
    rigid_ccd_settings,
    solver_settings,
    verify_collision_cooking,
)
from demo2eval.simulation.capture import capture_rgb
from demo2eval.simulation.predicates import trajectory_rmse


class ContactArchive:
    """Spool each tick's exact impulse rows and stream the existing NPZ evidence format."""

    widths = {"normal": 10, "friction": 9}

    def __init__(self, stack, directory):
        self.files = {key: stack.enter_context(TemporaryFile(dir=directory)) for key in self.widths}
        self.counts = dict.fromkeys(self.widths, 0)

    def append(self, stamp, impulses):
        for key, output in self.files.items():
            points = impulses[key]
            if len(points):
                rows = np.column_stack((np.full(len(points), stamp), points))
                if rows.shape[1] != self.widths[key] or rows.dtype != np.dtype(float):
                    raise ValueError(
                        "native contact archive rows differ from their declared layout"
                    )
                output.write(rows.tobytes())
                self.counts[key] += len(rows)

    def save(self, output, subjects, filters):
        from demo2eval.simulation.progress import advance

        staged = output.with_suffix(".npz.part")
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as packet:
            for key, source in self.files.items():
                source.seek(0)
                with packet.open(f"{key}_impulses.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array_header_2_0(
                        member,
                        {
                            "descr": np.dtype(float).str,
                            "fortran_order": False,
                            "shape": (self.counts[key], self.widths[key]),
                        },
                    )
                    while chunk := source.read(8 * 1024 * 1024):
                        member.write(chunk)
                        advance("writing_contact_archive")
            for key, names in (("subjects", subjects), ("filters", filters)):
                with packet.open(f"{key}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asarray(names), allow_pickle=False)
        staged.replace(output)


def keyframe_indices(times: np.ndarray, count: int, until_s: float | None = None) -> set[int]:
    available = np.arange(len(times)) if until_s is None else np.flatnonzero(times <= until_s)
    if not len(available):
        return set()
    selected = np.linspace(0, len(available) - 1, min(count, len(available))).astype(int)
    return set(map(int, available[selected]))


def run(
    environment,
    output: Path,
    raw: Path,
    source: str = "wire",
    capture: bool = True,
    gripper_source: str | None = None,
    frames_per_camera: int | None = None,
    diagnostic_until_s: float | None = None,
    capture_buffers: bool = False,
):
    if frames_per_camera is not None and (frames_per_camera < 1 or not capture):
        raise ValueError("diagnostic keyframes need a positive count and enabled capture")
    if capture_buffers and (not capture or frames_per_camera is not None):
        raise ValueError("dense buffers require complete capture without keyframe sampling")
    spec = environment.spec
    import os

    from demo2eval.simulation.audit import require_hard_servo

    require_hard_servo(spec, source)

    episode = raw if raw.is_file() else NpyMp4Adapter().select_episode(raw, spec.case)
    bindings = (
        Path(os.environ["DEMO2EVAL_EVIDENCE_BINDINGS"])
        if os.environ.get("DEMO2EVAL_EVIDENCE_BINDINGS")
        else None
    )
    evidence = read_episode(episode, bindings=bindings)
    if evidence.episode != spec.case:
        raise ValueError("recording identity differs from the declared scene case")
    source_hashes = {str(path): digest(path) for path in evidence.input_files}
    timelines = {
        r.name: MeasuredTrajectory(command_timeline(evidence, r.name, "state"))
        if source == "state-trajectory"
        else command_timeline(evidence, r.name, source)
        for r in spec.robots
    }
    gripper_timelines = {
        r.name: command_timeline(evidence, r.name, gripper_source)
        for r in spec.robots
        if gripper_source is not None
    }
    all_timelines = [*timelines.values(), *gripper_timelines.values()]
    cameras = {s.name: s for s in evidence.streams if s.kind == "rgb"}
    for robot in spec.robots:
        units = timelines[robot.name].units
        if units != ("rad",) * len(robot.joints) + ("normalized_opening",) * len(
            robot.gripper_channels
        ):
            raise ValueError("native targets require explicitly mapped radian and opening channels")
    origin = recording_origin(evidence, all_timelines)
    command_duration = max(
        float(t.times_s[-1].max() + (t.origin_ns - origin) * 1e-9) for t in all_timelines
    )
    source_label = (
        "offline_measured_state_trajectory_dynamics"
        if source == "state-trajectory"
        else ("sampled_wire_command_dynamics" if source == "wire" else f"{source}_target_dynamics")
    )
    if gripper_source is not None:
        source_label += f"_with_{gripper_source}_gripper"
    camera_times = {name: recorded_camera_times(evidence, name, origin) for name in cameras}
    duration = float(max(command_duration, max(t[-1] for t in camera_times.values())))
    source_duration = duration
    if diagnostic_until_s is not None:
        if (
            not np.isfinite(diagnostic_until_s)
            or diagnostic_until_s <= 0
            or (capture and frames_per_camera is None)
        ):
            raise ValueError(
                "a diagnostic cutoff needs positive seconds and no capture or explicit keyframes"
            )
        duration = min(duration, diagnostic_until_s)

    image_indices = {name: 0 for name in cameras}
    capture_times = {name: [] for name in cameras}
    captured_indices = {name: [] for name in cameras}
    camera_poses = {name: [] for name in cameras}
    keyframe_images = {name: [] for name in cameras}
    keyframe_ids = {name: [] for name in cameras}
    sparse_indices = {
        name: keyframe_indices(camera_times[name], 24, diagnostic_until_s) for name in cameras
    }
    selected = (
        {
            name: keyframe_indices(camera_times[name], frames_per_camera, diagnostic_until_s)
            for name in cameras
        }
        if frames_per_camera is not None
        else None
    )
    writers = {}
    trace_times = []
    joints = []
    grippers = []
    gripper_targets = []
    contact_trace = []
    object_poses = []
    object_velocity = []
    asset_by_name = {a.name: a for a in spec.assets}
    context_names = tuple(
        i.name
        for i in spec.instances
        if i.name not in spec.task.objects
        and (asset_by_name[i.asset].dynamic or i.name in spec.task.containers)
    )
    context_poses, context_velocity = [], []
    targets = []
    applied_targets = []
    target_velocities = []
    measured = {r.name: measured_states(evidence, r.name, origin) for r in spec.robots}
    states = {name: value[1] for name, value in measured.items()}
    state_times = {name: value[0] for name, value in measured.items()}
    started = time.monotonic()
    last_progress = -1
    from demo2eval.simulation.progress import advance

    environment.reset(seed=[0])
    advance("scene_reset", force=True)
    boundaries = asset_collision_boundaries(environment.stage, environment.spec)
    if spec.assets and not boundaries["valid"]:
        bad = [name for name, row in boundaries["assets"].items() if not row["valid"]]
        raise ValueError(f"loaded collision/material boundary differs from the scene: {bad}")
    collision_cooking = verify_collision_cooking(environment, output)
    dynamics = rigid_body_dynamics(environment)
    if not dynamics["valid"]:
        raise ValueError("native mass or inertia differs from the authored physics")
    solver_readback = solver_settings(environment.stage, spec.solver)
    if not solver_readback["valid"]:
        raise ValueError(f"native solver differs from its declared protocol: {solver_readback}")
    rigid_ccd = rigid_ccd_settings(environment)
    if not rigid_ccd["valid"]:
        raise ValueError(f"native rigid-body CCD differs from its declared protocol: {rigid_ccd}")
    camera_clipping = camera_clipping_settings(environment)
    if not camera_clipping["valid"]:
        raise ValueError(
            f"native camera bounds differ from their declared protocol: {camera_clipping}"
        )
    from demo2eval.simulation.contacts import ContactRecorder, configured_subjects

    sorting = spec.task.kind == "sort"
    measure_load = spec.task.kind in {"sort", "hang", "sequence"}
    contacts = ContactRecorder(
        environment,
        (spec.task.objects + spec.task.containers) if measure_load else configured_subjects(),
    )
    if measure_load:
        environment.task_contacts = contacts
        membership = []
    from demo2eval.simulation.interaction import InteractionRecorder

    link_recorder = InteractionRecorder(environment)
    interaction_inventory = link_recorder.inventory(output.parent / "interaction-colliders.json")
    capture_contacts = os.environ.get("DEMO2EVAL_CAPTURE_CONTACT_POINTS") == "1"
    classes = spec.semantic_classes
    semantic_indices = {
        n: set(np.linspace(0, s.samples - 1, 32).astype(int))
        | set(np.linspace(0, s.samples - 1, 4).astype(int))
        for n, s in cameras.items()
    }
    labels = {n: [] for n in cameras}
    instance_labels = {n: [] for n in cameras}
    label_indices = {n: [] for n in cameras}
    outcome = {"success": False, "reason": "recording_end"}
    initial_hold = {r.name: np.r_[r.initial_joint_rad, r.initial_gripper] for r in spec.robots}
    capture_profile = {"batches": 0, "camera_frames_read": 0, "rgb_wall_s": 0.0, "wall_s": 0.0}
    event_images = {n: [] for n in cameras}
    event_times, event_names = [], []
    event_seen = set()
    robot_filters = {
        robot.name: [
            i for i, name in enumerate(contacts.filters) if name.startswith(robot.name + "/")
        ]
        for robot in spec.robots
    }
    task_subjects = [i for i, name in enumerate(contacts.names) if name in spec.task.objects]

    def capture_event(name):
        if not capture or name in event_seen:
            return
        before = environment.elapsed_s
        pixels = capture_rgb(environment, tuple(cameras))
        if environment.elapsed_s != before:
            raise RuntimeError("event rendering advanced physical time")
        for camera in cameras:
            event_images[camera].append(pixels[camera][..., :3].copy())
        event_times.append(before)
        event_names.append(name)
        event_seen.add(name)

    def capture_due():
        if not capture:
            return
        due = []
        for name in cameras:
            while image_indices[name] < len(camera_times[name]) and (
                camera_times[name][image_indices[name]] <= environment.elapsed_s + 1e-9
            ):
                index = image_indices[name]
                image_indices[name] += 1
                if selected is None or index in selected[name]:
                    due.append((name, index))
        if not due:
            return
        capture_started = time.monotonic()
        names = tuple(dict.fromkeys(name for name, _index in due))
        observation = capture_rgb(environment, names)
        capture_profile["batches"] += 1
        capture_profile["camera_frames_read"] += len(names)
        capture_profile["rgb_wall_s"] += time.monotonic() - capture_started
        for name, index in due:
            frame = observation[name]
            camera_id = [s.name for s in spec.sensors].index(name)
            before_pose = environment.elapsed_s
            camera_poses[name].append(environment.capture_manager.pose(camera_id))
            if environment.elapsed_s != before_pose:
                raise RuntimeError("camera pose readback advanced physical time")
            if selected is not None or capture_buffers or index in semantic_indices[name]:
                camera_id = [s.name for s in spec.sensors].index(name)
                labels[name].append(environment.capture_manager.labels(camera_id, classes))
                instance_labels[name].append(
                    environment.capture_manager.labels(
                        camera_id, spec.task.objects, semantic_type="demo2eval_instance"
                    )
                )
                label_indices[name].append(index)
            if selected is None:
                writers[name].write(frame)
            if selected is not None or capture_buffers or index in sparse_indices[name]:
                keyframe_images[name].append(frame[..., :3].copy())
                keyframe_ids[name].append(index)
            capture_times[name].append(environment.elapsed_s)
            captured_indices[name].append(index)
        capture_profile["wall_s"] += time.monotonic() - capture_started

    with ExitStack() as points, ExitStack() as stack:
        archive = ContactArchive(points, output.parent) if capture_contacts else None
        if capture and frames_per_camera is None:
            for sensor in spec.sensors:
                fps = presentation_rate(evidence, sensor.name, source_duration)
                writer = VideoWriter(output.parent / f"{sensor.name}.mp4", sensor.resolution, fps)
                writers[sensor.name] = writer
                stack.callback(writer.close)
        stack.callback(advance, "closing_video", force=True)
        audit = PhysicsAudit(environment)
        stack.callback(audit.close)
        capture_due()
        while environment.elapsed_s <= duration:
            t = environment.elapsed_s
            actions = {
                name: timeline.sample(
                    t + (origin - timeline.origin_ns) * 1e-9, initial=initial_hold[name]
                )
                for name, timeline in timelines.items()
            }
            velocity = (
                {
                    name: timeline.velocity(t + (origin - timeline.origin_ns) * 1e-9)
                    for name, timeline in timelines.items()
                }
                if source == "state-trajectory"
                else None
            )
            for robot in spec.robots:
                if robot.name not in gripper_timelines:
                    continue
                timeline = gripper_timelines[robot.name]
                count = len(robot.gripper_channels)
                if count < 1:
                    raise ValueError("gripper override needs declared gripper channels")
                values = timeline.sample(
                    t + (origin - timeline.origin_ns) * 1e-9,
                    initial=initial_hold[robot.name],
                )
                actions[robot.name][-count:] = values[-count:]
                if velocity is not None:
                    velocity[robot.name][-count:] = 0
            outcome = environment.advance(actions, render=False, velocity=velocity)
            target_velocities.append(
                np.concatenate(
                    [
                        velocity[r.name][: len(r.joints)]
                        if velocity is not None
                        else np.zeros(len(r.joints))
                        for r in spec.robots
                    ]
                )
            )
            trace_times.append(environment.elapsed_s)
            link_recorder.read()
            joints.append(
                np.concatenate(
                    [
                        environment.robot_manager.get_joint(r)[0]
                        for r in environment.robot_manager.robot_list
                    ]
                )
            )
            targets.append(np.concatenate([actions[r.name][: len(r.joints)] for r in spec.robots]))
            applied_targets.append(
                np.concatenate([environment.last_applied_joint[r.name] for r in spec.robots])
            )
            grippers.append(
                [
                    environment.robot_manager.get_end_effector_real_val(r)[0]
                    for r in environment.robot_manager.robot_list
                ]
            )
            gripper_targets.append([actions[r.name][-1] for r in spec.robots])
            contact_trace.append(
                environment.task_forces if measure_load else contacts.read(spec.physics_dt_s)
            )
            if sorting:
                state = environment.evaluator.protocol["sorting"]
                membership.append(
                    [
                        [c in state["inside"][i] for c in spec.task.containers]
                        for i in spec.task.objects
                    ]
                )
            for robot, columns in robot_filters.items():
                interaction = contact_trace[-1][task_subjects][:, columns, :3]
                robot_force = np.linalg.norm(interaction, axis=-1).sum()
                contact_name = robot + ":first_task_contact"
                if robot_force >= spec.task.contact_force_min_n:
                    capture_event(contact_name)
                elif contact_name in event_seen:
                    capture_event(robot + ":first_task_contact_release")
            if environment.evaluator.protocol.get("press_actuation", {}).get("activated"):
                capture_event("physical_button_activation")
            if outcome.get("success"):
                capture_event("task_success")
            if archive is not None:
                archive.append(environment.elapsed_s, contacts.impulses(spec.physics_dt_s))
            measured_bodies = environment.last_evaluated_bodies
            context_only = tuple(name for name in context_names if name not in measured_bodies)
            bodies = (
                measured_bodies | environment.bodies(context_only)
                if context_only
                else measured_bodies
            )
            object_poses.append(
                [np.r_[bodies[n].position, bodies[n].quaternion_xyzw] for n in spec.task.objects]
            )
            object_velocity.append(
                [
                    np.r_[bodies[n].linear_velocity, bodies[n].angular_velocity]
                    for n in spec.task.objects
                ]
            )
            context_poses.append(
                [np.r_[bodies[n].position, bodies[n].quaternion_xyzw] for n in context_names]
            )
            context_velocity.append(
                [
                    np.r_[bodies[n].linear_velocity, bodies[n].angular_velocity]
                    for n in context_names
                ]
            )
            capture_due()
            progress = int(environment.elapsed_s / max(duration, 0.001) * 10)
            if progress != last_progress:
                print(
                    f"DEMO2EVAL dynamics {progress * 10}% t={environment.elapsed_s:.3f}", flush=True
                )
                last_progress = progress
        stack.close()  # Finish the camera writers and binding audit before archiving points.
        if audit.binding_report.get("valid") is not True:
            raise RuntimeError(f"native object-binding audit failed: {audit.binding_report}")
        if archive is not None:
            advance("writing_contact_archive", force=True)
            archive.save(output.parent / "contacts.npz", contacts.names, contacts.filters)
    advance("writing_evidence", force=True)
    times = np.asarray(trace_times)
    if spec.task.predicate_version == "released-bucket-1" and diagnostic_until_s is None:
        from demo2eval.simulation.predicates import released_bucket_outcome

        first = int(np.searchsorted(times, times[-1] - 0.05))
        outcome, detail = released_bucket_outcome(
            spec.task,
            environment.evaluator.placement,
            outcome["success"],
            contact_trace[first:],
            contacts.names,
            contacts.filters,
        )
        environment.evaluator.protocol["placement"] = detail
    q = np.asarray(joints)
    expected = []
    for robot in spec.robots:
        expected.append(
            np.column_stack(
                [
                    np.interp(times, state_times[robot.name], states[robot.name][:, j])
                    for j in range(len(robot.joints))
                ]
            )
        )
    reference_valid = np.ones(len(times), bool)
    for values in state_times.values():
        reference_valid &= (times >= values[0]) & (times <= values[-1])
    rmse = trajectory_rmse(
        times[reference_valid],
        np.concatenate(expected, axis=1)[reference_valid],
        q[reference_valid],
    )
    finger_limits = np.stack(
        [
            key.data.joint_pos_limits[0, native.gripper_joint_indices].cpu().numpy()
            for key, native in zip(
                environment.robot_manager.robot_key,
                environment.robot_manager.robot_list,
                strict=True,
            )
        ]
    )
    finger_span = finger_limits[..., 1] - finger_limits[..., 0]
    if np.any(finger_span <= 0):
        raise ValueError("selected coupled-finger adapter has invalid loaded limits")
    finger_positions = np.asarray(grippers)
    normalized = []
    for index in range(len(spec.robots)):
        key = environment.robot_manager.robot_key[index]
        native_robot = environment.robot_manager.robot_list[index]
        names = [key.joint_names[int(j)] for j in native_robot.gripper_joint_indices]
        normalized.append(
            environment.gripper_adapters[index].measured(
                names, finger_positions[:, index], finger_limits[index]
            )
        )
    normalized_grippers = np.column_stack(normalized)
    measured_grippers = np.column_stack(
        [np.interp(times, state_times[r.name], measured[r.name][2][:, 0]) for r in spec.robots]
    )
    gripper_rmse = trajectory_rmse(
        times[reference_valid],
        measured_grippers[reference_valid],
        normalized_grippers[reference_valid],
    )
    arrays = {
        **link_recorder.arrays(),
        "time_s": times,
        "joint_rad": q,
        "joint_reference_valid": reference_valid,
        "command_joint_rad": np.asarray(targets),
        "applied_joint_target_rad": np.asarray(applied_targets),
        "target_joint_velocity_rad_s": np.asarray(target_velocities),
        "gripper_position_si": finger_positions,
        "observed_gripper_normalized": normalized_grippers,
        "gripper_limits_si": finger_limits,
        "gripper_joint_units": np.asarray(
            [[f.unit for f in d.fingers] for d in environment.embodiments]
        ),
        "gripper_joint_names": np.asarray(
            [
                [key.joint_names[int(j)] for j in native.gripper_joint_indices]
                for key, native in zip(
                    environment.robot_manager.robot_key,
                    environment.robot_manager.robot_list,
                    strict=True,
                )
            ]
        ),
        **(
            {"gripper_position_m": finger_positions, "gripper_limits_m": finger_limits}
            if all(f.unit == "m" for d in environment.embodiments for f in d.fingers)
            else {}
        ),
        "robot_names": np.array([r.name for r in spec.robots]),
        "joint_channels": np.array([f"{r.name}/{name}" for r in spec.robots for name in r.joints]),
        "command_gripper_normalized": np.asarray(gripper_targets),
        "contacts_force_xyz_N_depth_m_count": np.asarray(contact_trace),
        "contact_object_names": np.asarray(contacts.names),
        "contact_filter_names": np.asarray(contacts.filters),
        "objects_pose": np.asarray(object_poses),
        "objects_velocity": np.asarray(object_velocity),
        **(
            {
                "sorting_membership": np.asarray(membership, dtype=bool),
                "sorting_containers": np.asarray(spec.task.containers),
            }
            if sorting
            else {}
        ),
        "object_names": np.asarray(spec.task.objects),
        "context_body_names": np.asarray(context_names),
        "context_body_pose": np.asarray(context_poses).reshape(len(times), len(context_names), 7),
        "context_body_velocity": np.asarray(context_velocity).reshape(
            len(times), len(context_names), 6
        ),
    }
    if all(t.clock_kind == "unix_ns" for t in all_timelines):
        arrays["origin_unix_ns"] = np.array(origin, dtype=np.int64)
    else:
        arrays["origin_relative_s"] = np.array(0.0)
    arrays.update({f"capture_{name}_s": np.asarray(t) for name, t in capture_times.items()})
    arrays.update(
        {f"capture_{name}_indices": np.asarray(i) for name, i in captured_indices.items()}
    )
    if capture:
        np.savez_compressed(
            output.parent / "event-frames.npz",
            times_s=np.asarray(event_times),
            names=np.asarray(event_names, dtype=str),
            **{f"rgb_{n}": np.asarray(p) for n, p in event_images.items()},
        )
        arrays.update(
            {
                f"capture_pose_{name}_m_xyzw": np.asarray(value).reshape(-1, 7)
                for name, value in camera_poses.items()
            }
        )
        arrays["capture_pose_frame"] = np.asarray(spec.world_frame)
        arrays["capture_pose_axes"] = np.asarray("opencv_right_down_forward")
    if source_hashes != {str(path): digest(path) for path in evidence.input_files}:
        raise RuntimeError("recording bytes changed during native replay")
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    if capture:
        keyframes = {}
        for name in cameras:
            keyframes[f"rgb_{name}"] = np.asarray(keyframe_images[name])
            keyframes[f"indices_{name}"] = np.asarray(keyframe_ids[name])
        np.savez_compressed(output.parent / "frames.npz", **keyframes)
        semantic = {"classes": np.asarray(classes), "instances": np.asarray(spec.task.objects)}
        for name in cameras:
            semantic[f"labels_{name}"] = np.asarray(labels[name])
            semantic[f"instances_{name}"] = np.asarray(instance_labels[name])
            semantic[f"indices_{name}"] = np.asarray(label_indices[name])
        np.savez_compressed(output.parent / "semantic.npz", **semantic)
    elapsed = time.monotonic() - started
    from demo2eval.simulation.capture import render_settings

    if outcome.get("reason") == "running":
        outcome["reason"] = "recording_end"
    if diagnostic_until_s is not None:
        outcome = {**outcome, "reason": "diagnostic_cutoff"}
    from demo2eval.simulation.registration import construction_defaults_report

    report = {
        "interaction_inventory": interaction_inventory,
        "construction_joint_defaults": construction_defaults_report(),
        "mode": source_label,
        "recording_adapter": evidence.adapter,
        "recording_bindings": str(bindings) if bindings else None,
        "source_sha256": source_hashes,
        "source_fingerprint": content_fingerprint(evidence),
        "source_bytes_verified_after_run": True,
        "scope": "robot/recording model admission only; no reconstructed task"
        if spec.task.kind == "diagnostic"
        else "physical replay of the declared reconstructed task",
        "source_relations": {
            k: v.model_dump(mode="json") for k, v in evidence.source_relations.items()
        },
        "recording_evidence_missing": list(evidence.missing),
        "recording_clocks": {
            s.name: s.clock.model_dump(mode="json") if s.clock else None for s in evidence.streams
        },
        "actuator_drive_types": environment.drive_contract(),
        "execution_profile": spec.execution_profile,
        "external_motion": environment.external_motion.readback,
        "control_audit": {
            "version": "recorded-target-control-1",
            "source_bytes_verified": True,
            "target_steps": len(targets),
            "finite_targets": bool(np.isfinite(targets).all()),
            "scope": "frozen target sampler, explicit source channels and native drive readback; "
            "not evidence of original motor-command equivalence",
        },
        "legal_control": bool(targets)
        and bool(np.isfinite(targets).all())
        and all(row["valid"] for row in environment.drive_contract().values()),
        "binding_audit": audit.binding_report,
        "execution_audit": {
            "version": "native-steps-1",
            "completed": bool(len(times) and times[-1] >= duration),
            "last_physics_time_s": float(times[-1]) if len(times) else None,
            "steps": len(times),
        },
        "task_collision_instances": {
            obj.instance_config["label"]: obj._prim_path
            for obj in [
                *environment.scene_manager._rigid_and_dynamic_objects[0].values(),
                *environment.scene_manager._geometry_objects[0].values(),
            ]
            if obj.instance_config["label"] in {*spec.task.objects, *spec.task.containers}
        },
        "solver_settings": solver_readback,
        "asset_collision_boundaries": asset_collision_boundaries(
            environment.stage, environment.spec
        ),
        "rigid_body_ccd": rigid_ccd,
        "camera_clipping": camera_clipping,
        "collision_cooking": collision_cooking,
        "rigid_dynamics": dynamics,
        "episode": spec.case,
        "scene_sha256": digest(Path(os.environ["DEMO2EVAL_SCENE"])),
        "task": spec.task.name,
        "predicate_protocol": environment.evaluator.protocol,
        "intrinsic_mechanisms": getattr(environment, "mechanism_readback", {}),
        "context_bodies_recorded": list(context_names),
        "render_profile": spec.render.model_dump(mode="json") if spec.render else None,
        **(
            {"neural_background": environment.visual_context_attachment}
            if spec.render and spec.render.neural_background
            else {}
        ),
        "render_settings": render_settings(),
        **(
            {"sensor_backend": environment.capture_manager.sensor_report}
            if getattr(environment.capture_manager, "sensor_report", None) is not None
            else {}
        ),
        "physics_dt_s": environment.sim.sim.get_physics_dt(),
        "duration_s": duration,
        "source_duration_s": source_duration,
        "diagnostic_until_s": diagnostic_until_s,
        "command_duration_s": command_duration,
        "initialization_hold_until_s": {
            n: (t.origin_ns - origin) * 1e-9 for n, t in timelines.items()
        },
        "gripper_initialization_hold_until_s": {
            n: (t.origin_ns - origin) * 1e-9 for n, t in gripper_timelines.items()
        },
        "physical_steps": len(times),
        "trajectory_interpolation": "offline_pchip_with_derivatives"
        if source == "state-trajectory"
        else "causal_zero_order_hold",
        "target_sources": {
            "arm": source,
            "gripper": gripper_source
            or ("state-trajectory" if source == "state-trajectory" else source),
            "mixed_explicitly": gripper_source is not None,
            "gripper_interpolation": "causal_zero_order_hold"
            if gripper_source is not None or source != "state-trajectory"
            else "offline_pchip_with_derivatives",
        },
        "joint_rmse_rad": rmse.tolist(),
        "gripper_rmse_normalized": gripper_rmse.tolist(),
        "task_outcome": outcome,
        "all_views_recorded": capture
        and selected is None
        and all(len(capture_times[n]) == len(camera_times[n]) for n in cameras),
        "capture_mode": "diagnostic_keyframes"
        if selected is not None
        else "complete"
        if capture
        else "none",
        "pose_injections_after_reset": len(audit.writes),
        "dense_rgb_semantic_buffers": capture_buffers,
        "capture_profile": {"version": "requested-cameras-1", **capture_profile},
        "diagnostic_events": [
            {"name": name, "native_s": stamp}
            for name, stamp in zip(event_names, event_times, strict=True)
        ],
        "video_timing": "codec presentation cadence; source and actual native capture clocks "
        "remain in replay.npz, without uniform resampling of source actions or observations",
        "runtime_s": elapsed,
        "realtime_factor": duration / elapsed,
        "physical_fidelity_accepted": False,
        "contact_penetration_max_m": float(np.asarray(contact_trace)[..., 3].max()),
        "contact_measurement": "native PhysX tensor contact reports",
        "contact_subjects": contacts.names,
        "contact_measurement_active": bool(np.asarray(contact_trace)[..., 4].sum() > 0),
        "controller_delay_s": {
            r.name: {g.name: g.command_delay_s for g in r.actuators} for r in spec.robots
        },
        "limitations": [
            "sampled commands are not full motor logs",
            "controller parameters are estimates",
            "independent object/contact comparison required",
        ],
    }
    output.write_text(yaml.safe_dump(report, sort_keys=False))
    advance("replay_saved", force=True)
    return report
