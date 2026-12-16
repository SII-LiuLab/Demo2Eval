import numpy as np

from demo2eval.adapters.datasets import (
    camera_times,
    command_timeline,
    read_episode,
    recording_origin,
)
from demo2eval.domain.time import MeasuredTrajectory
from demo2eval.runtime.provenance import digest


def observed_opening(scene, trace):
    recorded = trace.get("observed_gripper_normalized")
    if recorded is not None:
        return recorded
    if not {"gripper_joint_names", "gripper_position_si"} <= trace.keys():
        return None
    from demo2eval.adapters.robots.description import describe

    names, coordinates = trace["gripper_joint_names"], trace["gripper_position_si"]
    return np.column_stack(
        [
            describe(robot).opening(names[i].tolist(), coordinates[:, i])
            for i, robot in enumerate(scene.robots)
        ]
    )


def audit_control(case, scene, rollout, request=None):
    bundle = read_episode(case.recording, bindings=case.bindings)
    raw = [command_timeline(bundle, robot.name, "state") for robot in scene.robots]
    curves = [MeasuredTrajectory(stream) for stream in raw]
    origin = recording_origin(bundle, curves)
    with np.load(rollout / "replay.npz", allow_pickle=False) as data:
        time = data["time_s"]
        calls = time - scene.physics_dt_s
        names = data["robot_names"].tolist()
        if names != [robot.name for robot in scene.robots]:
            raise ValueError("native arm order differs from the selected recording")
        arm = data["command_joint_rad"]
        force_target = data["applied_joint_target_rad"]
        grip = data["command_gripper_normalized"]
        read = observed_opening(scene, data)
        finger = data.get("gripper_position_si", data.get("gripper_position_m"))
        positions = data["joint_rad"]
        samples, identities, requested_arm, requested_grip = {}, {}, [], []
        channels = data.get("contact_filter_names")
        contacts = data.get("contacts_force_xyz_N_depth_m_count")
        offset = 0
        for j, (robot, stream, curve) in enumerate(zip(scene.robots, raw, curves, strict=True)):
            local = calls + (origin - curve.origin_ns) * 1e-9
            value = curve.curve(np.clip(local, curve.times_s[0, 0], curve.times_s[-1, 0]))
            initial = np.r_[robot.initial_joint_rad, robot.initial_gripper]
            value[local < curve.times_s[0, 0]] = initial
            width = len(robot.joints)
            joint = slice(offset, offset + width)
            offset += width
            requested_arm.append(value[:, :width])
            requested_grip.append(value[:, width:])
            if bundle.adapter == "robodojo-hdf5-1":
                action = command_timeline(bundle, robot.name, "action").positions
                observed = stream.positions
                identities[robot.name] = {
                    "samples": len(observed),
                    "all_nonterminal_rows_exact_next_state": (
                        action.shape == observed.shape
                        and len(action) > 1
                        and np.array_equal(action[:-1], observed[1:])
                    ),
                    "last_row_repeated": bool(
                        len(action) and np.array_equal(action[-1], observed[-1])
                    ),
                }
            observed_velocity = np.linalg.norm(
                curve.derivative(np.clip(local, curve.times_s[0, 0], curve.times_s[-1, 0]))[
                    :, :width
                ],
                axis=1,
            )
            selected = {
                "first_tick": 0,
                "peak_recorded_joint_speed": int(observed_velocity.argmax()),
                "last_tick": len(time) - 1,
            }
            if channels is not None and contacts is not None:
                matches = np.char.startswith(channels.astype(str), robot.name + "/")
                touching = np.flatnonzero((contacts[:, :, matches, 4] > 0).any(axis=(1, 2)))
                if len(touching):
                    selected["first_contact"] = int(touching[0])
                    selected["last_contact"] = int(touching[-1])
            samples[robot.name] = {
                tag: {
                    "target_s": round(float(calls[i]), 6),
                    "readback_s": round(float(time[i]), 6),
                    "arm_target_error_rad": float(
                        np.max(np.abs(force_target[i, joint] - value[i, :width]))
                    ),
                    "arm_readback_error_rad": float(
                        np.max(np.abs(positions[i, joint] - arm[i, joint]))
                    ),
                    "gripper_target_normalized": float(grip[i, j]),
                    "gripper_readback_normalized": float(read[i, j]) if read is not None else None,
                    "finger_readback_si": finger[i, j].tolist() if finger is not None else None,
                }
                for tag, i in selected.items()
            }
        report = {
            "scope": "Offline achieved-state interpolation, sampled at the start of the recorded "
            "physics step. Readback belongs to its end. Exposure offset is not measured.",
            "source_sha256": {p.name: digest(p) for p in bundle.input_files},
            "action_state_identity": identities,
            "target_vs_state_arm_rad": float(
                np.max(np.abs(arm - np.concatenate(requested_arm, axis=1)))
            ),
            "applied_vs_requested_arm_rad": float(np.max(np.abs(force_target - arm))),
            "target_vs_state_gripper": float(
                np.max(np.abs(grip - np.concatenate(requested_grip, axis=1)))
            ),
            "capture_time_offsets_s": {
                sensor.name: float(
                    np.mean(
                        data[f"capture_{sensor.name}_s"]
                        - camera_times(bundle, sensor.name, origin)[
                            data[f"capture_{sensor.name}_indices"]
                        ]
                    )
                )
                for sensor in scene.sensors
                if f"capture_{sensor.name}_s" in data and len(data[f"capture_{sensor.name}_s"])
            },
            "samples": samples,
        }
        if request:
            report["matched_openings"] = matched_openings(
                scene, bundle, curves, origin, data, request
            )
        return report


def matched_openings(scene, bundle, curves, origin, trace, request):
    """Match diagnostic views by achieved opening without altering the recording clock."""
    from demo2eval.refinement.agent import ContactWindow

    window = ContactWindow.model_validate(request)
    arm_names = {name.partition("/")[0] for name in window.partners if "/" in name}
    if len(arm_names) != 1:
        raise ValueError("opening match needs named links of one acting arm")
    arm = arm_names.pop()
    index = trace["robot_names"].tolist().index(arm)
    curve = curves[index]
    times = trace["time_s"]
    observed = observed_opening(scene, trace)
    if observed is None:
        return {"views": [], "reason": "no observed gripper coordinates"}
    actual_gripper = observed[:, index]
    crossings = {}
    if window.opening_threshold is not None:
        normalized = window.opening_threshold
        local = times + (origin - curve.origin_ns) * 1e-9
        native = (
            (times >= window.start_s)
            & (times <= window.end_s)
            & (local >= curve.times_s[0, 0])
            & (local <= curve.times_s[-1, 0])
        )
        when = times[native]
        values = (
            actual_gripper[native],
            trace["command_gripper_normalized"][native, index],
            curve.curve(local[native])[:, -1],
        )
        for label, signal in zip(
            ("native_achieved", "native_target", "recorded_achieved"), values, strict=True
        ):
            sample_times = when - scene.physics_dt_s if label == "native_target" else when
            above = signal > normalized
            for kind, direction in (("falling", -1), ("rising", 1)):
                hit = np.flatnonzero(np.diff(above.astype(int)) == direction)
                if hit.size:
                    i = int(hit[0])
                    fraction = (normalized - signal[i]) / (signal[i + 1] - signal[i])
                    crossings.setdefault(label, {})[kind] = {
                        "s": sample_times[i : i + 2].round(6).tolist(),
                        "opening": signal[i : i + 2].round(6).tolist(),
                        "estimate_s": round(
                            float(
                                sample_times[i] + fraction * (sample_times[i + 1] - sample_times[i])
                            ),
                            6,
                        ),
                    }
    relevant = [
        s for s in scene.sensors if (s.mount or "").partition("/")[0] == arm or s.mount is None
    ]
    if any(s.mount for s in relevant):
        relevant = [s for s in relevant if s.mount]
    report = []
    for sensor in relevant:
        stamps = trace.get(f"capture_{sensor.name}_s")
        original = camera_times(bundle, sensor.name, origin)
        if stamps is None or not len(stamps):
            continue
        indices = trace[f"capture_{sensor.name}_indices"]
        slots = np.flatnonzero((stamps >= window.start_s) & (stamps <= window.end_s))
        options = np.flatnonzero((original >= window.start_s) & (original <= window.end_s))
        if not len(slots) or not len(options):
            continue
        local = original[options] + (origin - curve.origin_ns) * 1e-9
        source = curve.curve(np.clip(local, curve.times_s[0, 0], curve.times_s[-1, 0]))
        for slot in np.unique(np.linspace(slots[0], slots[-1], 3, dtype=int)):
            tick = int(np.argmin(abs(times - stamps[slot])))
            grip_error = abs(source[:, -1] - actual_gripper[tick])
            closest = int(grip_error.argmin())
            native_arm = trace["joint_rad"][
                tick, sum(len(r.joints) for r in scene.robots[:index]) :
            ][: len(scene.robots[index].joints)]
            report.append(
                {
                    "camera": sensor.name,
                    "native_source_frame": int(indices[slot]),
                    "matched_source_frame": int(options[closest]),
                    "native_s": round(float(times[tick]), 6),
                    "matched_source_s": round(float(original[options[closest]]), 6),
                    "opening_difference_normalized": round(float(grip_error[closest]), 6),
                    "matched_arm_error_rad": round(
                        float(np.max(abs(native_arm - source[closest, :-1]))), 6
                    ),
                }
            )
    return {
        "scope": "Closest recorded achieved opening within the requested window. This is a "
        "diagnostic pairing; camera pose agreement must be checked independently.",
        "views": report,
        "opening_threshold": window.opening_threshold,
        "crossings": crossings,
    }
