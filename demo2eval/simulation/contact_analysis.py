import numpy as np
from scipy.spatial.transform import Rotation


def _axis_motion(body, finger):
    """Finger-relative endpoint rotations combine possible sliding and compliance."""
    local = Rotation.from_quat(finger[:, 3:]).inv()
    axis = Rotation.from_quat(body[:, 3:]).apply([0, 0, 1])
    a, b = local.apply(axis)

    def degrees(cosine):
        return round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 2)

    return {
        "axis_change_relative_to_first_finger_deg": degrees(a @ b),
        "center_shift_in_finger_mm": round(
            float(1000 * np.linalg.norm(np.diff(local.apply(body[:, :3] - finger[:, :3]), axis=0))),
            2,
        ),
        "tilt_if_orientation_held_deg": degrees(local[-1].inv().apply(a)[2]),
    }


def contact_windows(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _spans(times, mask):
    intervals = [
        {"start_s": float(times[a]), "end_s": float(times[min(b, len(times) - 1)])}
        for a, b in contact_windows(mask)
    ]
    return sorted(intervals, key=lambda w: w["end_s"] - w["start_s"], reverse=True)[:6]


def _actor(times, names, touch, heights):
    both = touch.all(1)
    active = touch.any(1)
    hits = np.flatnonzero(active)
    return {
        "finger_filters": names,
        "any_finger_contact_s": float(np.trapz(active.astype(float), times)),
        "all_fingers_contact_s": float(np.trapz(both.astype(float), times)),
        "all_finger_intervals": _spans(times, both),
        "first_contact_s": float(times[hits[0]]) if hits.size else None,
        "last_contact_s": float(times[hits[-1]]) if hits.size else None,
        "max_lift_during_all_finger_contact_m": float((heights[both] - heights[0]).max())
        if both.any()
        else None,
    }


def _drift(part, palm, rows):
    local = Rotation.from_quat(palm[rows, 3:]).inv()
    a, b = local.apply(part[rows, :3] - palm[rows, :3])
    first, last = local * Rotation.from_quat(part[rows, 3:])
    return dict(
        drift_mm=round(float(1000 * np.linalg.norm(b - a)), 2),
        drift_deg=round(float(np.rad2deg((first.inv() * last).magnitude())), 2),
    )


def _early_load(forces, active, support, part, palm):
    """Summarize two measured world-frame pad forces through the first 10 mm of palm rise."""
    norms = np.linalg.norm(forces, axis=2)
    rows = np.flatnonzero(active & (norms > 0.01).all(1))
    if not rows.size:
        return {}
    start = rows[0]
    rise = palm[rows, 2] - palm[start, 2]
    crossings = np.flatnonzero(rise >= 0.010)
    if crossings.size:
        rows = rows[: crossings[0] + 1]
    end = rows[-1]
    directions = forces[rows] / norms[rows, :, None]
    opposition = -np.sum(directions[:, 0] * directions[:, 1], axis=1)
    return {
        "early_load": {
            "median_opposition": round(float(np.median(opposition).clip(-1, 1)), 3),
            "gap_samples": int(end - start + 1 - len(rows)),
            "support_fraction": round(float(support[rows].mean()), 3),
            "palm_rise_mm": round(float(1000 * (palm[end, 2] - palm[start, 2])), 2),
            "part_rise_mm": round(float(1000 * (part[end, 2] - part[start, 2])), 2),
            **_drift(part, palm, [start, end]),
        }
    }


def _free_carry(times, free, part, palm, link, start, support, last):
    for left, stop in contact_windows(free) + start:
        right = stop - 1
        if times[right] - times[left] < 0.06 - 1e-9:
            continue
        result = dict(
            unsupported_load=dict(
                sample=int(left),
                palm=link,
                start_s=round(float(times[left]), 5),
                end_s=round(float(times[right]), 5),
                **_drift(part, palm, [left, right]),
            )
        )
        hits = np.flatnonzero(support[stop : last + 1])
        if hits.size:
            contact = stop + hits[0]
            result["after_contact"] = dict(
                time_s=round(float(times[contact]), 5),
                **_drift(part, palm, [contact, last]),
            )
        return result
    return {}


def _before_touch(times, pose, contacts):
    hits = np.flatnonzero(contacts.any(1))
    stop = hits[0] if hits.size else len(times)
    if stop < 2 or not np.isfinite(pose[:stop, :3]).all():
        return None
    delta = pose[:stop, :3] - pose[0, :3]
    distance = np.linalg.norm(delta, axis=1)
    moving = np.flatnonzero(distance >= 0.001)
    if not moving.size:
        return None
    peak = int(distance.argmax())
    return dict(
        onset_s=float(times[moving[0]]),
        max_mm=round(float(distance[peak]) * 1000, 3),
        peak_s=round(float(times[peak]), 4),
        first_robot_s=round(float(times[stop]), 4) if hits.size else None,
    )


def _contact_path(times, history, links, target, onset):
    pending = [(target, onset, [])]
    visited = {}
    for name, end, path in pending:
        if end <= visited.get(name, -np.inf):
            continue
        visited[name] = end
        for other, hits in history.get(name, {}).items():
            stop = times[hits].searchsorted(end, side="right")
            if not stop:
                continue
            t = float(times[hits[stop - 1]])
            route = [[other, round(t, 5), name], *path]
            if other in links:
                return route
            if other in history:
                pending.append((other, t, route))
    return []


def contact_evidence(data, fingers, objects=(), palms=None, tracks=None):
    """Report force-bearing intervals separately from count-based event windows."""
    times = data["time_s"]
    filters = data["contact_filter_names"].astype(str)
    pairs = data["contacts_force_xyz_N_depth_m_count"]
    arms = np.asarray(data.get("robot_names", list(fingers)), dtype=str)
    opening = data.get("command_gripper_normalized")
    measured = data.get("observed_gripper_normalized")
    robot = np.array([s.partition("/")[0] in arms and "/" in s for s in filters], dtype=bool)
    poses = dict(tracks or {})
    for group, key in (
        ("object_names", "objects_pose"),
        ("context_body_names", "context_body_pose"),
    ):
        if key in data:
            poses.update({str(name): data[key][:, i] for i, name in enumerate(data.get(group, ()))})

    link_indices = {str(key): i for i, key in enumerate(data.get("link_names", ()))}
    links = data.get("link_pose_m_xyzw")
    masks = {}
    for arm in arms:
        names = fingers.get(arm, [])
        if not names or len(set(names)) != len(names) or not set(names) <= set(filters):
            names = []
        masks[arm] = (
            names,
            np.isin(filters, names) if names else np.char.startswith(filters, arm + "/"),
        )
    events, summary, motion, history = [], {}, {}, {}
    for name, values in zip(data["contact_object_names"], pairs.transpose(1, 0, 2, 3), strict=True):
        count = values[..., 4] > 0
        force = values[..., :3]
        force_norm = np.sqrt(np.einsum("ijk,ijk->ij", force, force))
        if tracks and name in tracks and robot.any():
            hit = count & (force_norm > 1e-5)
            history[str(name)] = {
                str(filters[j]): np.flatnonzero(hit[:, j]) for j in np.flatnonzero(hit.any(0))
            }
            if before := _before_touch(times, tracks[name], count[:, robot]):
                motion[str(name)] = before
        observed = count & (force_norm > 0)
        support = count[:, ~robot].any(axis=1)
        loaded = (values[:, ~robot, 2] > 1e-4).any(axis=1)
        actors = {}
        if name in objects:
            supports = {
                str(label): _spans(times, observed[:, j])
                for j, label in enumerate(filters)
                if not robot[j] and label != name and observed[:, j].any()
            }
            summary[str(name)] = {"actors": actors, "supports": supports}
        for column, arm in enumerate(arms):
            names, mask = masks[arm]
            pads = len(names) >= 2
            touch = observed[:, mask]
            if names and name in objects and name in poses:
                actors[str(arm)] = _actor(times, names, touch, poses[name][:, 2])
            for start, end in contact_windows(count[:, mask].any(axis=1)):
                if times[end - 1] - times[start] < 0.04:
                    continue
                window = slice(start, end)
                event = dict(
                    subject=str(name),
                    arm=str(arm),
                    links="fingers" if pads else "finger" if names else "whole_arm",
                    start_s=float(times[start]),
                    end_s=float(times[end - 1]),
                    supported=bool(support[window].all() and loaded[window].mean() > 0.8),
                )
                events.append(event)
                if not pads or name not in poses:
                    continue
                both = touch[window].all(axis=1)
                event["all_fingers_s"] = round(float(np.diff(times[window]) @ both[:-1]), 4)
                if not both.any():
                    continue
                part = poses[name]
                span = start + np.flatnonzero(both)[[0, -1]]
                first, last = span
                body = part[last]
                cosine = 1 - 2 * np.dot(body[3:5], body[3:5])
                event.update(
                    first_loaded_s=round(float(times[first]), 4),
                    last_loaded_s=round(float(times[last]), 4),
                    center_m=body[:3].astype(float).round(5).tolist(),
                    z_axis_tilt_deg=round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 2),
                )
                if opening is not None:
                    event["opening_command_at_load_ends"] = (
                        opening[span, column].astype(float).round(4).tolist()
                    )
                    if measured is not None:
                        event["loaded_opening"] = {
                            key: round(float(np.median(q[window, column][both])), 4)
                            for key, q in (("command", opening), ("observed", measured))
                        }
                force = force_norm[first : last + 1]
                hits = np.argwhere(~robot & ~count[first] & (force > 0.001))
                if hits.size:
                    offset, j = hits[0]
                    event["new_contact_during_load"] = dict(
                        other=str(filters[j]),
                        first_s=round(float(times[first + offset]), 4),
                        peak_N=round(float(force[:, j].max()), 4),
                    )
                if links is None:
                    continue
                if names[0] in link_indices and first < last:
                    event.update(_axis_motion(part[span], links[span, link_indices[names[0]]]))
                link = (palms or {}).get(arm)
                if len(names) == 2 and link in link_indices:
                    palm = links[:, link_indices[link]]
                    free = both & ~support[window] & (force_norm[window, mask] > 0.01).all(1)
                    event.update(_free_carry(times, free, part, palm, link, start, support, last))
                    event.update(
                        _early_load(
                            values[window, mask, :3],
                            both,
                            loaded[window],
                            part[window],
                            palm[window],
                        )
                    )
    for name, row in motion.items():
        onset = row["onset_s"]
        row["prior_contacts_s"] = {
            k: float(times[v[0]]) for k, v in history[name].items() if times[v[0]] <= onset
        }
        row["load_path"] = _contact_path(times, history, set(filters[robot]), name, onset)
    return dict(
        objects=summary, events=sorted(events, key=lambda e: e["start_s"]), precontact_motion=motion
    )
