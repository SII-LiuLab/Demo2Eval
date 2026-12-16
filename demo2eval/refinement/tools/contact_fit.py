import json
from functools import cache
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from demo2eval.reconstruction.geometry import geometry
from demo2eval.runtime.layout import saved
from demo2eval.runtime.provenance import digest


def cooked_hulls(rollout, world_frame, actors):
    """Return native convex geometry in metric body-local coordinates."""
    inventory = json.loads((rollout / "interaction-colliders.json").read_text())
    if inventory["world_frame"] != world_frame:
        raise ValueError("collision readback does not match the scene frame")
    groups = {n: [] for n in actors}
    scale = inventory["stage_meters_per_unit"]
    with np.load(rollout / "interaction-colliders.npz", allow_pickle=False) as data:
        for index, row in enumerate(inventory["colliders"]):
            name = row["body"]
            if name not in groups:
                continue
            cooked = row["cooked_geometry"]
            if cooked["status"] == "native-readback":
                parts = (data[key] for key in cooked["hulls"])
            elif row["type"] == "Cube" and f"shape_{index}_size" in data:
                half = float(data[f"shape_{index}_size"]) / 2
                parts = (np.asarray(list(product((-half, half), repeat=3))),)
            else:
                continue
            transform = np.asarray(row["body_transform_usd_row_vectors"])
            groups[name].extend(
                (vertices @ transform[:3, :3] + transform[3, :3]) * scale for vertices in parts
            )
    return groups


def slice_clearances(parts, xy_m, heights_m):
    """Find open radii and detect any hull covering the center of each probe."""
    edges = []
    for vertices in parts:
        triangles = ConvexHull(vertices).simplices
        indices = triangles[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
        indices = np.unique(np.sort(indices, axis=1), axis=0)
        segments = vertices[indices]
        edges.append(segments[np.arange(len(segments))[:, None], segments[:, :, 2].argsort(1)])
    points = np.asarray(xy_m, dtype=float)
    result = []
    for height in heights_m:
        gaps = np.full(len(points), np.inf)
        for segments in edges:
            low, high = segments.transpose(1, 0, 2)
            crosses = (low[:, 2] < height) & (high[:, 2] > height)
            start, end = low[crosses], high[crosses]
            stride = ((height - start[:, 2]) / (end[:, 2] - start[:, 2]))[:, None]
            coplanar = segments[np.abs(segments[:, :, 2] - height) <= 1e-9, :2]
            hits = np.vstack((coplanar, start[:, :2] + stride * (end[:, :2] - start[:, :2])))
            if not len(hits):
                continue
            inside = np.zeros(len(points), dtype=bool)
            if np.linalg.matrix_rank(hits - hits[0], tol=1e-9) == 2:
                hull = ConvexHull(hits)
                hits = hits[hull.vertices]
                equations = hull.equations
                inside = (points @ equations[:, :2].T + equations[:, 2] <= 1e-9).all(1)
            else:
                axis = np.ptp(hits, axis=0).argmax()
                hits = hits[[hits[:, axis].argmin(), hits[:, axis].argmax()]]
            vectors = np.roll(hits, -1, axis=0) - hits
            delta = points[:, None] - hits
            length2 = (vectors**2).sum(1)
            fraction = np.clip((delta * vectors).sum(2) / np.maximum(length2, 1e-20), 0, 1)
            distance = np.linalg.norm(delta - fraction[:, :, None] * vectors, axis=2).min(1)
            gaps = np.minimum(gaps, np.where(inside, -distance, distance))
        result.append([float(value) if np.isfinite(value) else None for value in gaps])
    return result


def _nearest_ticks(clock, samples):
    tick = np.clip(clock.searchsorted(samples), 1, len(clock) - 1)
    return tick - (abs(clock[tick - 1] - samples) < abs(clock[tick] - samples))


def resolve_contact_window(trace, impulses, request):
    from demo2eval.refinement.agent import ContactWindow

    window = ContactWindow.model_validate(request)
    filters = impulses["filters"].tolist()
    links = trace["link_names"].tolist() if "link_names" in trace else []

    def resolve(name, available):
        if name is None or name in available:
            return name
        matches = [key for key in available if key.replace("/", "_") == name]
        return matches[0] if len(matches) == 1 else name

    names = [resolve(partner, filters) for partner in window.partners]
    palm = resolve(window.palm_link, links)
    changes = {a: b for a, b in zip(window.partners, names, strict=True) if a != b}
    if palm != window.palm_link:
        changes[window.palm_link] = palm
    return ContactWindow.model_validate(
        {
            **window.model_dump(),
            "partners": names,
            "palm_link": palm,
        }
    ), changes


def pad_contact_sites(trace, impulses, window):
    links, filters = trace["link_names"].tolist(), impulses["filters"].tolist()
    clock = trace["time_s"]
    rays = {}
    for pad in window.partners:
        rows = impulses["normal_impulses"]
        rows = rows[rows[:, 2] == filters.index(pad)]
        weights = np.linalg.norm(rows[:, 6:9], axis=1)
        active = np.flatnonzero(weights > 0)
        if not len(active):
            continue
        deepest = active[rows[active, 9].argmin()]
        chosen = np.unique([active[0], active[-1], weights.argmax(), deepest])
        rows = rows[chosen]
        idx = _nearest_ticks(clock, rows[:, 0])
        pose = trace["link_pose_m_xyzw"][idx, links.index(pad)]
        inverse = Rotation.from_quat(pose[:, 3:]).inv()
        point = inverse.apply(rows[:, 3:6] - pose[:, :3])
        normal = inverse.apply(rows[:, 6:9] / weights[chosen, None])
        rays[pad] = [
            {
                "time_s": round(float(t), 6),
                "point_local_m": p.tolist(),
                "normal_local": n.tolist(),
                "native_separation_m": round(float(gap), 8),
            }
            for t, p, n, gap in zip(rows[:, 0], point, normal, rows[:, 9], strict=True)
        ]
    return rays


def read_window_impulses(
    path, trace, request, *, components=("normal_impulses", "friction_impulses")
):
    result = read_contact_windows(path, trace, (request,), components=components)[0]
    if isinstance(result, ValueError):
        raise result
    return result


def read_contact_windows(
    path, trace, requests, *, components=("normal_impulses", "friction_impulses")
):
    """Read multiple named windows in one bounded pass over each native channel."""
    with np.load(path, allow_pickle=False) as data:
        names = {key: data[key] for key in ("subjects", "filters")}
    subjects, filters = (names[key].tolist() for key in ("subjects", "filters"))
    scopes, results, output = [], [], []
    for request in requests:
        try:
            window, _ = resolve_contact_window(trace, names, request)
            if window.subject not in subjects or set(window.partners) - set(filters):
                raise ValueError("contact window requires recorded subject and partner channels")
            scopes.append(
                (
                    window.start_s - 1e-9,
                    window.end_s + 1e-9,
                    subjects.index(window.subject),
                    [filters.index(name) for name in window.partners],
                )
            )
        except ValueError as error:
            results.append(error)
        else:
            output.append(names.copy())
            results.append(output[-1])
    if not scopes:
        return results
    last = max(stop for _, stop, _, _ in scopes)
    headers = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }
    with ZipFile(path) as packet:
        for name in components:
            clips = [[] for _ in scopes]
            with packet.open(name + ".npy") as member:
                if not (header := headers.get(np.lib.format.read_magic(member))):
                    raise ValueError("unsupported contact array format")
                (length, width), fortran, dtype = header(member)
                if fortran or dtype.kind not in "fiu":
                    raise ValueError("contact archive requires numeric rows in native order")
                for first in range(0, length, 65536):
                    count = min(65536, length - first)
                    rows = np.frombuffer(
                        member.read(count * width * dtype.itemsize),
                        dtype=dtype,
                    ).reshape(count, width)
                    tick = rows[:, 0]
                    for selected, (start, stop, subject, partners) in zip(
                        clips, scopes, strict=True
                    ):
                        if tick[-1] < start or tick[0] > stop:
                            continue
                        sample = rows[
                            tick.searchsorted(start) : tick.searchsorted(stop, side="right")
                        ]
                        mask = sample[:, 1] == subject
                        if partners:
                            mask &= np.isin(sample[:, 2], partners)
                        if mask.any():
                            selected.append(sample[mask])
                    if tick[-1] > last:
                        break
            for item, selected in zip(output, clips, strict=True):
                item[name] = (
                    np.concatenate(selected) if selected else np.empty((0, width), dtype=dtype)
                )
    return results


def contact_window_readback(scene, trace, impulses, request, *, rollout=None):
    """Attribute signed native impulses to named bodies in a requested time window."""
    window, resolved = resolve_contact_window(trace, impulses, request)
    time = trace["time_s"]
    if window.start_s < time[0] - 1e-8 or window.end_s > time[-1] + 1e-8:
        raise ValueError(f"contact window must be within {time[0]:.3f}–{time[-1]:.3f} s")
    subjects, filters = (impulses[k].tolist() for k in ("subjects", "filters"))
    if window.subject not in subjects or set(window.partners) - set(filters):
        raise ValueError(
            f"contact window needs a recorded subject from {subjects} and partners from {filters}"
        )
    source = subjects.index(window.subject)
    pose = None
    for names, values in (
        ("object_names", "objects_pose"),
        ("context_body_names", "context_body_pose"),
    ):
        if names in trace and window.subject in trace[names]:
            pose = trace[values][:, trace[names].tolist().index(window.subject)]
            break
    instance = next((i for i in scene.instances if i.name == window.subject), None)
    asset = next((a for a in scene.assets if instance and a.name == instance.asset), None)
    center_m = asset.physics.center_of_mass_m if asset and asset.physics else None
    center_m = np.asarray(center_m) if center_m is not None else np.zeros(3)
    axis = window.reference_axis_local
    if axis is not None:
        axis = np.asarray(axis) / np.linalg.norm(axis)
    result = {partner: {} for partner in window.partners}
    links = trace["link_names"].tolist() if "link_names" in trace else []
    link_poses = trace.get("link_pose_m_xyzw")
    normal_links = {}
    force_floor_n = 0.01
    for field in ("normal", "friction"):
        samples = impulses[f"{field}_impulses"]
        rows = samples[
            (samples[:, 1] == source)
            & (samples[:, 0] >= window.start_s - 1e-9)
            & (samples[:, 0] <= window.end_s + 1e-9)
        ]
        ids = (
            (filters.index(partner) for partner in window.partners)
            if window.partners
            else {int(i) for i in rows[:, 2]}
        )
        for i in sorted(ids):
            hits = rows[rows[:, 2] == i]
            force = hits[:, 6:9]
            if field == "normal" and filters[i] in links:
                ticks, inverse = np.unique(hits[:, 0], return_inverse=True)
                resultant = np.zeros((len(ticks), 3))
                np.add.at(resultant, inverse, force)
                magnitude = np.linalg.norm(resultant, axis=1)
                loaded = magnitude > force_floor_n * scene.physics_dt_s
                normal_links[filters[i]] = (
                    ticks[loaded],
                    resultant[loaded] / magnitude[loaded, None],
                )
            weight = np.linalg.norm(force, axis=1)
            active = weight > 0
            stats = {
                "sum_world_xyz_Ns": force.sum(0).round(6).tolist(),
                "sum_magnitudes_Ns": round(float(weight.sum()), 6),
                "active_ticks": len(np.unique(hits[active, 0])),
            }
            if active.any():
                stamps = hits[active, 0]
                stats["active_extent_s"] = [
                    round(float(stamps.min()), 6),
                    round(float(stamps.max()), 6),
                ]
                if (
                    field == "normal"
                    and pose is not None
                    and link_poses is not None
                    and filters[i] in links
                ):
                    slip = _tangential_slip(
                        time, pose, link_poses[:, links.index(filters[i])], hits
                    )
                    if slip:
                        stats["weighted_median_slip_mm_s"] = slip["weighted_median_slip_mm_s"]
            if active.any() and pose is not None:
                k = _nearest_ticks(time, hits[:, 0])
                local = Rotation.from_quat(pose[k, 3:]).inv()
                points = local.apply(hits[:, 3:6] - pose[k, :3])
                local_force = local.apply(force)
                torque = np.cross(points - center_m, local_force)
                center = np.average(points, axis=0, weights=weight)
                stats["centroid_subject_mm"] = (1000 * center).round(4).tolist()
                stats["sum_subject_xyz_Ns"] = local_force.sum(0).round(6).tolist()
                stats["angular_impulse_subject_Nms"] = torque.sum(0).round(8).tolist()
                if axis is not None:
                    up = local.apply([0, 0, 1])
                    raise_axis = np.cross(axis, up)
                    length = np.linalg.norm(raise_axis, axis=1)
                    use = length > 1e-6
                    signed = (torque[use] * raise_axis[use]).sum(1) / length[use]
                    stats["axis_raising_impulse_Nms"] = (
                        round(float(signed.sum()), 8) if use.any() else None
                    )
            result.setdefault(filters[i], {})[field] = stats
    report = {
        "scope": "Signed impulses acting on the subject. Local centroid describes measured points; "
        "missing archived samples do not establish clearance.",
        "request": window.model_dump(mode="json"),
        "moment_about_subject_local_m": center_m.tolist(),
        "moment_reference": "declared COM"
        if asset and asset.physics and asset.physics.center_of_mass_m is not None
        else "tracked origin",
        "partners": result,
    }
    if resolved:
        report["resolved_native_names"] = resolved
    totals = {}
    for partner, readings in result.items():
        arm, sep, _ = partner.partition("/")
        if sep:
            total = totals.setdefault(arm, np.zeros(3))
            for reading in readings.values():
                total += reading["sum_world_xyz_Ns"]
    if totals:
        report["net_robot_impulse_xyz_Ns"] = {
            arm: value.round(6).tolist() for arm, value in totals.items()
        }
    if len(normal_links) >= 2:
        pairs = []
        for (left, (s, u)), (right, (t, v)) in combinations(normal_links.items(), 2):
            same, a, b = np.intersect1d(s, t, assume_unique=True, return_indices=True)
            opposed = int(((u[a] * v[b]).sum(1) <= -0.5).sum())
            pairs.append([left, right, len(s), len(t), len(same), opposed])
        report["paired_link_normal_load"] = {
            "ticks_in_window": int(
                time.searchsorted(window.end_s + 1e-9, side="right")
                - time.searchsorted(window.start_s - 1e-9)
            ),
            "normal_force_floor_N": force_floor_n,
            "opposed_cosine_at_most": -0.5,
            "columns": ["link_a", "link_b", "ticks_a", "ticks_b", "simultaneous", "opposed"],
            "rows": pairs,
        }
    fingers = [name for name in result if "/" in name]
    if pose is not None and fingers:
        parts = []
        if (
            len(fingers) == 2
            and rollout is not None
            and all(
                (rollout / name).is_file()
                for name in ("interaction-colliders.json", "interaction-colliders.npz")
            )
        ):
            parts = cooked_hulls(rollout, scene.world_frame, [window.subject])[window.subject]
        report["motion"] = grasp_window_motion(
            trace, window, pose, fingers, np.vstack(parts) if parts else None
        )
    if window.palm_link in fingers:
        normal = result[window.palm_link].get("normal", {})
        if "weighted_median_slip_mm_s" in normal:
            report["relative_slip_at_reference"] = {
                "weighted_median_slip_mm_s": normal["weighted_median_slip_mm_s"]
            }
    return report


def grasp_window_motion(trace, window, part, fingers, native_vertices=None):
    """Compare native closing, support loss and the held pose at the measured load."""
    time = trace["time_s"]
    start = time.searchsorted(window.start_s - 1e-8)
    end = time.searchsorted(window.end_s + 1e-8) - 1
    links = trace["link_names"].tolist() if "link_names" in trace else []
    fingers = [name for name in fingers if name in links]
    arms = {name.partition("/")[0] for name in fingers}
    if len(arms) != 1 or start > end:
        return {}
    arm = arms.pop()
    index = trace["robot_names"].tolist().index(arm)
    frames = trace["link_pose_m_xyzw"]
    palm = None
    if window.palm_link:
        if not window.palm_link.startswith(arm + "/") or window.palm_link not in links:
            raise ValueError("palm_link must be a tracked link of the measured arm")
        palm = frames[:, links.index(window.palm_link)]
    rows = {start: "window_start", end: "window_end"}
    if len(fingers) == 2 and "contacts_force_xyz_N_depth_m_count" in trace:
        subject = trace["contact_object_names"].tolist().index(window.subject)
        columns = [trace["contact_filter_names"].tolist().index(n) for n in fingers]
        force = trace["contacts_force_xyz_N_depth_m_count"][start : end + 1, subject]
        both = np.flatnonzero((np.linalg.norm(force[:, columns, :3], axis=-1) > 0.02).all(1))
        if len(both):
            first, last = start + int(both[0]), start + int(both[-1])
            rows.update({first: "first_dual_load", last: "last_dual_load"})
            if last < end:
                rows[last + 1] = "after_last_dual_load"
    progress = {}
    if palm is not None:
        motion = np.linalg.norm(palm[start : end + 1, :3] - palm[start, :3], axis=1)
        maximum = motion.max()
        if maximum > 1e-6:
            for fraction in (0.25, 0.5, 0.75):
                tick = start + int(np.flatnonzero(motion >= fraction * maximum)[0])
                progress.setdefault(tick, []).append(fraction)
                rows.setdefault(tick, "reference_link_travel")
    readback = trace.get("observed_gripper_normalized")
    baseline = part[start]
    axis = window.reference_axis_local or (0, 0, 1)
    axis = np.asarray(axis) / np.linalg.norm(axis)
    end_rotation = Rotation.from_quat(palm[end, 3:]) if palm is not None else None
    output = []
    for tick, phase in sorted(rows.items()):
        state = part[tick]
        rotation = Rotation.from_quat(state[3:])
        sample = {
            "phase": phase,
            "s": round(float(time[tick]), 6),
            "opening_target": round(float(trace["command_gripper_normalized"][tick, index]), 5),
            "opening_readback": round(float(readback[tick, index]), 5)
            if readback is not None
            else None,
            "part_rise_mm": round(float(1000 * (state[2] - baseline[2])), 3),
            "part_xyz_mm": (1000 * state[:3]).round(3).tolist(),
            "part_axis_up": round(float(rotation.apply(axis)[2]), 4),
        }
        if len(fingers) == 2:
            a, b = (frames[tick, links.index(n), :3] for n in fingers)
            span = np.linalg.norm(b - a)
            sample["finger_origins_apart_mm"] = round(float(1000 * span), 3)
            if native_vertices is not None and span > 1e-8:
                along_fingers = rotation.inv().apply((b - a) / span)
                sample["native_body_span_along_finger_origins_mm"] = round(
                    float(np.ptp(native_vertices @ along_fingers) * 1000), 3
                )
        if palm is not None:
            frame = Rotation.from_quat(palm[tick, 3:]).inv()
            sample["part_in_palm_mm"] = (
                (1000 * frame.apply(state[:3] - palm[tick, :3])).round(3).tolist()
            )
            held = frame.apply(rotation.apply(axis))
            sample["axis_in_palm"] = held.round(4).tolist()
            up = float(end_rotation.apply(held)[2])
            sample["held_axis_tilt_at_window_end_deg"] = round(
                float(np.rad2deg(np.arccos(np.clip(up, -1, 1)))), 4
            )
            sample["reference_travel_mm"] = round(
                float(1000 * np.linalg.norm(palm[tick, :3] - palm[start, :3])), 3
            )
            if tick in progress:
                sample["travel_fractions"] = progress[tick]
        output.append(sample)
    return {"arm": arm, "fingers": fingers, "palm_link": window.palm_link, "samples": output}


def _tangential_slip(time, part, pad, rows):
    if len(time) < 3:
        return {}
    indices = np.clip(time.searchsorted(rows[:, 0]), 1, len(time) - 2)
    gap = time[indices + 1] - time[indices - 1]
    impulse = rows[:, 6:9]
    weights = np.linalg.norm(impulse, axis=1)
    live = (weights > 0) & (np.abs(time[indices] - rows[:, 0]) < gap / 2)
    if not live.any():
        return {}
    indices, gap = indices[live], gap[live]
    points = rows[live, 3:6]
    weights = weights[live]

    def velocity(track):
        left, right = track[indices - 1], track[indices + 1]
        rotation = Rotation.from_quat(right[:, 3:]) * Rotation.from_quat(left[:, 3:]).inv()
        return (
            right[:, :3] - left[:, :3] + np.cross(rotation.as_rotvec(), points - track[indices, :3])
        ) / gap[:, None]

    relative = velocity(part) - velocity(pad)
    normal = impulse[live] / weights[:, None]
    tangent = relative - np.einsum("ij,ij->i", relative, normal)[:, None] * normal
    speeds = np.linalg.norm(tangent, axis=1)
    order = np.argsort(speeds)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    peak = int(speeds.argmax())
    return {
        "normal_impulse_Ns": round(float(weights.sum()), 6),
        "impulse_weighted_slip_mm_s": round(float(np.average(speeds, weights=weights)) * 1000, 2),
        "weighted_median_slip_mm_s": round(
            float(np.interp(0.5, cumulative, speeds[order])) * 1000, 3
        ),
        "signed_slip_world_xyz_mm_s": (1000 * np.average(tangent, weights=weights, axis=0))
        .round(2)
        .tolist(),
        "peak_slip_mm_s": round(1000 * float(speeds[peak]), 2),
        "peak_s": round(float(time[indices[peak]]), 6),
        "samples": int(live.sum()),
    }


def _surface_offset(triangles, point, direction):
    """Closest signed intersection along the measured contact normal, in metres."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    cross = np.cross(direction, v)
    determinant = np.einsum("ij,ij->i", u, cross)
    valid = np.abs(determinant) > 1e-12
    if not valid.any():
        return None
    inv = 1 / determinant[valid]
    w = point - a[valid]
    x = np.einsum("ij,ij->i", w, cross[valid]) * inv
    q = np.cross(w, u[valid])
    y = (q @ direction) * inv
    use = (x >= -1e-7) & (y >= -1e-7) & (x + y <= 1 + 1e-7)
    t = (np.einsum("ij,ij->i", v[valid], q) * inv)[use]
    return float(t[np.abs(t).argmin()]) if len(t) else None


def loaded_surface_clearance(scene, trace, impulses, rollout, request):
    """Measure authored and cooked gaps on the native load line before and after contact."""
    window, _ = resolve_contact_window(trace, impulses, request)
    time = trace["time_s"]
    parts = {
        str(name): track
        for names, poses in (
            ("object_names", "objects_pose"),
            ("context_body_names", "context_body_pose"),
        )
        if names in trace and poses in trace
        for name, track in zip(trace[names], trace[poses].swapaxes(0, 1), strict=True)
    }
    assets = {a.name: a for a in scene.assets}
    instances = {i.name: assets[i.asset] for i in scene.instances}
    subjects, filters = (impulses[k].tolist() for k in ("subjects", "filters"))
    if window.subject not in parts or window.subject not in subjects:
        raise ValueError("clearance requires a captured rigid subject and its point impulses")
    first = int(time.searchsorted(window.start_s))
    last = min(len(time) - 1, int(time.searchsorted(window.end_s, side="right")) - 1)
    if first > last or not window.partners:
        raise ValueError("clearance needs an observed interval and named rigid partners")
    points = impulses["normal_impulses"]
    strength = np.linalg.norm(points[:, 6:9], axis=1)
    points = points[
        (points[:, 1] == subjects.index(window.subject))
        & (strength > 0.02 * scene.physics_dt_s)
        & (points[:, 0] >= window.start_s)
        & (points[:, 0] <= window.end_s)
    ]
    # Static supports do not have a per-tick pose track.
    for instance in scene.instances:
        if instance.name in window.partners and not assets[instance.asset].dynamic:
            pose = instance.pose
            parts[instance.name] = np.broadcast_to(
                (*pose.position_m, *pose.quaternion_xyzw), (len(time), 7)
            )
    cooked = cooked_hulls(rollout, scene.world_frame, {window.subject, *window.partners})

    @cache
    def surfaces(name):
        visual, declared = geometry(instances[name])
        actual = cooked[name]
        return {
            "visual": visual.vertices[visual.faces],
            "declared": np.concatenate([p.vertices[p.faces] for p in declared]),
            "cooked": np.concatenate([p[ConvexHull(p).simplices] for p in actual]),
        }

    result = {}
    for name in window.partners:
        if (
            name not in parts
            or name not in filters
            or not cooked[name]
            or not cooked[window.subject]
        ):
            result[name] = {
                "unavailable": "Use pad-surface for robot links."
                if name in trace.get("link_names", ())
                else "missing body pose or native cooked convex shapes"
            }
            continue
        samples = points[points[:, 2] == filters.index(name)]
        if not len(samples):
            result[name] = {"unavailable": "no measured normal load above 0.02 N in the window"}
            continue
        initial = samples[samples[:, 0] == samples[:, 0].min()]
        hit = max(initial, key=lambda p: np.linalg.norm(p[6:9]))
        touched = int(np.argmin(abs(time - hit[0])))
        subject, partner = parts[window.subject], parts[name]
        fixed = Rotation.from_quat(partner[:, 3:])
        recorded = Rotation.from_quat(subject[touched, 3:])
        anchor = recorded.inv().apply(hit[3:6] - subject[touched, :3])
        normal = fixed[touched].inv().apply(hit[6:9] / np.linalg.norm(hit[6:9]))
        moving = Rotation.from_quat(subject[:, 3:])
        a, b = surfaces(window.subject), surfaces(name)
        indices = sorted(
            set(np.linspace(first, last, 13, dtype=int)) | {touched, max(first, touched - 1)}
        )
        readings = []
        for i in indices:
            world = moving[i].apply(anchor) + subject[i, :3]
            origin = fixed[i].inv().apply(world - partner[i, :3])
            local_normal = moving[i].inv().apply(fixed[i].apply(normal))
            gap = {}
            for key, triangles in a.items():
                subject_edge = _surface_offset(triangles, anchor, local_normal)
                partner_edge = _surface_offset(b[key], origin, normal)
                gap[key] = (
                    round(1000 * (subject_edge - partner_edge), 3)
                    if subject_edge is not None and partner_edge is not None
                    else None
                )
            readings.append({"s": round(float(time[i]), 6), "gap_mm": gap})
        result[name] = {
            "first_load_s": round(float(time[touched]), 6),
            "anchor_subject_mm": (1000 * anchor).round(3).tolist(),
            "normal_in_partner": normal.round(4).tolist(),
            "native_load_separation_mm": round(1000 * float(hit[9]), 3),
            "samples": readings,
        }
    return {
        "scope": "Discrete intersections along the first measured normal load line. "
        "Positive is a gap; null means that the ray missed. Contact offsets and "
        "possible collisions on other lines are outside this measurement.",
        "subject": window.subject,
        "partners": result,
    }


def _sampled_face_margin(points, normals, hit, sample):
    normal = normals[sample]
    delta = points - points[sample]
    plane = (normals @ normal >= 0.97) & (np.abs(delta @ normal) < 0.00025)
    _, _, basis = np.linalg.svd(normal[None, :])
    tangent = basis[1:].T
    boundary = np.unique(np.round(delta[plane] @ tangent, 6), axis=0)
    if len(boundary) < 4 or np.linalg.matrix_rank(boundary - boundary[0], tol=1e-6) < 2:
        return None
    edges = ConvexHull(boundary).equations
    spacing = float(np.percentile(cKDTree(boundary).query(boundary, k=2)[0][:, 1], 90))
    gaps = edges[:, :2] @ ((hit - points[sample]) @ tangent) + edges[:, 2]
    edge = int(gaps.argmax())
    return float(-gaps[edge] * 1000), spacing * 1000, tangent @ edges[edge, :2]


def sampled_pad_offsets(rollout, scene, robot_asset, trace, impulses, action, window):
    """Register attributed contact points against a separately attested surface sample."""
    receipt = saved(action.reference)
    surface = Path(action.registration).resolve(strict=True)
    expected = digest(rollout / "scene.yaml")
    if action.environment:
        from demo2eval.domain.contracts import SceneSpec, read_contract

        reference = read_contract(action.environment, SceneSpec)
        if reference.robots != scene.robots or reference.world_frame != scene.world_frame:
            raise ValueError("sampled pad surfaces require an unchanged embodiment and station")
        expected = digest(action.environment)
    if (
        receipt["state"] != "completed"
        or expected not in receipt["inputs"].values()
        or receipt["inputs"].get(str(robot_asset.resolve())) != digest(robot_asset)
        or receipt["outputs"].get(str(surface)) != digest(surface)
    ):
        raise ValueError("sampled surfaces need a completed probe of this exact scene")
    subject = action.target
    subjects, filters = (impulses[k].tolist() for k in ("subjects", "filters"))
    contact = impulses["normal_impulses"]
    contact = contact[contact[:, 1] == subjects.index(subject)]
    clock, names = trace["time_s"], trace["link_names"].tolist()
    subject_index = trace["contact_object_names"].tolist().index(subject)
    observed_filters = trace["contact_filter_names"].tolist()
    results = {}
    with np.load(surface, allow_pickle=False) as cloud:
        for pad in window.partners:
            key = pad.replace("/", "__")
            if key not in cloud or pad not in names:
                continue
            xyz, normals = cloud[key], cloud[key + "__normal"]
            if xyz.shape != normals.shape or xyz.ndim != 2 or xyz.shape[1] != 3:
                raise ValueError("probe points and outward normals must match in the pad frame")
            rows = contact[contact[:, 2] == filters.index(pad)]
            if not len(rows) or not len(xyz):
                continue
            first_point = float(rows[:, 0].min())
            force = trace["contacts_force_xyz_N_depth_m_count"][
                :, subject_index, observed_filters.index(pad), :3
            ]
            load = clock[np.linalg.norm(force, axis=1) > 0.02]
            load = load[(load >= window.start_s) & (load <= window.end_s)]
            if not load.size:
                results[pad] = {"first_contact_point_s": round(first_point, 6), "matched_points": 0}
                continue
            start = float(load[0])
            rows = rows[(rows[:, 0] >= start - 1e-8) & (rows[:, 0] <= start + 0.04 + 1e-8)]
            rows = rows[np.linalg.norm(rows[:, 6:9], axis=1) > 0]
            magnitudes = np.linalg.norm(rows[:, 6:9], axis=1)
            distances, offsets, margins = [], [], []
            for hit in rows[np.argsort(magnitudes)[-32:]]:
                i = int(np.abs(clock - hit[0]).argmin())
                pose = trace["link_pose_m_xyzw"][i, names.index(pad)]
                inverse = Rotation.from_quat(pose[3:]).inv()
                point = inverse.apply(hit[3:6] - pose[:3])
                direction = inverse.apply(hit[6:9] / np.linalg.norm(hit[6:9]))
                aligned = np.flatnonzero(normals @ direction >= 0.7)
                delta = xyz[aligned] - point
                if not len(delta):
                    continue
                length = np.linalg.norm(delta, axis=1)
                nearest = int(length.argmin())
                distances.append(length[nearest] * 1000)
                offsets.append((delta[nearest] @ direction) * 1000)
                margin = _sampled_face_margin(xyz, normals, point, aligned[nearest])
                if margin and length[nearest] * 1000 <= margin[1]:
                    margins.append(margin)
            results[pad] = {
                "first_contact_point_s": round(first_point, 6),
                "first_resultant_above_0_02_N_s": round(start, 6),
                "matched_points": len(distances),
                "sample_distance_median_mm": round(float(np.median(distances)), 3)
                if distances
                else None,
                "signed_offset_median_mm": round(float(np.median(offsets)), 3) if offsets else None,
            }
            if margins:
                values, spacing = np.asarray([m[:2] for m in margins]).T
                median = float(np.median(values))
                near_median = int(np.abs(values - median).argmin())
                results[pad]["sampled_face_inboard"] = {
                    "median_margin_mm": round(median, 3),
                    "sampling_p90_mm": round(float(np.median(spacing)), 3),
                    "nearest_edge_outward_local": margins[near_median][2].round(4).tolist(),
                    "points": len(margins),
                    "scope": "Signed margin inside the convex envelope of aligned planar samples. "
                    "Treat margins near the sample spacing as unresolved.",
                }
    report = {
        "scope": "40 ms from the first native resultant above 0.02 N. Nearest hit with aligned "
        "normal in the same rigid pad frame. Sparse or distant samples cannot attest depth.",
        "probe": receipt["id"],
        "subject": subject,
        "pads": results,
    }
    metadata = surface.with_suffix(".json")
    if metadata.is_file() and receipt["outputs"].get(str(metadata)) == digest(metadata):
        if springs := saved(metadata).get("loaded_articulation_contact_springs"):
            report["loaded_articulation_contact_springs"] = springs
    return report
