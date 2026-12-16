import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from demo2eval.reconstruction.geometry import collision_planes


def _face(outline):
    hull = ConvexHull(outline)
    if len(hull.vertices) != len(outline):
        raise ValueError("aperture landmarks must define a convex opening")
    return hull.equations


def openings(task, assets=None):
    result = {}
    for name, aperture in task.hanging.apertures.items():
        lower = upper = _face(aperture.xz_m)
        solids = None
        if aperture.positive_xz_m is not None:
            if not assets:
                raise ValueError("a tapered opening requires the collision geometry")
            upper = _face(aperture.positive_xz_m)
            parts = collision_planes(assets[name])
            solids = np.vstack(parts), np.cumsum([0, *map(len, parts[:-1])])
        result[name] = aperture.half_width_m, (lower, upper), solids
    return result


def _obstructed(segment, solids):
    planes, offsets = solids
    values = segment @ planes[:, :3].T + planes[:, 3]
    rate = values[1] - values[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = -values[0] / rate
    enter = np.where(rate < 0, crossing, np.where((rate == 0) & (values[0] > 0), 2.0, 0.0))
    exit_ = np.where(rate > 0, crossing, 1.0)
    return np.any(np.maximum.reduceat(enter, offsets) <= np.minimum.reduceat(exit_, offsets))


def threaded(pegs, aperture):
    """Test both faces at their actual Y coordinates, even when a peg points backwards."""
    half, faces, solids = aperture
    start, end = pegs[:, 0], pegs[:, 1]
    cross = (np.minimum(start[:, 1], end[:, 1]) < -half) & (
        np.maximum(start[:, 1], end[:, 1]) > half
    )
    ids = np.flatnonzero(cross)
    if not len(ids):
        return []
    delta = end[ids] - start[ids]
    fraction = (np.array([-half, half]) - start[ids, 1, None]) / delta[:, 1, None]
    points = start[ids, None, :] + fraction[:, :, None] * delta[:, None, :]
    for i, hull in enumerate(faces):
        inside = (points[:, i, [0, 2]] @ hull[:, :2].T + hull[:, 2] < 0).all(axis=1)
        ids, points = ids[inside], points[inside]
    return [
        int(i)
        for i, p in zip(ids, points, strict=True)
        if solids is None or not _obstructed(p, solids)
    ]


def approach(task, body, events, times):
    rack = body[task.container]
    for event in events:
        hit = event.get("new_contact_during_load")
        name = event["subject"]
        if not hit or hit["other"] != task.container or name not in task.objects:
            continue
        i = int(np.argmin(abs(times - hit["first_s"]))) - 1
        if i < 0:
            continue
        aperture = task.hanging.apertures[name]
        ring = np.asarray(aperture.xz_m)
        x, z = (ring.max(0) + ring.min(0)) / 2
        world = (
            Rotation.from_quat(rack[i, 3:]).apply(np.asarray(task.hanging.pegs_m).reshape(-1, 3))
            + rack[i, :3]
        )
        item = body[name][i]
        local = Rotation.from_quat(item[3:]).inv().apply(world - item[:3]).reshape(-1, 2, 3)
        errors = local[:, 1] - [x, 0, z]
        j = int(np.argmin(np.linalg.norm(errors, axis=1)))
        hit["before_touch"] = dict(
            time_s=round(float(times[i]), 6),
            nearest_peg=j,
            tip_minus_loop_xyz_mm=(1000 * errors[j]).round(2).tolist(),
            loop_half_width_mm=round(aperture.half_width_m * 1000, 2),
            rack_motion_xy_mm=(1000 * (rack[i, :2] - rack[0, :2])).astype(float).round(2).tolist(),
        )


def hanging_status(task, apertures, bodies, local_vertices, contacts):
    subjects, filters, forces = contacts

    def touching(name):
        return {
            other: entry[2]
            for other, entry in zip(filters, forces[subjects.index(name)], strict=True)
            if entry[4] > 0 and np.linalg.norm(entry[:3]) > 1e-5
        }

    rack = task.container
    anchor = bodies[rack]
    rotation = Rotation.from_quat(anchor.quaternion_xyzw)
    pegs = rotation.apply(np.array(task.hanging.pegs_m).reshape(-1, 3)) + anchor.position
    base = touching(rack)
    support = task.hanging.support
    upright = rotation.as_matrix()[2, 2] >= np.cos(np.deg2rad(7))
    valid = upright and base.get(support, 0) > 1e-5 and not set(base) - {support, *task.objects}
    assigned = {}
    loaded = []
    for name in task.objects:
        obj = bodies[name]
        rotation = Rotation.from_quat(obj.quaternion_xyzw).as_matrix()
        local = (pegs - obj.position) @ rotation
        ids = threaded(local.reshape(-1, 2, 3), apertures[name])
        hit = touching(name)
        if (
            set(hit) == {rack}
            and hit[rack] > 1e-5
            and (local_vertices[name] @ rotation[2]).min() + obj.position[2]
            > task.hanging.support_z_m
        ):
            loaded.append(name)
        if len(ids) == 1:
            assigned[name] = ids[0]
    return dict(
        assigned=assigned,
        supported=loaded,
        rack_stable=bool(valid),
        complete=bool(valid and len(set(assigned.values())) == len(loaded) == len(task.objects)),
    )
