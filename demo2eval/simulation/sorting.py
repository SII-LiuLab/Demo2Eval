import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.reconstruction.geometry import geometry


def cavity(asset):
    parts = geometry(asset)[1]
    if len(parts) != 5:
        raise ValueError("sorting requires one floor and four walls")
    solids = sorted((m.vertices for m in parts), key=lambda v: v[:, 2].max())
    floor = solids[0][:, 2].max()
    walls = np.vstack(solids[1:])
    rim = walls[:, 2].max()
    if not rim > floor or not np.all(np.isclose(walls[:, 2], floor) | np.isclose(walls[:, 2], rim)):
        raise ValueError("basket walls must connect the floor to a single rim")

    def ring(z):
        xy = walls[np.isclose(walls[:, 2], z), :2]
        inside = np.abs(xy).min(0)
        outside = np.abs(xy).max(0)
        if np.any(inside <= 0) or np.any(outside <= inside):
            raise ValueError("basket has no positive wall thickness or opening")
        for a in (-1, 1):
            for b in (-1, 1):
                for size in (inside, outside):
                    if not np.isclose(xy, size * [a, b]).all(1).any():
                        raise ValueError("missing basket corner")
        return inside

    bottom, top = ring(floor), ring(rim)
    if np.any(bottom > top) or np.any(np.min(abs(solids[0][:, :2]), axis=0) < bottom):
        raise ValueError("invalid tapered basket base")
    return floor, rim, bottom, top


def sorting_status(task, cavities, bodies, points, contacts, surfaces):
    """An item above the mouth still needs a load path to its own basket floor."""
    subjects, filters, forces = contacts
    eps = 8 * np.finfo(np.float32).eps

    def contact(a, b):
        return forces[subjects.index(a), filters.index(b)]

    def touching(a):
        return {
            b
            for b, row in zip(filters, forces[subjects.index(a)], strict=True)
            if row[4] > 0 and np.linalg.norm(row[:3]) > 1e-5
        }

    bins = task.containers
    inside = {k: [] for k in task.objects}
    supported = set()
    valid = True
    for name in bins:
        basket = bodies[name]
        inv = Rotation.from_quat(basket.quaternion_xyzw).inv()
        valid &= inv.as_matrix()[2, 2] >= np.cos(np.deg2rad(7))
        links = touching(name)
        valid &= not any("/" in other or other in bins for other in links)
        valid &= any(
            other not in task.objects
            and "/" not in other
            and other not in bins
            and contact(name, other)[2] > 1e-5
            for other in links
        )
        floor, rim, low, high = cavities[name]
        for item, cloud in points.items():
            xyz = inv.apply(cloud - basket.position)
            delta = xyz[:, 2] - floor
            limit = low + (high - low) * np.clip(delta[:, None] / (rim - floor), 0, 1)
            load = contact(item, name)
            if delta.min() < -eps - min(0.001, load[3]) or np.any(abs(xyz[:, :2]) >= limit):
                continue
            inside[item].append(name)
            if task.destinations[item] == name and load[2] > 1e-5 and delta.min() <= 0.001:
                supported.add(item)
    parents = {}
    for item, bin_name in task.destinations.items():
        links = touching(item) - {bin_name}
        valid &= inside[item] == [bin_name] and all(
            task.destinations.get(k) == bin_name for k in links
        )
        parents[item] = {k for k in links if contact(item, k)[2] > 1e-5}
    while extra := {item for item, links in parents.items() if links & supported} - supported:
        supported.update(extra)
    if valid and supported == set(task.objects):
        for item, links in parents.items():
            for parent in links:
                body = bodies[parent]
                xyz = (
                    Rotation.from_quat(body.quaternion_xyzw)
                    .inv()
                    .apply(points[item] - body.position)
                )
                depth = min(0.001, contact(item, parent)[3]) + eps
                if any(
                    np.any((xyz @ q[:, :3].T + q[:, 3] < -depth).all(1)) for q in surfaces[parent]
                ):
                    valid = False
    return dict(
        inside=inside,
        supported=sorted(supported),
        complete=bool(valid and supported == set(task.objects)),
    )
