"""Shared metric geometry for rendering, collision, predicates and previews."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from demo2eval.domain.contracts import AssetSpec, MaterialSpec


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray


def texture_uv(vertices: np.ndarray, material: MaterialSpec, *, upper_left: bool = False):
    local = vertices - np.asarray(material.uv_origin_m)
    if material.uv_projection == "cylindrical_z":
        if material.uv_height_m is None:
            raise ValueError("cylindrical mapping requires an explicit metric height")
        uv = np.column_stack(
            (
                np.arctan2(local[:, 1], local[:, 0]) / (2 * np.pi) + 0.5,
                local[:, 2] / material.uv_height_m + 0.5,
            )
        )
    else:
        if material.uv_extent_m is None:
            raise ValueError("object-fixed texture coordinates require a metric UV extent")
        uv = local[:, material.uv_axes] / np.asarray(material.uv_extent_m) + 0.5
    if upper_left:
        # glTF starts at the image's upper-left; USD's st convention starts at the lower-left.
        uv[:, 1] = 1 - uv[:, 1]
    return uv.astype(np.float32)


def textured_mesh(mesh: Mesh, material: MaterialSpec, *, upper_left: bool = False):
    """Duplicate cylindrical seam vertices so interpolation cannot cross the label atlas."""
    uv = texture_uv(mesh.vertices, material, upper_left=upper_left)
    if material.uv_projection != "cylindrical_z":
        return mesh, uv
    corners = uv[mesh.faces].copy()
    seam = np.ptp(corners[..., 0], axis=1) > 0.5
    corners[..., 0] += seam[:, None] & (corners[..., 0] < 0.5)
    vertices = mesh.vertices[mesh.faces].reshape(-1, 3)
    return Mesh(vertices, np.arange(len(vertices)).reshape(-1, 3)), corners.reshape(-1, 2)


def material_surfaces(asset: AssetSpec, visual: Mesh | None = None):
    """Partition appearance only; collision geometry and mass remain the original physical mesh."""
    visual = geometry(asset)[0] if visual is None else visual
    if not asset.surface_bands:
        return [("body", visual, asset.color_rgb, asset.material)]
    axis = asset.surface_bands[0].axis
    minimum, maximum = visual.vertices[:, axis].min(), visual.vertices[:, axis].max()
    cuts = sorted(
        {
            minimum,
            maximum,
            *(
                float(np.clip(v, minimum, maximum))
                for b in asset.surface_bands
                for v in b.interval_m
            ),
        }
    )
    groups = {}
    styles = {"body": (asset.color_rgb, asset.material)}
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        middle = (low + high) / 2
        band = next(
            (b for b in asset.surface_bands if b.interval_m[0] <= middle <= b.interval_m[1]), None
        )
        name = band.name if band else "body"
        if band:
            styles[name] = (band.color_rgb, band.material)
        part = clip_surface(visual, axis, low, above=True)
        if high < maximum:
            part = clip_surface(part, axis, high, above=False)
        if len(part.faces):
            groups.setdefault(name, []).append(part)
    return [(name, merge(parts), *styles[name]) for name, parts in groups.items()]


def read_stl(path: Path) -> Mesh:
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * count or not count:
        raise ValueError("mesh adapter requires nonempty binary STL")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    triangles = np.frombuffer(data, dtype=dtype, offset=84)["vertices"].astype(float)
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    if not np.isfinite(vertices).all():
        raise ValueError("mesh contains nonfinite vertices")
    return Mesh(vertices, inverse.reshape(-1, 3))


def write_stl(path: Path, mesh: Mesh):
    """Write metric geometry without changing source winding or coordinate frames."""
    import struct

    triangles = mesh.vertices[mesh.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-30)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        output.write(bytes(80) + struct.pack("<I", len(triangles)))
        for normal, triangle in zip(normals, triangles, strict=True):
            output.write(struct.pack("<12fH", *normal, *triangle.ravel(), 0))


def clip_surface(mesh: Mesh, axis: int, offset_m: float, *, above: bool) -> Mesh:
    """Clip surface triangles for paint boundaries; no collision caps are introduced."""
    if axis not in (0, 1, 2) or not np.isfinite(offset_m):
        raise ValueError("surface clipping needs an explicit metric coordinate plane")
    triangles = mesh.vertices[mesh.faces]
    signed = triangles[..., axis] - offset_m
    inside = signed >= 0 if above else signed < 0
    kept = triangles[inside.all(1)]
    vertices = kept.reshape(-1, 3).tolist()
    faces = np.arange(len(vertices)).reshape(-1, 3).tolist()
    for triangle in triangles[inside.any(1) & ~inside.all(1)]:
        polygon = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
            da, db = a[axis] - offset_m, b[axis] - offset_m
            inside_a, inside_b = da >= 0 if above else da < 0, db >= 0 if above else db < 0
            if inside_a:
                polygon.append(a)
            if inside_a != inside_b:
                polygon.append(a + (b - a) * (da / (da - db)))
        for index in range(1, len(polygon) - 1):
            points = np.array([polygon[0], polygon[index], polygon[index + 1]])
            if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) < 1e-16:
                continue
            start = len(vertices)
            vertices.extend(points)
            faces.append([start, start + 1, start + 2])
    return Mesh(np.array(vertices).reshape(-1, 3), np.array(faces, dtype=int).reshape(-1, 3))


def section(mesh: Mesh, normal: np.ndarray, offset_m: float) -> np.ndarray:
    """Intersect triangle edges with n·x=offset; sparse vertex samples miss contact faces."""
    normal = np.array(normal, float, copy=True)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError("section requires a finite nonzero plane normal")
    if not np.isfinite(offset_m):
        raise ValueError("section offset must be finite in metres")
    normal /= np.linalg.norm(normal)
    triangles = mesh.vertices[mesh.faces]
    points = []
    for first, second in [(0, 1), (1, 2), (2, 0)]:
        a, b = triangles[:, first], triangles[:, second]
        da, db = a @ normal - offset_m, b @ normal - offset_m
        crosses = ((da <= 0) & (db >= 0)) | ((da >= 0) & (db <= 0))
        proper = crosses & (np.abs(da - db) > 1e-12)
        fraction = da[proper] / (da[proper] - db[proper])
        points.append(a[proper] + fraction[:, None] * (b[proper] - a[proper]))
        points.extend([a[np.abs(da) <= 1e-12], b[np.abs(db) <= 1e-12]])
    return np.unique(np.round(np.concatenate(points), 12), axis=0)


def box(dimensions, center=(0, 0, 0)) -> Mesh:
    v = np.array([[x, y, z] for z in [-1, 1] for y in [-1, 1] for x in [-1, 1]], float)
    v = v * np.asarray(dimensions) / 2 + np.asarray(center)
    faces = np.array(
        [
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 6, 7],
            [2, 7, 3],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ],
        int,
    )
    return Mesh(v, faces)


def merge(parts: list[Mesh]) -> Mesh:
    vertices, faces, offset = [], [], 0
    for p in parts:
        vertices.append(p.vertices)
        faces.append(p.faces + offset)
        offset += len(p.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(faces))


def lathe(profile: list[tuple[float, float]], segments: int = 64) -> Mesh:
    angle = np.arange(segments) * 2 * np.pi / segments
    rings = [
        np.column_stack((r * np.cos(angle), r * np.sin(angle), np.full(segments, z)))
        for r, z in profile
    ]
    faces = []
    for ring in range(len(profile) - 1):
        for i in range(segments):
            j = (i + 1) % segments
            a, b = ring * segments + i, ring * segments + j
            c, d = (ring + 1) * segments + i, (ring + 1) * segments + j
            faces.extend([[a, b, d], [a, d, c]])
    return Mesh(np.concatenate(rings), np.asarray(faces))


def cylinder(radius: float, height: float, z: float = 0) -> Mesh:
    return lathe(
        [
            (0, z - height / 2),
            (radius, z - height / 2),
            (radius, z + height / 2),
            (0, z + height / 2),
        ]
    )


def cylinder_parts(radius: float, height: float, sectors: int) -> list[Mesh]:
    """Partition the unchanged 64-segment cylinder into closed, disjoint convex solids."""
    if sectors not in (1, 2, 4, 8, 16) or min(radius, height) <= 0:
        raise ValueError("cylinder parts need positive dimensions and a supported partition")
    if sectors == 1:
        return [cylinder(radius, height)]
    parts = []
    step = 64 // sectors
    for index in range(sectors):
        angles = np.arange(index * step, (index + 1) * step + 1) * 2 * np.pi / 64
        xy = np.r_[[[0.0, 0.0]], np.c_[radius * np.cos(angles), radius * np.sin(angles)]]
        count = len(xy)
        vertices = np.r_[
            np.c_[xy, np.full(count, -height / 2)],
            np.c_[xy, np.full(count, height / 2)],
        ]
        faces = []
        for i in range(1, count - 1):
            faces.extend([[0, i + 1, i], [count, count + i, count + i + 1]])
        for i in range(count):
            j = (i + 1) % count
            faces.extend([[i, j, count + j], [i, count + j, count + i]])
        parts.append(Mesh(vertices, np.asarray(faces)))
    return parts


def frustum_parts(r0: float, r1: float, z0: float, z1: float, sectors: int) -> list[Mesh]:
    """Partition a regular 64-sided frustum without changing its metric boundary."""
    parts = []
    for part in cylinder_parts(1, 1, sectors):
        vertices = part.vertices.copy()
        t = vertices[:, 2] + 0.5
        vertices[:, :2] *= ((1 - t) * r0 + t * r1)[:, None]
        vertices[:, 2] = z0 + t * (z1 - z0)
        parts.append(Mesh(vertices, part.faces))
    return parts


def profiled_bottle(
    dimensions,
    exponent: float,
    neck_diameter_m: float | None = None,
    base_bevel_m: float | None = None,
) -> tuple[Mesh, list[Mesh]]:
    """A superelliptic body with a circular neck; all consumers share the same SI mesh."""
    from scipy.spatial import ConvexHull

    x, y, height = dimensions
    angle = np.arange(64) * 2 * np.pi / 64
    neck = min(x, y) * 0.45 if neck_diameter_m is None else neck_diameter_m
    base = -0.42 if base_bevel_m is None else -0.5 + base_bevel_m / height
    rings = []
    for width, depth, z, power in [
        (0, 0, -0.5, 2),
        (x * 0.8, y * 0.8, -0.5, exponent),
        (x, y, base, exponent),
        (x, y, 0.22, exponent),
        (neck, neck, 0.38, 2),
        (neck, neck, 0.5, 2),
        (0, 0, 0.5, 2),
    ]:
        u, v = np.cos(angle), np.sin(angle)
        rings.append(
            np.column_stack(
                (
                    width / 2 * np.sign(u) * abs(u) ** (2 / power),
                    depth / 2 * np.sign(v) * abs(v) ** (2 / power),
                    np.full(len(angle), z * height),
                )
            )
        )
    # Reuse the established ring topology, including its consistent surface winding.
    topology = lathe([(1, n) for n in range(len(rings))]).faces
    visual = Mesh(np.concatenate(rings), topology)
    collisions = []
    for lower, upper in zip(rings[1:-2], rings[2:-1], strict=True):
        vertices = np.concatenate([lower, upper])
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        normals = np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        )
        reverse = np.sum(normals * hull.equations[:, :3], axis=1) < 0
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
        collisions.append(Mesh(vertices, faces))
    return visual, collisions


def curtain_offset(y, z, height: float, parameters: dict) -> np.ndarray:
    amplitude = parameters.get("fold_depth_m", 0.012)
    wavelength = parameters.get("fold_period_m", 0.12)
    if wavelength <= 0:
        raise ValueError("curtain fold period must be positive in metres")
    return amplitude * np.sin(2 * np.pi * y / wavelength) * (0.7 + 0.3 * z / height)


def convex_xy_quarters(source: Mesh) -> tuple[Mesh, ...]:
    """Partition a convex exterior at local x/y zero without changing its solid."""
    from scipy.spatial import ConvexHull, QhullError

    def hull_mesh(vertices):
        vertices = np.unique(np.round(vertices, 12), axis=0)
        try:
            hull = ConvexHull(vertices)
        except QhullError as error:
            raise ValueError("convex partition needs a finite three-dimensional solid") from error
        faces = hull.simplices.copy()
        triangle = vertices[faces]
        normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        reverse = np.einsum("ni,ni->n", normal, hull.equations[:, :3]) < 0
        faces[reverse] = faces[reverse][:, (0, 2, 1)]
        used = np.unique(faces)
        indices = np.full(len(vertices), -1, int)
        indices[used] = np.arange(len(used))
        return Mesh(vertices[used], indices[faces])

    if not np.isfinite(source.vertices).all():
        raise ValueError("convex partition needs finite SI vertices")
    whole = hull_mesh(source.vertices)
    parts = []
    for x, y in ((False, False), (True, False), (False, True), (True, True)):
        quarter = clip_surface(clip_surface(whole, 0, 0, above=x), 1, 0, above=y)
        if not len(quarter.faces) or np.any(np.ptp(quarter.vertices, axis=0) <= 1e-12):
            continue
        parts.append(hull_mesh(quarter.vertices))
    return tuple(parts)


def bounded_convex_parts(source: Mesh, vertex_limit: int = 64) -> tuple[Mesh, ...]:
    """Split an oversized convex solid exactly; keep its exterior and occupied volume.

    Leave capacity for cooked faces as well as vertices; the authored native hull
    vertex limit remains 128. Neither native surface tolerance nor geometry changes.
    Partition through the solid's own center, so translated compound parts work too.
    """
    from scipy.spatial import ConvexHull

    hull = ConvexHull(source.vertices)
    if len(hull.vertices) <= vertex_limit:
        return (source,)
    center = (source.vertices.min(0) + source.vertices.max(0)) / 2
    local = Mesh(source.vertices - center, source.faces)
    quarters = convex_xy_quarters(local)
    if len(quarters) < 2 or any(
        len(ConvexHull(part.vertices).vertices) >= len(hull.vertices) for part in quarters
    ):
        raise ValueError("precision hull cannot be partitioned within the native vertex limit")
    return tuple(
        Mesh(part.vertices + center, part.faces)
        for quarter in quarters
        for part in bounded_convex_parts(quarter, vertex_limit)
    )


def geometry(asset: AssetSpec) -> tuple[Mesh, list[Mesh]]:
    x, y, h = asset.dimensions_m
    if asset.shape == "mesh":
        visual = read_stl(asset.visual_source)
        if not np.allclose(
            np.ptp(visual.vertices, axis=0), asset.dimensions_m, rtol=1e-5, atol=1e-8
        ):
            raise ValueError(
                "mesh extents differ from declared SI dimensions; rescale the source explicitly"
            )
        if asset.collision_sources:
            return visual, [read_stl(source) for source in asset.collision_sources]
        collision = read_stl(asset.collision_source) if asset.collision_source else visual
        return visual, [collision]
    if asset.shape == "curtain":
        wavelength = asset.parameters.get("fold_period_m", 0.12)
        if wavelength <= 0:
            raise ValueError("curtain fold period must be positive in metres")
        rows, columns = 24, max(64, int(y / wavelength * 12))
        vertices = np.asarray(
            [
                [curtain_offset(v, z, h, asset.parameters), v, z]
                for z in np.linspace(-h / 2, h / 2, rows + 1)
                for v in np.linspace(-y / 2, y / 2, columns + 1)
            ]
        )
        faces = []
        for row in range(rows):
            for col in range(columns):
                a = row * (columns + 1) + col
                faces.extend([[a, a + 1, a + columns + 2], [a, a + columns + 2, a + columns + 1]])
        return Mesh(vertices, np.asarray(faces)), [box(asset.dimensions_m)]
    if asset.shape == "box":
        visual = box(asset.dimensions_m)
        collider = box(asset.collision_dimensions_m) if asset.collision_dimensions_m else visual
        return visual, [collider]
    if asset.shape == "cylinder":
        visual = cylinder(x / 2, h)
        sectors = asset.collision_cooking.cylinder_sectors if asset.collision_cooking else 1
        return visual, cylinder_parts(x / 2, h, sectors) if sectors != 1 else [visual]
    if asset.shape == "bottle":
        sectors = asset.collision_cooking.cylinder_sectors if asset.collision_cooking else 1
        if "body_exponent" in asset.parameters:
            if sectors != 1:
                raise ValueError(
                    "profiled bottles need an explicit convex-part mesh for partitioning"
                )
            return profiled_bottle(
                asset.dimensions_m,
                asset.parameters["body_exponent"],
                asset.parameters.get("neck_diameter_m"),
                asset.parameters.get("base_bevel_m"),
            )
        r = x / 2
        profile = [
            (r * 0.8, -h / 2),
            (r, -h / 2 + asset.parameters.get("base_bevel_m", 0.08 * h)),
            (r, h * 0.22),
            (r * 0.45, h * 0.38),
            (r * 0.45, h / 2),
        ]
        visual = lathe([(0, -h / 2), *profile, (0, h / 2)])
        # Closed convex frusta share the visual profile; coarse cylinders miss its ends.
        parts = []
        for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:], strict=True):
            parts.extend(
                frustum_parts(r0, r1, z0, z1, sectors)
                if sectors != 1
                else [lathe([(0, z0), (r0, z0), (r1, z1), (0, z1)])]
            )
        return visual, parts
    if asset.shape == "bucket":
        if {"floor_m", "inner_bottom_radius_m"} & asset.parameters.keys():
            return profiled_bucket(asset)
        thickness = asset.parameters["wall_m"]
        rb, rt = asset.parameters["bottom_radius_m"], x / 2
        visual = lathe(
            [
                (0, -h / 2),
                (rb, -h / 2),
                (rt, h / 2),
                (rt - thickness, h / 2),
                (rb - thickness, -h / 2 + thickness),
                (0, -h / 2 + thickness),
            ]
        )
        sectors = asset.collision_cooking.cylinder_sectors if asset.collision_cooking else 1
        floor_z = -h / 2 + thickness / 2
        parts = (
            [cylinder(rb, thickness, floor_z)]
            if sectors == 1
            else [
                Mesh(part.vertices + (0, 0, floor_z), part.faces)
                for part in cylinder_parts(rb, thickness, sectors)
            ]
        )
        # Individual convex wedges preserve the cavity under PhysX collision cooking.
        for i in range(64):
            angles = np.array([i, i + 1]) * 2 * np.pi / 64
            verts = []
            for z, r in [(-h / 2, rb), (h / 2, rt)]:
                for radius in [r - thickness, r]:
                    verts.extend([[radius * np.cos(a), radius * np.sin(a), z] for a in angles])
            parts.append(Mesh(np.asarray(verts), box((1, 1, 1)).faces))
        return visual, parts
    if asset.shape == "coin_bin":
        wall = asset.parameters["wall_m"]
        slot_w, slot_l = asset.parameters["slot_width_m"], asset.parameters["slot_length_m"]
        parts = [
            box((x, y, wall), (0, 0, -h / 2 + wall / 2)),
            box((wall, y, h), (-x / 2 + wall / 2, 0, 0)),
            box((wall, y, h), (x / 2 - wall / 2, 0, 0)),
            box((x - 2 * wall, wall, h), (0, -y / 2 + wall / 2, 0)),
            box((x - 2 * wall, wall, h), (0, y / 2 - wall / 2, 0)),
        ]
        z = h / 2 - wall / 2
        parts += [
            box(((x - slot_l) / 2, y, wall), (sign * (x + slot_l) / 4, 0, z)) for sign in [-1, 1]
        ]
        parts += [
            box((slot_l, (y - slot_w) / 2, wall), (0, sign * (y + slot_w) / 4, z))
            for sign in [-1, 1]
        ]
        if "stud_radius_m" in asset.parameters:
            radius = asset.parameters["stud_radius_m"]
            height = asset.parameters["stud_height_m"]
            bevel = min(height / 3, radius / 8)
            stud = lathe(
                [
                    (0, h / 2),
                    (radius, h / 2),
                    (radius, h / 2 + height - bevel),
                    (radius - bevel, h / 2 + height),
                    (0, h / 2 + height),
                ]
            )
            for sx in (-1, 1):
                for sy in (-1, 1):
                    center = np.array(
                        [
                            sx * asset.parameters["stud_pitch_x_m"] / 2,
                            sy * asset.parameters["stud_pitch_y_m"] / 2,
                            0,
                        ]
                    )
                    parts.append(Mesh(stud.vertices + center, stud.faces))
        return merge(parts), parts
    if asset.shape == "coin_holder":
        slot = asset.parameters["slot_width_m"]
        depth = asset.parameters["slot_depth_m"]
        parts = [box((x, y, h - depth), (0, 0, -depth / 2))]
        parts += [
            box(((x - slot) / 2, y, depth), (sign * (x + slot) / 4, 0, (h - depth) / 2))
            for sign in [-1, 1]
        ]
        return merge(parts), parts
    raise ValueError(f"no registered geometry implementation for {asset.shape}")


def profiled_bucket(asset: AssetSpec) -> tuple[Mesh, list[Mesh]]:
    """Separate a vessel's foot/floor from its wall and visible outer profile."""
    x, _, h = asset.dimensions_m
    wall = asset.parameters["wall_m"]
    rb, rt = asset.parameters["bottom_radius_m"], x / 2
    floor = asset.parameters.get("floor_m", wall)
    ri = asset.parameters.get("inner_bottom_radius_m", rb - wall)
    bottom, top, inner_z = -h / 2, h / 2, -h / 2 + floor
    visual = lathe(
        [(0, bottom), (rb, bottom), (rt, top), (rt - wall, top), (ri, inner_z), (0, inner_z)]
    )
    sectors = asset.collision_cooking.cylinder_sectors if asset.collision_cooking else 1
    floor_z = bottom + floor / 2
    parts = (
        [cylinder(rb, floor, floor_z)]
        if sectors == 1
        else [
            Mesh(p.vertices + (0, 0, floor_z), p.faces) for p in cylinder_parts(rb, floor, sectors)
        ]
    )
    for i in range(64):
        angles = np.array([i, i + 1]) * 2 * np.pi / 64
        vertices = []
        for level in (0, 1):
            rings = [(ri, inner_z), (rb, bottom)] if level == 0 else [(rt - wall, top), (rt, top)]
            for radius, z in rings:
                vertices.extend([[radius * np.cos(a), radius * np.sin(a), z] for a in angles])
        parts.append(Mesh(np.asarray(vertices), box((1, 1, 1)).faces))
    return visual, parts


def contains_points(asset: AssetSpec, points_local: np.ndarray, margin_m: float = 0) -> np.ndarray:
    if asset.shape not in {"bucket", "coin_bin"}:
        raise ValueError("containment requires an explicit cavity")
    x, y, h = asset.dimensions_m
    wall = asset.parameters["wall_m"]
    z = points_local[:, 2]
    floor = asset.parameters.get("floor_m", wall) if asset.shape == "bucket" else wall
    allowed = (z >= -h / 2 + floor + margin_m) & (z <= h / 2 - margin_m)
    if asset.shape == "bucket":
        rb = asset.parameters["bottom_radius_m"]
        if {"floor_m", "inner_bottom_radius_m"} & asset.parameters.keys():
            ri = asset.parameters.get("inner_bottom_radius_m", rb - wall)
            radius = ri + (x / 2 - wall - ri) * (z + h / 2 - floor) / (h - floor) - margin_m
        else:
            radius = rb + (x / 2 - rb) * (z + h / 2) / h - wall - margin_m
        allowed &= np.linalg.norm(points_local[:, :2], axis=1) <= radius
    else:
        allowed &= np.abs(points_local[:, 0]) <= x / 2 - wall - margin_m
        allowed &= np.abs(points_local[:, 1]) <= y / 2 - wall - margin_m
    return allowed


def opening_features(asset: AssetSpec) -> dict[str, tuple[float, float, float]]:
    """Functional points of the declared cavity, in the asset's local SI frame."""
    z = asset.dimensions_m[2] / 2
    if asset.shape == "coin_bin":
        x, y = asset.parameters["slot_length_m"] / 2, asset.parameters["slot_width_m"] / 2
    elif asset.shape == "bucket":
        x = y = asset.dimensions_m[0] / 2 - asset.parameters["wall_m"]
    else:
        raise ValueError("select a feature provider for this asset's functional geometry")
    return {
        "center": (0, 0, z),
        "positive_x": (x, 0, z),
        "negative_x": (-x, 0, z),
        "positive_y": (0, y, z),
        "negative_y": (0, -y, z),
    }


@dataclass(frozen=True)
class MassProperties:
    center_m: np.ndarray
    inertia_kg_m2: np.ndarray
    principal_axes_xyzw: np.ndarray
    distribution: str


def mass_properties(asset: AssetSpec) -> MassProperties:
    """Integrate a declared density prior; visual geometry does not measure inertial parameters."""
    from scipy.spatial.transform import Rotation

    if asset.physics is None:
        raise ValueError("mass properties need an explicit mass and provenance")
    physical = asset.physics
    if physical.inertia_kg_m2 is not None:
        return MassProperties(
            np.asarray(physical.center_of_mass_m or (0, 0, 0), float),
            np.asarray(physical.inertia_kg_m2, float),
            np.asarray(physical.principal_axes_xyzw or (0, 0, 0, 1), float),
            "explicit",
        )
    mesh, _ = geometry(asset)
    triangles = mesh.vertices[mesh.faces]
    total = triangles.sum(axis=1)
    products = np.einsum("nvi,nvj->nij", triangles, triangles)
    if physical.mass_distribution == "uniform_shell":
        weights = (
            np.linalg.norm(
                np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
                axis=1,
            )
            / 2
        )
        first_divisor, second_divisor = 3, 12
    else:
        weights = (
            np.einsum("ni,ni->n", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6
        )
        first_divisor, second_divisor = 4, 20
        # A volume prior requires a closed surface, including duplicated seam vertices.
        _, inverse = np.unique(np.round(mesh.vertices, 12), axis=0, return_inverse=True)
        faces = inverse[mesh.faces]
        faces = faces[
            np.linalg.norm(
                np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
                axis=1,
            )
            > 1e-18
        ]
        edges = np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]])), axis=1)
        if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
            raise ValueError("uniform-volume inertia requires a closed manifold mesh")
    measure = weights.sum()
    if abs(measure) < np.finfo(float).eps * max(1e-18, np.prod(asset.dimensions_m)):
        raise ValueError("density prior has zero area or volume")
    center = np.einsum("n,ni->i", weights, total) / (measure * first_divisor)
    second = np.einsum("n,nij->ij", weights, products + total[:, :, None] * total[:, None, :]) / (
        measure * second_divisor
    )
    covariance = second - np.outer(center, center)
    tensor = physical.mass_kg * (np.trace(covariance) * np.eye(3) - covariance)
    if np.max(abs(tensor - np.diag(np.diag(tensor)))) < np.max(abs(tensor)) * 1e-12:
        inertia, axes = np.diag(tensor), np.array([0, 0, 0, 1.0])
    else:
        inertia, basis = np.linalg.eigh(tensor)
        basis[:, -1] *= np.linalg.det(basis)
        axes = Rotation.from_matrix(basis).as_quat()
    if np.any(inertia <= 0) or not np.isfinite(inertia).all():
        raise ValueError("geometry does not yield a positive physical inertia")
    center[abs(center) < max(asset.dimensions_m) * 1e-14] = 0
    return MassProperties(center, inertia, axes, physical.mass_distribution)
