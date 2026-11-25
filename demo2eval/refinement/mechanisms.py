"""Metric appearance parts for reconstructed containers and mechanisms."""

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from demo2eval.adapters.geometry.visual import Y_TO_Z, load_visual
from demo2eval.reconstruction.geometry import lathe
from demo2eval.runtime.provenance import digest


def _finish(part, name, color, roughness, metallic=0):
    part.visual = TextureVisuals(
        material=PBRMaterial(
            name=name,
            baseColorFactor=(*color, 1.0),
            roughnessFactor=roughness,
            metallicFactor=metallic,
        )
    )
    return part


def _surface(profile):
    mesh = lathe(profile, segments=128)
    part = trimesh.Trimesh(mesh.vertices, mesh.faces)
    part.update_faces(part.nondegenerate_faces())
    return part


def _box(dims, center):
    mesh = trimesh.creation.box(extents=dims)
    mesh.apply_translation(center)
    return mesh


def _tube(points, radius):
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    axis = np.broadcast_to([0.0, 1.0, 0.0], tangents.shape)
    cross = np.cross(tangents, axis)
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    rings = points[:, None, :] + radius * (
        np.cos(theta)[None, :, None] * axis[:, None, :]
        + np.sin(theta)[None, :, None] * cross[:, None, :]
    )
    i, j = np.indices((len(points) - 1, len(theta)))
    a = i * len(theta) + j
    b = i * len(theta) + (j + 1) % len(theta)
    faces = np.stack(
        (
            np.stack((a, b, a + len(theta)), axis=-1),
            np.stack((b, b + len(theta), a + len(theta)), axis=-1),
        ),
        axis=-2,
    ).reshape(-1, 3)
    return trimesh.Trimesh(rings.reshape(-1, 3), faces, process=False)


def _bucket(asset):
    r, _, h = asset.dimensions_m
    r /= 2
    floor = asset.parameters.get("floor_m", 0.005)
    wall = asset.parameters["wall_m"]
    b = asset.parameters.get("bottom_radius_m", r * 0.72)
    lo, hi = -h / 2, h / 2
    color = tuple(asset.color_rgb)
    shell = _surface(
        [
            (0, lo),
            (b - 0.002, lo),
            (b, lo + 0.002),
            (r - 0.002, hi - 0.004),
            (r, hi - 0.001),
            (r - 0.001, hi),
            (r - wall, hi),
            (r - wall, hi - 0.003),
            (b - wall, lo + floor + 0.002),
            (b - wall - 0.003, lo + floor),
            (0, lo + floor),
        ]
    )
    parts = trimesh.Scene(_finish(shell, "moulded_bucket_plastic", color, 0.23))
    a = np.linspace(0, np.pi, 81)
    handle_radius = r + 0.004
    hinge_z = hi - 0.019
    drape = np.column_stack(
        (handle_radius * np.cos(a), np.zeros(len(a)), hinge_z - handle_radius * 0.92 * np.sin(a))
    )
    parts.add_geometry(
        _finish(_tube(drape, 0.00185), "wire_handle", (0.46, 0.50, 0.54), 0.30, 0.82)
    )
    for side in (-1, 1):
        hinge = _box((0.008, 0.018, 0.021), (side * (r - 0.005), 0, hinge_z))
        parts.add_geometry(_finish(hinge, f"hinge_{side + 1}", color, 0.29))
    return parts


def _conveyor(asset, *, deck_texture=None):
    x, y, z = asset.dimensions_m
    scene = trimesh.Scene()
    for sign in (-1, 1):
        rail = _box((x * 0.98, y * 0.07, z * 0.76), (0, sign * y * 0.46, -z * 0.09))
        scene.add_geometry(_finish(rail, f"rail_{sign + 1}", (0.025, 0.032, 0.039), 0.35, 0.18))
        positions = (-0.43, -0.32, 0.28, 0.41) if deck_texture else np.linspace(-0.38, 0.38, 4)
        for j, unit in enumerate(positions):
            pos = unit * x
            proportions = (0.061, 0.15, 0.10) if deck_texture else (0.075, 0.19, 0.12)
            tab = _box(np.asarray(proportions) * [x, y, z], (pos, sign * y * 0.50, -z * 0.33))
            scene.add_geometry(
                _finish(tab, f"tab_{sign + 1}_{j}", (0.035, 0.039, 0.042), 0.40, 0.09)
            )
            if not deck_texture:
                screw = trimesh.creation.cylinder(
                    radius=min(0.003, y * 0.019),
                    height=0.0015,
                    sections=16,
                )
                screw.apply_translation((pos, sign * y * 0.51, -z * 0.26))
                scene.add_geometry(
                    _finish(screw, f"anchor_{sign + 1}_{j}", (0.18, 0.19, 0.20), 0.30, 0.61)
                )
        roller = trimesh.creation.cylinder(radius=z * 0.23, height=y * 0.82, sections=48)
        roller.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        roller.apply_translation((sign * (x / 2 - z * 0.235), 0, z * 0.248))
        scene.add_geometry(_finish(roller, f"roller_{sign + 1}", (0.115, 0.12, 0.13), 0.41, 0.38))
    backing = _box((x * 0.90, y * 0.81, z * 0.61), (0, 0, -z * 0.12))
    scene.add_geometry(_finish(backing, "steel_backing", (0.037, 0.044, 0.052), 0.42, 0.24))
    if deck_texture:
        skin = _box((x, y, 0.003), (0, 0, z / 2 - 0.0015))
        with Image.open(deck_texture) as texture:
            skin.visual = TextureVisuals(
                uv=skin.vertices[:, :2] / [x, y] + 0.5,
                material=PBRMaterial(
                    name="captured_traction_surface",
                    baseColorTexture=texture.convert("RGB"),
                    roughnessFactor=0.58,
                    metallicFactor=0,
                ),
            )
    else:
        skin = _box((x - z * 0.45, y * 0.855, 0.003), (0, 0, z / 2 - 0.0015))
        _finish(skin, "traction_belt", (0.021, 0.030, 0.041), 0.52)
    scene.add_geometry(skin)
    return scene


def _conveyor_skin(asset, deck_texture):
    """An uninterrupted parametric belt with tangent returns at the native datum."""
    x, y, z = asset.dimensions_m
    radius = min(z * 0.24, x * 0.12)
    angle = np.linspace(-np.pi / 2, np.pi / 2, 33)
    turns = np.r_[angle, angle + np.pi]
    centers = np.repeat([x / 2 - radius, radius - x / 2], len(angle))
    path = np.column_stack(
        (centers + radius * np.cos(turns), z / 2 - radius + radius * np.sin(turns))
    )
    rings = np.concatenate(
        [
            np.column_stack((path[:, 0], np.full(len(path), side * 0.485 * y), path[:, 1]))
            for side in (-1, 1)
        ]
    )
    n = len(path)
    i = np.arange(n)
    j = (i + 1) % n
    ribbon = np.vstack((np.c_[i, i + n, j], np.c_[j, i + n, j + n]))
    # Duplicate the cap rim so the cut sides have independent normals.
    fan = np.c_[np.zeros(n - 2, int), i[1:-1], i[2:]]
    faces = np.vstack((ribbon, fan + 2 * n, fan[:, ::-1] + 3 * n))
    skin = trimesh.Trimesh(np.vstack((rings, rings)), faces, process=False)
    with Image.open(deck_texture) as image:
        skin.visual = TextureVisuals(
            uv=skin.vertices[:, :2] / [x, y] + 0.5,
            material=PBRMaterial(
                name="captured_traction_surface",
                baseColorTexture=image.convert("RGB"),
                roughnessFactor=0.91,
                metallicFactor=0,
            ),
        )
    scene = trimesh.Scene(skin)
    backing = _box((x - 2 * radius, y * 0.84, z - 2 * radius), (0, 0, -radius))
    scene.add_geometry(_finish(backing, "belt_underbody", (0.032, 0.040, 0.047), 0.71))
    return scene


def _lcd(part, width, depth, height, image):
    # The recorded LCD art is only a local display material. Captured
    # changes of clock digits remain outside this mechanical visual tool.
    vertices = np.array(
        [
            [-width / 2, -depth / 2, height],
            [width / 2, -depth / 2, height],
            [width / 2, depth / 2, height],
            [-width / 2, depth / 2, height],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    screen = trimesh.Trimesh(vertices, faces, process=False)
    screen.visual = TextureVisuals(
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
        material=PBRMaterial(
            name="source_lcd_glass",
            baseColorTexture=image,
            roughnessFactor=0.23,
            metallicFactor=0,
            doubleSided=True,
        ),
    )
    screen.apply_translation((0, depth * 0.44, 0))
    part.add_geometry(screen)


def _timer(scene, asset, action, directory):
    if not action.reference:
        raise ValueError("timer appearance needs a rectified LCD from the original source")
    body = next(i for i in scene.instances if i.asset == asset.name)
    children = [
        j for j in scene.joints if j.parent == body.name and j.name in scene.task.press_joints
    ]
    if not children:
        raise ValueError("timer appearance needs preserved, declared press joints")
    x, y, z = asset.dimensions_m
    rounded = action.anchor == "rounded-shoulder"
    radius = min(x, y) * 0.137 if rounded else 0.003
    # A capsule-shaped outline keeps nominal footprint and visual bulge.
    outline = np.concatenate(
        [
            np.column_stack(
                (
                    sx * (x / 2 - radius) + radius * np.cos(a),
                    sy * (y / 2 - radius) + radius * np.sin(a),
                )
            )
            for sx, sy, a in (
                (1, 1, np.linspace(0, np.pi / 2, 15)),
                (-1, 1, np.linspace(np.pi / 2, np.pi, 15)),
                (-1, -1, np.linspace(np.pi, np.pi * 1.5, 15)),
                (1, -1, np.linspace(np.pi * 1.5, np.pi * 2, 15)),
            )
        ]
    )
    levels = (
        (
            (-z / 2, 0.92),
            (-z / 2 + 0.002, 1),
            (z / 2 - 0.0047, 1),
            (z / 2 - 0.0027, 0.982),
            (z / 2 - 0.0012, 0.92),
        )
        if rounded
        else ((-z / 2, 0.96), (-z / 2 + 0.0015, 1), (z / 2 - 0.0021, 1), (z / 2 - 0.0012, 0.95))
    )
    mesh = trimesh.convex.convex_hull(
        np.vstack(
            [
                np.column_stack((outline * scale, np.full(len(outline), height)))
                for height, scale in levels
            ]
        )
    )
    parts = trimesh.Scene(_finish(mesh, "pale_timer_housing", (0.69, 0.73, 0.78), 0.28))
    bezel = _box((x * 0.76, y * 0.48, 0.0011), (0, y * 0.088, z / 2 - 0.00078))
    parts.add_geometry(_finish(bezel, "pearl_lcd_bezel", (0.44, 0.51, 0.59), 0.33))
    with Image.open(action.reference) as raw:
        _lcd(parts, x * 0.70, y * 0.40, z / 2, raw.convert("RGB"))
    result = {asset.name: _export(parts, directory / f"{asset.name}.glb")}
    instances = {i.name: i for i in scene.instances}
    assets = {i.name: i for i in scene.assets}
    for joint in children:
        cap = assets[instances[joint.child].asset]
        d, _, h = cap.dimensions_m
        r = d / 2
        shape = _surface(
            [
                (0, -h / 2),
                (r * 0.92, -h / 2),
                (r * 0.97, -h / 4),
                (r * 0.97, h * 0.12),
                (r * 0.88, h * 0.34),
                (r * 0.63, h * 0.48),
                (0, h / 2),
            ]
        )
        part = trimesh.Scene(_finish(shape, "native_spring_cap", (0.022, 0.25, 0.36), 0.24))
        result[cap.name] = _export(part, directory / f"{cap.name}.glb")
    return result


def _export(parts, output):
    parts.apply_transform(Y_TO_Z.T)
    output.write_bytes(trimesh.exchange.gltf.export_glb(parts, include_normals=True))
    load_visual(output)
    return output


def _turntable(asset):
    diameter, _, height = asset.dimensions_m
    radius = diameter / 2
    low, high = -height / 2, height / 2
    # Separate the stationary-looking skirt and shallow rotating deck without
    # changing the horizontal support plane or rotating native actor.
    skirt = _surface(
        [
            (0, low),
            (radius - 0.003, low),
            (radius - 0.001, low + 0.002),
            (radius - 0.001, high - 0.007),
            (radius - 0.003, high - 0.005),
            (0, high - 0.005),
        ]
    )
    deck = _surface(
        [
            (0, high - 0.005),
            (radius - 0.0015, high - 0.005),
            (radius, high - 0.003),
            (radius, high - 0.0017),
            (radius - 0.002, high),
            (0, high),
        ]
    )
    scene = trimesh.Scene(_finish(skirt, "turntable_skirt", (0.63, 0.67, 0.74), 0.37))
    scene.add_geometry(_finish(deck, "turntable_deck", (0.78, 0.81, 0.88), 0.33))
    pin = trimesh.creation.cylinder(radius=0.0044, height=0.010, sections=32)
    pin.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    pin.apply_translation((radius + 0.003, 0, high - 0.013))
    scene.add_geometry(_finish(pin, "side_winder", (0.65, 0.70, 0.77), 0.34))
    return scene


def finish_mechanism(scene, asset, action, directory):
    if action.operation == "bucket-detail":
        if asset.shape != "bucket":
            raise ValueError("bucket detail requires a declared bucket")
        outputs = {asset.name: _export(_bucket(asset), directory / "bucket.glb")}
    elif action.operation == "belt-detail":
        body = next(i for i in scene.instances if i.asset == asset.name)
        if asset.shape != "box" or body.motion is None or body.motion.driver != "surface_velocity":
            raise ValueError("belt detail requires a declared surface-velocity box")
        if action.anchor == "smooth-skin":
            if not action.reference:
                raise ValueError("smooth belt skin needs a declared raw traction crop")
            parts = _conveyor_skin(asset, action.reference)
        else:
            parts = _conveyor(asset, deck_texture=action.reference)
        outputs = {asset.name: _export(parts, directory / "belt.glb")}
    elif action.operation == "turntable-detail":
        body = next(i for i in scene.instances if i.asset == asset.name)
        if (
            asset.shape != "cylinder"
            or body.motion is None
            or body.motion.driver != "angular_velocity"
        ):
            raise ValueError("turntable detail requires the native rotating cylinder")
        outputs = {asset.name: _export(_turntable(asset), directory / "turntable.glb")}
    else:
        outputs = _timer(scene, asset, action, directory)
    revised = scene.model_copy(
        update={
            "assets": tuple(
                row.model_copy(update={"visual_asset": outputs[row.name], "visual_materials": {}})
                if row.name in outputs
                else row
                for row in scene.assets
            )
        }
    )
    return revised, {
        "visual_assets": {
            name: {"path": str(path), "sha256": digest(path)} for name, path in outputs.items()
        },
        "reference_sha256": digest(action.reference) if action.reference else None,
        "scope": "Visual mesh only. Native collision, drives and spring joints retained.",
    }
