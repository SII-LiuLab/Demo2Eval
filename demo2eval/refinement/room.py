"""Build a static metric room field from registered, foreground-excluded source views."""

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import (
    Contract,
    Finite,
    Pose,
    SceneSpec,
    SensorSpec,
    Vec3,
    read_contract,
)
from demo2eval.reconstruction.calibration import project
from demo2eval.rendering.gaussian.field import GaussianCloud
from demo2eval.rendering.gaussian.registration import real_sh_basis
from demo2eval.runtime.provenance import digest


class RoomSurface(Contract):
    name: str
    center_m: Vec3
    axes: tuple[Literal[0, 1, 2], Literal[0, 1, 2]]
    size_m: tuple[Finite, Finite]
    floor: bool = False


class RoomView(Contract):
    image: Path
    camera: SensorSpec
    polygon_xy: tuple[tuple[int, int], ...] = Field(min_length=3)


class RoomReference(Contract):
    episode: str
    world_frame: str
    surfaces: tuple[RoomSurface, ...] = Field(min_length=1, max_length=5)
    segments_m: tuple[tuple[Vec3, Vec3], ...] = Field(default=(), max_length=32)
    extra_views: tuple[RoomView, ...] = Field(default=(), max_length=4)


def _native_views(scene, case, rollout):
    import cv2

    from demo2eval.adapters.datasets import frame, read_episode

    bundle = read_episode(case.recording, bindings=case.bindings)
    with (
        np.load(rollout / "semantic.npz", allow_pickle=False) as semantic,
        np.load(rollout / "replay.npz", allow_pickle=False) as trace,
    ):
        if str(trace["capture_pose_frame"]) != scene.world_frame:
            raise ValueError("source room fitting requires registered native camera poses")
        classes = list(semantic["classes"])
        excluded = 1 + np.flatnonzero(~np.isin(classes, ["background", "floor"]))
        for camera in scene.sensors:
            if camera.intrinsics is None or any(camera.distortion):
                continue
            name = camera.name
            indices = semantic[f"indices_{name}"]
            poses = trace[f"capture_pose_{name}_m_xyzw"]
            captured = trace[f"capture_{name}_indices"]
            labels = semantic[f"labels_{name}"]
            # Leave the terminal frames and the middle of each motion block for review.
            phases = (
                (0.06, 0.13, 0.23, 0.37, 0.62, 0.79)
                if camera.motion == "mounted"
                else (0.05, 0.22, 0.73)
            )
            for pos in np.unique(np.rint(np.array(phases) * (len(indices) - 1)).astype(int)):
                index = int(indices[pos])
                match = np.flatnonzero(captured == index)
                if len(match) != 1:
                    continue
                t = poses[match[0]]
                p = Pose(position_m=t[:3], quaternion_xyzw=t[3:])
                protect = cv2.dilate(
                    np.isin(labels[pos], excluded).astype(np.uint8),
                    np.ones((29, 29), np.uint8),
                )
                yield name, index, p, camera.intrinsics, frame(bundle, name, index), protect == 0


def _extra_views(reference, allowed):
    import cv2
    from PIL import Image

    for view in reference.extra_views:
        path = view.image.resolve()
        if path not in allowed:
            raise ValueError("extra observations must be declared case assets")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        sensor = view.camera
        if sensor.motion != "fixed" or sensor.pose is None or sensor.intrinsics is None:
            raise ValueError("extra source image needs a fixed registered camera")
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.asarray(view.polygon_xy, np.int32)], 1)
        yield sensor.name, 0, sensor.pose, sensor.intrinsics, rgb, mask.astype(bool)


def _surface_points(surface):
    u, v = surface.axes
    if u == v or min(surface.size_m) <= 0:
        raise ValueError("room surfaces need two distinct axes and positive metric size")
    size = np.asarray(surface.size_m)
    shape = np.ceil(size / 0.011).astype(int).clip(6, 290)
    delta = size / shape
    a, b = np.meshgrid(
        *[
            (np.arange(n) + 0.5) * d - side / 2
            for n, d, side in zip(shape, delta, size, strict=True)
        ]
    )
    xyz = np.repeat(np.asarray(surface.center_m)[None], a.size, axis=0)
    xyz[:, u] += a.ravel()
    xyz[:, v] += b.ravel()
    normal = 3 - u - v
    scales = np.full(3, 0.0018, np.float32)
    scales[[u, v]] = delta * 0.76
    return xyz.astype(np.float32), a.shape, normal, scales


def _sample_room(surface, xyz, normal, shape, views, panels, *, directional=False):
    import cv2

    accum = np.zeros((len(xyz), 3), np.float32)
    weights = np.zeros(len(xyz), np.float32)
    support = []
    camera_bits = {name: 1 << i for i, name in enumerate(sorted({v[0] for v in views}))}
    if directional:
        gram = np.zeros((len(xyz), 4, 4), np.float32)
        rhs = np.zeros((len(xyz), 4, 3), np.float32)
        origins = np.zeros(len(xyz), np.uint16)
    for name, index, pose, k, rgb, allowed in views:
        pixels, visible = project(xyz, pose, k)
        h, w = allowed.shape
        candidates = (
            visible
            & (pixels[:, 0] >= 2)
            & (pixels[:, 0] < w - 3)
            & (pixels[:, 1] >= 2)
            & (pixels[:, 1] < h - 3)
        )
        selected = np.flatnonzero(candidates)
        uv = np.rint(pixels[selected]).astype(int)
        selected = selected[allowed[uv[:, 1], uv[:, 0]]]
        uv = np.rint(pixels[selected]).astype(int)
        values = rgb[uv[:, 1], uv[:, 0]].astype(np.float32)
        # Keep dark supports and low-chroma cloth. Exclude wood and colored props near
        # an imperfect projected workspace boundary, in addition to the native mask.
        context = (values[:, 0] - values[:, 2] < 23) & (values[:, 1] - values[:, 2] < 23)
        vec = xyz[selected] - np.asarray(pose.position_m)
        for other in panels:
            if other.name == surface.name:
                continue
            ax, ay = other.axes
            axis = 3 - ax - ay
            denominator = vec[:, axis]
            t = np.divide(
                other.center_m[axis] - pose.position_m[axis],
                denominator,
                out=np.full(len(vec), 2.0),
                where=abs(denominator) > 1e-8,
            )
            intersect = np.asarray(pose.position_m) + t[:, None] * vec
            local = np.abs(intersect[:, [ax, ay]] - np.asarray(other.center_m)[[ax, ay]])
            context &= ~((t > 0) & (t < 0.99) & (local < np.asarray(other.size_m) / 2).all(axis=1))
        selected = selected[context]
        if not len(selected):
            continue
        values, vec = values[context], vec[context]
        ray_dist = np.maximum(np.linalg.norm(vec, axis=1), 0.25)
        reliability = (abs(vec[:, normal]) / ray_dist) ** 1.5 / np.sqrt(ray_dist)
        reliability *= 1.15 if name == "top" else 0.85
        weights[selected] += reliability
        accum[selected] += reliability[:, None] * values
        if directional:
            directions = vec / np.linalg.norm(vec, axis=1, keepdims=True)
            basis = real_sh_basis(directions, 1).astype(np.float32)
            weighted = basis * reliability[:, None]
            gram[selected] += weighted[:, :, None] * basis[:, None, :]
            rhs[selected] += weighted[:, :, None] * (values[:, None, :] / 255 - 0.5)
            origins[selected] |= camera_bits[name]
        support.append({"camera": name, "frame": index, "samples": int(len(selected))})
    observed = (weights > 0.075).reshape(shape)
    coverage = float(observed.mean())
    if coverage < 0.025:
        return (
            None,
            None,
            {
                "surface": surface.name,
                "observed_fraction": coverage,
                "samples": support,
            },
        )
    colors = (accum / np.maximum(weights[:, None], 1e-8)).reshape(*shape, 3)
    _, nearest = cv2.distanceTransformWithLabels(
        (~observed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    filled = colors[observed][nearest - 1]
    # Feather only inferred texels; keep true edge samples sharp.
    fallback = cv2.GaussianBlur(filled, (0, 0), 1.1)
    filled[~observed] = fallback[~observed]
    color = np.clip(filled.reshape(-1, 3) / 255, 0, 1).astype(np.float32)
    coefficients = None
    appearance_fraction = 0.0
    if directional:
        coefficient_0 = (color - 0.5) / 0.28209479177387814
        coefficients = np.zeros((len(color), 4, 3), np.float32)
        coefficients[:, 0] = coefficient_0
        enough = np.flatnonzero((origins & (origins - 1)) != 0)
        if len(enough):
            ridge = np.array([0.025, 0.17, 0.17, 0.17], np.float32)
            gram[enough] += np.diag(ridge)
            rhs[enough, 0] += ridge[0] * coefficient_0[enough]
            fitted = np.linalg.solve(gram[enough], rhs[enough])
            fitted[:, 0] = np.clip(fitted[:, 0], -1.78, 1.78)
            fitted[:, 1:] = np.clip(fitted[:, 1:], -0.29, 0.29)
            coefficients[enough] = fitted
            appearance_fraction = len(enough) / len(color)
    return (
        color,
        coefficients,
        {
            "surface": surface.name,
            "observed_fraction": coverage,
            "view_dependent_fraction": appearance_fraction,
            "samples": support,
        },
    )


def build_room(scene, case, action, parent, rollout, directory):
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    from demo2eval.adapters.geometry.visual import Y_TO_Z

    if parent.shape != "curtain" or rollout is None or action.reference is None:
        raise ValueError(
            "room fitting needs a curtain, source reference and a measured native replay"
        )
    if read_contract(rollout / "scene.yaml", SceneSpec).sensors != scene.sensors:
        raise ValueError("room projection needs a replay with the candidate camera calibration")
    reference = read_contract(action.reference, RoomReference)
    if (reference.episode, reference.world_frame) != (scene.case, scene.world_frame):
        raise ValueError("room reference belongs to another metric scene")
    if len({p.name for p in reference.surfaces}) != len(reference.surfaces):
        raise ValueError("room surfaces need distinct identities")
    instance = next(i for i in scene.instances if i.asset == parent.name)
    rot = Rotation.from_quat(instance.pose.quaternion_xyzw)
    views = list(_native_views(scene, case, rollout))
    views += list(_extra_views(reference, {p.resolve() for p in case.assets}))
    outputs = []
    radiance = []
    records = []
    directional = action.anchor == "directional"
    coverage = trimesh.Scene()
    for panel in reference.surfaces:
        points, shape, normal, scales = _surface_points(panel)
        colors, sh, report = _sample_room(
            panel, points, normal, shape, views, reference.surfaces, directional=directional
        )
        records.append(report)
        if colors is None:
            continue
        outputs.append((points, colors, np.tile(scales, (len(points), 1))))
        if directional:
            radiance.append(sh)
        if panel.floor:
            continue
        corners = np.repeat(np.asarray(panel.center_m)[None], 4, axis=0)
        for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            corners[i, list(panel.axes)] += np.array([a, b]) * np.asarray(panel.size_m) / 2
        local = rot.inv().apply(corners - np.asarray(instance.pose.position_m))
        shape_mesh = trimesh.Trimesh(local, [[0, 1, 2], [0, 2, 3]], process=False)
        shade = np.median(colors, axis=0)
        shape_mesh.visual = TextureVisuals(
            material=PBRMaterial(
                name=panel.name,
                baseColorFactor=(*shade, 1.0),
                roughnessFactor=0.91,
                metallicFactor=0,
                doubleSided=True,
            )
        )
        coverage.add_geometry(shape_mesh, geom_name=panel.name)
    if not outputs or not len(coverage.geometry):
        raise ValueError(
            "source views do not support a room field with visible background geometry"
        )
    for start, end in reference.segments_m:
        length = np.linalg.norm(np.subtract(start, end))
        if not 0.007 <= length <= 2.7:
            raise ValueError("visible support segment has an invalid metric length")
        pts = np.linspace(start, end, int(length / 0.004) + 2, dtype=np.float32)
        outputs.append(
            (pts, np.tile([0.08, 0.09, 0.11], (len(pts), 1)), np.full((len(pts), 3), 0.0035))
        )
        if directional:
            constant = np.zeros((len(pts), 4, 3), np.float32)
            constant[:, 0] = (outputs[-1][1] - 0.5) / 0.28209479177387814
            radiance.append(constant)
    means, colors, scales = (np.vstack(v).astype(np.float32) for v in zip(*outputs, strict=True))
    sh = np.concatenate(radiance) if radiance else None
    field = GaussianCloud(
        means,
        np.tile(np.array([1, 0, 0, 0], np.float32), (len(means), 1)),
        scales,
        np.full(len(means), 0.96, np.float32),
        colors,
        world_frame=scene.world_frame,
        sh_dc=sh[:, 0] if sh is not None else None,
        sh_rest=sh[:, 1:] if sh is not None else None,
    )

    # Points are a static background, wholly separate from task contact geometry.
    keep = np.ones(len(means), bool)
    definitions = {a.name: a for a in scene.assets}
    for body in scene.instances:
        a = definitions[body.asset]
        if not a.dynamic and a.shape == "box" and a.class_label not in {"floor", "background"}:
            half = np.asarray(a.dimensions_m) / 2
            pad = np.array([0.04, 0.04, 0.055])
            keep &= ~field.overlaps_box(
                body.pose.position_m,
                Rotation.from_quat(body.pose.quaternion_xyzw).as_matrix(),
                -half - pad,
                half + pad,
            )
    clean = GaussianCloud(
        **{k: v[keep] if isinstance(v, np.ndarray) else v for k, v in vars(field).items()}
    )
    path = directory / "room.npz"
    clean.save(path)
    coverage.apply_transform(Y_TO_Z.T)
    backing = directory / "room-support.glb"
    coverage.export(backing)
    return (
        path,
        backing,
        {
            "registration": str(action.reference),
            "registration_sha256": digest(action.reference),
            "observations": records,
            "radiance": "regularized SH1 from multiple source cameras"
            if directional
            else "diffuse",
            "foreground_excluded_samples": int((~keep).sum()),
            "field_samples": int(keep.sum()),
            "support_mesh_sha256": digest(backing),
            "scope": "Original RGB on estimated static planes. "
            "Nearest observed colors complete unseen areas.",
        },
    )


def complete_room(scene, action, directory):
    """Add nearby recovered support to the retained source field at low opacity."""
    from scipy.spatial import cKDTree

    prior = scene.render.neural_background if scene.render else None
    if not prior or prior.backend != "isolated-gsplat" or action.field is None:
        raise ValueError("room completion needs a retained registered field and a local donor")
    room = GaussianCloud.load(prior.asset, expected_frame=scene.world_frame)
    donor = GaussianCloud.load(action.field, expected_frame=scene.world_frame)
    distance, _ = cKDTree(room.means_m).query(donor.means_m, workers=1)
    newer = (distance > 0.018) & (distance < 0.24) & (donor.opacity > 0.55)
    a = {asset.name: asset for asset in scene.assets}
    for body in scene.instances:
        asset = a[body.asset]
        if asset.class_label not in {"table", "mounting_plate"}:
            continue
        half = np.asarray(asset.dimensions_m) / 2
        newer &= ~donor.overlaps_box(
            body.pose.position_m,
            Rotation.from_quat(body.pose.quaternion_xyzw).as_matrix(),
            -half - [0.055, 0.055, 0.19],
            half + [0.055, 0.055, 0.55],
        )
    if newer.sum() < 1500:
        raise ValueError("the donor has too little proximal support outside the workcell")
    keep = np.flatnonzero(newer)
    if len(keep) > 90_000:
        keep = np.sort(np.random.default_rng(7).choice(keep, size=90_000, replace=False))
    sh_dc, sh_rest = room.sh_dc, room.sh_rest
    if sh_dc is not None:
        color = (donor.colors_srgb[keep] - 0.5) / 0.28209479177387814
        sh_dc = np.vstack((sh_dc, color))
        if sh_rest is not None:
            sh_rest = np.concatenate(
                (sh_rest, np.zeros((len(keep), *sh_rest.shape[1:]), np.float32))
            )
    combined = GaussianCloud(
        np.vstack((room.means_m, donor.means_m[keep])),
        np.vstack((room.quaternions_wxyz, donor.quaternions_wxyz[keep])),
        np.vstack((room.scales_m, donor.scales_m[keep])),
        np.r_[room.opacity, donor.opacity[keep] * 0.64],
        np.vstack((room.colors_srgb, donor.colors_srgb[keep])),
        world_frame=room.world_frame,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
    )
    path = directory / "room-completed.npz"
    combined.save(path)
    return (
        path,
        prior.background_classes,
        {
            "retained_sha256": prior.sha256,
            "donor_sha256": digest(action.field),
            "retained_samples": len(room.means_m),
            "added_samples": len(keep),
            "scope": "Depth-derived support outside the workcell. Retains the original field.",
        },
    )
