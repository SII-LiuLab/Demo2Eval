from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.adapters.geometry.visual import Y_TO_Z, load_visual
from demo2eval.domain.contracts import (
    Contract,
    Finite,
    SceneSpec,
    Vec3,
    read_contract,
)
from demo2eval.reconstruction.geometry import (
    Mesh,
    geometry,
    mass_properties,
    read_stl,
    section,
    write_stl,
)
from demo2eval.refinement.candidate import replace_asset
from demo2eval.runtime.provenance import digest


class PartScale(Contract):
    visual: str
    collision: str
    axis: int = Field(ge=0, le=2)
    anchor_m: Finite
    factor: Finite = Field(gt=0)


class PartScaleEvidence(Contract):
    episode: str
    scene_sha256: str
    parts: tuple[PartScale, ...] = Field(min_length=1)


class EnvelopeScaleEvidence(Contract):
    episode: str
    scene_sha256: str
    xyz_factors: Vec3
    basis: str


class AxialProfileEvidence(Contract):
    episode: str
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    basis: str = Field(min_length=1)
    stations_m_diameter_m: tuple[tuple[Finite, Vec3], ...] = Field(min_length=2)


def _inertia_fields(inertia):
    return {
        "center_of_mass_m": tuple(inertia.center_m),
        "inertia_kg_m2": tuple(inertia.inertia_kg_m2),
        "principal_axes_xyzw": tuple(inertia.principal_axes_xyzw),
    }


def fit_axial_collider(scene, action, directory):
    """Test an independently imaged contact band while retaining the judged surface."""
    fit = read_contract(action.reference, AxialProfileEvidence)
    body = next(i for i in scene.instances if i.name == action.target)
    asset = next(a for a in scene.assets if a.name == body.asset)
    if fit.episode != scene.case or not asset.dynamic or asset.kinematic:
        raise ValueError("profile evidence needs the original recording and a passive rigid body")
    if asset.collision != "convex_parts":
        raise ValueError("a local axial profile needs declared convex parts")
    rows = sorted(fit.stations_m_diameter_m)
    levels = np.array([z for z, _ in rows])
    if np.min(np.diff(levels)) <= 0 or any(not 0 < a <= b <= c for _, (a, b, c) in rows):
        raise ValueError("profile stations need distinct heights and ordered positive widths")
    z_axis = np.array([0.0, 0.0, 1.0])
    visual, pieces = geometry(asset)
    minimum, maximum = visual.vertices[:, 2].min(), visual.vertices[:, 2].max()
    spacing = np.diff(levels) / 2
    knots = np.r_[levels[0] - spacing[0], levels, levels[-1] + spacing[-1]]
    if not minimum < knots[0] < knots[-1] < maximum:
        raise ValueError("the measured band must leave both model ends unchanged")
    factors = [1.0]
    for z, widths in rows:
        plane = section(visual, z_axis, z)
        if len(plane) < 3:
            raise ValueError("source station misses the approved body surface")
        diameter = float(np.ptp(plane[:, :2], axis=0).mean())
        factors.append(widths[1] / diameter)
    factors.append(1.0)
    colliders = []
    for part in pieces:
        low, high = part.vertices[:, 2].min(), part.vertices[:, 2].max()
        cuts = [low, *knots[(low < knots) & (knots < high)], high]
        for bottom, top in pairwise(cuts):
            vertices = part.vertices
            if len(cuts) > 2:
                z = vertices[:, 2]
                vertices = np.concatenate(
                    (
                        vertices[(bottom <= z) & (z <= top)],
                        section(part, z_axis, bottom),
                        section(part, z_axis, top),
                    )
                )
            vertices = vertices.copy()
            vertices[:, :2] *= np.interp(vertices[:, 2], knots, factors)[:, None]
            hull = trimesh.convex.convex_hull(vertices)
            file = directory / f"shape-{len(colliders):03d}.stl"
            write_stl(file, Mesh(hull.vertices, hull.faces))
            colliders.append(file.resolve())
    visual_source = (directory / "retained-visual.stl").resolve()
    write_stl(visual_source, visual)
    inertia = mass_properties(asset)
    revised = asset.model_copy(
        update={
            "name": f"{body.name}_profile",
            "semantic_class": asset.class_label,
            "shape": "mesh",
            "parameters": {},
            "visual_source": visual_source,
            "collision_source": None,
            "collision_sources": tuple(colliders),
            "collision_cooking": None,
            "physics": asset.physics.model_copy(update=_inertia_fields(inertia)),
        }
    )
    data = scene.model_dump(mode="python")
    data["assets"] = [
        a
        for a in scene.assets
        if a != asset or any(i.asset == a.name and i.name != body.name for i in scene.instances)
    ] + [revised]
    data["instances"] = [
        i if i != body else i.model_copy(update={"asset": revised.name}) for i in scene.instances
    ]
    return SceneSpec.model_validate(data), {
        "physical_verification": {
            "scope": fit.basis,
            "source_measurement": fit.source_sha256,
            "instance": body.name,
            "local_z_m_and_radial_scale": list(zip(knots.tolist(), factors, strict=True)),
            "geometry": "Retained visual and predicate surface, fixed reset and inertia.",
        }
    }


def _export_parts(pieces, output: Path, scale=None):
    rendered = trimesh.Scene()
    axes = Y_TO_Z.T if scale is None else Y_TO_Z.T @ np.diag([*scale, 1])
    for name, mesh in pieces.items():
        mesh.apply_transform(axes)
        rendered.add_geometry(mesh, node_name=name, geom_name=name)
    rendered.export(output, include_normals=True)


def scale_matching_parts(scene, action, directory, parent):
    """Apply the same local deformation to a named visual part and its solid."""
    evidence = read_contract(action.reference, PartScaleEvidence)
    if (evidence.episode, evidence.scene_sha256) != (scene.case, digest(parent)):
        raise ValueError("part measurements must bind the reviewed parent scene")
    asset = next(a for a in scene.assets if a.name == action.target)
    if not asset.visual_asset:
        raise ValueError("local part scaling needs a named visual assembly")
    pieces = dict(load_visual(asset.visual_asset).pieces())
    collisions = {p.name: p for p in asset.collision_sources}
    if len(collisions) != len(asset.collision_sources):
        raise ValueError("collision part names must be unambiguous")
    seen = set()
    proof = {}
    for i, part in enumerate(evidence.parts):
        if (
            part.visual not in pieces
            or part.collision not in collisions
            or part.visual in proof
            or part.collision in seen
        ):
            raise ValueError("each edit must name one distinct visual and collision part")
        seen.add(part.collision)
        visual = pieces[part.visual]
        solid = read_stl(collisions[part.collision])
        bounds = np.array([solid.vertices.min(0), solid.vertices.max(0)])
        if not np.allclose(visual.bounds, bounds, atol=0.001, rtol=0):
            raise ValueError("named visual and collision parts do not describe the same region")
        transform = np.eye(4)
        transform[part.axis, part.axis] = part.factor
        transform[part.axis, 3] = part.anchor_m * (1 - part.factor)
        visual.apply_transform(transform)
        vertices = solid.vertices @ transform[:3, :3].T + transform[:3, 3]
        path = (directory / f"part-{i:02d}.stl").resolve()
        write_stl(path, Mesh(vertices, solid.faces))
        collisions[part.collision] = path
        proof[part.visual] = {
            "old_span_m": bounds[:, part.axis].tolist(),
            "new_span_m": visual.bounds[:, part.axis].tolist(),
        }
    visual_asset = (directory / "scaled-parts.glb").resolve()
    _export_parts(pieces, visual_asset)
    return replace_asset(
        scene, asset, visual_asset=visual_asset, collision_sources=tuple(collisions.values())
    ), {"physical_verification": proof}


def scale_matched_envelope(scene, action, directory, parent):
    """Scale the imaged envelope and its solid together while retaining support and inertia."""
    evidence = read_contract(action.reference, EnvelopeScaleEvidence)
    if (evidence.episode, evidence.scene_sha256) != (scene.case, digest(parent)):
        raise ValueError("envelope measurements must bind the exact reviewed parent")
    scale = np.asarray(evidence.xyz_factors)
    if np.any(scale <= 0) or np.all(scale == 1):
        raise ValueError("supply a positive, measured change in scale")
    asset = next(a for a in scene.assets if a.name == action.target)
    if asset.shape != "mesh" or not asset.collision_sources or not asset.physics:
        raise ValueError("envelope scaling needs a physical mesh with explicit collision parts")
    visual, pieces = geometry(asset)
    visual_source = (directory / "surface.stl").resolve()
    write_stl(visual_source, Mesh(visual.vertices * scale, visual.faces))
    visual_asset = None
    if asset.visual_asset:
        visual_asset = (directory / "surface.glb").resolve()
        _export_parts(dict(load_visual(asset.visual_asset).pieces()), visual_asset, scale=scale)
    colliders = []
    for i, solid in enumerate(pieces):
        path = (directory / f"collision-{i:04d}.stl").resolve()
        write_stl(path, Mesh(solid.vertices * scale, solid.faces))
        colliders.append(path)
    inertia = mass_properties(asset)
    size = tuple(np.asarray(asset.dimensions_m) * scale)
    data = scene.model_dump(mode="python")
    revised = next(item for item in data["assets"] if item["name"] == asset.name)
    revised.update(
        dimensions_m=size,
        visual_source=visual_source,
        visual_asset=visual_asset,
        collision_sources=tuple(colliders),
    )
    revised["physics"].update(_inertia_fields(inertia))
    offsets = {}
    vertices = np.concatenate([piece.vertices for piece in pieces])
    for instance in data["instances"]:
        if instance["asset"] == asset.name:
            pose = instance["pose"]
            rotation = Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix()
            dz = float((vertices @ rotation[2]).min() - ((vertices * scale) @ rotation[2]).min())
            x, y, z = pose["position_m"]
            pose["position_m"] = (x, y, z + dz)
            offsets[instance["name"]] = dz
    return SceneSpec.model_validate(data), {
        "physical_verification": {
            "basis": evidence.basis,
            "original_extent_m": list(asset.dimensions_m),
            "scaled_extent_m": list(size),
            "support_shift_z_m": offsets,
            "preserved_mass_kg": asset.physics.mass_kg,
            "preserved_inertia_kg_m2": inertia.inertia_kg_m2.tolist(),
        }
    }


def fitted_visual(asset, source, anchor, directory):
    """Fit a named work surface while retaining surrounding hardware and wiring."""
    if source is None or not anchor:
        raise ValueError("fitted visual needs a local GLB and a named contact-facing piece")
    visual = load_visual(source)
    pieces = dict(visual.pieces())
    if anchor not in pieces:
        raise ValueError(f"missing visual anchor {anchor}")
    bounds = pieces[anchor].bounds
    dimensions = np.array(asset.dimensions_m)
    span = bounds[1] - bounds[0]
    if min(span[:2]) <= 0 or abs(bounds[1, 2]) < 0.001:
        raise ValueError("visual anchor must have a bounded top above its local origin")
    scale = np.r_[dimensions[:2] / span[:2], dimensions[2] / (2 * bounds[1, 2])]
    if np.any((scale < 0.65) | (scale > 1.5)):
        raise ValueError("visual donor differs too much from the declared interaction envelope")
    transform = np.diag([*scale, 1])
    transform[:2, 3] = -scale[:2] * bounds.mean(0)[:2]
    output = directory / "fitted-visual.glb"
    visual.scene.apply_transform(Y_TO_Z.T @ transform)
    visual.scene.export(output)
    fitted = dict(load_visual(output).pieces())[anchor].bounds
    if not np.allclose(fitted[1, [0, 1, 2]], dimensions / 2, atol=1e-6):
        raise ValueError("fitted work surface disagrees with the physical top")
    return output, {
        "source": str(source),
        "source_sha256": digest(source),
        "visual_sha256": digest(output),
        "anchor": anchor,
        "anchor_bounds_m": fitted.tolist(),
        "visual_parts": list(pieces),
    }
