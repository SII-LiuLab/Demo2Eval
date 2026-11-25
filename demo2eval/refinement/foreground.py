"""Local visual geometry fitted against unchanged interaction envelopes."""

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from demo2eval.adapters.geometry.visual import Y_TO_Z, load_visual
from demo2eval.domain.contracts import MaterialSpec, RenderSpec, SceneSpec
from demo2eval.reconstruction.geometry import lathe
from demo2eval.runtime.provenance import digest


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


def _piece(shell, name, profile, color, *, label=None, phase=0.0):
    mesh = lathe(profile, segments=96)
    points, faces = mesh.vertices, mesh.faces
    uv, image = None, None
    if label:
        # Unwrap the visible print around the observed face, with an explicit
        # neutral paper continuation on the unseen circumference.
        u = ((np.arctan2(points[:, 1], points[:, 0]) - phase) / (2 * np.pi) + 0.5) % 1
        v = (points[:, 2] - points[:, 2].min()) / np.ptp(points[:, 2])
        uv = np.column_stack((u, v))[faces]
        seam = np.ptp(uv[..., 0], axis=1) > 0.5
        uv[..., 0] += seam[:, None] & (uv[..., 0] < 0.5)
        points = points[faces].reshape(-1, 3)
        faces = np.arange(len(points)).reshape(-1, 3)
        uv = uv.reshape(-1, 2)
        with Image.open(label) as source:
            cropped = source.convert("RGB")
            background = tuple(np.median(np.asarray(cropped), axis=(0, 1)).astype(int))
            image = Image.new("RGB", (640, 256), background)
            image.paste(cropped.resize((274, 256), Image.Resampling.LANCZOS), (183, 0))
        color = (1, 1, 1)
    vertices = trimesh.Trimesh(points, faces, process=False)
    vertices.update_faces(vertices.nondegenerate_faces())
    vertices.visual = TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            name=name,
            baseColorFactor=(*color, 1),
            baseColorTexture=image,
            metallicFactor=0,
        ),
    )
    shell.add_geometry(vertices, geom_name=name, node_name=name)


def _bottle_shell(asset, index, path, *, label=None, phase=0.0, label_band=None, print_layer=True):
    width, depth, length = asset.dimensions_m
    radius = width / 2
    neck = asset.parameters.get("neck_diameter_m", width * 0.45) / 2
    # The original images show four closures, two full-height printed sleeves, an
    # amber/cyan partial sleeve and a mostly unlabelled clear bottle with moulded ribs.
    band = ((-0.32, 0.13), (-0.31, 0.015), (-0.17, 0.055), (-0.16, -0.10))[index % 4]
    if label_band:
        band = label_band
    cap_color = (0.78, 0.83, 0.85) if index != 2 else (0.68, 0.72, 0.71)
    label_color = ((0.83, 0.85, 0.84), (0.05, 0.24, 0.14), (0.66, 0.41, 0.085), (0.14, 0.23, 0.28))[
        index % 4
    ]
    grooves = (
        [-0.40, -0.36, -0.08, 0.02, 0.11, 0.22] if index % 4 == 3 else [-0.43, -0.37, 0.17, 0.23]
    )
    ring = [
        (z + offset, fraction)
        for z in grooves
        if not band[0] - 0.025 < z < band[1] + 0.025
        for offset, fraction in [(-0.012, 1), (-0.003, 0.948), (0.004, 0.948), (0.012, 1)]
    ]
    ring.extend((z, 1) for z in band)
    profile = [
        (0.0, -0.497),
        (0.65, -0.497),
        (0.88, -0.49),
        (0.98, -0.465),
        *((fraction, z) for z, fraction in sorted(ring)),
        (1, 0.255),
        (0.96, 0.281),
        (0.80, 0.315),
        (0.60, 0.354),
        (neck / radius * 0.88, 0.383),
        (neck / radius * 0.88, 0.431),
        (0, 0.431),
    ]
    shell = trimesh.Scene()
    _piece(shell, "pet_body", [(radius * r, length * z) for r, z in profile], (0.90, 0.95, 0.97))
    if print_layer:
        _piece(
            shell,
            "printed_sleeve",
            [(radius * 1.003, length * band[0]), (radius * 1.003, length * band[1])],
            label_color,
            label=label,
            phase=phase,
        )
    _piece(
        shell,
        "cap",
        [
            (0, length * 0.424),
            (neck * 0.96, length * 0.424),
            (neck, length * 0.433),
            (neck, length * 0.490),
            (neck * 0.94, length * 0.5),
            (0, length * 0.5),
        ],
        cap_color,
    )
    shell.apply_transform(np.diag([1, depth / width, 1, 1]))
    shell.apply_transform(Y_TO_Z.T)
    shell.export(path)


def pet_optics(scene, names, evidence, directory, labels=None):
    """Replay coated PET shells with native path tracing and the original colliders."""
    targets = {asset.name: asset for asset in scene.assets if asset.name in names}
    if len(targets) != len(names) or any(a.shape != "bottle" for a in targets.values()):
        raise ValueError("PET optics requires known bottle assets")
    replacements, receipts = {}, {}
    materials = {
        "pet_body": MaterialSpec(
            roughness=0.045,
            transmission=0.985,
            ior=1.57,
            uv_projection="imported",
            provenance=evidence,
        ),
        "printed_sleeve": MaterialSpec(
            roughness=0.27, uv_projection="imported", provenance=evidence
        ),
        "cap": MaterialSpec(roughness=0.32, uv_projection="imported", provenance=evidence),
    }
    for index, name in enumerate(names):
        asset = targets[name]
        output = directory / f"{name}.glb"
        artwork = (labels or {}).get(name)
        phase = 0.0
        if artwork:
            top = next(s for s in scene.sensors if s.motion == "fixed" and s.pose)
            obj = next(i for i in scene.instances if i.asset == name).pose
            toward = np.subtract(top.pose.position_m, obj.position_m)
            normal = Rotation.from_quat(obj.quaternion_xyzw).inv().apply(toward)
            phase = float(np.arctan2(normal[1], normal[0]))
        use_print = labels is None or artwork is not None
        _bottle_shell(
            asset,
            index,
            output,
            label=artwork[0] if artwork else None,
            phase=phase,
            label_band=artwork[1] if artwork else None,
            print_layer=use_print,
        )
        styles = (
            materials
            if use_print
            else {key: value for key, value in materials.items() if key != "printed_sleeve"}
        )
        visual = load_visual(output, overrides=styles)
        if not np.allclose(visual.scene.extents, asset.dimensions_m, rtol=0.015):
            raise ValueError(f"PET shell differs from the physical envelope of {name}")
        replacements[name] = asset.model_copy(
            update={"visual_asset": output, "visual_materials": styles}
        )
        receipts[name] = {
            "mesh": str(output),
            "sha256": digest(output),
            "material_parts": visual.material_names,
            "source_print_sha256": digest(artwork[0]) if artwork else None,
        }
    render = scene.render or RenderSpec(renderer="RayTracedLighting")
    candidate = scene.model_copy(
        update={
            "assets": tuple(replacements.get(asset.name, asset) for asset in scene.assets),
            "render": render.model_copy(
                update={
                    "renderer": "PathTracing",
                    "samples_per_pixel": 4,
                    "accumulation_samples": 16,
                    "path_max_bounces": 8,
                    "path_transmission_bounces": 6,
                }
            ),
        }
    )
    return SceneSpec.model_validate(candidate.model_dump(mode="python")), {
        "bottles": receipts,
        "render": "PathTracing",
        "body_transmission": 0.985,
        "body_roughness": 0.045,
        "ior": 1.57,
        "samples_per_pixel": 4,
        "scope": "Estimated visual microgeometry, materials and optical transport.",
    }
