"""Material-preserving foreground import. Internal coordinates are metres, Z up."""

from __future__ import annotations

import io
import itertools
import json
import struct
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path

import numpy as np
import trimesh

from demo2eval.domain.contracts import MaterialSpec

# glTF Y up -> DEMO2EVAL Z up; exporters apply the inverse only at the file boundary.
Y_TO_Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


def scene_visual_diagnostics(scene):
    """Report local metric bounds before native rendering; fidelity remains separate."""
    rows = {}
    for asset in scene.assets:
        if not asset.visual_asset:
            continue
        try:
            visual = load_visual(asset.visual_asset)
            bounds = np.asarray(visual.scene.bounds)
            dimensions = bounds[1] - bounds[0]
            declared = np.asarray(asset.dimensions_m)
            rows[asset.name] = {
                "visual_dimensions_m": dimensions.tolist(),
                "declared_dimensions_m": declared.tolist(),
                "local_center_m": bounds.mean(0).tolist(),
                "dimension_ratio": (dimensions / declared).tolist(),
                "dimensions_consistent": bool(
                    np.allclose(dimensions, declared, rtol=0.05, atol=1e-6)
                ),
                "scope": "glTF Y-up to shared Z-up readback; mismatch may be scale, axes or "
                "intentional overhang; feedback only",
            }
            if asset.shape == "mesh" and asset.visual_source:
                from scipy.spatial import cKDTree

                from demo2eval.reconstruction.geometry import read_stl

                reference = read_stl(asset.visual_source)
                pieces = [part for _name, part in visual.pieces()]
                transported = trimesh.util.concatenate(pieces)

                def witnesses(vertices, faces):
                    # All vertices and face centroids, not only axis-aligned bounds.
                    return np.concatenate((vertices, vertices[faces].mean(1)))

                expected = witnesses(reference.vertices, reference.faces)
                actual = witnesses(transported.vertices, transported.faces)
                forward = cKDTree(actual).query(expected)[0]
                backward = cKDTree(expected).query(actual)[0]
                rows[asset.name]["surface_transport"] = {
                    "scope": "All vertex/triangle-centroid witnesses after standard glTF "
                    "transport. Different tessellation/detail can differ intentionally; "
                    "this is an axis/offset diagnostic, not physical acceptance.",
                    "reference_to_visual_max_m": float(forward.max()),
                    "visual_to_reference_max_m": float(backward.max()),
                    "reference_to_visual_p95_m": float(np.percentile(forward, 95)),
                    "visual_to_reference_p95_m": float(np.percentile(backward, 95)),
                }
        except (ValueError, OSError) as error:
            rows[asset.name] = {"error": str(error), "dimensions_consistent": None}
    return rows


@dataclass
class VisualAsset:
    scene: trimesh.Scene
    unsupported: list[str]
    material_names: tuple[str, ...]
    emissive_strengths: dict[str, float] = dataclass_field(default_factory=dict)
    samplers: dict[str, dict[str, tuple[str, str]]] = dataclass_field(default_factory=dict)

    def pieces(self):
        """Yield instances with graph transforms baked, without joining material boundaries."""
        for node in self.scene.graph.nodes_geometry:
            matrix, geometry = self.scene.graph[node]
            part = self.scene.geometry[geometry].copy()
            part.apply_transform(matrix)
            if part.visual.kind == "texture":
                strength = self.emissive_strengths.get(part.visual.material.name)
                if strength is not None:
                    part.visual.material._demo2eval_emissive_strength = strength
            yield str(node), part

    def decorate_gltf(self, document):
        """Keep standard HDR emission when trimesh re-exports its material view."""
        for material in document.get("materials", []):
            fields = {**material.get("pbrMetallicRoughness", {}), **material}
            modes = {"repeat": 10497, "clamp": 33071, "mirror": 33648}
            for field, wrap in self.samplers.get(material.get("name"), {}).items():
                if field in fields:
                    # Exporters may deduplicate an image across different source samplers.
                    texture = dict(document["textures"][fields[field]["index"]])
                    texture["sampler"] = len(document.setdefault("samplers", []))
                    fields[field]["index"] = len(document["textures"])
                    document["textures"].append(texture)
                    document["samplers"].append({"wrapS": modes[wrap[0]], "wrapT": modes[wrap[1]]})
            strength = self.emissive_strengths.get(material.get("name"))
            if strength is not None:
                material.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": strength
                }
                document["extensionsUsed"] = sorted(
                    set(document.get("extensionsUsed", [])) | {"KHR_materials_emissive_strength"}
                )

    def report(self):
        from demo2eval.reconstruction.geometry import Mesh, section

        summaries = []
        for node, part in self.pieces():
            material = getattr(part.visual, "material", None)
            uv = getattr(part.visual, "uv", None)
            # Exact-position welding diagnoses geometry independently of UV/normal seams.
            points, inverse = np.unique(part.vertices, axis=0, return_inverse=True)
            faces = inverse[part.faces]
            welded = trimesh.Trimesh(points, faces, process=False)
            edges = welded.edges
            edges = edges[edges[:, 0] != edges[:, 1]]
            _, edge_counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            collapsed = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
            collapsed |= faces[:, 0] == faces[:, 2]
            sections = []
            mesh = Mesh(np.asarray(part.vertices), np.asarray(part.faces))
            for axis in range(3):
                for fraction in (0.1, 0.5, 0.9):
                    offset = part.bounds[0, axis] + fraction * part.extents[axis]
                    points = section(mesh, np.eye(3)[axis], offset)
                    sections.append(
                        {
                            "axis": "xyz"[axis],
                            "fraction": fraction,
                            "offset": float(offset),
                            "bounds": [points.min(0).tolist(), points.max(0).tolist()]
                            if len(points)
                            else None,
                        }
                    )
            summaries.append(
                {
                    "node": node,
                    "vertices": len(part.vertices),
                    "triangles": len(part.faces),
                    "dimensions": part.extents.tolist(),
                    "center": part.bounds.mean(0).tolist(),
                    "topology": {
                        "scope": "exact-position weld for inspection only; source unchanged",
                        "watertight": bool(welded.is_watertight),
                        "winding_consistent": bool(welded.is_winding_consistent),
                        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
                        "nonmanifold_edges": int(np.count_nonzero(edge_counts > 2)),
                        "collapsed_triangles": int(collapsed.sum()),
                    },
                    "material": getattr(material, "name", None),
                    "uv_present": uv is not None,
                    "uv_bounds": [uv.min(0).tolist(), uv.max(0).tolist()]
                    if uv is not None
                    else None,
                    "material_factors": {
                        key: np.asarray(getattr(material, key)).tolist()
                        for key in ("baseColorFactor", "roughnessFactor", "metallicFactor")
                        if getattr(material, key, None) is not None
                    },
                    "images": {
                        key: list(image.size)
                        for key in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture")
                        if (image := getattr(material, key, None)) is not None
                    },
                    "axis_sections": sections,
                }
            )
        return {
            "version": "foreground-visual-1",
            "bounds": self.scene.bounds.tolist(),
            "dimensions": self.scene.extents.tolist(),
            "parts": len(self.scene.graph.nodes_geometry),
            "part_summaries": summaries,
            "section_scope": "coarse triangle-plane intersection bounds; "
            "not occupancy or cavity proof; units follow coordinates",
            "material_names": list(self.material_names),
            "unsupported": self.unsupported,
            "coordinates": "Z up; source units until prepared",
        }


def load_visual(
    source: Path, *, up_axis: str | None = None, overrides: dict[str, MaterialSpec] | None = None
) -> VisualAsset:
    source = Path(source)
    suffix = source.suffix.lower()
    if suffix not in {".glb", ".obj"}:
        raise ValueError("visual source must be a local GLB or OBJ")
    if suffix == ".obj" and up_axis not in {"y", "z"}:
        raise ValueError("OBJ requires an explicit up_axis='y' or 'z'")
    if suffix == ".glb" and up_axis not in {None, "y"}:
        raise ValueError("GLB is glTF Y up; do not override its coordinate convention")
    unsupported = []
    emissive_strengths = {}
    samplers = {}
    names = None
    mesh_source = source
    if suffix == ".glb":
        from demo2eval.adapters.geometry.gltf import read_glb

        document, chunks, _ = read_glb(source)
        # trimesh rejects opaque chunks; omit them only in this temporary mesh view.
        known = [(kind, data) for kind, data in chunks if kind in {b"JSON", b"BIN\0"}]
        body = b"".join(struct.pack("<I4s", len(data), kind) + data for kind, data in known)
        mesh_source = io.BytesIO(struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body)
        unsupported.extend(
            f"opaque GLB chunk: {kind!r}" for kind, _ in chunks if kind not in {b"JSON", b"BIN\0"}
        )
        names = {m["name"] for m in document.get("materials", []) if m.get("name")}
        unsupported.extend(
            e for e in document.get("extensionsUsed", []) if e != "KHR_materials_emissive_strength"
        )
        for index, material in enumerate(document.get("materials", [])):
            fields = {**material.get("pbrMetallicRoughness", {}), **material}
            wraps = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
            values = {}
            for field in (
                "baseColorTexture",
                "metallicRoughnessTexture",
                "normalTexture",
                "emissiveTexture",
            ):
                if field not in fields:
                    continue
                texture = document["textures"][fields[field]["index"]]
                sampler = (
                    document.get("samplers", [])[texture["sampler"]] if "sampler" in texture else {}
                )
                values[field] = tuple(
                    wraps[sampler.get(axis, 10497)] for axis in ("wrapS", "wrapT")
                )
            samplers[material.get("name", f"material_{index}")] = values
            emission = material.get("extensions", {}).get("KHR_materials_emissive_strength")
            if emission is not None:
                strength = emission.get("emissiveStrength", 1.0)
                if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                    raise ValueError("emissiveStrength must be a finite nonnegative number")
                if not np.isfinite(strength) or strength < 0:
                    raise ValueError("emissiveStrength must be a finite nonnegative number")
                if not material.get("name"):
                    raise ValueError("name an HDR emissive material before native import")
                emissive_strengths[material["name"]] = float(strength)
            normal = material.get("normalTexture", {})
            if normal.get("scale", 1) != 1:
                unsupported.append("normalTexture.scale")
            if material.get("occlusionTexture"):
                unsupported.append("native occlusionTexture")

        def texture_coordinates(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key == "texCoord" and child != 0:
                        unsupported.append("texture coordinates beyond TEXCOORD_0")
                    else:
                        texture_coordinates(child)
            elif isinstance(value, list):
                for child in value:
                    texture_coordinates(child)

        texture_coordinates(document.get("materials", []))
        for sampler in document.get("samplers", []):
            if any(key in sampler for key in ("minFilter", "magFilter")):
                unsupported.append("source texture filtering (renderer-selected filtering used)")
    # Isaac's pinned trimesh 4.5 and the CPU tool's 5.x share this scene-loading API.
    scene = trimesh.load(
        mesh_source, file_type=suffix[1:], force="scene", process=False, group_material=False
    )
    if not scene.geometry or any(
        not isinstance(m, trimesh.Trimesh) for m in scene.geometry.values()
    ):
        raise ValueError("visual source needs triangle mesh geometry")
    for mesh in scene.geometry.values():
        if not np.isfinite(mesh.vertices).all() or not len(mesh.faces):
            raise ValueError("visual source contains empty or nonfinite geometry")
        if mesh.visual.kind == "vertex":
            unsupported.append("native vertex colors use per-part main color; GLB preserves colors")
        if mesh.visual.kind == "texture":
            material = mesh.visual.material
            if hasattr(material, "to_pbr"):
                mesh.visual.material = material.to_pbr()
                # OBJ's material identity must survive conversion for named editing.
                mesh.visual.material.name = material.name
                # Phong MTL has no metallic channel; glTF's omitted default is metallic=1.
                mesh.visual.material.metallicFactor = 0.0
                unsupported.append("MTL metallicity absent; dielectric conversion prior")
    if suffix == ".glb" or up_axis == "y":
        scene.apply_transform(Y_TO_Z)
    if names is None:
        names = {
            getattr(m.visual.material, "name", None)
            for m in scene.geometry.values()
            if m.visual.kind == "texture"
        }
        names.discard(None)
    unknown = set(overrides or {}) - names
    if unknown:
        raise ValueError(
            f"unknown imported material names: {sorted(unknown)}; available: {sorted(names)}"
        )
    for mesh in scene.geometry.values():
        if mesh.visual.kind == "texture":
            settings = (overrides or {}).get(mesh.visual.material.name)
            if settings:
                _, image = override_base(mesh.visual.material, settings)
                if (image is not None or settings.transmission_texture) and mesh.visual.uv is None:
                    raise ValueError("named material textures require existing imported UVs")
    return VisualAsset(
        scene, sorted(set(unsupported)), tuple(sorted(names)), emissive_strengths, samplers
    )


def prepare(source: Path, output: Path, dimensions_m, *, up_axis=None) -> dict:
    """Match bounding-axis permutations; signs/front direction remain an explicit ambiguity."""
    dimensions = np.asarray(dimensions_m, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or min(dimensions) <= 0:
        raise ValueError("dimensions_m must contain three finite positive metres")
    if output.suffix.lower() != ".glb" or output.resolve() == source.resolve():
        raise ValueError("prepare requires a distinct explicit .glb output path")
    visual = load_visual(source, up_axis=up_axis)
    extent = visual.scene.extents
    if min(extent) <= 1e-12:
        raise ValueError("prepare requires nonzero bounds on all three axes")
    choices = []
    for order in itertools.permutations(range(3)):
        size = extent[list(order)]
        scale = float(np.dot(size, dimensions) / np.dot(size, size))
        choices.append((float(np.linalg.norm(size * scale / dimensions - 1)), order, scale))
    choices.sort()
    _, order, scale = choices[0]
    rotation = np.eye(3)[list(order)]
    rotation[0] *= np.linalg.det(rotation)  # Keep the alignment a proper rotation.
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * scale
    matrix[:3, 3] = -matrix[:3, :3] @ visual.scene.bounds.mean(axis=0)
    visual.scene.apply_transform(matrix)
    report = visual.report()
    report.update(
        output=str(output),
        uniform_scale=scale,
        target_dimensions_m=dimensions.tolist(),
        aspect_residual=(visual.scene.extents / dimensions - 1).tolist(),
        source_to_asset=(
            matrix @ Y_TO_Z if source.suffix.lower() == ".glb" or up_axis == "y" else matrix
        ).tolist(),
        orientation_ambiguity="bounding axes only; axis signs and semantic front are unobserved",
        equivalent_axis_orders=[
            list(p) for error, p, _ in choices if error <= choices[0][0] + 1e-6
        ],
    )
    portable = visual.scene.copy()
    portable.apply_transform(Y_TO_Z.T)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        trimesh.exchange.gltf.export_glb(portable, tree_postprocessor=visual.decorate_gltf)
    )
    report["coordinates"] = "metres, Z up internally; glTF Y up on disk"
    return report


def override_factor(factor, settings: MaterialSpec):
    color = np.ones(4) if settings.texture else np.array(factor, dtype=float)
    color[:3] *= settings.albedo_scale
    return color


def override_base(material, settings: MaterialSpec):
    """Resolve one named override identically for native authoring and glTF export."""
    from PIL import Image

    if settings.texture:
        with Image.open(settings.texture) as source:
            image = source.convert("RGBA")
        color = np.ones(4)
    else:
        image = getattr(material, "baseColorTexture", None)
        factor = getattr(material, "baseColorFactor", None)
        color = np.ones(4) if factor is None else np.asarray(factor, dtype=float) / 255
    return override_factor(color, settings), image


def append_glb(document, binary, visual: VisualAsset, name: str, matrix, overrides=None):
    """Append trimesh's material/UV preserving payload under the existing Z-up world root."""
    raw = trimesh.exchange.gltf.export_glb(visual.scene, tree_postprocessor=visual.decorate_gltf)
    size = struct.unpack_from("<I", raw, 12)[0]
    incoming = json.loads(raw[20 : 20 + size])
    payload = bytearray(raw[28 + size :])
    overrides = overrides or {}
    unknown = set(overrides) - set(visual.material_names)
    if unknown:
        raise ValueError(f"unknown imported material names: {sorted(unknown)}")

    def embed(image):
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        data = stream.getvalue()
        payload.extend(b"\0" * (-len(payload) % 4))
        views = incoming.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": len(payload), "byteLength": len(data)})
        payload.extend(data)
        images = incoming.setdefault("images", [])
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
        textures = incoming.setdefault("textures", [])
        textures.append({"source": len(images) - 1})
        return {"index": len(textures) - 1}

    for entry in incoming.get("materials", []):
        settings = overrides.get(entry.get("name"))
        if settings is None:
            continue
        pbr = entry.setdefault("pbrMetallicRoughness", {})
        color = override_factor(pbr.get("baseColorFactor", [1, 1, 1, 1]), settings)
        pbr.update(
            baseColorFactor=color.tolist(),
            roughnessFactor=settings.roughness,
            metallicFactor=settings.metallic,
        )
        pbr.pop("metallicRoughnessTexture", None)
        if settings.texture:
            _, image = override_base(None, settings)
            pbr["baseColorTexture"] = embed(image)
        # With no replacement, keep this material's own embedded image and UV convention.
        # trimesh already converts its lower-left UVs back to glTF's upper-left UVs.
        extensions = entry.setdefault("extensions", {})
        extensions["KHR_materials_ior"] = {"ior": settings.ior}
        extensions["KHR_materials_transmission"] = {"transmissionFactor": settings.transmission}
        if settings.transmission_texture:
            from PIL import Image

            with Image.open(settings.transmission_texture) as mask:
                extensions["KHR_materials_transmission"]["transmissionTexture"] = embed(
                    mask.convert("RGB")
                )
        incoming["extensionsUsed"] = sorted(
            set(incoming.get("extensionsUsed", [])) | set(extensions)
        )
    for field in ("extensionsUsed", "extensionsRequired"):
        if incoming.get(field):
            document[field] = sorted(set(document.get(field, [])) | set(incoming[field]))
    binary.extend(b"\0" * (-len(binary) % 4))
    offset = len(binary)
    binary.extend(payload)
    collections = (
        "bufferViews",
        "accessors",
        "images",
        "samplers",
        "textures",
        "materials",
        "meshes",
        "nodes",
    )
    base = {key: len(document.get(key, [])) for key in collections}
    for view in incoming.get("bufferViews", []):
        view["byteOffset"] = view.get("byteOffset", 0) + offset
    for entry in incoming.get("accessors", []):
        entry["bufferView"] += base["bufferViews"]
    for entry in incoming.get("images", []):
        entry["bufferView"] += base["bufferViews"]
    for entry in incoming.get("textures", []):
        entry["source"] += base["images"]
        if "sampler" in entry:
            entry["sampler"] += base["samplers"]

    def textures(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.endswith("Texture") and isinstance(child, dict):
                    child["index"] += base["textures"]
                else:
                    textures(child)

    for entry in incoming.get("materials", []):
        textures(entry)
    for entry in incoming.get("meshes", []):
        for primitive in entry["primitives"]:
            primitive["indices"] += base["accessors"]
            if "material" in primitive:
                primitive["material"] += base["materials"]
            primitive["attributes"] = {
                key: value + base["accessors"] for key, value in primitive["attributes"].items()
            }
    for entry in incoming.get("nodes", []):
        if "mesh" in entry:
            entry["mesh"] += base["meshes"]
        if "children" in entry:
            entry["children"] = [i + base["nodes"] for i in entry["children"]]
    for key in collections:
        if incoming.get(key):
            document.setdefault(key, []).extend(incoming[key])
    root = len(document["nodes"])
    document["nodes"].append(
        {
            "name": name,
            "matrix": np.asarray(matrix).T.reshape(-1).tolist(),
            "children": [i + base["nodes"] for i in incoming["scenes"][0]["nodes"]],
        }
    )
    document["nodes"][0]["children"].append(root)


def usd_material(stage, path: Path, name: str, material, *, namespace: str, samplers=None):
    """Portable opaque PBR via PreviewSurface; no transmission/refraction implementation."""
    from pxr import Gf, Sdf, UsdShade

    if hasattr(material, "to_pbr"):
        material = material.to_pbr()
    prefix = f"/Asset/Materials/{name}"
    result = UsdShade.Material.Define(stage, prefix)
    shader = UsdShade.Shader.Define(stage, prefix + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    color = getattr(material, "baseColorFactor", None)
    color = np.ones(4) if color is None else np.asarray(color, dtype=float) / 255
    roughness = getattr(material, "roughnessFactor", None)
    metallic = getattr(material, "metallicFactor", None)
    emission = getattr(material, "emissiveFactor", None)
    emission = np.zeros(3) if emission is None else emission
    emission = np.asarray(emission) * getattr(material, "_demo2eval_emissive_strength", 1.0)
    values = {
        "diffuseColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color[:3])),
        "roughness": (Sdf.ValueTypeNames.Float, 1.0 if roughness is None else roughness),
        "metallic": (Sdf.ValueTypeNames.Float, 1.0 if metallic is None else metallic),
        "emissiveColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*emission)),
        "opacity": (Sdf.ValueTypeNames.Float, float(color[3])),
        "normal": (Sdf.ValueTypeNames.Normal3f, Gf.Vec3f(0, 0, 1)),
    }
    for key, (kind, value) in values.items():
        shader.CreateInput(key, kind).Set(value)
    alpha = getattr(material, "alphaMode", None) or "OPAQUE"
    if alpha == "OPAQUE":
        shader.GetInput("opacity").Set(1.0)
    if alpha == "MASK":
        cutoff = getattr(material, "alphaCutoff", None)
        shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(
            0.5 if cutoff is None else cutoff
        )
    reader = UsdShade.Shader.Define(stage, prefix + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(field, space, scale=(1, 1, 1, 1), bias=(0, 0, 0, 0)):
        image = getattr(material, field, None)
        if image is None:
            return None
        file = path.parent / f"{namespace}_{name}_{field}.png"
        image.save(file)
        node = UsdShade.Shader.Define(stage, prefix + "/" + field)
        node.CreateIdAttr("UsdUVTexture")
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file.name))
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        # glTF defaults to REPEAT. USD metadata fallback is black for ordinary PNGs.
        wrap = (samplers or {}).get(field, ("repeat", "repeat"))
        for axis, value in zip(("wrapS", "wrapT"), wrap, strict=True):
            node.CreateInput(axis, Sdf.ValueTypeNames.Token).Set(value)
        node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        for channel in ("r", "g", "b", "a", "rgb"):
            node.CreateOutput(
                channel, Sdf.ValueTypeNames.Float3 if channel == "rgb" else Sdf.ValueTypeNames.Float
            )
        return node

    def connect(node, target, channel):
        if node:
            shader.GetInput(target).ConnectToSource(node.ConnectableAPI(), channel)

    base = texture("baseColorTexture", "sRGB", tuple(color))
    connect(base, "diffuseColor", "rgb")
    if alpha != "OPAQUE":
        connect(base, "opacity", "a")
    # glTF packed metallic/roughness is linear: G roughness, B metallic.
    packed = texture(
        "metallicRoughnessTexture", "raw", (1, values["roughness"][1], values["metallic"][1], 1)
    )
    connect(packed, "roughness", "g")
    connect(packed, "metallic", "b")
    connect(texture("normalTexture", "raw", (2, 2, 2, 1), (-1, -1, -1, 0)), "normal", "rgb")
    connect(texture("emissiveTexture", "sRGB", (*emission, 1)), "emissiveColor", "rgb")
    result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return result
