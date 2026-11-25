"""Lossless-container GLB material edits and compact asset-diff diagnosis (CPU only)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Annotated

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from demo2eval.adapters.geometry.gltf import read_glb, write_glb
from demo2eval.domain.contracts import Contract, Finite

RGB8Channel = Annotated[int, Field(strict=True, ge=0, le=255)]
RGB8 = tuple[RGB8Channel, RGB8Channel, RGB8Channel]


class MaterialEdit(Contract):
    material_name: str = Field(min_length=1)
    base_color_srgb: RGB8 | None = None
    base_color_texture: Path | None = None
    roughness_factor: Finite | None = Field(default=None, ge=0, le=1)
    metallic_factor: Finite | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def valid_edit(self):
        if self.base_color_srgb is not None and self.base_color_texture is not None:
            raise ValueError("choose base_color_srgb or base_color_texture")
        if all(getattr(self, k) is None for k in MaterialEdit.model_fields if k != "material_name"):
            raise ValueError("specify at least one material edit")
        return self


def edit_material(source: Path, output: Path, edit: MaterialEdit) -> dict:
    """Append resources; never serialize geometry through a triangle-mesh importer."""
    source, output = Path(source), Path(output)
    edit = MaterialEdit.model_validate(edit)
    if output.suffix.lower() != ".glb" or output.resolve() == source.resolve() or output.exists():
        raise ValueError("output must be a distinct NEW .glb path")
    document, chunks, original_binary = read_glb(source)
    matches = [
        i
        for i, m in enumerate(document.get("materials", []))
        if m.get("name") == edit.material_name
    ]
    if len(matches) != 1:
        names = [m.get("name") for m in document.get("materials", [])]
        reason = "unknown material_name" if not matches else "ambiguous duplicate material_name"
        raise ValueError(f"{reason} {edit.material_name!r}; available: {names}")
    index = matches[0]
    primitives = [
        p
        for mesh in document.get("meshes", [])
        for p in mesh["primitives"]
        if p.get("material") == index
    ]
    if edit.base_color_texture is not None and any(
        "TEXCOORD_0" not in p["attributes"] for p in primitives
    ):
        raise ValueError("image replacement requires existing TEXCOORD_0; unwrap explicitly first")
    binary = bytearray(original_binary)
    resources = {"images": [], "textures": [], "uv_accessors": []}

    def append_view(data):
        binary.extend(b"\0" * (-len(binary) % 4))
        views = document.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(views) - 1

    pbr = document["materials"][index].setdefault("pbrMetallicRoughness", {})
    previous_texture = pbr.get("baseColorTexture", {})
    alpha_factor = pbr.get("baseColorFactor", [1, 1, 1, 1])[3]
    changed = []
    if edit.base_color_srgb is not None or edit.base_color_texture is not None:
        if edit.base_color_srgb is not None:
            stream = io.BytesIO()
            pixels = Image.new("RGB", (1, 1), edit.base_color_srgb)
            if (
                previous_texture
                and document["materials"][index].get("alphaMode", "OPAQUE") != "OPAQUE"
            ):
                previous_pixels = _texture_pixels(document, original_binary, previous_texture)
                if previous_pixels is None:
                    raise ValueError(
                        "source alpha backend is unsupported; preserve opacity explicitly"
                    )
                alpha = previous_pixels[:, :, 3]
                if np.any(alpha != 255):
                    pixels = Image.new(
                        "RGBA", (alpha.shape[1], alpha.shape[0]), (*edit.base_color_srgb, 255)
                    )
                    pixels.putalpha(Image.fromarray(alpha))
            pixels.save(stream, format="PNG")
            image_data, mime = stream.getvalue(), "image/png"
            for primitive in primitives:
                attributes = primitive["attributes"]
                if "TEXCOORD_0" in attributes:
                    continue
                if pixels.size != (1, 1):
                    raise ValueError(
                        "spatial alpha requires existing TEXCOORD_0; unwrap explicitly"
                    )
                count = document["accessors"][attributes["POSITION"]]["count"]
                view = append_view(np.full((count, 2), 0.5, dtype="<f4").tobytes())
                accessors = document.setdefault("accessors", [])
                attributes["TEXCOORD_0"] = len(accessors)
                resources["uv_accessors"].append(len(accessors))
                accessors.append(
                    {"bufferView": view, "componentType": 5126, "count": count, "type": "VEC2"}
                )
        else:
            image_data = edit.base_color_texture.read_bytes()
            with Image.open(io.BytesIO(image_data)) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise ValueError("base_color_texture must contain PNG or JPEG")
                image.load()
                mime = "image/png" if image.format == "PNG" else "image/jpeg"
        view = append_view(image_data)
        images, textures = document.setdefault("images", []), document.setdefault("textures", [])
        resources["images"].append(len(images))
        resources["textures"].append(len(textures))
        images.append({"bufferView": view, "mimeType": mime})
        texture = {"source": len(images) - 1}
        if previous_texture:
            previous = textures[previous_texture["index"]]
            if "sampler" in previous:
                texture["sampler"] = previous["sampler"]
        textures.append(texture)
        # Keep UV transforms, wrapping and opacity while replacing only the color.
        pbr["baseColorTexture"] = {**previous_texture, "index": len(textures) - 1}
        pbr["baseColorFactor"] = [1, 1, 1, alpha_factor]
        changed.extend(["baseColorTexture", "baseColorFactor"])
    for field, value in (
        ("roughnessFactor", edit.roughness_factor),
        ("metallicFactor", edit.metallic_factor),
    ):
        if value is not None:
            if pbr.get(field) != value:
                changed.append(field)
            pbr[field] = value  # Retain multiplicative metallicRoughnessTexture.
    if len(binary) != len(original_binary):
        if not document.get("buffers"):
            document["buffers"] = [{"byteLength": 0}]
        document["buffers"][0]["byteLength"] = len(binary)
    write_glb(output, document, chunks, binary)
    return {
        "output": str(output),
        "material_name": edit.material_name,
        "changed_material_fields": changed,
        "new_resources": resources,
        "geometry_preserved_by_operation": True,
        "preservation_scope": "original positions, indices, scene graph and binary bytes retained; "
        "only missing target UVs may be appended",
        "scope": "container material edit; no visual or physics approval",
        "native_optics": "transmission/IOR still require named scene visual_materials",
    }


def _texture_pixels(document, binary, info):
    texture = document["textures"][info["index"]]
    if "source" not in texture:
        return None
    image = document["images"][texture["source"]]
    if "uri" in image:
        data = base64.b64decode(image["uri"].split(",", 1)[1])
    else:
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = binary[start : start + view["byteLength"]]
    with Image.open(io.BytesIO(data)) as pixels:
        return np.asarray(pixels.convert("RGBA"))


def _images(document, binary, material):
    """Resolve material texture slots to decoded pixels, including optical extensions."""
    result = {}

    def walk(value, path=""):
        if isinstance(value, dict):
            for key, child in value.items():
                slot = f"{path}.{key}".lstrip(".")
                if key.endswith("Texture") and isinstance(child, dict) and "index" in child:
                    result[slot] = _texture_pixels(document, binary, child)
                else:
                    walk(child, slot)

    walk(material)
    return result


def compare(source: Path, reference: Path) -> dict:
    """Compare current coordinates without fitting/alignment; no acceptance inference."""
    from demo2eval.adapters.geometry.visual import load_visual

    docs = [read_glb(Path(p)) for p in (source, reference)]
    visuals = [load_visual(Path(p)) for p in (source, reference)]
    pieces = [dict(v.pieces()) for v in visuals]
    parts = []
    for name in sorted(pieces[0].keys() | pieces[1].keys()):
        a, b = (p.get(name) for p in pieces)
        if a is None or b is None:
            parts.append(
                {"node": name, "changed": True, "presence": [a is not None, b is not None]}
            )
            continue
        topology = len(a.vertices) == len(b.vertices) and np.array_equal(a.faces, b.faces)
        vertices = np.array_equal(a.vertices, b.vertices)
        uv = [getattr(p.visual, "uv", None) for p in (a, b)]
        uv_equal = (uv[0] is None and uv[1] is None) or (
            uv[0] is not None and uv[1] is not None and np.array_equal(*uv)
        )
        names = [getattr(getattr(p.visual, "material", None), "name", None) for p in (a, b)]
        parts.append(
            {
                "node": name,
                "topology_equal": topology,
                "vertices_equal": vertices,
                "max_vertex_delta": float(np.linalg.norm(a.vertices - b.vertices, axis=1).max())
                if topology
                else None,
                "vertex_delta_scope": "corresponding loaded vertices"
                if topology
                else "not comparable: different topology",
                "uv_changed": not uv_equal,
                "uv_present": [u is not None for u in uv],
                "dimensions": [p.extents.tolist() for p in (a, b)],
                "center": [p.bounds.mean(0).tolist() for p in (a, b)],
                "materials": names,
                "changed": not (topology and vertices and uv_equal) or names[0] != names[1],
            }
        )
    materials = []
    ma, mb = (d[0].get("materials", []) for d in docs)
    for i in range(max(len(ma), len(mb))):
        a = ma[i] if i < len(ma) else None
        b = mb[i] if i < len(mb) else None
        images = [_images(d[0], d[2], m or {}) for d, m in zip(docs, (a, b), strict=True)]
        image_changes = []
        for slot in sorted(images[0].keys() | images[1].keys()):
            x, y = (im.get(slot) for im in images)
            equal = (x is None and y is None and (slot in images[0]) == (slot in images[1])) or (
                x is not None and y is not None and np.array_equal(x, y)
            )
            image_changes.append(
                {
                    "slot": slot,
                    "present": [slot in im for im in images],
                    "sizes": [list(v.shape[1::-1]) if v is not None else None for v in (x, y)],
                    "changed": not equal,
                }
            )
        materials.append(
            {
                "index": i,
                "names": [(m or {}).get("name") for m in (a, b)],
                "metadata": [a, b],
                "changed_fields": [
                    k
                    for k in sorted((a or {}).keys() | (b or {}).keys())
                    if (a or {}).get(k) != (b or {}).get(k)
                ],
                "images": image_changes,
                "changed": a != b or any(im["changed"] for im in image_changes),
            }
        )
    for part in parts:
        part["material_changed"] = any(
            m["changed"]
            and any(n in m["names"] for n in part.get("materials", []) if n is not None)
            for m in materials
        )
        part["changed"] |= part["material_changed"]
    return {
        "source": str(source),
        "reference": str(reference),
        "parts": parts,
        "materials": materials,
        "changed": any(p["changed"] for p in parts)
        or any(m["changed"] for m in materials)
        or docs[0][0] != docs[1][0],
        "unsupported": sorted(set(visuals[0].unsupported + visuals[1].unsupported)),
        "notes": [
            "Asset-diff diagnosis only; no geometry/physics/visual acceptance.",
            "No scale alignment; Z up, source units until prepared.",
            "Unknown surfaces are not empty space; extension-only images may be undecoded.",
        ],
    }
