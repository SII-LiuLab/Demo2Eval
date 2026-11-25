"""Portable glTF preview compiled from the same metric scene and cited CAD geometry."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from demo2eval.adapters.robots.model import RobotKinematics, transform
from demo2eval.domain.contracts import MaterialSpec, Pose, SceneSpec
from demo2eval.reconstruction.geometry import material_surfaces, read_stl, textured_mesh

stl_mesh = read_stl


def glb(
    scene: SceneSpec,
    model: RobotKinematics | Mapping[str, RobotKinematics] | None,
    path: Path,
):
    identities = {r.name for r in scene.robots}
    if len(identities) != len(scene.robots):
        raise ValueError("robot preview identities must be unique")
    models = dict(model) if isinstance(model, Mapping) else {name: model for name in identities}
    if set(models) != identities or any(m is None for m in models.values()):
        raise ValueError("robot previews require an explicit source model for every robot identity")
    for robot in scene.robots:
        if models[robot.name].family != robot.model:
            raise ValueError(f"robot {robot.name}: source model family must match {robot.model!r}")
    binary = bytearray()
    document = {
        "asset": {"version": "2.0", "generator": "DEMO2EVAL metric scene compiler"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": scene.world_frame, "rotation": [-(2**-0.5), 0, 0, 2**-0.5], "children": []}
        ],
        "meshes": [],
        "materials": [],
        "bufferViews": [],
        "accessors": [],
        "buffers": [{}],
    }
    document["asset"]["extras"] = {
        "demo2eval": {
            "version": scene.version,
            "task": scene.task.name,
            "world_frame": scene.world_frame,
            "scope": "initial-state visual preview",
            "sensors": [s.name for s in scene.sensors],
            "entities": {
                i.name: {
                    "dimensions_m": next(a.dimensions_m for a in scene.assets if a.name == i.asset),
                    "evidence": next(
                        a.provenance.kind.value for a in scene.assets if a.name == i.asset
                    ),
                    "source": next(a.provenance.source for a in scene.assets if a.name == i.asset),
                    "mass_kg": next(
                        a.physics.mass_kg if a.physics else None
                        for a in scene.assets
                        if a.name == i.asset
                    ),
                }
                for i in scene.instances
            },
        }
    }

    def accessor(array, component, kind, target):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(array.tobytes())
        view = len(document["bufferViews"])
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": offset, "byteLength": array.nbytes, "target": target}
        )
        result = {"bufferView": view, "componentType": component, "count": len(array), "type": kind}
        if kind == "VEC3":
            result.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        index = len(document["accessors"])
        document["accessors"].append(result)
        return index

    textures = {}

    def texture(path):
        from PIL import Image

        key = path.resolve()
        if key in textures:
            return textures[key]
        with Image.open(path) as image:
            mime = {"PNG": "image/png", "JPEG": "image/jpeg"}.get(image.format)
            if mime is None:
                raise ValueError("portable preview textures must be PNG or JPEG")
            image.verify()
        payload = path.read_bytes()
        binary.extend(b"\0" * ((-len(binary)) % 4))
        offset = len(binary)
        binary.extend(payload)
        view = len(document["bufferViews"])
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        )
        images = document.setdefault("images", [])
        images.append({"bufferView": view, "mimeType": mime})
        entries = document.setdefault("textures", [])
        entries.append({"source": len(images) - 1, "sampler": 0})
        document["samplers"] = [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ]
        textures[key] = len(entries) - 1
        return textures[key]

    def add(name, mesh, pose, color, settings: MaterialSpec | None = None, *, flat=False):
        uv = None
        if settings and (settings.texture or settings.transmission_texture):
            mesh, uv = textured_mesh(mesh, settings, upper_left=True)
        vertices = mesh.vertices.astype("<f4")
        indices = mesh.faces.reshape(-1).astype("<u4")
        normals = None
        if flat:
            # Shared box corners otherwise receive averaged normals and look bent in glTF viewers.
            triangles = vertices[mesh.faces]
            normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            lengths = np.linalg.norm(normal, axis=1)
            valid = lengths > 1e-12
            vertices = triangles[valid].reshape(-1, 3)
            normals = np.repeat(normal[valid] / lengths[valid, None], 3, axis=0).astype("<f4")
            indices = np.arange(len(vertices), dtype="<u4")
            if uv is not None:
                uv = uv[mesh.faces[valid]].reshape(-1, 2)
        p = accessor(vertices, 5126, "VEC3", 34962)
        i = accessor(indices, 5125, "SCALAR", 34963)
        material = len(document["materials"])
        description = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [
                    *(np.asarray(color[:3]) * (settings.albedo_scale if settings else 1)).tolist(),
                    color[3] if len(color) == 4 else 1,
                ],
                "roughnessFactor": settings.roughness if settings else 0.5,
                "metallicFactor": settings.metallic if settings else 0,
            },
        }
        if len(color) == 4 and color[3] < 1:
            description["alphaMode"] = "BLEND"
        attributes = {"POSITION": p}
        if normals is not None:
            attributes["NORMAL"] = accessor(normals, 5126, "VEC3", 34962)
        if uv is not None:
            attributes["TEXCOORD_0"] = accessor(uv, 5126, "VEC2", 34962)
        if settings and settings.texture:
            description["pbrMetallicRoughness"]["baseColorFactor"] = [
                *([settings.albedo_scale] * 3),
                1,
            ]
            description["pbrMetallicRoughness"]["baseColorTexture"] = {
                "index": texture(settings.texture)
            }
        if settings and settings.transmission > 0:
            description["extensions"] = {
                "KHR_materials_transmission": {"transmissionFactor": settings.transmission},
                "KHR_materials_ior": {"ior": settings.ior},
            }
            if settings.transmission_texture:
                description["extensions"]["KHR_materials_transmission"]["transmissionTexture"] = {
                    "index": texture(settings.transmission_texture)
                }
            document["extensionsUsed"] = sorted(
                set(document.get("extensionsUsed", [])) | set(description["extensions"])
            )
        document["materials"].append(description)
        index = len(document["meshes"])
        document["meshes"].append(
            {
                "name": name,
                "primitives": [{"attributes": attributes, "indices": i, "material": material}],
            }
        )
        node = len(document["nodes"])
        document["nodes"].append(
            {
                "name": name,
                "mesh": index,
                "translation": list(pose.position_m),
                "rotation": list(pose.quaternion_xyzw),
            }
        )
        document["nodes"][0]["children"].append(node)

    visual_reports = {}
    assets = {a.name: a for a in scene.assets}
    for instance in scene.instances:
        a = assets[instance.asset]
        if a.visual_asset:
            from scipy.spatial.transform import Rotation

            from demo2eval.adapters.geometry.visual import append_glb, load_visual

            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(instance.pose.quaternion_xyzw).as_matrix()
            matrix[:3, 3] = instance.pose.position_m
            imported = load_visual(a.visual_asset, overrides=a.visual_materials)
            visual_reports[a.name] = imported.report()
            append_glb(document, binary, imported, instance.name, matrix, a.visual_materials)
            continue
        for name, part, color, material in material_surfaces(a):
            identity = instance.name if name == "body" else f"{instance.name}_{name}"
            add(
                identity,
                part,
                instance.pose,
                color,
                material,
                flat=a.shape == "box" or a.class_label == "door",
            )
    from scipy.spatial.transform import Rotation

    for robot in scene.robots:
        model = models[robot.name]
        bodies, _ = model.fk(
            model.state_map(
                robot.joints, np.asarray(robot.initial_joint_rad), robot.initial_gripper[0]
            )
        )
        base = np.eye(4)
        base[:3, :3] = Rotation.from_quat(robot.pose.quaternion_xyzw).as_matrix()
        base[:3, 3] = robot.pose.position_m
        for body in model.bodies:
            name = body.attrib["name"]
            for geom in body.findall("geom"):
                matrix = base @ bodies[name] @ transform(geom)
                pose = Pose(
                    position_m=tuple(matrix[:3, 3]),
                    quaternion_xyzw=tuple(Rotation.from_matrix(matrix[:3, :3]).as_quat()),
                )
                color = model.visual_color(body, geom)
                add(
                    f"{robot.name}/{name}", stl_mesh(model.meshes[geom.attrib["mesh"]]), pose, color
                )
    document["buffers"][0]["byteLength"] = len(binary)
    metadata = json.dumps(document, separators=(",", ":")).encode()
    metadata += b" " * ((-len(metadata)) % 4)
    binary.extend(b"\0" * ((-len(binary)) % 4))
    total = 12 + 8 + len(metadata) + 8 + len(binary)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<III", 0x46546C67, 2, total))
        fp.write(struct.pack("<II", len(metadata), 0x4E4F534A))
        fp.write(metadata)
        fp.write(struct.pack("<II", len(binary), 0x004E4942))
        fp.write(binary)
    return {
        "nodes": len(document["nodes"]),
        "size_bytes": path.stat().st_size,
        "scope": "visual metric preview; physics validation remains native USD",
        **({"visual_imports": visual_reports} if visual_reports else {}),
    }
