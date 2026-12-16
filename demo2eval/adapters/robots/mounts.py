"""Rigid visual accessories and optical-frame composition, without changing the plant.

New visuals share an existing rigid link. They introduce no hidden rigid bodies,
guessed accessory inertia, collision hulls, or changes to the original joint tree.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.adapters.robots.model import numbers
from demo2eval.domain.contracts import Pose


@dataclass(frozen=True)
class FixedVisual:
    name: str
    mesh: Path
    pose: Pose
    rgba: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1)


def compose_pose(parent: Pose, child: Pose) -> Pose:
    """T_A_C = T_A_B T_B_C, with xyzw quaternions and metre translations."""
    rotation = Rotation.from_quat(parent.quaternion_xyzw)
    return Pose(
        position_m=tuple(rotation.apply(child.position_m) + np.asarray(parent.position_m)),
        quaternion_xyzw=tuple((rotation * Rotation.from_quat(child.quaternion_xyzw)).as_quat()),
    )


def attach_visuals(source: Path, output: Path, link: str, parts: tuple[FixedVisual, ...]):
    """Write a relocatable URDF with metre-scale STL accessories on a named parent.

    Mechanical placement must already be established by the caller. This function
    does not estimate installation from the source mesh or change physics settings.
    """
    source = source.resolve(strict=True)
    output = output.absolute()
    if source == output or output.exists():
        raise ValueError("write an owned new URDF; preserve the source and prior candidates")
    tree = ET.parse(source)
    root = tree.getroot()
    parent = root.find(f"link[@name='{link}']")
    if parent is None:
        raise ValueError(f"accessory parent {link!r} is absent from the URDF")
    names = [p.name for p in parts]
    if len(set(names)) != len(names) or set(names) & {
        v.get("name") for v in parent.findall("visual")
    }:
        raise ValueError("accessory visual names must be distinct from existing visuals")
    for part in parts:
        if part.mesh.suffix.lower() != ".stl" or not part.mesh.is_file():
            raise ValueError("accessories require an existing metre-scale STL")
        if (
            len(part.rgba) != 4
            or not np.isfinite(part.rgba).all()
            or any(not 0 <= x <= 1 for x in part.rgba)
        ):
            raise ValueError("visual RGBA must contain four finite values in [0,1]")
    originals = []
    for mesh in root.findall(".//geometry/mesh"):
        name = mesh.get("filename", "")
        if "://" in name:
            raise ValueError("normalize package mesh URIs before adding rigid accessories")
        originals.append((mesh, (source.parent / name).resolve(strict=True)))
    meshes = output.parent / "meshes"
    meshes.mkdir(parents=True, exist_ok=False)
    copied = {}

    def own_mesh(path):
        path = path.resolve(strict=True)
        if path not in copied:
            target = meshes / f"{len(copied):02d}_{path.name}"
            shutil.copyfile(path, target)
            copied[path] = target.relative_to(output.parent).as_posix()
        return copied[path]

    for mesh, path in originals:
        mesh.set("filename", own_mesh(path))
    for part in parts:
        visual = ET.SubElement(parent, "visual", name=part.name)
        ET.SubElement(
            visual,
            "origin",
            xyz=numbers(part.pose.position_m),
            rpy=numbers(Rotation.from_quat(part.pose.quaternion_xyzw).as_euler("xyz")),
        )
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "mesh", filename=own_mesh(part.mesh))
        material = ET.SubElement(visual, "material", name=f"{part.name}_color")
        ET.SubElement(material, "color", rgba=numbers(part.rgba))
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return {
        "source": str(source),
        "output": str(output),
        "parent": link,
        "accessories": names,
        "physical_links_added": 0,
        "scope": "visual geometry only; source joints, inertia and collision elements preserved",
    }


def attach_usd_visuals(source: Path, output: Path, link: str, parts: tuple[FixedVisual, ...]):
    """Overlay geometry on an existing native asset, preserving its physics layers."""
    import trimesh
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    source = source.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise ValueError("write a new native layer; keep the parent asset immutable")
    original = Usd.Stage.Open(str(source))

    def physics_signature(value):
        result = {}
        for prim in value.Traverse():
            attributes = {
                a.GetName(): str(a.Get())
                for a in prim.GetAttributes()
                if a.GetName().startswith(("physics:", "physx"))
            }
            relationships = {
                r.GetName(): tuple(map(str, r.GetTargets()))
                for r in prim.GetRelationships()
                if r.GetName().startswith(("physics:", "physx"))
            }
            if attributes or relationships:
                result[str(prim.GetPath())] = (attributes, relationships)
        return result

    prior_physics = physics_signature(original)
    bodies = [
        p.GetPath()
        for p in original.Traverse()
        if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(bodies) != 1:
        raise ValueError("native attachment requires one identified rigid parent")
    output.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(output))
    layer.subLayerPaths = [os.path.relpath(source, output.parent)]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath(original.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError("the source robot must use metre-scale native coordinates")
    parent = stage.GetPrimAtPath(bodies[0])
    visual_root = parent.GetPath().AppendChild("visuals")
    visual_prim = stage.GetPrimAtPath(visual_root)
    if visual_prim and visual_prim.IsInstance():
        visual_prim.SetInstanceable(False)
    for part in parts:
        path = visual_root.AppendChild(part.name)
        if stage.GetPrimAtPath(path):
            raise ValueError("native accessory name already exists")
        xform = UsdGeom.Xform.Define(stage, path)
        xform.AddTranslateOp().Set(Gf.Vec3d(*part.pose.position_m))
        q = part.pose.quaternion_xyzw
        xform.AddOrientOp().Set(Gf.Quatf(q[3], *q[:3]))
        source_mesh = trimesh.load(part.mesh, force="mesh")
        mesh = UsdGeom.Mesh.Define(stage, path.AppendChild("mesh"))
        mesh.CreatePointsAttr(source_mesh.vertices.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(source_mesh.faces))
        mesh.CreateFaceVertexIndicesAttr(source_mesh.faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        material = UsdShade.Material.Define(stage, path.AppendChild("material"))
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*part.rgba[:3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if physics_signature(stage) != prior_physics:
        raise ValueError("accessory overlay changed a native physics property")
    stage.GetRootLayer().Save()
    return {
        "output": str(output),
        "parent": str(bodies[0]),
        "accessories": [p.name for p in parts],
        "physics_layers_reused": True,
        "physics_properties_unchanged": True,
    }


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "parts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--link", required=True)
    args = parser.parse_args()
    values = yaml.safe_load(args.parts.read_text())["visuals"]
    parts = tuple(
        FixedVisual(
            name=v["name"],
            mesh=Path(v["mesh"]),
            pose=Pose.model_validate(v["pose"]),
            rgba=tuple(v["rgba"]),
        )
        for v in values
    )
    print(json.dumps(attach_usd_visuals(args.source, args.output, args.link, parts)))


if __name__ == "__main__":
    main()
