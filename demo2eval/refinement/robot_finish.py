"""Author named visual paint regions while retaining an identical native robot plant."""

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.adapters.robots.yam import SurfaceBand, painted_surfaces
from demo2eval.domain.contracts import Contract, Finite, SceneSpec, read_contract, write_contract
from demo2eval.domain.embodiment import Embodiment
from demo2eval.reconstruction.geometry import Mesh, read_stl, write_stl
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest


class PaintRegion(Contract):
    link: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    visual: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    axis: Literal[0, 1, 2]
    white_interval_m: tuple[Finite, Finite]


class PaintRecipe(Contract):
    regions: tuple[PaintRegion, ...] = Field(min_length=1, max_length=8)


def standalone_usd_env(python, env):
    """Use the USD library shipped with the selected local Isaac installation."""
    isaac = next(python.parent.parent.glob("lib/python*/site-packages/isaacsim"), None)
    if not isaac:
        return env
    lib = next((isaac / "extscache").glob("omni.usd.libs-*"), None)
    if not lib:
        return env
    return {
        **env,
        "PYTHONPATH": ":".join(filter(None, [str(lib), env.get("PYTHONPATH")])),
        "LD_LIBRARY_PATH": ":".join(
            filter(
                None,
                [str(lib / "bin"), str(isaac / "kit/kernel/plugins"), env.get("LD_LIBRARY_PATH")],
            )
        ),
    }


def _physical(stage):
    from pxr import Usd, UsdPhysics

    report = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        p = str(prim.GetPath())
        if "/visuals" in p:
            continue
        if "/collisions" not in p and not (
            prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint)
        ):
            continue
        report[p] = (
            prim.GetTypeName(),
            prim.GetAppliedSchemas(),
            {a.GetName(): str(a.Get()) for a in prim.GetAttributes()},
            {r.GetName(): tuple(map(str, r.GetTargets())) for r in prim.GetRelationships()},
        )
    return report


def _without_visuals(tree):
    result = copy.deepcopy(tree)
    for link in result.findall("link"):
        for node in link.findall("visual"):
            link.remove(node)
    return ET.tostring(result.getroot())


def author(source: Path, specification: Path, scene_path: Path, out: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, Vt

    scene = read_contract(scene_path, SceneSpec)
    recipe = read_contract(specification, PaintRecipe)
    if len({(r.link, r.visual) for r in recipe.regions}) != len(recipe.regions):
        raise ValueError("each native visual may be split only once")
    owned = out / "painted-robot"
    owned.mkdir(exist_ok=False)
    root = source.parent
    original = root / source.with_suffix(".urdf").name
    if not original.is_file():
        raise ValueError("localized paint needs the matching nominal URDF")
    shutil.copytree(root, owned / "nominal")
    tree = ET.parse(original)
    unchanged = _without_visuals(tree)
    before = Usd.Stage.Open(str(source))
    output = owned / source.name
    layer = Sdf.Layer.CreateNew(str(output))
    layer.subLayerPaths = [f"nominal/{source.name}"]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath(before.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(before))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(before))
    materials = {}
    for region in recipe.regions:
        body = tree.find(f"./link[@name='{region.link}']")
        visual = body.find(f"./visual[@name='{region.visual}']") if body is not None else None
        if visual is None or visual.find("geometry/mesh") is None:
            raise ValueError(f"no source CAD visual for {region.link}/{region.visual}")
        mesh = visual.find("geometry/mesh")
        mesh_path = (root / mesh.attrib["filename"]).resolve()
        if not mesh_path.is_relative_to(root.resolve()):
            raise ValueError("source paint geometry must be inside the nominal robot bundle")
        loc = visual.find("origin")
        attrs = loc.attrib if loc is not None else {}
        matrix = np.eye(4)
        matrix[:3, 3] = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        source_mesh = read_stl(mesh_path)
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        outside, white = painted_surfaces(
            Mesh(source_mesh.vertices * scale, source_mesh.faces),
            matrix,
            SurfaceBand(
                axis=region.axis, interval_m=region.white_interval_m, color_rgb=(0.85, 0.85, 0.86)
            ),
        )
        prim = next(
            p
            for p in stage.Traverse()
            if p.GetName() == region.link
            and stage.GetPrimAtPath(p.GetPath().AppendChild("visuals"))
        )
        path = prim.GetPath().AppendChild("visuals")
        stage.GetPrimAtPath(path).SetInstanceable(False)
        original_prim = stage.GetPrimAtPath(path.AppendChild(region.visual))
        if not original_prim:
            raise ValueError("CAD visual and composited native robot disagree")
        UsdGeom.Imageable(original_prim).MakeInvisible()
        body.remove(visual)
        for name, surface, rgb in (
            ("joint", outside, (0.003, 0.004, 0.005)),
            ("arm", white, (0.85, 0.85, 0.86)),
        ):
            label = f"{region.visual}_{name}"
            pts = np.ascontiguousarray(surface.vertices, np.float32)
            triangles = np.ascontiguousarray(surface.faces.ravel(), np.int32)
            imported = UsdGeom.Mesh.Define(stage, path.AppendChild(label))
            imported.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
            imported.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles))
            imported.CreateFaceVertexCountsAttr([3] * len(surface.faces))
            imported.CreateSubdivisionSchemeAttr("none")
            generated = owned / "visuals" / f"{label}.stl"
            write_stl(generated, surface)
            node = ET.SubElement(body, "visual", name=label)
            part = ET.SubElement(node, "geometry")
            ET.SubElement(part, "mesh", filename=generated.relative_to(owned).as_posix())
            mat = ET.SubElement(node, "material", name=label)
            ET.SubElement(mat, "color", rgba=" ".join(map(str, (*rgb, 1))))
            materials[label] = len(surface.faces)
    # Preserve the original URDF references within the portable copied bundle.
    for mesh in tree.findall(".//geometry/mesh"):
        path = mesh.attrib["filename"]
        if not path.startswith("visuals/"):
            mesh.set("filename", "nominal/" + path)
    testing = copy.deepcopy(tree)
    for mesh in testing.findall(".//collision/geometry/mesh"):
        mesh.set("filename", mesh.attrib["filename"].removeprefix("nominal/"))
    if unchanged != _without_visuals(testing) or _physical(before) != _physical(stage):
        raise ValueError("visual paint changed a native physical property or robot model element")
    layer.Save()
    urdf = output.with_suffix(".urdf")
    tree.write(urdf, encoding="utf-8")
    replacement = []
    for robot in scene.robots:
        from demo2eval.adapters.robots.description import describe

        description = describe(robot)
        path = owned / f"{robot.name}-embodiment.yaml"
        write_contract(path, description.model_copy(update={"urdf": urdf, "usd": output}))
        replacement.append(robot.model_copy(update={"description": path}))
    write_contract(out / "scene.yaml", scene.model_copy(update={"robots": tuple(replacement)}))
    resources = {str(p): digest(p) for p in owned.rglob("*") if p.is_file()}
    atomic_json(
        owned / "finish.json",
        {
            "nominal": str(source),
            "nominal_sha256": digest(source),
            "native_usd": str(output),
            "geometry_sha256": digest(specification),
            "resources": resources,
            "urdf_mechanics_equal": True,
            "native_physics_equal": True,
            "paint_triangles": materials,
        },
    )


def robot_asset(case, baseline: SceneSpec, candidate: SceneSpec, owned: Path):
    if candidate.robots == baseline.robots:
        return case.robot_asset
    if [r.model_dump(exclude={"description"}) for r in candidate.robots] != [
        r.model_dump(exclude={"description"}) for r in baseline.robots
    ]:
        raise ValueError("candidate changed physical robot configuration")
    parents = {r.description.resolve().parent for r in candidate.robots if r.description}
    if len(parents) != 1 or any(not r.description for r in candidate.robots):
        raise ValueError("separate visual finish requires a shared verified robot package")
    folder = next(iter(parents))
    if not folder.is_relative_to(owned.resolve()) or folder.name != "painted-robot":
        raise ValueError("robot visual package must come from the run's own preparation tool")
    receipt = json.loads((folder / "finish.json").read_text())
    asset = Path(receipt["native_usd"])
    if (
        receipt["nominal"] != str(case.robot_asset)
        or receipt["nominal_sha256"] != digest(case.robot_asset)
        or not all(receipt[k] for k in ("urdf_mechanics_equal", "native_physics_equal"))
        or asset.parent != folder
        or any(
            not Path(p).is_relative_to(folder) or digest(Path(p)) != d
            for p, d in receipt["resources"].items()
        )
    ):
        raise ValueError("painted robot changed since the native equivalence check")
    for robot in candidate.robots:
        from demo2eval.adapters.robots.description import describe

        cert = read_contract(robot.description, Embodiment)
        if cert.usd != asset or cert.urdf != asset.with_suffix(".urdf"):
            raise ValueError("robot finish description binds a different package")
        original = next(r for r in baseline.robots if r.name == robot.name)
        if cert.model_dump(exclude={"urdf", "usd"}) != describe(
            original, case.robot_asset
        ).model_dump(exclude={"urdf", "usd"}):
            raise ValueError("robot finish changes an embodiment field")
    return asset


if __name__ == "__main__":
    author(*(Path(p).resolve() for p in sys.argv[1:]))
