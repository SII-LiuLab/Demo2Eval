"""Independent USD mesh export; bindings and native libraries stay in the tool process."""

from __future__ import annotations

import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path

import numpy as np

from demo2eval.reconstruction.geometry import Mesh, merge, write_stl
from demo2eval.runtime.provenance import digest


def _bindings():
    libraries = [p for p in os.environ.get("DEMO2EVAL_TOOL_LIBRARIES", "").split(":") if p]
    if not libraries:
        raise ValueError("select the registered usd-mesh tool and its binding library")
    if os.environ.get("DEMO2EVAL_USD_BOOTSTRAPPED") != "1":
        env = dict(os.environ)
        env["DEMO2EVAL_USD_BOOTSTRAPPED"] = "1"
        env["LD_LIBRARY_PATH"] = ":".join(
            [
                str(Path(libraries[0]) / "bin"),
                sysconfig.get_config_var("LIBDIR"),
                env.get("LD_LIBRARY_PATH", ""),
            ]
        )
        os.execve(
            sys.executable,
            [sys.executable, "-m", "demo2eval.adapters.geometry.usd", *sys.argv[1:]],
            env,
        )
    sys.path[:0] = libraries


def export_mesh(asset: Path, output: Path) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics

    asset, output = asset.resolve(), output.resolve()
    stage = Usd.Stage.Open(str(asset))
    if stage is None or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError(
            "this rigid export requires a valid Z-up stage; convert source axes explicitly"
        )
    for layer in stage.GetUsedLayers():
        if (
            not layer.anonymous
            and layer.realPath != str(asset)
            and not layer.realPath.startswith(str(asset) + "[")
        ):
            raise ValueError("package external USD layers in USDZ before freezing an asset export")
    cache = UsdGeom.XformCache()
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    visuals, colliders, parts = [], [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if (
            mesh.GetPointsAttr().GetNumTimeSamples()
            or UsdGeom.Xformable(prim).TransformMightBeTimeVarying()
        ):
            raise ValueError("animated geometry needs an explicit snapshot before rigid export")
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        vertices = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3] * unit
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        faces, offset = [], 0
        for index, count in enumerate(counts):
            polygon = indices[offset : offset + count]
            offset += count
            if count not in (3, 4):
                raise ValueError("triangulate source n-gons before rigid export")
            if index not in holes:
                faces.extend(
                    [[polygon[0], polygon[j], polygon[j + 1]] for j in range(1, count - 1)]
                )
        faces = np.asarray(faces, int)
        if (mesh.GetOrientationAttr().Get() == "leftHanded") != (np.linalg.det(matrix[:3, :3]) < 0):
            faces = faces[:, [0, 2, 1]]
        result = Mesh(vertices, faces)
        collision = prim.HasAPI(UsdPhysics.CollisionAPI) and (
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        )
        imageable = UsdGeom.Imageable(prim)
        purpose = imageable.ComputePurpose()
        visible = imageable.ComputeVisibility() != UsdGeom.Tokens.invisible and purpose in (
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
        )
        if collision:
            colliders.append(result)
        if visible:
            visuals.append(result)
        parts.append(
            {
                "path": str(prim.GetPath()),
                "collision": collision,
                "visible": visible,
                "purpose": str(purpose),
                "vertices": len(vertices),
                "triangles": len(faces),
                "low_m": vertices.min(0).tolist(),
                "high_m": vertices.max(0).tolist(),
            }
        )
    if not visuals or not colliders:
        roles = [
            {k: part[k] for k in ("path", "collision", "visible", "purpose")} for part in parts
        ]
        raise ValueError(f"source needs visible render and enabled collision meshes; found {roles}")
    visual, collision = merge(visuals), merge(colliders)
    output.mkdir(parents=True, exist_ok=True)
    write_stl(output / "visual.stl", visual)
    write_stl(output / "collision.stl", collision)
    report = {
        "source_sha256": digest(asset),
        "usd_version": Usd.GetVersion(),
        "meters_per_unit": unit,
        "export_frame": "source world Z-up, no normalization or scale fitting",
        "visual_dimensions_m": np.ptp(visual.vertices, axis=0).tolist(),
        "visual_low_m": visual.vertices.min(0).tolist(),
        "visual_high_m": visual.vertices.max(0).tolist(),
        "parts": parts,
        "outputs": {name: digest(output / name) for name in ("visual.stl", "collision.stl")},
        "limitations": ["geometry only; source UVs and materials are not transferred"],
    }
    (output / "metadata.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _bindings()
    print(json.dumps(export_mesh(args.asset, args.output)), flush=True)


if __name__ == "__main__":
    main()
