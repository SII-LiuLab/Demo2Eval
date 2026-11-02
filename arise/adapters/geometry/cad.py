"""STEP surfaces in an isolated OpenCASCADE runtime, with explicit metre units.

This adapter preserves the CAD frame. Importing a part does not identify its
mount on a robot, optical centre, density, or collision representation.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def convert_step(source: Path, output: Path, *, edge_m: float = 0.001):
    import gmsh

    source = source.resolve(strict=True)
    if source.suffix.lower() not in {".step", ".stp"} or not 0 < edge_m < 1:
        raise ValueError("STEP import requires .step/.stp and a positive edge length in metres")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, output / "source.step")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.add(source.stem)
        solids = gmsh.model.occ.importShapes(str(source))
        gmsh.model.occ.synchronize()
        if not solids or any(dim != 3 for dim, _ in solids):
            raise ValueError("select a STEP containing closed solids")
        gmsh.option.setNumber("Mesh.MeshSizeMax", edge_m)
        gmsh.option.setNumber("Mesh.MeshSizeMin", edge_m / 6)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.mesh.generate(2)
        node_ids, xyz, _ = gmsh.model.mesh.getNodes()
        vertices = np.asarray(xyz).reshape(-1, 3)
        lookup = {int(tag): i for i, tag in enumerate(node_ids)}
        faces, colors, surface_ids, surfaces = [], [], [], []
        for dim, tag in gmsh.model.getEntities(2):
            types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
            rgba = gmsh.model.getColor(dim, tag)
            # Alpha zero is Gmsh's unstyled entity, not measured transparent material.
            color = rgba if rgba[3] else (128, 128, 128, 255)
            for kind, flat in zip(types, nodes, strict=True):
                if kind != 2:
                    raise ValueError("STEP meshing produced a non-triangular surface")
                triangles = np.array([lookup[int(n)] for n in flat]).reshape(-1, 3)
                faces.extend(triangles)
                colors.extend([color] * len(triangles))
                surface_ids.extend([tag] * len(triangles))
            lower, upper = gmsh.model.getParametrizationBounds(dim, tag)
            uv = (np.asarray(lower) + np.asarray(upper)) / 2
            surfaces.append({
                "id": tag,
                "type": gmsh.model.getType(dim, tag),
                "center_m": gmsh.model.occ.getCenterOfMass(dim, tag),
                "normal": gmsh.model.getNormal(tag, uv).tolist(),
                "area_m2": gmsh.model.occ.getMass(dim, tag),
                "cad_rgba": rgba,
            })
        if not len(vertices) or not faces or not np.isfinite(vertices).all():
            raise ValueError("CAD meshing produced no finite triangles")
        np.savez_compressed(
            output / "mesh.npz", vertices_m=vertices, faces=faces,
            rgba=colors, surface=surface_ids,
        )
        gmsh.write(str(output / "mesh.stl"))
        report = {
            "version": "step-metric-surfaces-1", "source": str(source),
            "retained_source": "source.step",
            "backend": f"gmsh-{gmsh.__version__}/OpenCASCADE", "units": "m",
            # Trimmed B-spline bounds can include unused control poles. Report actual mesh bounds.
            "mesh_bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
            "triangles": len(faces), "solids": len(solids), "surfaces": surfaces,
            "solid_volume_m3": sum(gmsh.model.occ.getMass(3, t) for _, t in solids),
            "scope": (
                "CAD-frame geometry only; no robot mount, optical calibration, "
                "mass or collision inference"
            ),
        }
        (output / "report.json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        gmsh.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edge-m", type=float, default=0.001)
    args = parser.parse_args()
    report = convert_step(args.source, args.output, edge_m=args.edge_m)
    print(json.dumps({k: report[k] for k in ("units", "mesh_bounds_m", "triangles", "solids")}))


if __name__ == "__main__":
    main()
