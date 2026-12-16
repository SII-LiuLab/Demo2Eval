from collections import Counter

import numpy as np
from scipy.spatial import ConvexHull

from demo2eval.domain.contracts import Contract, read_contract
from demo2eval.reconstruction.geometry import Mesh, geometry, write_stl
from demo2eval.refinement.candidate import replace_asset


class PrismGroups(Contract):
    episode: str
    groups: tuple[tuple[int, ...], ...]


def _prism_union(parts):
    import trimesh

    footprints, bounds = [], set()
    for part in parts:
        vertices = np.unique(part.vertices, axis=0)
        footprint = np.unique(vertices[:, :2], axis=0)
        heights = np.unique(vertices[:, 2])
        if len(vertices) != 6 or len(footprint) != 3 or len(heights) != 2:
            raise ValueError("each selected cell must be a triangular prism along local Z")
        footprints.append(footprint[ConvexHull(footprint).vertices])
        bounds.add(tuple(heights))
    if len(bounds) != 1:
        raise ValueError("merged cells must share the same bottom and top planes")

    def edges(ring):
        points = list(map(tuple, ring))
        for a, b in zip(points, (*points[1:], points[0]), strict=True):
            yield (a, b) if a < b else (b, a), 1 if a < b else -1

    points = np.unique(np.vstack(footprints), axis=0)
    hull = points[ConvexHull(points).vertices]
    boundary = Counter()
    for ring in footprints:
        for edge, sign in edges(ring):
            boundary[edge] += sign
    if {p: n for p, n in boundary.items() if n} != dict(edges(hull)) or len(hull) > 32:
        raise ValueError("groups must fill a convex footprint without gaps, overlap or holes")
    base, top = bounds.pop()
    caps = np.array([(0, j, j + 1) for j in range(1, len(hull) - 1)])
    mesh = trimesh.creation.extrude_triangulation(hull, caps, top - base)
    mesh.vertices[:, 2] += base
    return Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))


def merge_prism_parts(scene, action, directory):
    recipe = read_contract(action.reference, PrismGroups)
    instance = next((i for i in scene.instances if i.name == action.target), None)
    asset = next((a for a in scene.assets if instance and a.name == instance.asset), None)
    if (
        recipe.episode != scene.case
        or asset is None
        or asset.shape != "mesh"
        or asset.collision != "convex_parts"
        or not asset.collision_sources
        or sum(i.asset == asset.name for i in scene.instances) != 1
    ):
        raise ValueError("convex consolidation needs an instance with its own explicit mesh parts")
    _, parts = geometry(asset)
    selected = [i for group in recipe.groups for i in group]
    if (
        not recipe.groups
        or any(len(g) < 2 for g in recipe.groups)
        or len(set(selected)) != len(selected)
        or min(selected) < 0
        or max(selected) >= len(parts)
    ):
        raise ValueError(
            "declare distinct valid part indices and at least two triangular prisms per group"
        )
    replacements = {}
    for group in recipe.groups:
        index = min(group)
        path = (directory / f"prism-{index:04}.stl").resolve()
        write_stl(path, _prism_union([parts[i] for i in group]))
        replacements[index] = path
    sources = tuple(
        replacements.get(i, path)
        for i, path in enumerate(asset.collision_sources)
        if i in replacements or i not in selected
    )
    return replace_asset(scene, asset, collision_sources=sources), {
        "physical_verification": {
            "scope": "Identical occupied prisms with interior cell boundaries removed. "
            "Native cooking and actual motion still require verification.",
            "merged_groups": [list(group) for group in recipe.groups],
            "parts_before": len(parts),
            "parts_after": len(sources),
        }
    }
