import numpy as np

from demo2eval.domain.contracts import (
    AssetSpec,
    Claim,
    InstanceSpec,
    MaterialSpec,
    Pose,
    SceneSpec,
    TaskSpec,
)
from demo2eval.reconstruction.geometry import box


def test_box_contact_proxy_keeps_visual_uv_and_mass_distribution():
    import pytest

    from demo2eval.domain.contracts import PhysicsSpec
    from demo2eval.reconstruction.geometry import geometry, mass_properties, texture_uv

    claim = Claim(kind="estimated", source="bounded contact proxy")
    parent = AssetSpec(
        name="block",
        shape="box",
        dimensions_m=(0.024,) * 3,
        collision="primitive",
        color_rgb=(0.5, 0.5, 0.5),
        dynamic=True,
        provenance=claim,
        physics=PhysicsSpec(
            mass_kg=0.005,
            friction_static=0.8,
            friction_dynamic=0.7,
            restitution=0,
            provenance=claim,
        ),
        material=MaterialSpec(uv_extent_m=(0.024, 0.024), provenance=claim),
    )
    candidate = AssetSpec.model_validate(
        {**parent.model_dump(), "collision_dimensions_m": (0.025,) * 3}
    )
    visual, collision = geometry(candidate)
    original, _ = geometry(parent)
    np.testing.assert_array_equal(visual.vertices, original.vertices)
    np.testing.assert_array_equal(visual.faces, original.faces)
    np.testing.assert_array_equal(
        texture_uv(visual.vertices, candidate.material),
        texture_uv(original.vertices, parent.material),
    )
    np.testing.assert_allclose(np.ptp(collision[0].vertices, axis=0), 0.025)
    np.testing.assert_allclose(collision[0].vertices.mean(0), 0, atol=1e-16)
    np.testing.assert_array_equal(
        mass_properties(candidate).inertia_kg_m2, mass_properties(parent).inertia_kg_m2
    )
    assert "collision_dimensions_m" not in parent.model_dump()
    for override in (
        {"collision_dimensions_m": (0.025, 0, 0.025)},
        {"shape": "cylinder"},
        {"collision": "convex_parts"},
    ):
        with pytest.raises(ValueError):
            AssetSpec.model_validate({**candidate.model_dump(), **override})


def test_precision_cylinder_partition_preserves_surface_volume_and_physics():
    from demo2eval.domain.contracts import ConvexCookingSpec, PhysicsSpec
    from demo2eval.reconstruction.geometry import geometry, mass_properties

    claim = Claim(kind="derived", source="numerical cooking regression")
    original = AssetSpec(
        name="thin_disk",
        shape="cylinder",
        dimensions_m=(0.0209, 0.0209, 0.001),
        color_rgb=(0.5, 0.5, 0.5),
        dynamic=True,
        physics=PhysicsSpec(
            mass_kg=0.005,
            friction_static=0.6,
            friction_dynamic=0.5,
            restitution=0,
            provenance=claim,
        ),
        provenance=claim,
    )
    cooked = original.model_copy(
        update={
            "collision_cooking": ConvexCookingSpec(
                coordinate_scale=1000,
                cylinder_sectors=4,
                provenance=claim,
            )
        }
    )
    before, _ = geometry(original)
    visual, parts = geometry(cooked)
    np.testing.assert_array_equal(visual.vertices, before.vertices)
    np.testing.assert_array_equal(visual.faces, before.faces)
    assert len(parts) == 4 and all(len(part.vertices) <= 64 for part in parts)

    def volume(mesh):
        triangles = mesh.vertices[mesh.faces]
        return (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6
        )

    np.testing.assert_allclose(sum(volume(part) for part in parts), volume(before), rtol=1e-12)
    for part in parts:
        assert volume(part) > 0
        edges = np.concatenate(
            [part.faces[:, (0, 1)], part.faces[:, (1, 2)], part.faces[:, (2, 0)]]
        )
        _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert (count == 2).all()
    directions = np.random.default_rng(0).normal(size=(200, 3))
    np.testing.assert_allclose(
        (directions @ np.concatenate([part.vertices for part in parts]).T).max(1),
        (directions @ before.vertices.T).max(1),
        atol=1e-16,
    )
    old, new = mass_properties(original), mass_properties(cooked)
    np.testing.assert_allclose(old.center_m, new.center_m)
    np.testing.assert_allclose(old.inertia_kg_m2, new.inertia_kg_m2)


def test_cylindrical_texture_seams_do_not_interpolate_across_the_atlas():
    from demo2eval.reconstruction.geometry import cylinder, textured_mesh

    material = MaterialSpec(
        uv_projection="cylindrical_z",
        uv_height_m=0.2,
        uv_origin_m=(0, 0, 0.03),
        provenance=Claim(kind="estimated", source="synthetic wrap"),
    )
    original = cylinder(0.025, 0.2, z=0.03)
    mesh, uv = textured_mesh(original, material)
    side = np.ptp(mesh.vertices[mesh.faces, 2], axis=1) > 0
    assert np.ptp(uv[mesh.faces[side], 0], axis=1).max() < 0.03
    np.testing.assert_allclose(mesh.vertices, original.vertices[original.faces].reshape(-1, 3))
    assert uv[:, 1].min() == 0 and uv[:, 1].max() == 1


def test_compound_mesh_collision_preserves_visual_inertia_and_freezes_every_part(tmp_path):
    import pytest

    from demo2eval.adapters.backends.robodojo import scene_inputs
    from demo2eval.domain.contracts import PhysicsSpec
    from demo2eval.reconstruction.geometry import geometry, mass_properties, write_stl

    directory = tmp_path / "assets"
    directory.mkdir()
    visual_source = directory / "visual.stl"
    write_stl(visual_source, box((0.04, 0.02, 0.02)))
    parts = tuple(directory / f"part_{i}.stl" for i in range(2))
    for path, center in zip(parts, (-0.01, 0.01), strict=True):
        write_stl(path, box((0.02, 0.02, 0.02), (center, 0, 0)))
    claim = Claim(kind="derived", source="two disjoint convex halves of one visual box")
    original = AssetSpec(
        name="body",
        shape="mesh",
        dimensions_m=(0.04, 0.02, 0.02),
        color_rgb=(0.5, 0.5, 0.5),
        dynamic=True,
        visual_source=visual_source,
        physics=PhysicsSpec(
            mass_kg=0.005,
            friction_static=0.6,
            friction_dynamic=0.5,
            restitution=0,
            provenance=claim,
        ),
        provenance=claim,
    )
    asset = AssetSpec.model_validate({**original.model_dump(), "collision_sources": parts})
    visual, collision = geometry(asset)
    assert len(collision) == 2
    np.testing.assert_allclose(np.ptp(visual.vertices, axis=0), original.dimensions_m)
    np.testing.assert_allclose(collision[0].vertices[:, 0].max(), 0, atol=1e-8)
    np.testing.assert_allclose(collision[1].vertices[:, 0].min(), 0, atol=1e-8)
    np.testing.assert_allclose(
        mass_properties(asset).inertia_kg_m2, mass_properties(original).inertia_kg_m2
    )
    scene = SceneSpec(
        version="test",
        case="test",
        world_frame="world",
        robots=(),
        sensors=(),
        assets=(asset,),
        instances=tuple(InstanceSpec(name=n, asset="body", pose=Pose()) for n in ("a", "b")),
        task=TaskSpec(name="test", kind="stack", objects=("a", "b"), timeout_s=5),
    )
    resources = scene_inputs(scene, tmp_path / "separate_robot" / "robot.usd")
    assert set(resources) == {visual_source, *parts}
    for update, message in [
        ({"collision_source": visual_source}, "choose one"),
        ({"collision_sources": (parts[0], parts[0])}, "distinct files"),
        ({"collision": "triangle_mesh"}, "mesh with convex parts"),
        ({"shape": "box"}, "mesh with convex parts"),
    ]:
        with pytest.raises(ValueError, match=message):
            AssetSpec.model_validate({**asset.model_dump(), **update})


def test_bucket_floor_and_convex_quarters_preserve_source_geometry():
    from demo2eval.domain.contracts import ConvexCookingSpec
    from demo2eval.reconstruction.geometry import convex_xy_quarters, cylinder, geometry

    claim = Claim(kind="derived", source="exact convex partition regression")
    asset = AssetSpec(
        name="bucket",
        shape="bucket",
        dimensions_m=(0.26, 0.26, 0.18),
        parameters={"wall_m": 0.004, "bottom_radius_m": 0.105},
        color_rgb=(0.1, 0.6, 0.7),
        dynamic=False,
        provenance=claim,
    )
    refined = asset.model_copy(
        update={"collision_cooking": ConvexCookingSpec(cylinder_sectors=4, provenance=claim)}
    )
    visual, before = geometry(asset)
    after_visual, after = geometry(refined)
    np.testing.assert_array_equal(visual.vertices, after_visual.vertices)
    np.testing.assert_array_equal(visual.faces, after_visual.faces)
    assert len(before) == 65 and len(after) == 68
    for a, b in zip(before[1:], after[4:], strict=True):
        np.testing.assert_array_equal(a.vertices, b.vertices)
    directions = np.random.default_rng(5).normal(size=(200, 3))

    def volume(mesh):
        t = mesh.vertices[mesh.faces]
        return np.einsum("ni,ni->n", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6

    sources = [before[0], cylinder(0.03, 0.1), box((0.04, 0.02, 0.01), (0.01, 0, 0))]
    for source in sources:
        parts = convex_xy_quarters(source)
        assert all(len(part.vertices) <= 36 for part in parts)
        np.testing.assert_allclose(sum(volume(part) for part in parts), volume(source), rtol=1e-9)
        np.testing.assert_allclose(
            (directions @ np.concatenate([part.vertices for part in parts]).T).max(1),
            (directions @ source.vertices.T).max(1),
            atol=1e-10,
        )


def test_profiled_vessel_separates_interior_floor_from_outer_foot():
    import pytest
    from scipy.spatial import ConvexHull

    from demo2eval.reconstruction.geometry import contains_points, geometry

    vessel = AssetSpec(
        name="bowl",
        shape="bucket",
        dimensions_m=(0.2, 0.2, 0.05),
        parameters={
            "wall_m": 0.003,
            "bottom_radius_m": 0.07,
            "floor_m": 0.009,
            "inner_bottom_radius_m": 0.05,
        },
        color_rgb=(0.7, 0.6, 0.3),
        dynamic=False,
        provenance=Claim(kind="estimated", source="independent interior profile"),
    )
    visual, parts = geometry(vessel)
    np.testing.assert_allclose(np.ptp(visual.vertices, axis=0), vessel.dimensions_m)
    samples = np.array([[0, 0, -0.015], [0, 0, -0.018], [0.06, 0, -0.014]])
    np.testing.assert_equal(contains_points(vessel, samples), [True, False, False])
    occupied = np.zeros(len(samples), dtype=bool)
    for part in parts:
        hull = ConvexHull(part.vertices)
        occupied |= (samples @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-10).all(1)
    np.testing.assert_equal(occupied, [False, True, True])
    for params in [{"floor_m": 0.06}, {"inner_bottom_radius_m": 0.09}]:
        with pytest.raises(ValueError, match="physical shell"):
            AssetSpec.model_validate(
                {**vessel.model_dump(), "parameters": {**vessel.parameters, **params}}
            )


def test_radial_frusta_preserve_the_closed_solid_without_exceeding_gpu_hull_size():
    import trimesh

    from demo2eval.reconstruction.geometry import frustum_parts, lathe

    r0, r1, z0, z1 = 0.03, 0.012, -0.08, 0.07
    original = lathe([(0, z0), (r0, z0), (r1, z1), (0, z1)])
    expected = trimesh.Trimesh(original.vertices, original.faces, process=False).volume
    parts = frustum_parts(r0, r1, z0, z1, 4)
    meshes = [trimesh.Trimesh(p.vertices, p.faces, process=False) for p in parts]
    assert len(parts) == 4 and all(len(p.vertices) <= 64 for p in parts)
    assert all(m.is_watertight and m.is_convex for m in meshes)
    np.testing.assert_allclose(sum(m.volume for m in meshes), expected, rtol=1e-10)
