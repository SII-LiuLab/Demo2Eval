import numpy as np
import pytest

from demo2eval.domain.contracts import AssetSpec, InstanceSpec, Pose, SceneSpec, TaskSpec
from demo2eval.reconstruction.geometry import contains_points, geometry
from demo2eval.simulation.predicates import (
    BodyState,
    TaskEvaluator,
    released_bucket_outcome,
)


def test_released_bucket_distinguishes_placement_support_and_strict_settling():
    task = TaskSpec(
        name="buckets",
        kind="contain",
        objects=("a", "b"),
        container="bucket",
        timeout_s=10,
        predicate_version="released-bucket-1",
        boundary_tolerance_m=0.0004,
    )
    placement = {
        "entered": {"a": True, "b": True},
        "contained": {"a": True, "b": True},
        "released": True,
    }
    contacts = np.zeros((2, 2, 4, 5), dtype=float)
    contacts[0, 0, 2, [2, 4]] = [0.3, 1]  # a supported directly by the bucket.
    contacts[1, 1, 0, [2, 4]] = [0.2, 1]  # b supported by a.
    args = (("a", "b"), ("a", "b", "bucket", "arm/finger"))
    outcome, detail = released_bucket_outcome(task, placement, False, contacts, *args)
    assert outcome["success"] and not detail["strict_settling"]
    unsupported = contacts.copy()
    unsupported[1, 1] = 0
    assert released_bucket_outcome(task, placement, False, unsupported, *args)[0] == {
        "terminated": False,
        "truncated": False,
        "success": False,
        "reason": "bucket_supported",
    }
    contacts[1, 1, 3, [2, 4]] = [0.3, 1]
    assert released_bucket_outcome(task, placement, False, contacts, *args)[0]["reason"] == (
        "released"
    )


def scene_for(kind):
    claim = {"kind": "estimated", "source": "test"}
    physics = {
        "mass_kg": 0.01,
        "friction_static": 0.6,
        "friction_dynamic": 0.5,
        "restitution": 0,
        "provenance": claim,
    }
    cube = AssetSpec(
        name="cube",
        shape="box",
        dimensions_m=(0.02, 0.02, 0.02),
        color_rgb=(0.5, 0.5, 0.5),
        dynamic=True,
        physics=physics,
        provenance=claim,
    )
    bucket = AssetSpec(
        name="bucket",
        shape="bucket",
        dimensions_m=(0.2, 0.2, 0.2),
        parameters={"wall_m": 0.005, "bottom_radius_m": 0.08},
        color_rgb=(0, 0.5, 0.5),
        dynamic=False,
        provenance=claim,
    )
    names = ("a", "b") if kind == "stack" else ("a",)
    return SceneSpec(
        version="test",
        case="test",
        world_frame="world",
        robots=(),
        sensors=(),
        assets=(cube, bucket),
        instances=tuple(InstanceSpec(name=n, asset="cube", pose=Pose()) for n in names)
        + (InstanceSpec(name="bucket", asset="bucket", pose=Pose()),),
        task=TaskSpec(
            name="test",
            kind=kind,
            objects=names,
            container="bucket" if kind == "contain" else None,
            timeout_s=2,
        ),
    )


def body(position):
    return BodyState(np.array(position, float), np.array([0, 0, 0, 1]), np.zeros(3), np.zeros(3))


def test_nested_bowls_require_source_alignment_height_orientation_release_and_home():
    scene = scene_for("stack")
    bowl = scene.assets[0].model_copy(
        update={
            "shape": "bucket",
            "dimensions_m": (0.12, 0.12, 0.055),
            "parameters": {"wall_m": 0.004, "bottom_radius_m": 0.026},
        }
    )
    scene = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "assets": (bowl,),
                "instances": tuple(
                    InstanceSpec(name=n, asset=bowl.name, pose=Pose()) for n in ("a", "b", "c")
                ),
                "task": TaskSpec(
                    name="bowls",
                    kind="nest",
                    objects=("a", "b", "c"),
                    timeout_s=2,
                    predicate_version="nested-bowls-1",
                ),
            }
        ).model_dump()
    )
    states = {n: body((0, 0, 0.03 + i * 0.01)) for i, n in enumerate(scene.task.objects)}
    evaluator = TaskEvaluator(scene)
    assert not evaluator.step(0, states, True)["success"]  # Unknown robot home cannot pass.
    assert not evaluator.step(0.1, states, True, robot_home=False)["success"]
    assert not evaluator.step(0.2, states, False, robot_home=True)["success"]
    assert not evaluator.step(0.3, states, True, robot_home=True)["success"]
    assert evaluator.step(0.9, states, True, robot_home=True)["success"]
    states["c"] = body((0, 0, 0.043))  # Only 3 mm above the next centre.
    assert not evaluator.step(1, states, True, robot_home=True)["success"]
    with pytest.raises(ValueError, match="frozen task protocol"):
        TaskSpec(name="bad", kind="nest", objects=("a", "b"), timeout_s=2)


def test_stacking_requires_overlap_release_and_stability():
    evaluator = TaskEvaluator(scene_for("stack"))
    bodies = {"a": body((0, 0, 0.01)), "b": body((0, 0, 0.03))}
    assert not evaluator.step(0, bodies, False)["success"]
    assert not evaluator.step(0.1, bodies, True)["success"]
    assert evaluator.step(0.7, bodies, True)["success"]
    evaluator.reset()
    bodies["b"] = body((0.1, 0, 0.03))
    assert not evaluator.step(1, bodies, True)["success"]
    assert evaluator.step(2, bodies, True)["truncated"]


def test_containment_requires_entry_and_actual_cavity():
    scene = scene_for("contain")
    evaluator = TaskEvaluator(scene)
    bodies = {"bucket": body((0, 0, 0)), "a": body((0, 0, 0))}
    assert not evaluator.step(0, bodies, True)["success"]
    bodies["a"] = body((0, 0, 0.12))
    evaluator.step(0.1, bodies, True)
    bodies["a"] = body((0, 0, 0))
    evaluator.step(0.2, bodies, True)
    assert evaluator.step(0.8, bodies, True)["success"]
    points = np.array([[0, 0, 0], [0.095, 0, -0.09], [0, 0, -0.1]])
    np.testing.assert_equal(contains_points(scene.assets[1], points), [True, False, False])
    _, parts = geometry(scene.assets[1])
    assert len(parts) > 10


def test_extraction_requires_initial_containment_full_exit_release_stability_and_no_fall():
    scene = scene_for("contain")
    scene = scene.model_copy(
        update={
            "task": TaskSpec(
                name="extract",
                kind="extract",
                objects=("a",),
                container="bucket",
                timeout_s=3,
                stable_s=0.5,
                predicate_version="extraction-1",
            )
        }
    )
    evaluator = TaskEvaluator(scene)
    states = {"a": body([0, 0, 0]), "bucket": body([0, 0, 0])}
    assert not evaluator.step(0.004, states, True)["success"]
    states["a"] = body([0.105, 0, 0])  # Its center is outside; some geometry remains inside.
    assert not evaluator.step(0.6, states, True)["success"]
    states["a"] = body([0.2, 0, 0])
    assert not evaluator.step(0.8, states, False)["success"]
    assert not evaluator.step(1.0, states, True)["success"]
    assert evaluator.step(1.51, states, True)["success"]
    evaluator.reset()
    evaluator.step(0.004, states, True)  # Initially outside cannot qualify later.
    assert not evaluator.step(1, states, True)["success"]
    evaluator.reset()
    states["a"] = body([0, 0, 0])
    evaluator.step(0.004, states, True)
    states["a"] = body([0.2, 0, -0.3])
    evaluator.step(0.1, states, True)
    assert not evaluator.step(1, states, True)["success"]
