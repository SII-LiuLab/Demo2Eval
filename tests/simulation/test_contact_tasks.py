"""Portable tests for geometry and contact-dependent task predicates."""

from types import SimpleNamespace

import numpy as np
import pytest

from demo2eval.domain.contracts import TaskSpec
from demo2eval.reconstruction.geometry import box, tetrahedra
from demo2eval.simulation.hanging import hanging_status, openings, threaded
from demo2eval.simulation.predicates import BodyState
from demo2eval.simulation.sequence import RelationSequence
from demo2eval.simulation.sorting import sorting_status


def test_sorting_needs_correct_labels_and_load_paths():
    groups = {"a": "left", "b": "right", "c": "left"}
    task = TaskSpec(
        name="two_bins",
        kind="sort",
        predicate_version="sorted-baskets-1",
        objects=tuple(groups),
        destinations=groups,
        timeout_s=2,
    )
    names = [*groups, *task.containers]
    filters = [*names, "bench", "arm/pad"]
    forces = np.zeros((5, 7, 5))
    for item, support in zip(names, ["left", "right", "a", "bench", "bench"], strict=True):
        forces[names.index(item), filters.index(support), [2, 4]] = 1
    half = np.array([0.05, 0.05])
    cavities = {k: (0, 0.03, half, half) for k in task.containers}
    bodies = {
        k: SimpleNamespace(position=np.array([x, 0, 0]), quaternion_xyzw=[0, 0, 0, 1])
        for k, x in zip(names, [0, 1, 0, 0, 1], strict=True)
    }
    clouds = {
        k: box([0.02] * 3).vertices + bodies[k].position + [0, 0, 0.03 if k == "c" else 0.01]
        for k in groups
    }

    def ok(q=forces, cloud=clouds):
        return sorting_status(
            task, cavities, bodies, cloud, (names, filters, q), {k: [] for k in groups}
        )["complete"]

    assert ok()
    for other in ("bench", "arm/pad", "right"):
        extra = forces.copy()
        extra[2, filters.index(other), [2, 4]] = 1
        assert not ok(extra)
    flying = forces.copy()
    flying[2] = 0
    assert not ok(flying)
    assert not ok(cloud=dict(clouds, b=clouds["a"]))
    assert not ok(cloud=dict(clouds, c=clouds["c"] + [0.05, 0, 0]))
    with pytest.raises(ValueError, match="destination"):
        TaskSpec.model_validate({**task.model_dump(), "destinations": {"a": "left", "b": "right"}})


def test_tetrahedral_partition_has_no_loss_of_volume():
    original = box([0.1, 0.2, 0.3])
    cells = np.stack([m.vertices for m in tetrahedra(original)])
    volumes = abs(np.linalg.det(cells[:, :3] - cells[:, 3:])) / 6
    assert volumes.min() > 0 and volumes.sum() == pytest.approx(0.006)
    assert np.array_equal(
        np.unique(cells[:, :3].reshape(-1, 3), axis=0), np.unique(original.vertices, axis=0)
    )


def test_ordered_relations_check_identity_dwell_and_late_loss():
    places = {"a": -0.18, "b": 0, "c": 0.18}
    lids = tuple("lid_" + key for key in places)
    objects = (*places, *lids)
    filters = (*objects, "table", "arm/finger")
    names = tuple(places)
    phase_states = ((), ("a",), ("a", "b"), names, ("a", "c"), ("a",), ())
    task = TaskSpec(
        name="ordered-relations",
        kind="sequence",
        predicate_version="ordered-relations-1",
        objects=objects,
        timeout_s=30,
        stable_s=0.125,
        sequence={
            "instruction": "Cover in row order and reveal the middle one first.",
            "relations": {
                key: {"kind": "cover", "subject": key, "targets": lids, "opening_axis": "Z"}
                for key in places
            },
            "phases": [
                {
                    "name": str(i),
                    "present": state,
                    "absent": tuple(k for k in names if k not in state),
                }
                for i, state in enumerate(phase_states)
            ],
        },
    )
    cube = SimpleNamespace(shape="box", dimensions_m=(0.02,) * 3, collision_dimensions_m=None)
    lid = SimpleNamespace(
        shape="bucket",
        dimensions_m=(0.09, 0.09, 0.08),
        parameters={"wall_m": 0.003, "bottom_radius_m": 0.035},
        collision_cooking=None,
    )
    seq = RelationSequence(task, {k: cube if k in places else lid for k in objects})
    zero = np.zeros(3)
    load = np.zeros((len(objects), len(filters), 5))

    def replay(states, ticks=3):
        seq.reset()
        time = 0.0
        for state in states:
            bodies = {}
            for key, x in places.items():
                bodies[key] = BodyState(np.array([x, 0, 0.01]), [0, 0, 0, 1], zero, zero)
                bodies["lid_" + key] = BodyState(
                    np.array([x, 0 if key in state else 0.15, 0.04]), [1, 0, 0, 0], zero, zero
                )
            for _ in range(ticks):
                outcome, detail = seq.step(time, bodies, True, True, (objects, filters, load))
                time += 0.0625
        return outcome, detail

    success, detail = replay(phase_states)
    assert success["success"] and len(detail["completed"]) == len(phase_states)
    for states in (
        ((), (), ()),
        (*phase_states[:1], ("b",), *phase_states[1:]),
        (*phase_states[:3], *phase_states[4:]),
        (*phase_states[:3], (), *phase_states[3:]),
        (*phase_states, ("a",)),
    ):
        assert not replay(states)[0]["success"]
    assert not replay(phase_states, ticks=1)[0]["success"]


def test_stack_then_cover_requires_native_load_and_survives_covering():
    levels = ("bottom", "middle", "top")
    objects = (*levels, "shell")
    filters = (*objects, "bench", "hand/pad")
    relations = {
        upper: {"kind": "support", "subject": upper, "targets": [lower]}
        for upper, lower in zip(levels, ("bench", *levels[:-1]), strict=True)
    }
    relations.update(
        {
            "enclosed_" + name: {
                "kind": "cover",
                "subject": name,
                "targets": ["shell"],
                "opening_axis": "Z",
            }
            for name in levels
        }
    )
    enclosed = tuple("enclosed_" + name for name in levels)
    task = TaskSpec(
        name="support-then-enclose",
        kind="sequence",
        predicate_version="ordered-relations-1",
        objects=objects,
        timeout_s=30,
        stable_s=0.125,
        sequence={
            "instruction": "Build a pile and cover it.",
            "relations": relations,
            "phases": [
                {"name": "reset", "present": ["bottom"], "absent": ["middle", "top", *enclosed]},
                {"name": "stack", "present": levels, "absent": enclosed},
                {"name": "cover", "present": (*levels, *enclosed)},
            ],
        },
    )
    cube = SimpleNamespace(shape="box", dimensions_m=(0.02,) * 3, collision_dimensions_m=None)
    lid = SimpleNamespace(
        shape="bucket",
        dimensions_m=(0.09, 0.09, 0.08),
        parameters={"wall_m": 0.003, "bottom_radius_m": 0.035},
        collision_cooking=None,
    )
    seq = RelationSequence(task, {**dict.fromkeys(levels, cube), "shell": lid})
    zero = np.zeros(3)

    def play(conditions):
        seq.reset()
        for i, (stacked, covered, carries) in enumerate(conditions):
            bodies = {
                key: BodyState(
                    np.array([0 if stacked else 0.1 * j, 0, 0.01 + (0.02 * j if stacked else 0)]),
                    [0, 0, 0, 1],
                    zero,
                    zero,
                )
                for j, key in enumerate(levels)
            }
            bodies["shell"] = BodyState(
                np.array([0, 0 if covered else 0.12, 0.04]), [1, 0, 0, 0], zero, zero
            )
            load = np.zeros((len(objects), len(filters), 5))
            load[0, filters.index("bench"), [2, 4]] = 1
            if carries:
                load[1, 0, [2, 4]] = load[2, 1, [2, 4]] = 1
            for j in range(3):
                outcome, _ = seq.step(
                    (3 * i + j) * 0.0625, bodies, True, True, (objects, filters, load)
                )
        return outcome["success"]

    reset, stack, cover = (False, False, False), (True, False, True), (True, True, True)
    assert play((reset, stack, cover))
    assert not play((reset, (True, False, False), cover))
    assert not play((reset, cover))
    assert not play((reset, stack, (False, False, False), cover))


def test_distinct_threads_need_both_faces_and_sustained_rack_load():
    names = ["a", "b", "rack"]
    pegs = [((x, -0.02, 0.2), (x, 0.02, 0.2)) for x in (0.0, 0.1)]
    aperture = dict(
        xz_m=[[-0.01, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.01, 0.01]], half_width_m=0.005
    )
    spec = TaskSpec(
        name="loops",
        kind="hang",
        objects=names[:2],
        container="rack",
        timeout_s=2,
        predicate_version="threaded-loops-1",
        hanging=dict(
            support="base", support_z_m=0, pegs_m=pegs, apertures=dict(a=aperture, b=aperture)
        ),
    )
    limits = openings(spec)
    forces = np.zeros((3, 5, 5))
    forces[:2, 2, [2, 4]] = 1
    forces[2, 3, [2, 4]] = 1

    def ok(a=(0.0, 0.0, 0.2)):
        states = {
            k: SimpleNamespace(position=np.array(p), quaternion_xyzw=[0, 0, 0, 1])
            for k, p in zip(names, [a, (0.1, 0, 0.2), (0, 0, 0)], strict=True)
        }
        points = {k: np.zeros((1, 3)) for k in states}
        hits = names, [*names, "base", "arm/pad"], forces
        return hanging_status(spec, limits, states, points, hits)["complete"]

    assert ok()
    for offset in ((0, 0.018, 0.2), (0.1, 0, 0.2), (0.05, 0, 0.2)):
        assert not ok(offset)
    forces[1, 4, [2, 4]] = 1
    assert not ok()
    forces[1] = 0
    assert not ok()


def test_tapered_loop_requires_a_clear_path_in_both_directions(monkeypatch):
    from scipy.spatial import ConvexHull

    from demo2eval.domain.contracts import LoopAperture

    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.01
    loop = LoopAperture(xz_m=square, half_width_m=0.004, positive_xz_m=square + [0.006, 0])
    task = SimpleNamespace(hanging=SimpleNamespace(apertures={"cup": loop}))
    peg = np.array([[[0.0, -0.01, 0], [0.0, 0.01, 0]]])
    with pytest.raises(ValueError, match="collision"):
        openings(task)
    mesh = box([0.002] * 3)
    monkeypatch.setattr(
        "demo2eval.simulation.hanging.collision_planes",
        lambda center: [ConvexHull(mesh.vertices + center).equations],
    )
    free = openings(task, {"cup": [0.02, 0, 0]})["cup"]
    blocked = openings(task, {"cup": [0, 0, 0]})["cup"]
    for path in (peg, peg[:, ::-1]):
        assert threaded(path, free) == [0]
        assert not threaded(path - [0.006, 0, 0], free)
        assert not threaded(path, blocked)
        assert threaded(path + [0.003, 0, 0], blocked) == [0]


def test_frozen_pose_cannot_substitute_for_velocity_or_complete_clock():
    from demo2eval.domain.contracts import PhysxSolverSpec
    from demo2eval.simulation.components import _motion_window

    assert not PhysxSolverSpec().stabilization
    task = TaskSpec(kind="stack", name="stack", objects=("a", "b"), timeout_s=1)
    scene = SimpleNamespace(
        task=task, solver=PhysxSolverSpec(stabilization=True), physics_dt_s=0.002
    )
    pose = {name: np.zeros((251, 7)) for name in task.objects}
    data = dict(
        time_s=np.arange(251) * 0.002,
        object_names=task.objects,
        objects_velocity=np.zeros((251, 2, 6)),
    )
    assert _motion_window(scene, data, pose)["passed"]
    data["objects_velocity"][:, 1, 5] = 0.18
    result = _motion_window(scene, data, pose)
    assert not result["passed"] and result["unchanged_pose_above_limit"] == ["b"]
    pose["b"][0, 2] = 0.002
    assert not _motion_window(scene, data, pose)["unchanged_pose_above_limit"]
    data["objects_velocity"][:] = 0
    data["time_s"][123] += 0.001
    assert not _motion_window(scene, data, pose)["passed"]


def test_contact_archive_keeps_exact_row_bytes_and_empty_shapes(tmp_path):
    from contextlib import ExitStack

    from demo2eval.refinement.tools.contact_fit import read_window_impulses
    from demo2eval.simulation.replay import ContactArchive

    normal = np.arange(27, dtype=np.float32).reshape(3, 9)
    normal[:, :2] = [(0, 0), (0, 1), (1, 1)]
    friction = np.empty((0, 8), np.float32)
    target = tmp_path / "contacts.npz"
    with ExitStack() as stack:
        out = ContactArchive(stack, tmp_path)
        for stamp in (0.002, 0.004):
            out.append(stamp, {"normal": normal, "friction": friction})
        out.save(target, ("part", "other"), ("support", "arm/link"))
    expected = np.concatenate(
        [np.column_stack((np.full(len(normal), stamp), normal)) for stamp in (0.002, 0.004)]
    )
    with np.load(target, allow_pickle=False) as capture:
        assert capture["normal_impulses"].tobytes() == expected.tobytes()
        assert capture["normal_impulses"].dtype == expected.dtype
        assert capture["friction_impulses"].shape == (0, 9)
        assert capture["subjects"].tolist() == ["part", "other"]
        assert capture["filters"].tolist() == ["support", "arm/link"]
    window = read_window_impulses(
        target, {}, dict(subject="part", start_s=0.003, end_s=0.004, partners=["arm_link"])
    )
    assert window["normal_impulses"].tobytes() == expected[4:5].tobytes()
    assert window["friction_impulses"].shape == (0, 9)
