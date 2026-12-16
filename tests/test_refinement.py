"""Portable invariants for a live replay loop. Native validation uses retained real sources."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from demo2eval.domain.contracts import SceneSpec, write_contract
from demo2eval.refinement import loop, selection, session
from demo2eval.refinement.agent import Proposal
from demo2eval.refinement.candidate import apply_edits, check_mass_properties, scene_keys
from demo2eval.refinement.config import Agents, Case, EarlyStop
from demo2eval.refinement.evaluation import _physical, measure
from demo2eval.runtime.jobs import JobSpec
from demo2eval.runtime.layout import atomic_json
from examples.offline import example_scene


def proposal(path, value):
    return Proposal(
        parent=1,
        change="Change the scene",
        evidence="Use the preceding result",
        edits=[
            {"path": path, "value_json": value},
        ],
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("/task/stable_s", "0.001"),
        ("/assets/block/dynamic", "false"),
        ("/assets/block/dimensions_m", "[0.03, 0.03, 0.03]"),
        ("/instances/lower/motion", "null"),
    ],
)
def test_predicate_geometry_controls_and_roles_stay_fixed(path, value):
    with pytest.raises(ValueError, match="protected"):
        apply_edits(example_scene(), proposal(path, value), set())


@pytest.mark.parametrize("field", ["angular_damping", "linear_damping"])
def test_passive_damping_is_a_physical_change_without_altering_old_manifests(field):
    parent = example_scene()
    key = f"/assets/block/physics/{field}"
    assert field not in parent.model_dump_json()
    changed = apply_edits(parent, proposal(key, "1.5"), set())
    assert changed.task == parent.task
    assert scene_keys(changed)["dynamics_sha256"] != scene_keys(parent)["dynamics_sha256"]
    with pytest.raises(ValueError):
        apply_edits(parent, proposal(key, "-0.1"), set())


def test_instance_physics_edits_isolate_an_exact_shared_body():

    parent = example_scene()
    assert sum(i.asset == "block" for i in parent.instances) > 1
    planned = proposal("/assets/lower/physics/contact_offset_m", "0.0004")
    with pytest.raises(ValueError, match="protected or unknown"):
        apply_edits(parent, planned, set())
    direct = proposal("/instances/lower/physics/contact_offset_m", "0.0004")
    candidate = apply_edits(parent, direct, set())
    before = {i.name: i for i in parent.instances}
    after = {i.name: i for i in candidate.instances}
    assert after["lower"].pose == before["lower"].pose
    assert [name for name in after if after[name] != before[name]] == ["lower"]
    asset = next(a for a in candidate.assets if a.name == after["lower"].asset)
    assert asset.class_label == "block" and asset.physics.contact_offset_m == 0.0004
    assert candidate.assets[0] == parent.assets[0] and candidate.task == parent.task


def test_preflight_checks_explicit_inertia_against_edited_instance_mass():
    data = example_scene().model_dump(mode="json")
    data["assets"][0]["physics"]["inertia_kg_m2"] = [3e-7] * 3
    parent = SceneSpec.model_validate(data)
    edit = proposal("/instances/lower/physics/mass_kg", "0.0005")
    candidate = apply_edits(parent, edit, set())
    with pytest.raises(ValueError, match=r"/instances/lower/physics/inertia_kg_m2.*upper bound"):
        check_mass_properties(parent, candidate)
    coupled = Proposal.model_validate(
        {
            **edit.model_dump(),
            "edits": [
                *edit.model_dump()["edits"],
                {
                    "path": "/instances/lower/physics/inertia_kg_m2",
                    "value_json": "[3e-8,3e-8,3e-8]",
                },
            ],
        }
    )
    check_mass_properties(parent, apply_edits(parent, coupled, set()))


def test_prism_consolidation_preserves_convex_filled_volume():
    from scipy.spatial import ConvexHull

    from demo2eval.reconstruction.geometry import Mesh
    from demo2eval.refinement.tools.fixture_fit import _prism_union

    def prism(xy):
        vertices = np.c_[np.tile(xy, (2, 1)), np.repeat([0.0, 0.01], 3)]
        return Mesh(vertices, ConvexHull(vertices).simplices)

    a = prism([(0, 0), (0.02, 0), (0.02, 0.02)])
    b = prism([(0, 0), (0.02, 0.02), (0, 0.02)])
    hull = _prism_union([a, b])
    assert ConvexHull(hull.vertices).volume == pytest.approx(0.02**2 * 0.01)
    with pytest.raises(ValueError, match="without gaps, overlap or holes"):
        _prism_union([a, a])


def test_solver_defaults_are_explicit_and_historical_scenes_keep_their_solver(tmp_path):
    from demo2eval.domain.contracts import read_contract

    scene = example_scene()
    assert not scene.solver.stabilization
    path = tmp_path / "scene.yaml"
    write_contract(path, scene)
    assert "stabilization: false" in path.read_text()
    assert read_contract(path, SceneSpec) == scene
    assert SceneSpec.from_document(scene.model_dump(exclude={"solver"})).solver.stabilization


def test_a_support_cannot_become_a_render_only_curtain():
    seed = example_scene().model_dump(mode="json")
    seed["assets"].append(
        {
            "name": "support",
            "shape": "box",
            "dimensions_m": [1, 1, 0.02],
            "color_rgb": [0.4, 0.4, 0.4],
            "dynamic": False,
            "provenance": {"kind": "estimated", "source": "portable fixture"},
        }
    )
    with pytest.raises(ValueError, match="collision participation"):
        apply_edits(
            SceneSpec.model_validate(seed),
            proposal("/assets/support/shape", '"curtain"'),
            set(),
        )


def test_native_success_requires_attested_physics(tmp_path, monkeypatch):
    import yaml

    from demo2eval.refinement import verify
    from demo2eval.runtime.provenance import digest

    scene = example_scene()
    folder = tmp_path / "rounds/001"
    folder.mkdir(parents=True)
    scene_path = folder / "scene.yaml"
    write_contract(scene_path, scene)
    report = dict(
        task_outcome={"success": True, "reason": "success"},
        legal_control=True,
        pose_injections_after_reset=0,
        scene_sha256=digest(scene_path),
    )
    task, physical = _physical(report, scene)
    assert task["status"] == "unverified"
    assert task["native_outcome"]["success"] is True
    assert physical["metrics"]["joint_rmse_max_rad"] is None
    assert physical["checks"]["collision_verified"] is None
    replay = folder / "replay.yaml"
    replay.write_text(yaml.safe_dump(report))
    trace = folder / "replay.npz"
    np.savez(trace, time_s=[0, 1])
    receipt = dict(
        inputs={str(scene_path): digest(scene_path)},
        outputs={str(p): digest(p) for p in (replay, trace)},
    )
    atomic_json(
        tmp_path / "run.json",
        {
            "rounds": [
                {
                    "job": "recorded",
                    "task": {"status": "success"},
                    "review": {"assessment": "False historical success"},
                }
            ]
        },
    )
    monkeypatch.setattr(
        verify,
        "_native_jobs",
        lambda *a, **kw: {"recorded": (1, "prior", "completed", json.dumps(receipt))},
    )
    obs = verify.recorded_candidates({"ledger": str(replay)})["recorded"]
    assert obs["task"] == "unverified" and "finding" not in obs
    replay.write_text("different facts")
    assert "observation" not in verify.recorded_candidates({"ledger": str(replay)})["recorded"]


def test_short_clamped_replay_is_evidence_without_blocking_full_capture(tmp_path, monkeypatch):
    import yaml

    from demo2eval.refinement import verify
    from demo2eval.refinement.candidate import repeated_scene
    from demo2eval.runtime.provenance import digest

    scene = example_scene()
    scene_path = tmp_path / "scene.yaml"
    replay = tmp_path / "replay.yaml"
    trace = tmp_path / "replay.npz"
    write_contract(scene_path, scene)
    np.savez(trace, time_s=[0, 1])
    rules = {"right": {"close_at": 0.36}}

    def native_jobs(*args, **kwargs):
        receipt = {
            "inputs": {str(scene_path): digest(scene_path)},
            "outputs": {str(p): digest(p) for p in (replay, trace)},
        }
        return {"recorded": (1, "prior", "completed", json.dumps(receipt))}

    monkeypatch.setattr(verify, "_native_jobs", native_jobs)
    report = {
        "diagnostic_until_s": 15.4,
        "scene_sha256": digest(scene_path),
        "target_sources": {"discrete_gripper": rules},
    }
    replay.write_text(yaml.safe_dump(report))
    manifest = {"ledger": str(replay)}
    assert not verify.recorded_candidates(manifest)
    report["target_sources"] = {}
    replay.write_text(yaml.safe_dump(report))
    prior = verify.recorded_candidates(manifest).values()
    keys = scene_keys(scene)
    assert repeated_scene(keys, prior) is None
    assert repeated_scene(keys, prior, diagnostic_until_s=15.4)["recording_start"] == 1
    replay.write_text(yaml.safe_dump({**report, "diagnostic_until_s": None}))
    assert repeated_scene(keys, verify.recorded_candidates(manifest).values())


def test_background_preparation_carries_depth_diagnostics_into_replay(tmp_path, monkeypatch):

    from PIL import Image

    from demo2eval.refinement import background
    from demo2eval.refinement.tools import Action, Toolbox
    from demo2eval.refinement.tools.worker import execute
    from demo2eval.rendering.gaussian.field import GaussianCloud

    scene = example_scene()
    field = tmp_path / "room.npz"
    GaussianCloud(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[0.1, 0.1, 0.1]]),
        np.array([0.9]),
        np.array([[0.4, 0.4, 0.4]]),
        world_frame=scene.world_frame,
    ).save(field)
    packet = tmp_path / "packet.json"
    view = {
        "pose": {},
        "rgb": "rgb.png",
        "source_observation": "frame 0",
        "intrinsics": [3, 3, 1, 1],
        "size": [2, 2],
    }
    Image.new("RGB", (2, 2)).save(tmp_path / "rgb.png")
    np.save(tmp_path / "depth.npy", np.ones((2, 2)))
    audits = [dict(view, key="depth", depth_npy="depth.npy"), dict(view, key="rgb")]
    atomic_json(
        packet,
        dict(
            episode=scene.case,
            world_frame=scene.world_frame,
            background_classes=["room"],
            max_median_relative_error=0.20,
            audit_views=audits,
        ),
    )
    profile = tmp_path / "raster-config.json"
    atomic_json(
        profile,
        dict(
            upstream_commit="fixture",
            executable=sys.executable,
            source=str(profile),
            toolkit=str(tmp_path),
            libraries=[],
            cache=str(tmp_path),
        ),
    )
    sensor = Mock()
    sensor.render.return_value = dict(
        rgb=np.zeros((2, 2, 3)), alpha=np.ones((2, 2)), depth_z_m=np.full((2, 2), 2.0)
    )
    monkeypatch.setattr(background, "RasterSensor", lambda _: sensor)
    monkeypatch.setattr(background, "generate", lambda *_: (field, ("room",), {}))
    candidate, result = background.prepare_flashworld(
        scene, packet, profile, profile, tmp_path, None
    )
    audit = Path(result["metric_audit"])
    data = json.loads(audit.read_text())
    assert [view["median_relative_error"] for view in data["views"]] == [1.0, None]
    assert "passed" not in data
    audit.write_text(json.dumps(dict(data, passed=False)))
    tool = Action(
        id="room",
        operation="background-artifact",
        target="room",
        reference=Path(result["artifact"]),
        registration=audit,
    )
    restored, _ = execute(None, scene, tool, Toolbox(actions=(tool,)), tmp_path)
    assert restored == candidate
    audit.write_text(json.dumps(dict(data, episode="wrong-episode")))
    with pytest.raises(ValueError, match="does not describe this background"):
        execute(None, scene, tool, Toolbox(actions=(tool,)), tmp_path)


def test_source_start_pins_the_scene_and_raw_inputs(tmp_path):
    from demo2eval.refinement.config import SourceStart

    proof = tmp_path / "source-start.yaml"
    original = tmp_path / "capture.npz"
    original.write_bytes(b"recording bytes")
    scene = example_scene()
    case = case_at(tmp_path, source_start=proof)
    write_contract(case.scene, scene)
    write_contract(
        proof,
        SourceStart(
            episode=scene.case,
            scene_sha256=loop.digest(case.scene),
            inputs={original: loop.digest(original)},
        ),
    )
    bundle = SimpleNamespace(input_files=(original,))
    assert session._source_start(case, scene, bundle) == (proof, original)
    original.write_bytes(b"changed capture")
    with pytest.raises(ValueError, match="direct source-start input"):
        session._source_start(case, scene, bundle)


def test_reject_new_wrist_housing_occlusion_before_replay(tmp_path):

    from demo2eval.domain.contracts import Claim, Pose, SensorSpec
    from demo2eval.reconstruction.geometry import Mesh, write_stl
    from demo2eval.refinement.optics import check_camera_clearance

    write_stl(
        tmp_path / "housing.stl",
        Mesh(np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0]]), np.array([[0, 1, 2]])),
    )
    (tmp_path / "robot.urdf").write_text(
        '<robot><link name="gripper"><visual><geometry><mesh filename="housing.stl"/>'
        "</geometry></visual></link></robot>"
    )
    camera = SensorSpec(
        name="wrist",
        kind="rgb",
        resolution=(100, 100),
        intrinsics=(100, 100, 50, 50),
        motion="mounted",
        mount="right/gripper",
        clipping_range_m=(0.01, 10),
        pose=Pose(position_m=(0, 0, -0.003)),
        provenance=Claim(kind="derived", source="portable fixture"),
    )
    parent = example_scene().model_copy(update={"sensors": (camera,)})
    check_camera_clearance(parent, parent, tmp_path / "robot.usd")
    moved = camera.model_copy(update={"pose": Pose(position_m=(0, 0, -0.02))})
    candidate = parent.model_copy(update={"sensors": (moved,)})
    with pytest.raises(ValueError, match="wrist optical preflight.*100%"):
        check_camera_clearance(parent, candidate, tmp_path / "robot.usd")


def case_at(directory: Path, **changes):
    source = directory / "seed.yaml"
    if not source.is_file():
        write_contract(source, example_scene())
    return Case(
        scene=source,
        recording=directory / "recording",
        robot_asset=directory / "robot.usd",
        isaac_python=Path(sys.executable),
        robodojo=directory,
        budget=directory / "budget.yaml",
        replay_source="wire",
        agents=Agents(executable=Path(sys.executable)),
        **changes,
    )


def result(task, visual):
    return {
        "task": {"status": task, "reason": task},
        "visual": {
            "status": "measured" if visual is not None else "unavailable",
            "metrics": {"ssim_mean": visual},
        },
        "physics": {"metrics": {"joint_rmse_max_rad": 0.04, "penetration_max_m": 0.0001}},
    }


def test_reviewed_physical_parent_survives_promotion_of_current_round():
    older, failed, retained, latest = (
        {"number": n, "native_state": status}
        for n, status in enumerate(("completed", "failed", "completed", "completed"), start=1)
    )
    latest.update(
        review={"experiment": {"parent": 1}},
    )
    state = {"rounds": [older, failed, retained, latest], "best_diagnostic_round": 3}
    options = selection.candidate_parents(SimpleNamespace(stop_on_success=True), state, latest, ())
    assert options == {1: older, 3: retained, 4: latest}


def test_promotion_and_diminishing_returns_require_known_scores(tmp_path):
    case = case_at(tmp_path, early_stop=EarlyStop(patience=2))
    seed = {**result("success", 0.8), "number": 1, "new_best": True}
    missing = result("success", None)
    failing = result("failure", 0.99)
    assert not selection.improves(missing, seed, case)
    assert not selection.improves(failing, seed, case)
    assert selection.compare(missing, seed)["delta"]["ssim_mean"] is None
    opinion = {"status": "completed", "preference": "candidate"}
    lower = {**result("success", 0.76), "review": opinion}
    assert selection._selection(lower, seed) == "insufficient_evidence"
    assert (
        selection._selection({**lower, "paired_round": 1}, seed) == "reviewer_preferred_candidate"
    )
    assert (
        selection._selection({**failing, "review": opinion, "paired_round": 1}, seed)
        == "native_checks"
    )

    tail = [
        {
            **result("success", 0.798),
            "number": n,
            "new_best": False,
            "paired_round": 1,
            "comparisons": [{"camera": "top"}],
            "review": {
                "status": "completed",
                "preference": "incumbent",
                "remaining_gain": "marginal" if n == 3 else "meaningful",
            },
        }
        for n in (2, 3)
    ]
    state = {"rounds": [seed, *tail], "best_round": 1}
    assert selection.stopping(state, case)["reason"] == "diminishing_returns"
    tail[-1]["comparisons"] = []
    assert selection.stopping(state, case) is None
    tail[-1]["comparisons"] = [{"camera": "top"}]
    tail[-1]["visual"]["metrics"]["ssim_mean"] = None
    assert selection.stopping(state, case) is None


def test_current_tool_trial_is_unavailable_to_the_reviewer(tmp_path):
    profile = tmp_path / "tools.yaml"
    profile.write_text(
        "actions:\n"
        "- {id: wood, operation: imagegen-surface, target: table}\n"
        "- {id: shell, operation: fitted-visual, target: bottle}\n"
    )
    case = case_at(tmp_path, tool_profile=profile)
    current = {"tool_attempts": [{"id": "wood", "status": "completed"}], "artifacts": {}}
    state = {"rounds": [], "pending": current}

    def available(row=None):
        return [item["id"] for item in selection._untried_tools(case, state, row)[1]]

    assert available(current) == ["shell"]
    current["artifacts"]["replay.npz"] = "trace"
    assert available(current) == ["shell", "control-audit"]
    # A resume can still recover a prepared candidate before the replay starts.
    assert available() == ["wood", "shell", "control-audit"]


def test_fixed_parent_tool_counts_an_older_completed_trial(tmp_path):
    a, b = "a" * 64, "b" * 64
    profile = tmp_path / "tools.yaml"
    profile.write_text(
        "actions:\n"
        f"- {{id: tried, operation: scene-edits, target: item, parent_sha256: {a}}}\n"
        f"- {{id: unused, operation: scene-edits, target: item, parent_sha256: {b}}}\n"
    )
    old = {"scene_sha256": a, "fingerprint": a, "number": 1}
    current = {
        "scene_sha256": b,
        "fingerprint": b,
        "number": 2,
        "tool_attempts": [{"id": "tried", "input": a, "status": "completed"}],
    }
    _, choices = selection._untried_tools(
        case_at(tmp_path, tool_profile=profile),
        {"rounds": [old, current], "best_diagnostic_round": 2},
    )
    assert [(row["id"], row.get("bound_parent_round")) for row in choices] == [("unused", 2)]


def test_axial_fit_keeps_other_instances_and_the_judged_surface(tmp_path):
    from demo2eval.reconstruction.geometry import geometry
    from demo2eval.refinement.tools import Action
    from demo2eval.refinement.tools.foreground import fit_axial_collider

    scene = example_scene()
    path = tmp_path / "measured-profile.json"
    atomic_json(
        path,
        {
            "episode": scene.case,
            "source_sha256": "a" * 64,
            "basis": "Independent sections",
            "stations_m_diameter_m": [
                [-0.002, [0.019, 0.021, 0.023]],
                [0.002, [0.019, 0.021, 0.023]],
            ],
        },
    )
    action = Action(id="profile", operation="fit-axial-collider", target="upper", reference=path)
    repaired, _ = fit_axial_collider(scene, action, tmp_path)
    assert repaired.task == scene.task and repaired.instances[0] == scene.instances[0]
    assert repaired.instances[1].pose == scene.instances[1].pose
    assert repaired.assets[0] == scene.assets[0]
    visual, parts = geometry(repaired.assets[1])
    original, _ = geometry(scene.assets[0])
    assert np.unique(visual.vertices.round(7), axis=0) == pytest.approx(
        np.unique(original.vertices.round(7), axis=0)
    )
    bounds = np.concatenate([part.vertices for part in parts])
    assert np.ptp(bounds, axis=0) == pytest.approx([0.021, 0.021, 0.02])


def test_support_fit_needs_a_displaced_check_view(tmp_path):

    from demo2eval.reconstruction.calibration import look_at, project
    from demo2eval.refinement.tools.station import Corner, SupportEvidence, fit_support

    data = example_scene().model_dump(mode="json")
    source = {"kind": "estimated", "source": "bounded fixture"}
    data["assets"].append(
        {
            "name": "worktop",
            "shape": "box",
            "dimensions_m": [0.7, 0.55, 0.04],
            "color_rgb": [0.4, 0.3, 0.2],
            "dynamic": False,
            "provenance": source,
        }
    )
    data["instances"].append(
        {"name": "worktop", "asset": "worktop", "pose": {"position_m": [0, 0, -0.02]}}
    )
    views = {
        name: look_at(position, (0, 0, 0))
        for name, position in {
            "top": (0, 0, 1.5),
            "left": (-0.7, 0, 1),
            "right": (0.8, 0, 1),
        }.items()
    }
    k = (500, 500, 320, 240)
    data["sensors"] = [
        {
            "name": name,
            "kind": "rgb",
            "motion": "fixed",
            "resolution": [640, 480],
            "intrinsics": k,
            "pose": pose.model_dump(mode="json"),
            "provenance": source,
        }
        for name, pose in views.items()
    ]
    scene = SceneSpec.model_validate(data)
    trace = tmp_path / "replay.npz"
    slot = {f"capture_{name}_indices": [0] for name in views}
    capture = {
        f"capture_pose_{name}_m_xyzw": [[*pose.position_m, *pose.quaternion_xyzw]]
        for name, pose in views.items()
    }
    np.savez(
        trace,
        capture_pose_frame=scene.world_frame,
        capture_pose_axes="opencv_right_down_forward",
        **slot,
        **capture,
    )
    corners = {}
    for name, pose in views.items():
        corners[name] = [
            Corner(
                camera=name,
                frame=0,
                signs=(x, y),
                pixel_xy=project(np.array([[0.03 + 0.4 * x, 0.25 * y, 0]]), pose, k)[0][0],
            )
            for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    evidence = SupportEvidence(
        episode=scene.case,
        world_frame=scene.world_frame,
        instance="worktop",
        scale_basis="fixed calibrated fixture",
        fit=tuple(corners["top"] + corners["left"]),
        check=tuple(corners["right"]),
        tolerance_px=1,
    )
    path = tmp_path / "edges.yaml"
    write_contract(path, evidence)
    asset, body = scene.assets[-1], scene.instances[-1]
    fitted, report = fit_support(scene, asset, body, path, trace)
    assert fitted.assets[-1].dimensions_m == pytest.approx((0.8, 0.5, 0.04))
    assert fitted.instances[-1].pose.position_m == pytest.approx((0.03, 0, -0.02))
    assert max(row["after_px"] for row in report["held_view_checks"]) < 1e-6
    write_contract(path, evidence.model_copy(update={"check": tuple(corners["top"])}))
    with pytest.raises(ValueError, match="displaced check viewpoint"):
        fit_support(scene, asset, body, path, trace)


def color_variant(scene, rgb, **changes):
    replacement = scene.assets[0].model_copy(update={"color_rgb": rgb, **changes})
    return scene.model_copy(update={"assets": (replacement, *scene.assets[1:])})


def measured(root, n, scene, **extra):
    path = root / f"rounds/{n:03}/scene.yaml"
    write_contract(path, scene)
    return dict(
        result("success", 0.8),
        number=n,
        directory=str(path.parent.relative_to(root)),
        scene_sha256=loop.digest(path),
        change="trial",
        parent=1 if n > 1 else None,
        **extra,
    )


def study(rows):
    return dict(
        rounds=rows, best_round=1, issues=[], task="stack", plan={"early_stop": None}, pending={}
    )


def test_scene_edit_tool_is_offered_only_on_parents_it_would_change(tmp_path):
    original = example_scene()
    changed = color_variant(original, (0.1, 0.2, 0.3))
    rows = [
        measured(tmp_path, n, scene, native_state="completed")
        for n, scene in enumerate((original, changed), 1)
    ]
    source = tmp_path / "edit.json"
    edits = proposal("/assets/block/color_rgb", "[0.1,0.2,0.3]").model_dump(mode="json")
    atomic_json(source, {**edits, "episode": original.case})
    choices = [
        dict(id="available", operation="scene-edits", reference=str(source)),
        dict(id="no-op", operation="scene-edits", reference=str(source), bound_parent_round=2),
    ]
    state = {**study(rows), "episode": original.case}
    available = selection._scene_edit_choices(case_at(tmp_path), state, rows[1], choices, tmp_path)
    assert list(available) == [{**choices[0], "allowed_parent_rounds": [1]}]


def test_settling_focus_uses_the_moving_body_and_fixed_camera(tmp_path, monkeypatch):
    from demo2eval.refinement import closeups

    time = np.arange(21) / 10
    np.savez(
        tmp_path / "replay.npz",
        time_s=time,
        capture_top_s=time,
        capture_top_indices=np.arange(len(time)),
    )
    row = {
        "task": {"status": "failure"},
        "artifacts": {},
        "physics": {
            "predicate": {"seated": {"moving": True, "still": True}},
            "trace_summary": {"terminal_motion": {"moving": [0.1, 1.0]}},
        },
    }
    events = [
        dict(subject="moving", arm="arm", start_s=0.2, end_s=0.8, supported=False),
        dict(subject="still", arm="arm", start_s=1.0, end_s=1.5, supported=False),
    ]
    monkeypatch.setattr(
        closeups,
        "capture_closeup",
        lambda bundle, request, *args: {
            "sha256": "test",
            "pairs": [{"source_frame": request.source_frame}],
        },
    )
    views = closeups.focus_frames(
        None, tmp_path, row, ("top", "wrist"), events, mounts={"wrist": "arm/base"}, settling_s=0.4
    )
    assert row["physics"]["focus"]["subject"] == "moving"
    assert [(v["camera"], v["pairs"][0]["source_frame"]) for v in views] == [
        ("top", 8),
        ("top", 12),
        ("top", 20),
    ]


def test_budget_counts_started_failed_replay_and_resume_does_not_relaunch(tmp_path, monkeypatch):
    case = case_at(tmp_path, max_rounds=3, early_stop=None)
    case.budget.write_text("gpu_hours: 1\n")
    seed = example_scene().model_dump(mode="json")
    seed["sensors"] = [
        {
            "name": "top",
            "kind": "rgb",
            "resolution": [10, 10],
            "provenance": {"kind": "estimated", "source": "portable fixture"},
        }
    ]
    write_contract(case.scene, SceneSpec.model_validate(seed))
    bundle = SimpleNamespace(
        episode=seed["case"],
        input_files=(),
        streams=(SimpleNamespace(name="top", kind="rgb", resource=case.recording, samples=4),),
    )
    monkeypatch.setattr(loop, "read_episode", lambda *a, **k: bundle)
    monkeypatch.setattr(loop, "_check_recorded_controls", lambda *a: None)
    monkeypatch.setattr(session, "scene_inputs", lambda *a: ())
    monkeypatch.setattr(loop, "snapshot", lambda *a: None)
    seen = []
    first_measurement = True

    def replay(case, scene, directory, backend, bundle, runner, parent, source):
        seen.append(directory.name)
        n = int(directory.name)
        return runner.run(
            JobSpec(
                capability=loop.JOB,
                version="fixture",
                parent=parent,
                argv=(sys.executable, "-c", f"raise SystemExit({int(n == 2)})"),
                timeout_s=10,
            )
        )

    def measurements(case, scene, directory, job, bundle, source):
        nonlocal first_measurement
        if first_measurement:
            first_measurement = False
            raise KeyboardInterrupt
        n = int(directory.name)
        if job["state"] == "failed":
            return measure(case, scene, directory, job, bundle, source)
        return result("success", 0.83 - n * 0.01)

    def review(case, root, row, state, bundle):
        if row["number"] == 3:
            row["paired_round"] = 1
        n = row["number"] + 1
        edit = proposal("/assets/block/color_rgb", f"[0.{n},0.3,0.15]")
        return {
            "status": "completed",
            "preference": "candidate",
            "remaining_gain": "meaningful",
            "assessment": "surface mismatch",
            "experiment": dict(
                parent=1,
                edits=edit.model_dump(mode="json")["edits"],
                change=edit.change,
                prediction="reduce color residual",
                veto="geometry changed",
            ),
        }

    monkeypatch.setattr(loop, "launch_replay", replay)
    monkeypatch.setattr(loop, "measure", measurements)
    monkeypatch.setattr(loop, "_review", review)
    output, workbench = tmp_path / "case", tmp_path / "workbench"
    with pytest.raises(KeyboardInterrupt):
        loop.run(case, output, workbench)
    state = loop.run(case, output, workbench)
    assert state["stop"]["reason"] == "replay_budget"
    assert state["stop"]["replays"] == 3
    assert state["best_round"] == 3
    assert state["score_best_round"] == 1
    assert state["rounds"][2]["selection"] == "reviewer_preferred_candidate"
    failed = state["rounds"][1]
    assert failed["task"]["status"] == "unavailable"
    assert not failed["new_best"]
    assert failed["visual"]["status"] == failed["physics"]["status"] == "unavailable"
    assert failed["review"]["status"] == "completed"
    assert state["rounds"][2]["comparison"]["previous"]["delta"]["ssim_mean"] is None
    assert loop.run(case, output, workbench) == state
    assert seen == ["001", "002", "003"]


def test_resume_can_add_candidate_assets_but_not_change_the_evidence(tmp_path):
    scene = str(tmp_path / "scene.yaml")
    texture = str(tmp_path / "texture.png")
    ledger = tmp_path / "ledger.sqlite"
    frozen = {"sha256": {scene: "seed"}, "config": {"assets": []}, "ledger": str(ledger)}
    config = {"assets": [texture]}
    versions = {scene: "seed", texture: "cloth"}
    session._verify_resume(config, versions, frozen, {}, ledger)
    state = {"admitted_assets": {texture: "cloth"}}
    session._verify_resume(config, versions, frozen, state, ledger)
    with pytest.raises(ValueError, match="admitted candidate asset changed"):
        session._verify_resume(config, {**versions, texture: "other"}, frozen, state, ledger)
    with pytest.raises(ValueError, match="frozen replay/scoring inputs changed"):
        session._verify_resume(config, {**versions, scene: "other"}, frozen, state, ledger)


def test_input_binding_repair_requires_absence_of_native_measurements(tmp_path):
    ledger = tmp_path / "ledger.sqlite"
    old = {"assets": [], "gripper_source": "wire"}
    frozen = {"config": old, "sha256": {}, "ledger": str(ledger)}
    repaired = {**old, "gripper_source": "action"}
    row = {"task": {"status": "unavailable"}, "artifacts": {}}
    state = {"rounds": [row]}
    session._verify_resume(repaired, {}, frozen, state, ledger)
    assert state["binding_repairs"][-1]["after_round"] == 1
    row["artifacts"]["replay.npz"] = "trace"
    with pytest.raises(ValueError, match="run configuration"):
        session._verify_resume(repaired, {}, frozen, {"rounds": [row]}, ledger)


def test_checkpoint_extension_preserves_the_recording_start_limit(tmp_path):
    ledger = tmp_path / "ledger.sqlite"
    old = {"assets": [], "engineering": True, "recording_max_starts": 20, "max_rounds": 3}
    frozen = {"config": old, "sha256": {}, "ledger": str(ledger)}
    state = {"rounds": [{}, {}, {}], "stop": {"reason": "checkpoint"}}
    config = {**old, "max_rounds": 5}
    session._verify_resume(config, {}, frozen, state, ledger)
    assert state["replay_budget_extensions"] == [{"after_round": 3, "from": 3, "to": 5}]
    with pytest.raises(ValueError, match="run configuration"):
        session._verify_resume({**config, "recording_max_starts": 21}, {}, frozen, state, ledger)


def test_reject_prepared_archives_the_draft_without_spending_a_start(tmp_path):
    folder = tmp_path / "rounds/002"
    folder.mkdir(parents=True)
    scene = folder / "scene.yaml"
    scene.write_text("draft")
    stamp = loop.digest(scene)
    runner = loop.Runner(tmp_path / "jobs")
    state = dict(
        id="current",
        recording_starts=3,
        rounds=[{}],
        issues=[],
        pending=dict(
            number=2, directory="rounds/002", scene_sha256=stamp, dynamics_sha256="draft-dynamics"
        ),
    )
    evidence = tmp_path / "preflight.json"
    atomic_json(evidence, {"candidate_sha256": "wrong", "reason": "Source silhouette regressed"})
    with pytest.raises(ValueError, match="exact unlaunched candidate"):
        loop._reject_prepared(tmp_path, runner, state, evidence)
    atomic_json(evidence, {"candidate_sha256": stamp, "reason": "Source silhouette regressed"})
    result = loop._reject_prepared(tmp_path, runner, state, evidence)
    assert result["pending"] is None and result["recording_starts"] == 3
    archived = result["rejected_dynamics"]["draft-dynamics"]
    assert loop.digest(tmp_path / archived["scene"]) == stamp
    assert loop.digest(tmp_path / archived["receipt"]) == loop.digest(evidence)


def test_decision_is_exclusive_and_direct(tmp_path, monkeypatch):
    from demo2eval.refinement import proposal as edits
    from demo2eval.refinement import review
    from demo2eval.refinement.agent import Decision

    edit = proposal("/assets/block/color_rgb", "[0.15,0.22,0.33]")
    experiment = dict(
        parent=1,
        change=edit.change,
        edits=edit.edits,
        prediction="closer color",
        veto="lost contact",
    )
    with pytest.raises(ValueError):
        Decision(kind="observe", experiment=experiment, evidence="ambiguous")
    case = case_at(tmp_path)
    scene = example_scene()
    current = measured(tmp_path, 1, scene, native_state="completed")
    state = dict(rounds=[], plan={}, task="stack", best_round=None, cameras={}, issues=[])
    calls = []

    def agent(config, role, folder, packet, images):
        calls.append(role)
        parent = packet["parent_scene"]
        assert parent["instances"]["lower"]["asset"] == "block"
        assert parent["assets"]["block"]["physics"]["mass_kg"] > 0
        return Decision(kind="propose", evidence="displaced view", experiment=experiment)

    monkeypatch.setattr(review, "run_agent", agent)
    current["review"] = review._decide(
        case, tmp_path, current, state, None, scene, tmp_path / "rounds/001"
    )
    state.update(rounds=[current], best_round=1, pending={"number": 2})
    candidate, _ = edits._propose(case, tmp_path, state, set(), tmp_path / "rounds/002")
    assert candidate == apply_edits(scene, edit, set())
    assert state["pending"]["applied_plan"]["check"] == "closer color"
    assert calls == ["scene_architect"]


def test_compare_only_valid_pairs(tmp_path, monkeypatch):
    from demo2eval.refinement import review
    from demo2eval.refinement.agent import Review

    scene = example_scene()
    case = case_at(tmp_path, max_rounds=2)
    state = dict(
        rounds=[measured(tmp_path, 1, scene)], plan={}, task="stack", best_round=1, cameras={}
    )
    row = measured(tmp_path, 2, scene, paired_round=1)
    row["comparisons"] = [dict(camera="wrist", file="view.jpg", pairs=[dict(source_frame=3)])]
    calls = []

    def agent(config, role, folder, packet, images):
        calls.append(role)
        assert "history" not in packet and "tool_choices" not in packet
        return Review(
            preference="incumbent", evidence="less texture drift", camera="wrist", source_frame=3
        )

    monkeypatch.setattr(review, "run_agent", agent)
    monkeypatch.setattr(review, "_review_images", lambda *a, **kw: (tmp_path / "frame",))

    def decide():
        return review._decide(case, tmp_path, row, state, None, scene, tmp_path)["preference"]

    assert decide() == "incumbent"
    row["comparisons"][0]["pairs"][0]["source_frame"] = 4
    assert decide() == "insufficient_evidence"
    row["task"]["status"] = "failure"
    assert decide() == "insufficient_evidence"
    assert calls == ["reviewer", "reviewer"]


def test_measurement_receipt_identity_and_worker_environment(tmp_path):
    from demo2eval.refinement.tools import Action, prepare_tool
    from demo2eval.runtime.process import isolated_environment

    assert isolated_environment({"PATH": "/bin", "MY_TOKEN": "test", "CLOUD_SECRET": "test"}) == {
        "PATH": "/bin"
    }
    source = tmp_path / "scene.yaml"
    source.write_text("first")
    action = Action(id="read", operation="control-audit", target="task")
    folder = tmp_path / "read"
    calls = []

    def read():
        calls.append(1)
        return {"value": 0}

    for _ in range(2):
        result = prepare_tool(tmp_path / "case", source, action, folder, {}, readback=read)
        assert result["status"] == "measured"
    assert calls == [1]
    with pytest.raises(ValueError, match="different"):
        prepare_tool(
            tmp_path / "case",
            source,
            action.model_copy(update={"target": "other"}),
            folder,
            {},
            readback=read,
        )


def test_isolation_rejects_unsupported_workers_and_never_falls_back(tmp_path, monkeypatch):
    from demo2eval.refinement.tools import OPERATIONS, Action, measurement_inputs, prepare_tool

    for name in OPERATIONS:
        assert measurement_inputs(Action(id="test", operation=name, target="task"), None)
    with pytest.raises(ValueError, match="file-only"):
        Action(id="probe", operation="pad-surface", target="task", isolated=True)
    action = Action(id="edit", operation="scene-edits", target="task", isolated=True)
    monkeypatch.setattr("shutil.which", lambda name: None)
    case = case_at(tmp_path)
    receipt = prepare_tool(tmp_path / "case", case.scene, action, tmp_path / "trial", {})
    assert receipt["status"] == "failed" and "bubblewrap" in receipt["reason"]


def test_run_paths_preserve_recording_and_input_case(tmp_path):
    case = case_at(tmp_path)
    with pytest.raises(ValueError, match="outside the recording"):
        loop.run(case, tmp_path / "run", case.recording / "jobs")
    (tmp_path / "case.yaml").write_text("input")
    with pytest.raises(ValueError, match="separate run"):
        loop.run(case, tmp_path, tmp_path / "jobs")
