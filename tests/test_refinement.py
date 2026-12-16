"""Portable invariants for a live replay loop. Native validation uses retained real sources."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from demo2eval.domain.contracts import SceneSpec, write_contract
from demo2eval.refinement import loop
from demo2eval.refinement.agent import Proposal
from demo2eval.refinement.candidate import apply_edits
from demo2eval.refinement.config import Agents, Case, EarlyStop
from demo2eval.refinement.evaluation import _physical, measure
from demo2eval.runtime.jobs import JobSpec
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


def test_native_success_requires_attested_physics():
    scene = example_scene()
    task, physical = _physical(
        {
            "task_outcome": {"success": True, "reason": "success"},
            "legal_control": True,
            "pose_injections_after_reset": 0,
        },
        scene,
    )
    assert task["status"] == "unverified"
    assert task["native_outcome"]["success"] is True
    assert physical["metrics"]["joint_rmse_max_rad"] is None
    assert physical["checks"]["collision_verified"] is None


def test_background_preparation_carries_depth_diagnostics_into_replay(tmp_path, monkeypatch):
    import json

    import numpy as np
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
    packet.write_text(
        json.dumps(
            {
                "episode": scene.case,
                "world_frame": scene.world_frame,
                "background_classes": ["room"],
                "max_median_relative_error": 0.20,
                "audit_views": [
                    dict(view, key="depth", depth_npy="depth.npy"),
                    dict(view, key="rgb"),
                ],
            }
        )
    )
    profile = tmp_path / "raster-config.json"
    profile.write_text(
        json.dumps(
            {
                "upstream_commit": "fixture",
                "executable": sys.executable,
                "source": str(profile),
                "toolkit": str(tmp_path),
                "libraries": [],
                "cache": str(tmp_path),
            }
        )
    )

    class Sensor:
        def __init__(self, path):
            pass

        def render(self, *_):
            return {
                "rgb": np.zeros((2, 2, 3)),
                "alpha": np.ones((2, 2)),
                "depth_z_m": np.full((2, 2), 2.0),
            }

        def close(self):
            pass

    monkeypatch.setattr(background, "RasterSensor", Sensor)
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
    assert loop._source_start(case, scene, bundle) == (proof, original)
    original.write_bytes(b"changed capture")
    with pytest.raises(ValueError, match="direct source-start input"):
        loop._source_start(case, scene, bundle)


def test_long_explanation_keeps_valid_proposal_and_original_receipt(tmp_path):
    from demo2eval.refinement.agent import _decode_response

    path = tmp_path / "response.json"
    value = proposal("/render/tonemap_operator", "2")
    raw = value.model_copy(update={"plan_deviation": "The source is incomplete. " * 30})
    path.write_text(raw.model_dump_json())
    decoded, trimmed = _decode_response(Proposal, path)
    assert decoded.edits == value.edits
    assert trimmed == ["plan_deviation"] and len(decoded.plan_deviation) <= 600
    assert path.read_text() == raw.model_dump_json()


def test_reject_new_wrist_housing_occlusion_before_replay(tmp_path):
    import numpy as np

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
    return Case(
        scene=directory / "seed.yaml",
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


def test_promotion_and_diminishing_returns_require_known_scores(tmp_path):
    case = case_at(tmp_path, early_stop=EarlyStop(patience=2))
    seed = {**result("success", 0.8), "number": 1, "new_best": True}
    missing = result("success", None)
    failing = result("failure", 0.99)
    assert not loop.improves(missing, seed, case)
    assert not loop.improves(failing, seed, case)
    assert loop.compare(missing, seed)["delta"]["ssim_mean"] is None
    opinion = {"status": "completed", "preference": "candidate"}
    lower = {**result("success", 0.76), "review": opinion}
    assert loop._selection(lower, seed) == "insufficient_evidence"
    assert loop._selection({**lower, "paired_round": 1}, seed) == "reviewer_preferred_candidate"
    assert (
        loop._selection({**failing, "review": opinion, "paired_round": 1}, seed) == "native_checks"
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
    assert loop.stopping(state, case)["reason"] == "diminishing_returns"
    tail[-1]["comparisons"] = []
    assert loop.stopping(state, case) is None
    tail[-1]["comparisons"] = [{"camera": "top"}]
    tail[-1]["visual"]["metrics"]["ssim_mean"] = None
    assert loop.stopping(state, case) is None


def test_current_tool_trial_is_unavailable_to_the_reviewer(tmp_path):
    profile = tmp_path / "tools.yaml"
    profile.write_text(
        "actions:\n"
        "- {id: wood, operation: imagegen-surface, target: table}\n"
        "- {id: shell, operation: blender-form, target: bottle}\n"
    )
    case = case_at(tmp_path, tool_profile=profile)
    current = {"tool_attempts": [{"id": "wood", "status": "completed"}]}
    state = {"rounds": [], "pending": current}
    assert [item["id"] for item in loop._untried_tools(case, state, current)[1]] == ["shell"]
    # A resume can still recover a prepared candidate before the replay starts.
    assert [item["id"] for item in loop._untried_tools(case, state)[1]] == ["wood", "shell"]


def test_support_fit_needs_a_displaced_check_view(tmp_path):
    import numpy as np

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


def test_automatic_owner_retries_an_already_measured_scene(tmp_path, monkeypatch):
    original = example_scene()
    asset = original.assets[0]
    trial = original.model_copy(
        update={
            "assets": (
                asset.model_copy(
                    update={
                        "color_rgb": (0.1, 0.2, 0.3),
                        "provenance": asset.provenance.model_copy(update={"note": "prior trial"}),
                    }
                ),
                *original.assets[1:],
            ),
        }
    )
    rows = []
    for number, scene in enumerate((original, trial), 1):
        directory = f"rounds/{number:03d}"
        path = tmp_path / directory / "scene.yaml"
        write_contract(path, scene)
        rows.append(
            {
                **result("success", 0.8 - number * 0.1),
                "number": number,
                "parent": None,
                "change": "texture trial",
                "directory": directory,
                "scene_sha256": loop.digest(path),
                "review": {"status": "completed"},
            }
        )
    edits = iter((asset.color_rgb, (0.4, 0.5, 0.6)))
    errors = []

    def agent(config, role, directory, packet, images):
        errors.append(packet["previous_proposal_error"])
        return Proposal(
            parent=2,
            change="Surface change",
            evidence="Matched frame",
            edits=[
                {
                    "path": f"/assets/{asset.name}/color_rgb",
                    "value_json": str(list(next(edits))),
                }
            ],
        )

    monkeypatch.setattr(loop, "run_agent", agent)
    state = {
        "rounds": rows,
        "best_round": 1,
        "issues": [],
        "task": "stack",
        "plan": {},
        "pending": {},
    }
    candidate, _ = loop._propose(case_at(tmp_path), tmp_path, state, set(), tmp_path / "rounds/003")
    assert candidate.assets[0].color_rgb == (0.4, 0.5, 0.6)
    assert errors == [None, "scene already has a measured replay; propose a new test on it"]


def test_reviewer_closeup_keeps_source_frame_identity_and_reaches_owner(tmp_path, monkeypatch):
    import numpy as np

    from demo2eval.refinement import closeups
    from demo2eval.refinement.agent import Closeup, ImageCrop, Review

    data = example_scene().model_dump(mode="json")
    data["sensors"] = [
        {
            "name": "top",
            "kind": "rgb",
            "resolution": [12, 9],
            "provenance": {"kind": "estimated", "source": "portable fixture"},
        }
    ]
    rows = []
    for n in (1, 2):
        folder = tmp_path / "rounds" / f"{n:03}"
        write_contract(folder / "scene.yaml", SceneSpec.model_validate(data))
        np.savez(folder / "replay.npz", capture_top_indices=[0, 7, 19], origin_unix_ns=100)
        (folder / "top.mp4").write_bytes(f"video {n}".encode())
        rows.append(
            {
                **result("success", 0.8),
                "number": n,
                "parent": 1 if n == 2 else None,
                "directory": str(folder.relative_to(tmp_path)),
                "change": "prior shell",
                "scene_sha256": loop.digest(folder / "scene.yaml"),
                "artifacts": {
                    name: loop.digest(folder / name) for name in ("replay.npz", "top.mp4")
                },
            }
        )
    state = {
        "rounds": rows[:1],
        "best_round": 1,
        "cameras": {"top": {"frames": 20}},
        "task": "stack",
        "plan": {"early_stop": None},
        "pending": {},
        "issues": [],
    }
    overview = tmp_path / rows[1]["directory"] / "overview.jpg"
    overview.write_bytes(b"overview")
    monkeypatch.setattr(
        loop,
        "paired_review",
        lambda *a, **k: {
            "views": [
                {
                    "camera": "top",
                    "image": str(overview),
                    "sha256": loop.digest(overview),
                    "pairs": [],
                    "compared_incumbent": True,
                }
            ]
        },
    )
    monkeypatch.setattr(closeups, "frame", lambda *a: np.zeros((9, 12, 3), np.uint8))
    decoded = []

    def decode(video, slots, count):
        decoded.append((video.parent.name, slots, count))
        return {1: np.zeros((9, 12, 3), np.uint8)}

    monkeypatch.setattr(closeups, "_review_video_frames", decode)
    request = Closeup(
        camera="top",
        source_frame=7,
        crop=ImageCrop(x0=2, y0=1, x1=9, y1=8),
        question="Does the near edge shift with the frame?",
    )
    verdict = Review(
        assessment="Inspect the outline",
        evidence="The full image is ambiguous",
        priority="Recover the fitted edge",
        remaining_gain="meaningful",
    )

    def agent(config, role, directory, packet, images):
        if role == "owner":
            assert len([p for p in images if p.name == "closeup-01.jpg"]) == 1
            assert packet["review"]["closeup_results"][0]["source_frame"] == 7
            return proposal("/assets/block/color_rgb", "[0.31,0.32,0.33]")
        if directory.name == "reviewer":
            return verdict.model_copy(
                update={"closeups": (request, request.model_copy(update={"source_frame": 8}))}
            )
        assert directory.name == "reviewer-closeups" and images[-1].is_file()
        assert packet["closeup_results"][0]["crop_xyxy"] == (2, 1, 9, 8)
        assert packet["closeup_results"][1]["status"] == "unavailable"
        return verdict.model_copy(update={"preference": "candidate"})

    monkeypatch.setattr(loop, "run_agent", agent)
    case = case_at(tmp_path)
    current = rows[1]
    current["review"] = loop._review(case, tmp_path, current, state, object())
    assert current["review"]["preference"] == "candidate"
    assert decoded == [("001", (1,), 3), ("002", (1,), 3)]
    assert current["comparisons"][-1]["scope"] == "closeup"
    state["rounds"].append(current)
    new, _ = loop._propose(case, tmp_path, state, set(), tmp_path / "rounds/003")
    assert new.assets[0].color_rgb == (0.31, 0.32, 0.33)


@pytest.mark.parametrize("add_owner_edit", [True, False])
def test_reconstruction_plan_passes_the_combined_draft_to_the_owner(
    tmp_path, monkeypatch, add_owner_edit
):
    from demo2eval.domain.contracts import read_contract

    scene = example_scene()
    parent = tmp_path / "rounds/001/scene.yaml"
    write_contract(parent, scene)
    tools = tmp_path / "tools.yaml"
    tools.write_text(
        "actions:\n- {id: surface, operation: surface, target: block}\n"
        "- {id: finish, operation: fitted-visual, target: block}\n"
    )
    case = case_at(tmp_path, tool_profile=tools)
    row = {
        **result("success", 0.7),
        "number": 1,
        "parent": None,
        "directory": "rounds/001",
        "change": "Seed",
        "scene_sha256": loop.digest(parent),
        "review": {
            "status": "completed",
            "plan": {
                "goal": "Coherent surface response",
                "hypothesis": "Lighting explains both defects",
                "steps": [
                    {"tool_id": "surface", "change": "Prepare appearance"},
                    {"tool_id": "finish", "change": "Fit the surface response"},
                    {"tool_id": None, "change": "Set the shared lighting"},
                ],
            },
        },
    }
    state = {
        "rounds": [row],
        "best_round": 1,
        "issues": [],
        "task": "stack",
        "plan": {},
        "pending": {"number": 2},
    }
    calls = []

    def tool(case_path, scene_path, action, directory, request, *, rollout):
        draft = read_contract(scene_path, SceneSpec)
        calls.append((action.id, draft.assets[0].color_rgb, rollout))
        color = (0.1, 0.2, 0.3) if action.id == "surface" else (0.4, 0.5, 0.6)
        draft = draft.model_copy(
            update={
                "assets": (
                    draft.assets[0].model_copy(update={"color_rgb": color}),
                    *draft.assets[1:],
                )
            }
        )
        path = directory / "scene.yaml"
        write_contract(path, draft)
        return {
            "status": "completed",
            "parent_sha256": loop.digest(scene_path),
            "scene_sha256": loop.digest(path),
        }

    def owner(config, role, directory, packet, images):
        assert packet["prepared_parent"] == 1
        assert packet["parents"][1]["assets"][scene.assets[0].name]["color_rgb"] == [0.4, 0.5, 0.6]
        return (
            proposal("/render/tonemap_operator", "2")
            if add_owner_edit
            else Proposal(
                parent=1, change="Use the prepared draft", evidence="Both tools ran", edits=()
            )
        )

    monkeypatch.setattr(loop, "prepare_tool", tool)
    monkeypatch.setattr(loop, "run_agent", owner)
    candidate, _ = loop._propose(case, tmp_path, state, set(), tmp_path / "rounds/002")
    assert calls == [
        ("surface", scene.assets[0].color_rgb, parent.parent),
        ("finish", (0.1, 0.2, 0.3), parent.parent),
    ]
    assert candidate.assets[0].color_rgb == (0.4, 0.5, 0.6)
    if add_owner_edit:
        assert candidate.render.tonemap_operator == 2
    else:
        assert candidate.render == scene.render
    assert state["pending"]["applied_plan"] == row["review"]["plan"]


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
    monkeypatch.setattr(loop, "scene_inputs", lambda *a: ())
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
        return {"status": "completed", "preference": "candidate", "remaining_gain": "meaningful"}

    def agent(config, role, directory, packet, images=()):
        n = int(directory.parent.name)
        return proposal("/assets/block/color_rgb", f"[0.{n},0.3,0.15]")

    monkeypatch.setattr(loop, "launch_replay", replay)
    monkeypatch.setattr(loop, "measure", measurements)
    monkeypatch.setattr(loop, "_review", review)
    monkeypatch.setattr(loop, "run_agent", agent)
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
    loop._verify_resume(config, versions, frozen, {}, ledger)
    state = {"admitted_assets": {texture: "cloth"}}
    loop._verify_resume(config, versions, frozen, state, ledger)
    with pytest.raises(ValueError, match="admitted candidate asset changed"):
        loop._verify_resume(config, {**versions, texture: "other"}, frozen, state, ledger)
    with pytest.raises(ValueError, match="frozen replay/scoring inputs changed"):
        loop._verify_resume(config, {**versions, scene: "other"}, frozen, state, ledger)


def test_input_binding_repair_requires_absence_of_native_measurements(tmp_path):
    ledger = tmp_path / "ledger.sqlite"
    old = {"assets": [], "gripper_source": "wire"}
    frozen = {"config": old, "sha256": {}, "ledger": str(ledger)}
    repaired = {**old, "gripper_source": "action"}
    row = {"task": {"status": "unavailable"}, "artifacts": {}}
    state = {"rounds": [row]}
    loop._verify_resume(repaired, {}, frozen, state, ledger)
    assert state["binding_repairs"][-1]["after_round"] == 1
    row["artifacts"]["replay.npz"] = "trace"
    with pytest.raises(ValueError, match="run configuration"):
        loop._verify_resume(repaired, {}, frozen, {"rounds": [row]}, ledger)
