import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from demo2eval.domain.contracts import TaskSpec
from demo2eval.domain.recording import sample_index
from demo2eval.reconstruction.initialization import initial_masks
from demo2eval.simulation.contacts import ContactRecorder
from demo2eval.simulation.predicates import TaskEvaluator
from tests.simulation.test_evaluation import body, scene_for


def test_nested_episode_frame_identity_and_duplicates(tmp_path):
    name = "robodojo/stack_bowls/episode_000/episode_000"
    key = f"fit/{name}/cam_head/0"
    mask = np.zeros((1, 1, 40, 48), bool)
    mask[:, :, 10:20, 12:24] = True
    packet = tmp_path / "mask.npz"
    np.savez(packet, names=[key], prompts=["rim"], m_0_0=mask, s_0_0=[0.97])
    assert initial_masks(packet, name, "cam_head", "rim", (48, 40), 0.6)[0].sum() == 120
    assert not sample_index([key], "episode_000")
    with pytest.raises(ValueError, match="duplicate"):
        sample_index([key, key], name)


def test_physx_reuses_pair_indices():
    counts, starts = np.array([[2, 1]]), np.array([[0, 2]])
    xyz = np.eye(3)

    def friction(dt):
        counts[0, 0], starts[0, 1] = 1, 1
        return xyz, xyz, counts, starts

    view = SimpleNamespace(
        get_contact_data=lambda dt: (np.ones(3), xyz, xyz, np.zeros(3), counts, starts),
        get_friction_data=friction,
        max_contact_data_count=10,
    )
    rig = SimpleNamespace(views=[view], filter_owners=[0, 0], filters=["table", "other"])
    forces = ContactRecorder.read(rig, 0.004)
    assert forces.tolist() == [[[1, 1, 1, 0, 3], [0, 0, 0, 0, 0]]]
    rig.filter_owners[1] = 1
    saved = ContactRecorder.impulses(rig, 0.004)
    assert saved["normal"][:, 1].tolist() == [0, 0, 1]
    assert saved["friction"][:, 1].tolist() == [0, 1]


@pytest.mark.parametrize("insert", [False, True])
def test_seating_requires_every_body_and_release(insert):
    rack = (
        dict(rim_z_m=0.015, insertion_m=0.012, slots_xy_m=[(-0.02, 0), (0.02, 0)]) if insert else {}
    )
    task = TaskSpec(
        name="fit",
        objects=["a", "b"],
        kind="insert" if insert else "upright",
        predicate_version="seated-inserts-1" if insert else "upright-1",
        container="bucket" if insert else None,
        timeout_s=10,
        seating=dict(support_z_m=0.0, tilt_deg=10, clearance_m=0.001, **rack),
    )
    scene = scene_for("stack").model_copy(update={"task": task})
    check = TaskEvaluator(scene)
    states = {"a": body((-0.02, 0, 0.01)), "b": body((0.02, 0, 0.01))}
    if insert:
        states["bucket"] = body((0, 0, 0))

    def ok(t, release=True, home=True):
        return check.step(t, states, release, robot_home=home)["success"]

    assert not ok(0, False)
    assert not ok(0.6) and ok(1.2)
    assert check.protocol["settling"]["dwell_s"] == pytest.approx(0.6)
    states["b"].angular_velocity[0] = 0.11
    assert not ok(1.21) and not check.protocol["settling"]["still"]
    states["b"].angular_velocity[0] = 0
    assert not ok(1.22) and check.protocol["settling"]["dwell_s"] == 0
    if insert:
        from demo2eval.simulation.components import _motion_window

        states["bucket"].angular_velocity[2] = 0.15
        assert not ok(1.25) and not check.protocol["settling"]["still"]
        t = np.arange(0, 1, scene.physics_dt_s)
        trace = dict(
            time_s=t,
            object_names=task.objects,
            objects_velocity=np.zeros((len(t), 2, 6)),
            context_body_names=task.containers,
            context_body_velocity=np.zeros((len(t), 1, 6)),
        )
        trace["context_body_velocity"][:, 0, 5] = 0.15
        window = _motion_window(scene, trace, {k: np.zeros((len(t), 7)) for k in states})
        assert not window["passed"] and window["unchanged_pose_above_limit"] == ["bucket"]
        states["bucket"].angular_velocity[2] = 0
        assert not ok(1.3, home=False)
        states["b"] = states["a"]
        assert not ok(2)
    states["b"] = body((0.02, 0, 0.017))
    assert not ok(3)


def test_recording_budget_uses_start_time_across_runs(tmp_path):
    from demo2eval.refinement.verify import recording_starts

    db = tmp_path / "ledger.sqlite"
    manifest = {"config": {"recording": "a"}, "ledger": str(db)}
    (tmp_path / "inputs.json").write_text(json.dumps(manifest))
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE runs(id,parent,started,state,result,definition,capability)")
        for i, (name, t) in enumerate([("a", None), ("a", 5), ("b", 2), ("a", 3)]):
            source = json.dumps({"environment": {"DEMO2EVAL_RAW_ROOT": name}})
            conn.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                (str(i), f"run-{i}:1:1", t, "failed", None, source, "isaac-refinement-replay"),
            )
        conn.commit()
        assert recording_starts(tmp_path) == {"3": 1, "1": 2}
        manifest.update(recording_inputs=["a"], sha256={"a": "raw-content"})
        (tmp_path / "inputs.json").write_text(json.dumps(manifest))
        for content, expected in (
            ("different", {"3": 1, "1": 2}),
            ("raw-content", {"2": 1, "3": 2, "1": 3}),
        ):
            conn.execute(
                "UPDATE runs SET result=? WHERE id='2'",
                (json.dumps({"inputs": {"recording-copy/b": content}}),),
            )
            conn.commit()
            assert recording_starts(tmp_path) == expected
    finally:
        conn.close()


def test_gripper_evidence_excludes_palm_and_marks_preclosure(tmp_path, monkeypatch):
    from demo2eval.refinement.closeups import focus_frames

    times = np.arange(101) / 100
    pairs = np.zeros((len(times), 1, 4, 5))
    pairs[:, :, 0, [2, 4]] = 1
    pairs[:10, 0, 1, [0, 4]] = 1
    pairs[20:80, 0, 2, [0, 4]] = 1
    pairs[50:71, 0, 3, [0, 4]] = 1
    poses = np.zeros((len(times), 1, 7))
    poses[:, :, 3] = np.sin(np.deg2rad(12))
    poses[:, :, 6] = np.cos(np.deg2rad(12))
    np.savez(
        tmp_path / "replay.npz",
        time_s=times,
        contact_filter_names=["desk", "x/palm", "x/a", "x/b"],
        contact_object_names=["part"],
        robot_names=["x"],
        contacts_force_xyz_N_depth_m_count=pairs,
        command_gripper_normalized=(times < 0.55)[:, None].astype(float),
        observed_gripper_normalized=np.where(times < 0.55, 1.0, 0.18)[:, None],
        objects_pose=poses,
        object_names=["part"],
        link_names=["x/a"],
        link_pose_m_xyzw=poses.copy(),
        capture_rig_s=times,
        capture_rig_indices=np.arange(len(times)),
        capture_tool_s=times,
        capture_tool_indices=np.arange(len(times)),
    )
    row = {"artifacts": {}, "physics": {"finger_filters": {"x": ["x/a", "x/b"]}}}
    from demo2eval.refinement.review import _views

    monkeypatch.setattr(
        "demo2eval.refinement.closeups.capture_closeup", lambda *args: dict(sha256="x", pairs=[])
    )
    mounts = {"rig": None, "idle": "other/hand", "tool": "x/palm"}
    row["comparisons"] = focus_frames(None, tmp_path, row, mounts, mounts=mounts)
    assert [v["camera"] for v in _views(row, focused=True)] == ["rig", "rig", "tool", "tool"]
    e = row["physics"]["focus"]
    assert (e["start_s"], e["before_midclose_s"]) == (0.2, 0.35)
    assert (e["last_loaded_s"], e["z_axis_tilt_deg"]) == (0.7, 24)
    assert e["all_fingers_s"] == pytest.approx(0.21)
    assert e["loaded_opening"] == {"command": 0.0, "observed": 0.18}
    assert e["axis_change_relative_to_first_finger_deg"] == 0
    assert e["tilt_if_orientation_held_deg"] == 24
    slip = dict(e, start_s=0.55, first_loaded_s=0.561, end_s=0.70, early_separation=True)
    slip.pop("before_midclose_s")
    views = focus_frames(None, tmp_path, row, mounts, [slip], mounts=mounts)
    assert [v["file"] for v in views if v["phase"] == "first_load"] == ["events/tool-57.jpg"]
    row["physics"]["predicate"] = {"hanging": {"supported": [], "assigned": {}}}
    impact = dict(e, unsupported_load={"sample": 53}, new_contact_during_load={"first_s": 0.68})
    views = focus_frames(None, tmp_path, row, mounts, [impact], mounts=mounts)
    assert row["physics"]["item_checks"] == {"part": False}
    assert [(q["phase"], q["file"]) for q in views[:3]] == [
        ("approach", "events/rig-60.jpg"),
        ("contact", "events/rig-68.jpg"),
        ("separation", "events/rig-99.jpg"),
    ]
    row["task"] = {"status": "failure"}
    row["physics"]["predicate"] = {"seated": {"part": True}, "settling": {"required_s": 0.3}}
    views = focus_frames(None, tmp_path, row, mounts, [impact], mounts=mounts)
    assert row["physics"]["focus"]["settling"]
    assert [q["file"] for q in views[:2]] == ["events/rig-70.jpg", "events/rig-100.jpg"]


@pytest.mark.parametrize("diagnostic", [False, True])
def test_focus_with_motion_but_no_contact_channel(tmp_path, monkeypatch, diagnostic):
    from demo2eval.refinement.closeups import focus_frames

    seconds = np.arange(41) / 100
    poses = np.zeros((len(seconds), 1, 7))
    poses[..., 6] = 1
    poses[19:, 0, 0] = 0.003
    np.savez(
        tmp_path / "replay.npz",
        time_s=seconds,
        robot_names=["arm"],
        object_names=[] if diagnostic else ["part"],
        objects_pose=np.empty((len(seconds), 0)) if diagnostic else poses,
        context_body_names=["part"] if diagnostic else [],
        context_body_pose=poses if diagnostic else np.empty((len(seconds), 0)),
        command_gripper_normalized=(seconds < 0.1)[:, None],
        capture_head_s=seconds,
        capture_head_indices=np.arange(len(seconds)),
    )
    monkeypatch.setattr(
        "demo2eval.refinement.closeups.capture_closeup", lambda *args: dict(sha256="x", pairs=[])
    )
    row = {"artifacts": {}, "physics": {"finger_filters": {"arm": ["arm/a", "arm/b"]}}}
    views = focus_frames(None, tmp_path, row, ["head"])
    assert row["physics"]["focus"] == {
        "subject": "part",
        "arm": None,
        "start_s": 0.19,
        "end_s": 0.19,
        "body_motion": True,
        "contact_channels_recorded": False,
    }
    assert [(view["phase"], view["file"]) for view in views] == [
        ("pre_motion", "events/head-18.jpg"),
        ("motion", "events/head-19.jpg"),
        ("after_motion", "events/head-39.jpg"),
    ]


def test_early_load_distinguishes_carry_from_supported_pushing():
    from demo2eval.simulation.contact_analysis import _early_load, _free_carry

    hand = np.zeros((6, 7))
    hand[:, 6] = 1
    hand[:, 2] = np.arange(6) * 0.002
    force = np.zeros((6, 2, 3))
    force[:, :, 0] = [1, -1]
    active = np.ones(6, dtype=bool)
    carried = _early_load(force, active, ~active, hand, hand)["early_load"]
    assert carried["median_opposition"] == 1 and carried["drift_mm"] == 0
    assert carried["palm_rise_mm"] == carried["part_rise_mm"] == 10
    force[:, 1, 0] = 1
    force[3] = 0
    stuck = _early_load(force, active, active, hand[:1].repeat(6, axis=0), hand)["early_load"]
    assert stuck["median_opposition"] == -1 and stuck["gap_samples"] == 1
    assert stuck["support_fraction"] == 1 and stuck["drift_mm"] == 10
    assert not _early_load(force * 0, active, active, hand, hand)
    table = np.array([False, False, False, False, True, True])
    part = hand.copy()
    part[-1, 0] = 0.008
    carry = _free_carry(np.arange(6) * 0.03, ~table[:3], part, hand, "palm", 0, table, 5)
    assert carry["unsupported_load"]["drift_mm"] == 0
    assert carry["after_contact"] == dict(time_s=0.12, drift_mm=8, drift_deg=0)


def test_rim_offset_separates_palm_motion_from_tip_drift():
    from demo2eval.simulation.components import rim_approach

    rack = np.zeros((4, 7))
    rack[:, 6] = 1
    poses = rack.copy()
    poses[:, 2] = [0.10, 0.09, 0.08, 0.06]
    poses[:, 0] = [0.002, 0.004, 0.010, 0.010]
    hand = poses.copy()
    hand[2:, 0] -= 0.003
    trace = dict(link_names=["a/palm"], link_pose_m_xyzw=hand[:, None])
    seat = SimpleNamespace(rim_z_m=0.02, slots_xy_m=[[0, 0], [0.03, 0]])
    event = dict(unsupported_load=dict(sample=0, palm="a/palm"), end_s=0.3)
    row = rim_approach(np.arange(4) / 10, poses, rack, 0.05, seat, events=[event], trace=trace)
    assert row["time_s"] == 0.2 and row["tip_offset_xy_mm"] == [10, 0]
    assert row["rigid_offset_xy_mm"] == [7, 0] and row["carry_drift_xy_mm"] == [3, 0]


def test_motion_before_contact_includes_missed_objects_and_excludes_the_hit():
    from demo2eval.simulation.contact_analysis import _before_touch, _contact_path

    clock = np.arange(4) * 0.1
    pose = np.zeros((4, 7))
    pose[:, 0] = [0, 0.003, 0.001, 0.035]
    contact = np.zeros((4, 2), bool)
    loads = {"b": {"desk": [0], "a": [1]}, "a": {"hand": [2]}}
    assert not _contact_path(clock, loads, {"hand"}, "b", 0.3)
    loads["a"]["hand"] = [0, 2]
    assert _contact_path(clock, loads, {"hand"}, "b", 0.3) == [["hand", 0, "a"], ["a", 0.1, "b"]]
    assert _before_touch(clock, pose, contact) == dict(
        onset_s=0.1, max_mm=35, peak_s=0.3, first_robot_s=None
    )
    contact[3, 1] = True
    assert _before_touch(clock, pose, contact) == dict(
        onset_s=0.1, max_mm=3, peak_s=0.1, first_robot_s=0.3
    )
    contact[0, 0] = True
    assert _before_touch(clock, pose, contact) is None


def test_agent_sees_overview_end_and_contacts_before_crops():
    from demo2eval.refinement.review import _review_context

    views = [
        dict(camera=c, file=f"{c}-source-native{suffix}.jpg", pairs=[dict(source_frame=n)])
        for c in ("head", "wrist1", "wrist2")
        for suffix, n in [("", 0), ("-02", 99)]
    ]
    views.extend(
        dict(camera="head", file=str(n), scope="closeup", pairs=[dict(source_frame=n)])
        for n in range(5, 11)
    )
    packet = _review_context(
        dict(
            comparisons=views,
            physics=dict(predicate={"seated": {"b": False}}, trace_summary={"objects": {"b": {}}}),
        )
    )
    assert [v["frames"][0] for v in packet["comparisons"]] == [0, 0, 0, 99, 5, 6]
    assert (
        not packet["physics"]["predicate"]["seated"]["b"] and "trace_summary" in packet["physics"]
    )


def test_five_starts_and_agent_tool_choice(tmp_path):
    from demo2eval.refinement.selection import (
        _automatic_tool,
        _selection,
        remaining_replays,
        stopping,
    )
    from tests.test_refinement import case_at, result

    case = case_at(tmp_path, max_rounds=10)
    rows = [dict(result("failure", 0.9), number=i, review={}) for i in range(1, 6)]
    state = dict(rounds=rows, best_round=None, plan={})
    assert remaining_replays(case, state, 4, "failure") == 1
    assert remaining_replays(case, state, 4, "success") == 6
    assert stopping(state, case)["reason"] == "first_success_limit"
    assert stopping(dict(state, rounds=rows[:4]), case) is None
    existing = dict(state, rounds=rows[:1], seed_evidence={"job": "old"}, recording_starts=6)
    assert remaining_replays(case, existing, 1, "failure") == 0
    assert stopping(existing, case)["replays"] == 0
    engineering = case.model_copy(update={"engineering": True, "max_rounds": 2})
    assert remaining_replays(engineering, existing, 1, "failure") == 2
    assert stopping(existing, engineering) is None
    capped = engineering.model_copy(update={"recording_max_starts": 6})
    assert remaining_replays(capped, existing, 1, "failure") == 0
    assert stopping(existing, capped)["reason"] == "recording_budget"
    uncapped = engineering.model_copy(update={"max_rounds": None})
    assert remaining_replays(uncapped, existing, 120, "failure") is None
    assert stopping(dict(existing, recording_starts=120), uncapped) is None
    assert _automatic_tool(case, state) is None
    assert _selection(result("success", None), None) == "insufficient_evidence"


def test_nominal_clearance_uses_collision_geometry_on_both_sides(tmp_path):
    from trimesh.creation import box

    from demo2eval.adapters.robots.urdf import URDFModel
    from demo2eval.domain.contracts import Pose
    from demo2eval.simulation.diagnostics import support_clearance

    box((0.01, 0.01, 0.01)).export(tmp_path / "pad.stl")
    xml = '<robot name="hand"><link name="palm"/>'
    for i, name in enumerate(("a", "b")):
        mimic = '<mimic joint="a"/>' if i else ""
        xml += f"""<link name="{name}"><collision><geometry><mesh filename="pad.stl"/></geometry>
            </collision></link><joint type="prismatic" name="{name}"><parent link="palm"/>
            <child link="{name}"/><axis xyz="0 0 1"/><limit lower="0" upper="0.01"/>
            {mimic}</joint>"""
    src = tmp_path / "robot.urdf"
    src.write_text(xml + "</robot>")
    m = URDFModel(
        src, cache_dir=tmp_path / "cache", family="hand", finger_coordinates={"a": (0, 0.01)}
    )
    assert set(m.finger_links) == {"a", "b"}

    def pose(z):
        return Pose(position_m=(0, 0, z), quaternion_xyzw=(0, 0, 0, 1))

    arm = SimpleNamespace(name="arm", pose=pose(0), joints=(), gripper_channels=("g",))
    table = SimpleNamespace(name="platform", asset="box", pose=pose(-0.01))
    fixture = SimpleNamespace(
        name="box", shape="box", dimensions_m=(1, 1, 0.02), collision_dimensions_m=None
    )
    item = SimpleNamespace(name="part", asset="box", pose=pose(0.02))
    scene = SimpleNamespace(robots=[arm], instances=[table, item], assets=[fixture])
    report = support_clearance(
        scene,
        "arm",
        m,
        np.arange(2),
        np.array([[1], [0]]),
        m.finger_links,
        "platform",
        targets=("part",),
    )
    assert report["links"]["b"]["minimum_clearance_m"] == pytest.approx(-0.005)
    assert report["links"]["b"]["time_s"] == 1
    assert report["reset_reach"] == [dict(nearest_seed_item="part", time_s=1, gap_lower_mm=[5, 5])]


def test_hard_servo_checks_requested_and_loaded_gains():
    from demo2eval.simulation.audit import require_hard_servo

    group = SimpleNamespace(
        name="hand",
        joints=("pad",),
        drive_type="force",
        stiffness=5000,
        damping=40,
        command_delay_s=0,
    )
    arm = SimpleNamespace(name="arm", joints=("j0",), actuators=[group])
    scene = SimpleNamespace(execution_profile="replay", robots=[arm])
    measured = dict(valid=True, physx_stiffness=[5000], physx_damping=[40])
    receipt = dict(
        execution_profile="replay",
        actuator_drive_types={
            "arm": dict(valid=True, requested="force", groups={"hand": measured})
        },
        controller_delay_s={"arm": {"hand": 0}},
    )
    require_hard_servo(scene, "state-trajectory", receipt)
    with pytest.raises(ValueError, match="state-trajectory"):
        require_hard_servo(scene, "action")
    measured["physx_damping"] = [5]
    with pytest.raises(ValueError, match="readback"):
        require_hard_servo(scene, "state-trajectory", receipt)
    group.stiffness = 100
    with pytest.raises(ValueError, match="hard servo"):
        require_hard_servo(scene, "state-trajectory")


def test_replay_clock_follows_the_native_grid():
    from demo2eval.adapters.backends import replay_clock

    for hz in (250, 300, 360, 400, 500):
        dt = 1 / hz
        clock = replay_clock(dt)
        render = 1 / (dt * clock["render_interval"])
        assert render == (60 if hz == 360 else 50)
        assert render % clock["camera_hz"] == 0
        assert hz % clock["observation_hz"] == 0
    assert replay_clock(0.003)["quantized_control"]


def test_approximate_cooking_allows_capture_but_cannot_pass(tmp_path, monkeypatch):
    from demo2eval.simulation import audit
    from demo2eval.simulation.replay_evidence import physical_constraints

    asset = SimpleNamespace(collision_dimensions_m=None, dimensions_m=(0.025, 0.1, 0.1))
    task = SimpleNamespace(seating=SimpleNamespace(clearance_m=0.002))
    assert audit._replay_surface_limit(asset, task) == 0.0005
    result = {"valid": False, "replayable": True, "instances": {}}
    monkeypatch.setattr(audit, "collision_cooking_settings", lambda _: result)
    args = (None, tmp_path / "replay.yaml")
    cooking = audit.verify_collision_cooking(*args, replay=True)
    facts = physical_constraints({"collision_cooking": cooking, "task_outcome": {"success": True}})
    assert facts["collision_verified"] is False and facts["task_success"] is None
    with pytest.raises(ValueError, match="native collision"):
        audit.verify_collision_cooking(*args)
    result["replayable"] = False
    with pytest.raises(ValueError, match="native collision"):
        audit.verify_collision_cooking(*args, replay=True)
