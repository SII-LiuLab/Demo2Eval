from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Pose
from demo2eval.reconstruction.calibration import (
    fit_planar_pose,
    look_at,
    project,
    transfer_local_pose,
)
from demo2eval.refinement.memory import history, observation


def test_recording_sidecar_does_not_erase_a_start_recorded_at_another_path(tmp_path):
    import json
    import sqlite3

    from demo2eval.refinement.verify import _native_jobs
    from demo2eval.runtime.provenance import digest

    raw = tmp_path / "now.hdf5"
    earlier = tmp_path / "original.hdf5"
    correction = tmp_path / "source-color.json"
    for path in (raw, earlier):
        path.write_bytes(b"same original recording bytes")
    correction.write_text("{}")
    ledger = tmp_path / "ledger.sqlite"
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE runs (id, parent, state, result, started, definition, capability)")
        db.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy-start",
                "older:1:0",
                "completed",
                json.dumps({"inputs": {str(earlier): digest(earlier)}}),
                10,
                json.dumps({"environment": {"DEMO2EVAL_RAW_ROOT": str(earlier)}}),
                "isaac-refinement-replay",
            ),
        )
    jobs = _native_jobs(
        {
            "config": {"recording": str(raw)},
            "ledger": str(ledger),
            "recording_inputs": [str(raw), str(correction)],
            "sha256": {str(p): digest(p) for p in (raw, correction)},
        }
    )
    assert {job: row[0] for job, row in jobs.items()} == {"legacy-start": 1}


def test_distinct_starts_join_ledger_by_job_and_trigger_reconsideration():
    def measured(index, finger):
        return dict(
            number=index,
            job=str(index),
            recording_start=index,
            native_state="completed",
            task={"status": "unverified"},
            physics=dict(
                contact_peaks=[dict(subject="part", other="arm/" + finger, penetration_max_m=0.002)]
            ),
        )

    a, b = measured(1, "left"), measured(2, "left")
    for row in (a, b):
        row["physics"]["contact_peaks"][0]["penetration_time_s"] = 1.5
    state = dict(
        rounds=[a], recorded_candidates={"1": dict(recording_start=1, observation=observation(a))}
    )
    assert not history(state, a)["reconsider_scene"]
    assert history(state, b)["same_failure"] == 2
    b["physics"]["contact_peaks"][0]["other"] = "arm/right"
    assert history(state, b)["same_failure"] == 1
    b["physics"]["contact_peaks"][0]["other"] = "arm/left"
    for row, at in ((a, 1.5), (b, 4.2)):
        row["physics"]["contact_peaks"][0]["penetration_time_s"] = at
    assert history(state, b)["same_failure"] == 1
    b["task"]["status"] = "success"
    assert not history(state, b)["reconsider_scene"]


def test_repeated_separation_without_item_scores_requires_same_arm_subject_and_phase():
    hold = {"start_s": 1.4, "end_s": 1.6, "drift_deg": 2.0}
    event = dict(
        arm="a",
        subject="part",
        links="tool",
        start_s=1,
        end_s=2,
        early_separation=True,
        unsupported_load=hold,
    )
    a = dict(
        number=1, native_state="completed", task={"status": "failure"}, physics={"focus": event}
    )
    state = {"rounds": [a]}
    for change in (
        {"end_s": 2.12},
        {"arm": "b"},
        {"subject": "other"},
        {"links": "palm"},
        {"start_s": 0.2},
        {"end_s": 5.0},
        {"empty_grasp": True},
        {"unsupported_load": {**hold, "end_s": 1.9}},
        {"new_contact_during_load": {"other": "support"}},
    ):
        b = dict(a, number=2, physics={"focus": {**event, **change}})
        result = history(state, b)
        assert result["same_failure"] == (2 if change.get("end_s") == 2.12 else 1)
        assert not result["trials"][-1]["missing"]


def test_memory_retains_refuted_precedent_without_future_or_unknown_outcomes():
    rows = []
    for n in range(1, 10):
        rows.append(
            dict(
                number=n,
                recording_start=n,
                scene_sha256=str(n),
                native_state="completed",
                task={"status": "failure"},
                physics={
                    "predicate": {"version": "v1"},
                    "item_checks": {"part": False, "hidden": None},
                },
                parent=1,
            )
        )
    rows[1].update(
        applied_plan={"hypothesis": "The inlet is blocked", "check": "Tip reaches the inlet"},
        review={"trial_verdict": "refuted"},
    )
    future = {"protocol": "v1", "passed": ["part"]}
    result = history(
        {
            "rounds": rows,
            "best_round": 9,
            "recorded_candidates": {"unseen": {"recording_start": 10, "observation": future}},
        },
        rows[7],
    )
    assert [r["start"] for r in result["trials"]] == [7, 8]
    assert result["counterexamples"][0]["refuted_hypothesis"] == "The inlet is blocked"
    assert result["counterexamples"][0]["parent_scene_sha256"] == "1"
    assert result["retained_parent"] is None and result["same_failure"] == 0
    assert result["trials"][-1]["dwell_s"] is None
    assert result["trials"][-1]["stable_supported_pairs"] is None
    assert result["trials"][-1]["missing"] == ["part"]
    assert result["trials"][-1]["unobserved_items"] == ["hidden"]


def test_planar_fit_and_base_relative_observation():
    k = (480, 500, 315, 235)
    camera = look_at([0, -0.4, 0.65], [0, 0, 0])
    xy = np.array([[0.09, 0.05], [-0.09, 0.05], [-0.09, -0.05], [0.09, -0.05]])
    pos = np.array([0.1, 0.05, 0.06])
    R = Rotation.from_euler("z", 0.78)
    pixels, ok = project(R.apply(np.c_[xy, np.zeros(4)]) + pos, camera, k)
    assert ok.all()
    measured = fit_planar_pose(xy, pixels, camera, k, pos[2])
    np.testing.assert_allclose(measured.position_m, pos, atol=1e-9)
    assert np.allclose(R.as_matrix(), Rotation.from_quat(measured.quaternion_xyzw).as_matrix())
    point = Pose(position_m=(0.02, 0, 0))
    new = transfer_local_pose(point, Pose(), measured)
    np.testing.assert_allclose(new.position_m, R.apply(point.position_m) + pos)
    with pytest.raises(ValueError, match="degenerate"):
        fit_planar_pose(xy * 0, pixels, camera, k, pos[2])


def test_camera_refit_ignores_check_pixels():
    from types import SimpleNamespace

    from demo2eval.domain.contracts import Claim, SensorSpec
    from demo2eval.domain.protocol import CameraPoint
    from demo2eval.reconstruction.camera_evidence import _refit

    claim = Claim(kind="estimated", source="synthetic points")
    camera = SensorSpec(
        name="fixed",
        kind="rgb",
        motion="fixed",
        model="pinhole",
        pose=Pose(),
        intrinsics=(300, 300, 320, 240),
        resolution=(640, 480),
        provenance=claim,
    )
    rig = SimpleNamespace(scene=SimpleNamespace(robots=[]), camera=lambda *_: camera.pose)
    points = np.array(list(product((-0.1, 0.1), (-0.1, 0.1), (0.5, 0.8))))
    pixels, _ = project(points, Pose(position_m=(0.01, 0, 0)), camera.intrinsics)
    fit = [
        CameraPoint(
            sensor="fixed",
            frame=i % 2,
            point=str(i),
            point_frame="world",
            point_m=point,
            pixel_xy=px,
            split="fit",
            provenance=claim,
        )
        for i, (point, px) in enumerate(zip(points, pixels, strict=True))
    ]
    check = fit[0].model_copy(update={"frame": 2, "pixel_xy": (0, 0), "split": "check"})
    candidate = _refit(camera, rig, fit)
    assert candidate == _refit(camera, rig, [*fit, check])
    uv, _ = project(points, candidate.pose, candidate.intrinsics)
    assert np.linalg.norm(uv - pixels, axis=1).mean() < 1
