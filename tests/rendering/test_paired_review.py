"""A failed replay still gives the reviewer matched, explicitly identified pixels."""

from types import SimpleNamespace

import numpy as np
import pytest

from demo2eval.rendering.media import paired_review


def test_complete_video_produces_bound_review_without_duplicate_rgb_buffers(tmp_path, monkeypatch):
    from demo2eval.simulation.replay import VideoWriter

    raw, rollout = tmp_path / "raw", tmp_path / "native"
    raw.mkdir()
    rollout.mkdir()
    writer = VideoWriter(rollout / "top.mp4", (64, 48), 10)
    for index in range(10):
        writer.write(np.full((48, 64, 3), index * 15, np.uint8))
    writer.close()
    stamps = np.arange(10) * 0.1 + 0.001
    np.savez(
        rollout / "replay.npz",
        origin_unix_ns=123,
        capture_top_s=stamps,
        capture_top_indices=np.arange(10),
    )
    bundle = SimpleNamespace(root=raw, episode="fit")
    seen = []

    def source_frame(_bundle, _camera, index):
        seen.append(index)
        return np.full((48, 64, 3), index * 15, np.uint8)

    monkeypatch.setattr("demo2eval.adapters.datasets.frame", source_frame)
    monkeypatch.setattr("demo2eval.adapters.datasets.camera_times", lambda *_: np.arange(10) * 0.1)
    result = paired_review(bundle, rollout, ("top",), tmp_path / "review")
    assert result["available"] and result["rgb_capture"] == "complete-video"
    assert seen == list(np.unique(np.linspace(0, 9, 8).astype(int)))
    assert result["views"][-1]["pairs"][-1]["source_frame"] == 9
    assert result["views"][-1]["pairs"][-1]["native_s"] == stamps[-1]


def test_sparse_capture_pairs_actual_source_indices_not_requested_times(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    rollout = tmp_path / "native"
    rollout.mkdir()
    bundle = SimpleNamespace(root=raw, episode="fit")
    indices = np.array([1, 4, 9])
    times = np.array([0.101, 0.401, 0.901])
    np.savez(
        rollout / "frames.npz", rgb_top=np.zeros((3, 48, 64, 3), np.uint8), indices_top=indices
    )
    np.savez(rollout / "replay.npz", origin_unix_ns=np.array(123), capture_top_s=times)
    seen = []

    def source_frame(_bundle, camera, index):
        seen.append(index)
        return np.full((48, 64, 3), index, np.uint8)

    monkeypatch.setattr("demo2eval.adapters.datasets.frame", source_frame)
    monkeypatch.setattr("demo2eval.adapters.datasets.camera_times", lambda *_: np.arange(10) * 0.1)
    result = paired_review(bundle, rollout, ("top",), tmp_path / "review")
    assert seen == [1, 4, 9]
    assert [p["source_frame"] for p in result["views"][0]["pairs"]] == [1, 4, 9]
    assert result["views"][0]["pairs"][1]["source_s"] == 0.4
    assert result["views"][0]["pairs"][1]["native_s"] == 0.401
    assert result["available"] and len(result["images"]) == 1
    assert "28px header" in result["layout"]
    with pytest.raises(ValueError, match="outside original"):
        paired_review(bundle, rollout, ("top",), raw / "forbidden")


def test_contact_event_uses_nearest_source_clock_without_entering_cv_samples(tmp_path, monkeypatch):
    rollout = tmp_path / "native"
    rollout.mkdir()
    source = tmp_path / "raw"
    source.mkdir()
    bundle = SimpleNamespace(root=source, episode="fit")
    np.savez(rollout / "frames.npz", rgb_top=np.zeros((2, 48, 64, 3), np.uint8), indices_top=[0, 9])
    np.savez(rollout / "replay.npz", origin_unix_ns=123, capture_top_s=[0.0, 0.9])
    np.savez(
        rollout / "event-frames.npz",
        names=["first_robot_contact"],
        times_s=[0.452],
        rgb_top=np.ones((1, 48, 64, 3), np.uint8),
    )
    monkeypatch.setattr(
        "demo2eval.adapters.datasets.frame", lambda *_: np.zeros((48, 64, 3), np.uint8)
    )
    monkeypatch.setattr("demo2eval.adapters.datasets.camera_times", lambda *_: np.arange(10) * 0.1)
    result = paired_review(bundle, rollout, ("top",), tmp_path / "review")
    assert len(result["images"]) == 2
    pair = result["views"][1]["pairs"][0]
    assert pair["source_frame"] == 5 and pair["source_s"] == 0.5 and pair["native_s"] == 0.452
    assert "separate from CV" in result["views"][1]["scope"]
    assert len(result["views"][0]["pairs"]) == 2


def test_sparse_preview_over_full_capture_preserves_original_clock_slots(tmp_path, monkeypatch):
    rollout, raw = tmp_path / "native", tmp_path / "raw"
    rollout.mkdir()
    raw.mkdir()
    selected = np.array([0, 4, 9])
    np.savez(
        rollout / "frames.npz", rgb_top=np.zeros((3, 48, 64, 3), np.uint8), indices_top=selected
    )
    np.savez(
        rollout / "replay.npz",
        origin_unix_ns=123,
        capture_top_indices=np.arange(10),
        capture_top_s=np.arange(10) / 10 + 0.001,
    )
    monkeypatch.setattr(
        "demo2eval.adapters.datasets.frame", lambda *_: np.zeros((48, 64, 3), np.uint8)
    )
    monkeypatch.setattr("demo2eval.adapters.datasets.camera_times", lambda *_: np.arange(10) / 10)
    result = paired_review(
        SimpleNamespace(root=raw, episode="fit"), rollout, ("top",), tmp_path / "review"
    )
    pairs = result["views"][0]["pairs"]
    assert [p["source_frame"] for p in pairs] == [0, 4, 9]
    assert [p["native_capture_index"] for p in pairs] == [0, 4, 9]
    assert [p["native_s"] for p in pairs] == [0.001, 0.401, 0.901]


def test_later_actor_events_and_overview_pages_survive_early_contact(tmp_path, monkeypatch):
    from PIL import Image

    rollout, raw = tmp_path / "native", tmp_path / "raw"
    rollout.mkdir()
    raw.mkdir()
    bundle = SimpleNamespace(root=raw, episode="fit")
    indices = np.arange(12)
    np.savez(
        rollout / "frames.npz",
        rgb_top=np.zeros((12, 48, 64, 3), np.uint8),
        indices_top=indices,
    )
    np.savez(
        rollout / "replay.npz",
        origin_unix_ns=123,
        capture_top_s=indices.astype(float),
        robot_names=["left", "right"],
    )
    names = [
        "left:first_contact",
        "left:first_contact_release",
        "right:first_contact",
        "right:first_contact_release",
        "task_success",
    ]
    np.savez(
        rollout / "event-frames.npz",
        names=names,
        times_s=[1.0, 1.1, 9.7, 10.2, 10.8],
        rgb_top=np.zeros((5, 48, 64, 3), np.uint8),
    )
    monkeypatch.setattr(
        "demo2eval.adapters.datasets.frame", lambda *_: np.zeros((48, 64, 3), np.uint8)
    )
    monkeypatch.setattr(
        "demo2eval.adapters.datasets.camera_times", lambda *_: indices.astype(float)
    )
    result = paired_review(bundle, rollout, ("top",), tmp_path / "review")
    overview = result["views"][:2]
    assert sum(len(v["pairs"]) for v in overview) == 8
    assert overview[-1]["pairs"][-1]["native_s"] == 11.0
    assert all(Image.open(v["image"]).width <= 2048 for v in overview)
    assert [p["event"] for p in result["views"][-1]["pairs"]] == names
    assert result["views"][-1]["pairs"][2]["native_s"] == 9.7
