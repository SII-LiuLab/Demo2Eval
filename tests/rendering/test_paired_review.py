"""Matched frame identity across full video, sparse capture and physical events."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from demo2eval.adapters import datasets
from demo2eval.rendering.media import paired_review
from demo2eval.simulation.replay import VideoWriter


@pytest.fixture
def capture(tmp_path, monkeypatch):
    native = tmp_path / "native"
    native.mkdir()
    bundle = SimpleNamespace(root=tmp_path / "raw", episode="fit")
    bundle.root.mkdir()
    seen = []

    def frame(bundle, camera, i):
        seen.append(i)
        return np.full((48, 64, 3), i * 15, np.uint8)

    monkeypatch.setattr(datasets, "frame", frame)

    def read(indices, *, full=False, events=None, hz=10, n=10, video=False):
        times = np.arange(n) / hz
        monkeypatch.setattr(datasets, "camera_times", lambda *_: times)
        samples = np.arange(n) if full else indices
        trace = dict(origin_unix_ns=123, capture_top_s=times[samples] + (0.001 if hz == 10 else 0))
        if full:
            trace.update(capture_top_indices=samples)
        if video:
            writer = VideoWriter(native / "top.mp4", (64, 48), hz)
            for i in samples:
                writer.write(np.full((48, 64, 3), i * 15, np.uint8))
            writer.close()
        else:
            rgb = np.zeros((len(indices), 48, 64, 3), np.uint8)
            np.savez(native / "frames.npz", rgb_top=rgb, indices_top=indices)
        if events:
            trace.update(robot_names=["left", "right"])
            rgb = np.zeros((len(events), 48, 64, 3), np.uint8)
            np.savez(
                native / "event-frames.npz",
                names=list(events),
                times_s=list(events.values()),
                rgb_top=rgb,
            )
        np.savez(native / "replay.npz", **trace)
        return paired_review(bundle, native, ("top",), tmp_path / "review")

    return read, seen, bundle, native


def test_complete_video_produces_bound_review_without_duplicate_rgb_buffers(capture):
    read, seen, *_ = capture
    result = read([], full=True, video=True)
    assert result["available"] and result["rgb_capture"] == "complete-video"
    assert seen == list(np.linspace(0, 9, 8).astype(int))
    end = result["views"][-1]["pairs"][-1]
    assert end["source_frame"] == 9 and end["native_s"] == 0.901


@pytest.mark.parametrize("full,indices", [(False, [1, 4, 9]), (True, [0, 4, 9])])
def test_sparse_preview_keeps_source_clock(capture, full, indices):
    read, seen, bundle, native = capture
    result = read(indices, full=full)
    pairs = result["views"][0]["pairs"]
    assert seen == indices == [p["source_frame"] for p in pairs]
    assert [p["native_s"] for p in pairs] == pytest.approx([i / 10 + 0.001 for i in indices])
    assert pairs[1]["source_s"] == 0.4
    if full:
        assert [p["native_capture_index"] for p in pairs] == indices
    assert result["available"] and len(result["images"]) == 1
    assert "28px header" in result["layout"]
    with pytest.raises(ValueError, match="outside original"):
        paired_review(bundle, native, ("top",), bundle.root / "forbidden")


def test_contact_event_uses_nearest_source_clock_without_entering_cv_samples(capture):
    result = capture[0]([0, 9], events={"first_robot_contact": 0.452})
    assert len(result["images"]) == len(result["views"][0]["pairs"]) == 2
    event = result["views"][1]
    pair = event["pairs"][0]
    assert (pair["source_frame"], pair["source_s"], pair["native_s"]) == (5, 0.5, 0.452)
    assert "separate from CV" in event["scope"]


def test_later_actor_events_and_overview_pages_survive_early_contact(capture):
    names = [
        f"{arm}:first_contact{suffix}" for arm in ("left", "right") for suffix in ("", "_release")
    ]
    names.append("task_success")
    events = dict(zip(names, [1.0, 1.1, 9.7, 10.2, 10.8], strict=True))
    result = capture[0](np.arange(12), events=events, hz=1, n=12)
    overview = result["views"][:2]
    assert sum(len(v["pairs"]) for v in overview) == 8
    assert overview[-1]["pairs"][-1]["native_s"] == 11.0
    assert all(Image.open(v["image"]).width <= 2048 for v in overview)
    assert [p["event"] for p in result["views"][-1]["pairs"]] == names
    assert result["views"][-1]["pairs"][2]["native_s"] == 9.7
