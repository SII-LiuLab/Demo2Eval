import numpy as np
import pytest

from demo2eval.domain.contracts import Claim, ClockSpec


def test_visible_boundary_is_symmetric_and_absent_objects_remain_unknown():
    from demo2eval.rendering.metrics import boundary_error

    a = np.zeros((40, 40), bool)
    a[10:20, 10:20] = True
    b = np.roll(a, 4, axis=1)
    assert boundary_error(a, a) == 0
    assert boundary_error(a, b) == pytest.approx(boundary_error(b, a))
    assert boundary_error(a, b) > 0
    assert boundary_error(a, np.zeros_like(a)) is None


def test_selected_view_evaluation_never_decodes_or_reads_the_withheld_stream(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import demo2eval.rendering.metrics as visual

    epoch = 1_790_000_000_000_000_000
    clock = tmp_path / "clock.npy"
    np.save(clock, epoch + np.arange(3, dtype=np.int64) * 33_000_000)
    selected = SimpleNamespace(
        kind="rgb",
        name="fit",
        resource=tmp_path / "raw.mp4",
        timestamps=clock,
        clock=ClockSpec(
            name="fixture", unit="unix_ns", provenance=Claim(kind="measured", source="fixture")
        ),
        samples=3,
    )
    withheld = SimpleNamespace(
        kind="rgb",
        name="held",
        resource=tmp_path / "must-not-read",
        timestamps=tmp_path / "unavailable-clock",
        samples=3,
    )
    evidence = SimpleNamespace(episode="case", streams=(selected, withheld), adapter="npy-mp4-v1")
    monkeypatch.setattr(visual, "read_episode", lambda *args, **kwargs: evidence)
    (tmp_path / "fit.mp4").write_bytes(b"simulated video fixture")
    image = np.full((16, 20, 3), 100, np.uint8)

    @contextmanager
    def videos(path):
        assert path.name in {"raw.mp4", "fit.mp4"}
        yield iter([image] * 3)

    monkeypatch.setattr(visual, "video_frames", videos)
    monkeypatch.setattr(
        visual,
        "recording_frames",
        lambda bundle, name: videos(next(s.resource for s in bundle.streams if s.name == name)),
    )
    np.savez_compressed(
        tmp_path / "replay.npz", origin_unix_ns=epoch, capture_fit_s=np.arange(3) * 0.033
    )
    report = visual.score_rollout(
        tmp_path, tmp_path, tmp_path / "score.yaml", reference_views=("fit",)
    )
    assert report["selection_complete"] and not report["all_views"]
    assert report["withheld_views"] == ["held"]
    assert set(report["views"]) == {"fit"}


def test_instance_motion_detects_identity_swaps_and_separates_unknown_from_uncaptured(tmp_path):
    from types import SimpleNamespace

    import yaml

    from demo2eval.rendering.metrics import instance_motion
    from demo2eval.runtime.provenance import digest

    video = tmp_path / "source.mp4"
    video.write_bytes(b"source identity fixture")
    bundle = SimpleNamespace(
        episode="demo",
        streams=(SimpleNamespace(name="eye", kind="rgb", resource=video, samples=3),),
    )
    reference, semantic = tmp_path / "reference.npz", tmp_path / "semantic.npz"
    left = np.zeros((2, 6), bool)
    left[:, 1:3] = True
    right = np.zeros((2, 6), bool)
    right[:, 4:6] = True
    np.savez_compressed(
        reference,
        version="instance-masks-1",
        episode="demo",
        kind="estimated",
        sensor=["eye"] * 4,
        frame=[0, 0, 1, 2],
        object=["a", "b", "a", "a"],
        visibility=["visible", "partial", "visible", "unknown"],
        source_sensors=["eye"],
        source_sha256=[digest(video)],
        m_0=left,
        m_1=right,
        m_2=left,
    )
    (tmp_path / "replay.yaml").write_text(yaml.safe_dump({"episode": "demo"}))
    for swapped in [False, True]:
        labels = left.astype(np.uint16) * (2 if swapped else 1)
        labels += right.astype(np.uint16) * (1 if swapped else 2)
        np.savez_compressed(
            semantic,
            instances=["a", "b"],
            indices_eye=[0, 2],
            instances_eye=np.stack([labels, labels]),
        )
        report, trace = instance_motion(bundle, reference, tmp_path)
        assert report["observed"] == 2 and report["unknown"] == 1 and report["uncaptured"] == 1
        assert report["objects"]["a"]["eye"]["iou_mean"] == (0 if swapped else 1)
        assert trace["frame"].tolist() == [0, 0]
    np.savez_compressed(
        semantic,
        instances=["a", "b"],
        indices_eye=[0, 2],
        instances_eye=np.zeros((2, 2, 6), np.uint16),
    )
    report, trace = instance_motion(bundle, reference, tmp_path)
    assert report["objects"]["a"]["eye"]["missing_in_simulation"] == 1
    assert report["objects"]["a"]["eye"]["iou_mean"] == 0
    assert np.isnan(trace["rendered_centroid_px"]).all()
    video.write_bytes(b"different source")
    with pytest.raises(ValueError, match="source video failed"):
        instance_motion(bundle, reference, tmp_path)
