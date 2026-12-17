import io

import h5py
import numpy as np
import pytest
from PIL import Image

from demo2eval.adapters.datasets import camera_times, command_timeline, frame, read_episode
from demo2eval.domain.contracts import Claim
from demo2eval.domain.recording import HdfBindings
from demo2eval.runtime.provenance import digest


def recording(path, rate):
    with h5py.File(path, "w") as data:
        data["instruction"] = "Move the fixture."
        if rate:
            data["additional_info/frequency"] = rate
        for source in ["state", "action"]:
            data[f"{source}/armA_arm_joint_states"] = np.array([[0.1, 0.2], [0.3, 0.4]])
            data[f"{source}/armA_ee_joint_states"] = np.array([[0.8], [0.4]])
        raw = np.zeros((2, 24, 32, 3), np.uint8)
        raw[..., 0] = 190
        data["vision/front/colors"] = raw
        data["vision/front/colors"].attrs["color_order"] = "RGB"
        data["vision/front/shape"] = (24, 32, 3)
        buffer = io.BytesIO()
        Image.fromarray(raw[0]).save(buffer, format="JPEG")
        compressed = np.frombuffer(buffer.getvalue(), np.uint8)
        data["vision/tool_eye/colors"] = np.stack([compressed, compressed])
        data["vision/tool_eye/shape"] = (24, 32, 3)


def bindings(**kwargs):
    return HdfBindings(
        joints={"armA": ("shoulder", "elbow")},
        joint_unit="rad",
        gripper_unit="normalized_opening",
        provenance=Claim(kind="derived", source="fixture channel declaration"),
        **kwargs,
    )


@pytest.mark.parametrize("rate", [25, 30])
def test_adapter_preserves_variable_inventory_clocks_and_source_bytes(tmp_path, rate):
    path = tmp_path / "episode.hdf5"
    recording(path, rate)
    before = digest(path)
    bundle = read_episode(path, bindings=bindings())
    assert bundle.arms == ("armA",)
    assert {s.name for s in bundle.sensors} == {"front", "tool_eye"}
    assert all(s.model == "unknown" and s.intrinsics is None for s in bundle.sensors)
    assert np.array_equal(camera_times(bundle, "front"), [0, 1 / rate])
    assert frame(bundle, "front", 0)[0, 0, 0] == 190
    assert frame(bundle, "tool_eye", 1).shape == (24, 32, 3)
    timeline = command_timeline(bundle, "armA", "action")
    assert timeline.channels == ("shoulder", "elbow", "gripper0")
    assert timeline.units == ("rad", "rad", "normalized_opening")
    assert timeline.clock_kind == "relative_s"
    assert np.array_equal(timeline.sample(0.5 / rate), [0.1, 0.2, 0.8])
    assert np.array_equal(timeline.sample(1 / rate), [0.3, 0.4, 0.4])
    assert digest(path) == before
    mapped = bundle.model_copy(
        update={
            "streams": tuple(
                s.model_copy(
                    update={
                        "clock": s.clock.model_copy(
                            update={"scale_to_world": 1.25, "offset_s": 0.054}
                        )
                    }
                )
                if s.name == "front"
                else s
                for s in bundle.streams
            )
        }
    )
    np.testing.assert_array_equal(
        camera_times(mapped, "front"), np.array([0, 1 / rate]) * 1.25 + 0.054
    )


def test_encoded_color_binding_preserves_raw_bytes_and_versions_source_images(tmp_path):
    from demo2eval.adapters.datasets import frames
    from demo2eval.refinement.closeups import source_picture

    path, evidence = tmp_path / "episode.hdf5", tmp_path / "color-evidence.txt"
    recording(path, 30)
    evidence.write_text("Corresponding published frames establish reversed red and blue.")
    before = digest(path)
    original = read_episode(path, bindings=bindings())
    corrected = read_episode(
        path,
        bindings=bindings(
            encoded_color={
                "tool_eye": {
                    "order": "BGR",
                    "evidence": evidence,
                    "provenance": {"kind": "derived", "source": "paired recording frames"},
                }
            }
        ),
    )
    original_pixels = frame(original, "tool_eye", 0)
    corrected_pixels = frame(corrected, "tool_eye", 0)
    assert np.array_equal(original_pixels[..., ::-1], corrected_pixels)
    assert np.array_equal(frame(original, "front", 0), frame(corrected, "front", 0))
    with frames(corrected, "tool_eye") as stream:
        assert all(np.array_equal(image, corrected_pixels) for image in stream)
    assert source_picture(original, tmp_path, "tool_eye", 0) != source_picture(
        corrected, tmp_path, "tool_eye", 0
    )
    assert evidence in corrected.input_files
    assert digest(path) == before


def test_diagnostic_closeup_only_pairs_captured_source_indices(tmp_path):
    from demo2eval.refinement.agent import Closeup
    from demo2eval.refinement.closeups import capture_closeup

    path = tmp_path / "episode.hdf5"
    recording(path, 30)
    bundle = read_episode(path, bindings=bindings())
    trace, buffers = tmp_path / "replay.npz", tmp_path / "frames.npz"
    np.savez(trace, capture_front_indices=[1], capture_front_s=[0.034])
    np.savez(buffers, indices_front=[1], rgb_front=np.zeros((1, 24, 32, 3), dtype=np.uint8))
    candidate = tmp_path, {p.name: digest(p) for p in (trace, buffers)}
    output = tmp_path / "crop.jpg"
    request = Closeup(camera="front", source_frame=0, question="Where is the fixture?")
    original = capture_closeup(bundle, request, output, candidate)["pairs"][0]
    assert original == {
        "source_frame": 0,
        "source_s": 0.0,
        "candidate_status": "frame_not_captured",
    }
    pair = capture_closeup(
        bundle, request.model_copy(update={"source_frame": 1}), output, candidate
    )["pairs"][0]
    assert pair["candidate_capture_index"] == 0 and pair["candidate_s"] == 0.034


def test_multiview_video_export_encodes_all_hdf_views_and_preserves_original(tmp_path):
    import shutil

    import yaml

    from demo2eval.adapters.datasets import frames
    from demo2eval.rendering.media import export_comparison

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("video encoding tools are unavailable")
    raw = tmp_path / "original"
    raw.mkdir()
    source = raw / "episode.hdf5"
    recording(source, 25)
    mapping = bindings(episode="fixture")
    bundle = read_episode(source, bindings=mapping)
    before = digest(source)
    rollout = tmp_path / "native"
    rollout.mkdir()
    report = {
        "episode": "fixture",
        "duration_s": 0.04,
        "source_duration_s": 0.04,
        "diagnostic_until_s": None,
        "pose_injections_after_reset": 0,
        "task_outcome": {"success": True},
        "solver_settings": {"valid": True},
        "rigid_body_ccd": {"valid": True},
        "actuator_drive_types": {"arm": {"valid": True}},
    }
    (rollout / "replay.yaml").write_text(yaml.safe_dump(report))
    images, trace = {}, {}
    for camera in ("front", "tool_eye"):
        with frames(bundle, camera) as source_frames:
            images[f"rgb_{camera}"] = np.array(list(source_frames))
        images[f"indices_{camera}"] = np.arange(2)
        trace[f"capture_{camera}_indices"] = np.arange(2)
        trace[f"capture_{camera}_s"] = np.array([0, 0.04])
    np.savez_compressed(rollout / "frames.npz", **images)
    np.savez_compressed(rollout / "replay.npz", **trace)
    output = tmp_path / "exports/compare.mp4"
    result = export_comparison(
        source,
        rollout,
        rollout / "frames.npz",
        output,
        bindings=mapping,
        simulation=output.with_name("simulation.mp4"),
    )
    assert result["layout"] == {"columns": 2, "rows": 2}
    assert result["source_frames_per_view"] == 2 and not result["text_overlay"]
    assert result["videos"]["comparison"]["info"]["nb_frames"] == "2"
    assert result["output_fps"] == "25"
    assert result["videos"]["comparison"]["info"]["width"] == 64
    assert result["videos"]["comparison"]["info"]["height"] == 48
    assert digest(source) == before
    report["collision_cooking"] = {"valid": False, "replayable": True}
    (rollout / "replay.yaml").write_text(yaml.safe_dump(report))
    with pytest.raises(ValueError, match="audited complete rollout"):
        export_comparison(source, rollout, rollout / "frames.npz", output, bindings=mapping)
    with pytest.raises(ValueError, match="every distinct"):
        export_comparison(
            source, rollout, rollout / "frames.npz", output, bindings=mapping, views=("front",)
        )
    with pytest.raises(ValueError, match="outside the original"):
        export_comparison(
            source, rollout, rollout / "frames.npz", raw / "bad.mp4", bindings=mapping
        )


def test_init_binds_a_new_arm_without_inventing_a_scene(tmp_path):
    import json

    import yaml

    from demo2eval.cli.app import main

    source = tmp_path / "episode.hdf5"
    recording(source, 25)
    mapping = tmp_path / "bindings.yaml"
    mapping.write_text(bindings().model_dump_json())
    description = tmp_path / "robot.yaml"
    for name in ("model.urdf", "model.usd"):
        (tmp_path / name).touch()
    robot = dict(
        family="demo",
        urdf="model.urdf",
        usd="model.usd",
        base_link="base",
        tool_link="tip",
        arm_joints=["shoulder", "elbow"],
        fingers=[dict(joint="finger", closed=0, open=0.04)],
        tool_offset_m=[0] * 3,
        provenance=dict(kind="estimated", source="nominal example"),
    )
    description.write_text(yaml.safe_dump(robot))
    output = tmp_path / "draft"
    args = [
        "init",
        str(source),
        "--bindings",
        str(mapping),
        "--embodiment",
        str(description),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert json.loads((output / "intake.json").read_bytes())["hardware"]["family"] == "demo"
    data = yaml.safe_load((output / "scene.draft.yaml").read_bytes())
    assert data["physics_dt_s"] == 0.002
    assert data["robots"][0]["initial_joint_rad"] == [0.1, 0.2]
    assert data["task"] is None and not (output / "case.yaml").exists()
    assert main(args) == 1
    description.write_text(yaml.safe_dump(dict(robot, arm_joints=["elbow", "shoulder"])))
    assert main([*args[:-1], str(tmp_path / "bad")]) == 1
    assert not (tmp_path / "bad").exists()


def test_read_case_checks_the_recorded_identity(tmp_path):
    from demo2eval.adapters import datasets

    source = tmp_path / "episode.hdf5"
    recording(source, 25)
    mapping = tmp_path / "bindings.yaml"
    mapping.write_text(bindings().model_dump_json())
    episode = datasets.read_episode(source, bindings=mapping)
    assert datasets.read_case(source, episode.episode, bindings=mapping) == episode
    with pytest.raises(ValueError, match="differs from scene"):
        datasets.read_case(source, "another-episode", bindings=mapping)
