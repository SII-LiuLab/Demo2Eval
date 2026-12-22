"""Unit tests for DirectPolicyEnvironment video naming, remote host, and full layout checks."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml

from demo2eval.adapters.datasets import video as video_module
from demo2eval.reconstruction import layout as layout_module
from demo2eval.simulation import audit as audit_module
from demo2eval.simulation import policy as policy_module
from demo2eval.simulation.direct_policy import DirectPolicyEnvironment


class _FakeVideoWriter:
    def __init__(self, path: Path, size, fps, *, comparison=False):
        del size, fps, comparison
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames = 0
        self.closed = False

    def write(self, image):
        self.frames += 1

    def close(self):
        self.closed = True
        self.path.write_bytes(b"fake-mp4")


class _FakeAudit:
    def __init__(self, _env):
        self.writes = []
        self.binding_report = {"valid": True}

    def close(self):
        pass


class _FakeTask:
    def __init__(self, sensors=("top", "left")):
        self.spec = SimpleNamespace(
            physics_dt_s=0.004,
            sensors=tuple(SimpleNamespace(name=name) for name in sensors),
            robots=(),
            task=SimpleNamespace(name="test", objects=()),
            render=None,
        )
        self.obs_manager = SimpleNamespace(collect_freq=25.0, quantized_control=False)
        self.sim_config = SimpleNamespace(render_interval=1)
        self.camera_manager = SimpleNamespace(
            camera_names=[[f"camera_{i}" for i in range(len(sensors))]],
            cameras=[[SimpleNamespace(get_frequency=lambda: 25.0) for _ in sensors]],
        )
        self.elapsed_s = 0.04
        self.policy_states = [[0.0]]
        self.policy_actions = [[0.0]]
        self.policy_trace = [[0.0, 0.04, 0.0, 0.04, 0.01, 0, 0]]
        self.policy_exchange = {"observations": 1, "actions": 1, "model_requests": 1}
        self.sim = SimpleNamespace(
            cfg=SimpleNamespace(decimation=1),
            sim=SimpleNamespace(
                current_time=0.04,
                get_physics_dt=lambda: 0.004,
                cfg=SimpleNamespace(render_interval=1),
            ),
        )

    def reset(self, seed=None):
        del seed

    def observation(self):
        frame = np.zeros((16, 20, 3), dtype=np.uint8)
        return [
            {
                "vision": {
                    sensor.name: {
                        "color": frame,
                        "intrinsic_matrix": np.eye(3),
                        "camera_to_world_m_xyzw": np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                    }
                    for sensor in self.spec.sensors
                },
                "state": {"left_arm_joint_state": np.zeros(6)},
            }
        ]

    def bodies(self):
        return {}

    def evaluate(self):
        return {"terminated": True, "truncated": False, "success": True, "reason": "done"}

    def close(self):
        pass


class _FakeClient:
    def call(self, func_name, **kwargs):
        del kwargs
        if func_name == "get_stats":
            return {"policy": "hold"}
        return None

    def close(self):
        pass


def test_direct_policy_video_names_match_policy_evaluate_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(video_module, "VideoWriter", _FakeVideoWriter)
    monkeypatch.setattr(audit_module, "PhysicsAudit", _FakeAudit)
    monkeypatch.delenv("DEMO2EVAL_POLICY_CONFIG", raising=False)
    monkeypatch.delenv("DEMO2EVAL_LAYOUT_CHECK", raising=False)
    monkeypatch.setenv("DEMO2EVAL_RECORD_VIDEO", "1")

    task = _FakeTask(sensors=("top", "left"))
    config = SimpleNamespace(eval_cfg={"record_video": True})

    def driver(env, _client):
        env.get_obs()
        env._outcome = {"terminated": True, "truncated": False, "success": True}
        env.end_flag[0] = True

    env = DirectPolicyEnvironment(task, _FakeClient(), config, tmp_path, driver)
    output = tmp_path / "report.yaml"
    policy_module.evaluate(env, output)

    report = yaml.safe_load(output.read_text())
    assert report["videos"] == [
        str(tmp_path / "policy_camera_0.mp4"),
        str(tmp_path / "policy_camera_1.mp4"),
    ]
    assert report["video_views"] == {
        "top": str(tmp_path / "policy_camera_0.mp4"),
        "left": str(tmp_path / "policy_camera_1.mp4"),
    }
    assert (tmp_path / "policy_camera_0.mp4").is_file()
    assert (tmp_path / "policy_camera_1.mp4").is_file()


def test_policy_evaluate_delegates_layout_check_with_directions_and_additional_views(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audit_module, "PhysicsAudit", _FakeAudit)
    monkeypatch.delenv("DEMO2EVAL_POLICY_CONFIG", raising=False)
    monkeypatch.setenv("DEMO2EVAL_RECORD_VIDEO", "0")

    masks = tmp_path / "masks.npz"
    masks.write_bytes(b"placeholder")
    check_path = tmp_path / "layout-check.yaml"
    check_path.write_text(
        yaml.safe_dump(
            {
                "camera": "top",
                "masks": str(masks),
                "tolerance_px": 12.0,
                "directions": {
                    "bottle": {
                        "local_points_m": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]],
                        "pixels_xy": [[10.0, 10.0], [10.0, 20.0]],
                        "tolerance_deg": 10.0,
                        "provenance": {"kind": "measured", "source": "unit-test"},
                    }
                },
                "additional_views": [{"camera": "left", "masks": str(masks)}],
            }
        )
    )
    monkeypatch.setenv("DEMO2EVAL_LAYOUT_CHECK", str(check_path))

    seen = {}

    def fake_audit_layout_check(spec, check, evidence):
        seen["spec"] = spec
        seen["check"] = check
        seen["evidence"] = evidence
        return {"accepted": False, "objects": {"bottle": {"direction_error_deg": 45.0}}}

    monkeypatch.setattr(layout_module, "audit_layout_check", fake_audit_layout_check)

    task = _FakeTask(sensors=("top", "left"))
    config = SimpleNamespace(eval_cfg={"record_video": False})
    env = DirectPolicyEnvironment(task, _FakeClient(), config, tmp_path, lambda *_: None)

    with pytest.raises(ValueError, match="frozen projection tolerance"):
        policy_module.evaluate(env, tmp_path / "report.yaml")

    assert seen["check"].camera == "top"
    assert "bottle" in seen["check"].directions
    assert len(seen["check"].additional_views) == 1
    assert (tmp_path / "layout-check.yaml").is_file()


def test_create_fixture_environment_preserves_remote_policy_hostname(tmp_path, monkeypatch):
    endpoint_path = tmp_path / "endpoint.yaml"
    endpoint_path.write_text(
        yaml.safe_dump(
            {
                "name": "remote-joint",
                "url": "ws://10.20.30.40:18766",
                "action_format": "chunk",
                "target_interpolation": "dojo_ramp",
                "control_hz": 25.0,
            }
        )
    )
    monkeypatch.setenv("DEMO2EVAL_POLICY_CONFIG", str(endpoint_path))

    captured = {}
    fake_native_eval = ModuleType("src.eval_client.eval_env")
    fake_native_eval.TARGET_INTERPOLATION_MODES = ("dojo_ramp", "direct")

    def fake_create_eval_env(cfg, app):
        del app
        captured["deploy_cfg"] = dict(cfg.deploy_cfg)
        return SimpleNamespace()

    fake_native_eval.create_eval_env = fake_create_eval_env
    src_pkg = ModuleType("src")
    eval_pkg = ModuleType("src.eval_client")
    monkeypatch.setitem(sys.modules, "src", src_pkg)
    monkeypatch.setitem(sys.modules, "src.eval_client", eval_pkg)
    monkeypatch.setitem(sys.modules, "src.eval_client.eval_env", fake_native_eval)

    class _CfgDict(dict):
        pass

    config = SimpleNamespace(
        eval_cfg=SimpleNamespace(
            observation=SimpleNamespace(collect_freq=25.0),
            update=lambda d: None,
        ),
        deploy_cfg=_CfgDict(),
    )

    _, server = policy_module.create_fixture_environment(config, object(), tmp_path, tmp_path)
    assert server is None
    assert captured["deploy_cfg"]["host"] == "10.20.30.40"
    assert captured["deploy_cfg"]["port"] == 18766
    assert captured["deploy_cfg"]["policy_server_url"] == "ws://10.20.30.40:18766"
