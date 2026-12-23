"""Unit tests for mounted camera USD link resolution and native progress heartbeats."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from demo2eval.simulation import progress, state
from demo2eval.simulation.links import resolve_mounted_cameras


class _FakePrim:
    def __init__(
        self,
        path: str,
        *,
        rigid_body: bool = False,
        xformable: bool = True,
        gprim: bool = False,
        valid: bool = True,
        instance: bool = False,
        proxy: bool = False,
    ):
        self._path = path
        self._rigid_body = rigid_body
        self._xformable = xformable
        self._gprim = gprim
        self._valid = valid
        self._instance = instance
        self._proxy = proxy

    def IsValid(self) -> bool:
        return self._valid

    def IsActive(self) -> bool:
        return self._valid

    def IsInstance(self) -> bool:
        return self._instance

    def IsInstanceProxy(self) -> bool:
        return self._proxy

    def GetName(self) -> str:
        return self._path.rsplit("/", 1)[-1]

    def GetPath(self) -> str:
        return self._path

    def HasAPI(self, api) -> bool:
        return api == "RigidBodyAPI" and self._rigid_body

    def IsA(self, schema) -> bool:
        return schema == "Gprim" and self._gprim


class _FakeStage:
    def __init__(self, prims: list[_FakePrim]):
        self._prims = {prim.GetPath(): prim for prim in prims}

    def GetPrimAtPath(self, path: str):
        return self._prims.get(path)

    def subtree(self, root: _FakePrim) -> list[_FakePrim]:
        prefix = root.GetPath() + "/"
        return [
            prim
            for path, prim in self._prims.items()
            if path == root.GetPath() or path.startswith(prefix)
        ]


@pytest.fixture
def fake_pxr(monkeypatch):
    def install(stage: _FakeStage):
        pxr = ModuleType("pxr")
        pxr.Usd = SimpleNamespace(PrimRange=stage.subtree)
        pxr.UsdPhysics = SimpleNamespace(RigidBodyAPI="RigidBodyAPI")
        pxr.UsdGeom = SimpleNamespace(
            Gprim="Gprim",
            Xformable=lambda prim: bool(prim and prim._xformable),
        )
        monkeypatch.setitem(sys.modules, "pxr", pxr)

    return install


def test_resolve_mounted_cameras_exact_direct_nested_and_xform_fallback(fake_pxr):
    prefix = "/World/envs/env_0"
    stage = _FakeStage(
        [
            _FakePrim(f"{prefix}/robot0"),
            _FakePrim(f"{prefix}/robot0/root_joint/link_6", rigid_body=True),
            _FakePrim(f"{prefix}/robot1"),
            _FakePrim(f"{prefix}/robot1/wrist_link", rigid_body=True),
            _FakePrim(f"{prefix}/robot2"),
            _FakePrim(f"{prefix}/robot2/arm/nested/tool_frame", rigid_body=True),
            _FakePrim(f"{prefix}/robot3"),
            _FakePrim(f"{prefix}/robot3/base_mount", rigid_body=False, xformable=True),
            _FakePrim(f"{prefix}/robot3/visuals/base_mount", rigid_body=False, gprim=True),
        ]
    )
    fake_pxr(stage)
    cfg = {
        "cam_exact": {"camera": {"mount_link": "/robot0/root_joint/link_6/"}},
        "cam_direct": {"camera": {"mount_link": "robot1/root_joint/wrist_link"}},
        "cam_nested": {"camera": {"mount_link": "robot2/root_joint/tool_frame"}},
        "cam_xform": {"camera": {"mount_link": "robot3/root_joint/base_mount"}},
        "cam_fixed": {"camera": {"position": [0, 0, 1]}},
        "meta": "ignored",
    }

    resolved = resolve_mounted_cameras(stage, cfg)
    assert resolved == {
        "cam_exact": "robot0/root_joint/link_6",
        "cam_direct": "robot1/wrist_link",
        "cam_nested": "robot2/arm/nested/tool_frame",
        "cam_xform": "robot3/base_mount",
    }
    assert cfg["cam_exact"]["camera"]["mount_link"] == "robot0/root_joint/link_6"
    assert cfg["cam_direct"]["camera"]["mount_link"] == "robot1/wrist_link"
    assert cfg["cam_nested"]["camera"]["mount_link"] == "robot2/arm/nested/tool_frame"
    assert cfg["cam_xform"]["camera"]["mount_link"] == "robot3/base_mount"


def test_resolve_mounted_cameras_rejects_ambiguous_invalid_and_missing(fake_pxr):
    prefix = "/World/envs/env_0"
    stage = _FakeStage(
        [
            _FakePrim(f"{prefix}/robot0"),
            _FakePrim(f"{prefix}/robot0/a/link_6", rigid_body=True),
            _FakePrim(f"{prefix}/robot0/b/link_6", rigid_body=True),
            _FakePrim(f"{prefix}/robot1"),
            _FakePrim(f"{prefix}/robot1/visuals/link_6", rigid_body=False, xformable=True),
        ]
    )
    fake_pxr(stage)

    with pytest.raises(ValueError, match="ambiguous"):
        resolve_mounted_cameras(stage, {"cam": {"camera": {"mount_link": "robot0/root/link_6"}}})

    with pytest.raises(ValueError, match="not found"):
        resolve_mounted_cameras(stage, {"cam": {"camera": {"mount_link": "robot1/root/link_6"}}})

    with pytest.raises(ValueError, match="robot and link name"):
        resolve_mounted_cameras(stage, {"cam": {"camera": {"mount_link": "link_6"}}})


def test_exact_xform_wins_over_same_named_rigid_body(fake_pxr):
    root = "/World/envs/env_0/robot0"
    stage = _FakeStage(
        [
            _FakePrim(root),
            _FakePrim(f"{root}/root_joint/wrist"),
            _FakePrim(f"{root}/wrist", rigid_body=True),
        ]
    )
    fake_pxr(stage)
    cfg = {"camera_0": {"camera": {"mount_link": "robot0/root_joint/wrist"}}}
    assert resolve_mounted_cameras(stage, cfg) == {"camera_0": "robot0/root_joint/wrist"}
    assert cfg["camera_0"]["camera"]["mount_link"] == "robot0/root_joint/wrist"


@pytest.mark.parametrize(
    "direct,nested", [(True, True), (True, False), (False, True), (False, False)]
)
def test_shorter_path_does_not_break_fallback_ties(fake_pxr, direct, nested):
    root = "/World/envs/env_0/robot0"
    stage = _FakeStage(
        [
            _FakePrim(root),
            _FakePrim(f"{root}/wrist", rigid_body=direct),
            _FakePrim(f"{root}/arm/wrist", rigid_body=nested),
        ]
    )
    fake_pxr(stage)
    cfg = {"camera_0": {"camera": {"mount_link": "robot0/root_joint/wrist"}}}
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_mounted_cameras(stage, cfg)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("kind", ["proxy", "instance"])
def test_cannot_author_cameras_on_instances(fake_pxr, exact, kind):
    root = "/World/envs/env_0/robot0"
    stage = _FakeStage(
        [
            _FakePrim(root),
            _FakePrim(f"{root}/arm/wrist", rigid_body=True, **{kind: True}),
        ]
    )
    fake_pxr(stage)
    link = "robot0/arm/wrist" if exact else "robot0/root_joint/wrist"
    with pytest.raises(ValueError, match="camera_0"):
        resolve_mounted_cameras(stage, {"camera_0": {"camera": {"mount_link": link}}})


class _Tensor(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _environment(stage, mount, get_world_pose):
    root = "/World/envs/env_0/robot0"
    key = SimpleNamespace(
        joint_names=["joint", "finger"],
        body_names=["wrist"],
        root_physx_view=SimpleNamespace(prim_paths=[root], link_paths=[[f"{root}/wrist"]]),
        data=SimpleNamespace(
            joint_pos=np.zeros((1, 2)).view(_Tensor),
            body_pos_w=np.zeros((1, 1, 3)).view(_Tensor),
            body_quat_w=np.array([[[1, 0, 0, 0]]]).view(_Tensor),
        ),
    )
    robot = SimpleNamespace(
        name="left", joints=["joint"], initial_joint_rad=[0], initial_gripper=[0]
    )
    sensor = SimpleNamespace(
        motion="mounted",
        mount="left/wrist",
        pose=SimpleNamespace(position_m=(0.03, 0, 0), quaternion_xyzw=(0, 0, 0, 1)),
    )
    return SimpleNamespace(
        stage=stage,
        camera_mount_paths={"camera_0": mount},
        spec=SimpleNamespace(robots=[robot], sensors=[sensor]),
        robot_manager=SimpleNamespace(
            robot_key=[key], robot_list=[SimpleNamespace(gripper_joint_indices=[1])]
        ),
        embodiments=[SimpleNamespace(targets=lambda _: ({"finger": 0}, None), fingers=[])],
        camera_manager=SimpleNamespace(
            camera_names=[["camera_0"]], cameras=[[SimpleNamespace(get_world_pose=get_world_pose)]]
        ),
    )


@pytest.mark.parametrize("frame_name", ["wrist", "tool_frame"])
def test_reset_uses_resolved_frame_with_or_without_a_same_named_body(monkeypatch, frame_name):
    root = "/World/envs/env_0/robot0"
    frame = f"{root}/arm/{frame_name}"
    rotation = Rotation.from_euler("z", 90, degrees=True)
    calls = []

    def read_frame(stage, path):
        calls.append(path)
        return np.array([0.1, 0, 0]), rotation

    monkeypatch.setattr(state, "_usd_mount_pose", read_frame)
    pose = ([0.1, 0.03, 0], rotation.as_quat()[[3, 0, 1, 2]])
    env = _environment(None, frame, lambda camera_axes: pose)
    env.spec.sensors[0].mount = f"left/{frame_name}"
    errors = state.initial_errors(env)
    assert errors["camera_position_max_m"] < 1e-8
    assert errors["camera_rotation_max_rad"] < 1e-8
    env.camera_mount_paths["camera_0"] = f"{root}/wrist"
    env.spec.sensors[0].mount = "left/wrist"
    assert state.initial_errors(env)["camera_position_max_m"] > 0.05
    assert calls == [frame]


def test_usd_camera_follows_moving_wrist():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prefix = "/World/envs/env_0/"
    wrist = UsdGeom.Xform.Define(stage, prefix + "robot0/arm/wrist")
    move = wrist.AddTranslateOp()
    turn = wrist.AddRotateZOp()
    UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(prefix + "robot0/wrist", "Xform"))
    cfg = {"camera_0": {"camera": {"mount_link": "robot0/arm/wrist"}}}
    resolved = resolve_mounted_cameras(stage, cfg)
    path = prefix + resolved["camera_0"]
    camera = UsdGeom.Camera.Define(stage, path + "/Camera_0")
    offset = camera.AddTranslateOp()
    offset.Set(Gf.Vec3d(0.03, 0, 0))

    def world_pose(camera_axes):
        assert camera_axes == "ros"
        matrix = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        quat = matrix.ExtractRotationQuat()
        return matrix.ExtractTranslation(), [quat.GetReal(), *quat.GetImaginary()]

    env = _environment(stage, path, world_pose)
    for y, angle in [(0.0, 0.0), (0.1, 90.0)]:
        move.Set(Gf.Vec3d(0, y, 0))
        turn.Set(angle)
        errors = state.initial_errors(env)
        assert errors["camera_position_max_m"] < 1e-8
        assert errors["camera_rotation_max_rad"] < 1e-8
    np.testing.assert_allclose(world_pose("ros")[0], [0, 0.13, 0], atol=1e-8)
    offset.Set(Gf.Vec3d(0.04, 0, 0))
    assert state.initial_errors(env)["camera_position_max_m"] == pytest.approx(0.01)


def test_progress_advance_tracks_env_dynamically_and_creates_parent(tmp_path, monkeypatch):
    first = tmp_path / "run_a" / "progress.json"
    second = tmp_path / "run_b" / "progress.json"

    monkeypatch.setenv("DEMO2EVAL_NATIVE_PROGRESS", str(first))
    progress.advance("material_warmup", force=True)
    assert json.loads(first.read_text()) == {"step": 1, "phase": "material_warmup"}
    progress.advance("render_warmup", force=True)
    assert json.loads(first.read_text()) == {"step": 2, "phase": "render_warmup"}

    monkeypatch.setenv("DEMO2EVAL_NATIVE_PROGRESS", str(second))
    progress.advance("render_pass", force=True)
    assert json.loads(second.read_text()) == {"step": 1, "phase": "render_pass"}
