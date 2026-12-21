"""Unit tests for mounted camera USD link resolution and native progress heartbeats."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from demo2eval.simulation import progress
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
    ):
        self._path = path
        self._rigid_body = rigid_body
        self._xformable = xformable
        self._gprim = gprim
        self._valid = valid

    def IsValid(self) -> bool:
        return self._valid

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
        pxr.Usd = SimpleNamespace(
            TraverseInstanceProxies=lambda: "traverse_proxies",
            PrimRange=lambda root, _pred=None: stage.subtree(root),
        )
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
