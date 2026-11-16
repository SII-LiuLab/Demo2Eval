"""Finalize a small source-authored draft with named hardware and recorded reset channels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from arise.adapters.datasets import read_episode
from arise.domain.contracts import RobotSpec, SceneSpec, write_contract
from arise.domain.protocol import EpisodeState
from arise.reconstruction.state import (
    episode_instances,
    observed_robot_initial_state,
    reset_mechanism_poses,
    station_signature,
)
from arise.runtime.provenance import digest


def build(input_path: Path, draft_path: Path, output: Path):
    info = json.loads(input_path.read_text())
    draft = yaml.safe_load(draft_path.read_text())
    evidence = draft.pop("source_evidence", {})
    generic = bool(info.get("robot_priors"))
    hardware = (
        info["physics_prior"]
        if generic
        else yaml.safe_load(Path(info["hardware_drive_prior"]).read_text())
    )
    assembly = {} if generic else yaml.safe_load(Path(info["camera_assembly_prior"]).read_text())
    transform = np.eye(4)
    for name in (
        ()
        if generic
        else (
            "parent_to_bracket",
            "bracket_to_camera_cad",
            "camera_cad_to_nominal_color_optical",
        )
    ):
        item = assembly[name]
        part = np.eye(4)
        part[:3, :3] = Rotation.from_quat(item["quaternion_xyzw"]).as_matrix()
        part[:3, 3] = item["position_m"]
        transform = transform @ part
    bundle = read_episode(
        Path(info["recording"]),
        check_video=False,
        **(
            {"bindings": Path(info["recording_bindings"])} if info.get("recording_bindings") else {}
        ),
    )
    claim = {
        "kind": "estimated",
        "source": str(draft_path.resolve()),
        "note": "Source-only rough seed; physical and visual hypotheses "
        "require immediate native checking",
    }
    robots = []
    for value in draft["robots"]:
        arm = value["name"]
        prior = (
            info["robot_priors"][arm]
            if generic
            else {
                "model": hardware["family"],
                "actuators": hardware["actuators"],
                "gravity_compensation": hardware["gravity_compensation"],
                "description": info["robot_descriptions"][arm],
            }
        )
        value = {
            "joints": bundle.joints_per_arm[arm],
            "gripper_channels": ("gripper0",),
            "control": "joint_position",
            "provenance": claim,
            **value,
            **prior,
        }
        # Construct with a temporary named reset, then replace from original feedback.
        value.setdefault("initial_joint_rad", [0] * len(value["joints"]))
        value.setdefault("initial_gripper", [1])
        robot = RobotSpec.model_validate(value)
        reset = observed_robot_initial_state(robot, bundle)
        robots.append(
            robot.model_copy(
                update={
                    "initial_joint_rad": tuple(reset.joints_rad[n] for n in robot.joints),
                    "initial_gripper": tuple(reset.gripper[n] for n in robot.gripper_channels),
                }
            )
        )
    for sensor in draft["sensors"]:
        if generic:
            sensor.update({**info["camera_priors"][sensor["name"]], **sensor})
        sensor.setdefault("kind", "rgb")
        sensor.setdefault("resolution", [640, 480])
        sensor.setdefault("model", "pinhole")
        sensor.setdefault("provenance", claim)
        if not generic and sensor["name"] in {"left", "right"}:
            sensor.setdefault("motion", "mounted")
            sensor.setdefault("mount", sensor["name"] + "/gripper")
            sensor.setdefault(
                "pose",
                {
                    "position_m": transform[:3, 3].tolist(),
                    "quaternion_xyzw": Rotation.from_matrix(transform[:3, :3]).as_quat().tolist(),
                },
            )
            sensor.setdefault("clipping_range_m", assembly["clipping_range_m"])
    for asset in draft["assets"]:
        asset.setdefault("provenance", claim)
        if asset.get("physics"):
            asset["physics"].setdefault("provenance", claim)
    task = draft["task"]
    task.update(
        kind=info["required_kind"],
        predicate_version=info["required_predicate"],
        **info.get("required_task_parameters", {}),
    )
    task.setdefault("name", info["task"])
    if info.get("required_task"):
        draft["task"] = info["required_task"]
    draft.update(
        version="source-draft-1",
        case=info["episode"],
        robots=robots,
        physics_dt_s=hardware["physics_dt_s"],
        solver=hardware["solver"],
    )
    draft.setdefault("render", {"renderer": "RayTracedLighting", "neural_background": None})
    draft["task"] = {**draft["task"], **info.get("required_task_parameters", {})}
    scene = reset_mechanism_poses(SceneSpec.model_validate(draft))
    output.mkdir(parents=True, exist_ok=True)
    write_contract(output / "candidate.yaml", scene)
    state = EpisodeState(
        version="episode-state-2",
        episode=scene.case,
        world_frame=scene.world_frame,
        robots={r.name: observed_robot_initial_state(r, bundle) for r in scene.robots},
        object_poses={
            i.name: i.pose for i in scene.instances if i.name in episode_instances(scene)
        },
        station_sha256=station_signature(scene),
        reference_sha256=digest(draft_path),
        provenance=claim,
    )
    write_contract(output / "initial-state.yaml", state)
    evidence.setdefault(
        "source_outcome",
        {
            "status": "unknown",
            "basis": "No supplied success label; inspect source response, not simulator score",
        },
    )
    evidence.setdefault("static_polygons", {})
    (output / "source-evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    return scene


def main():
    parser = argparse.ArgumentParser()
    for name in ("input", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.draft, args.output)


if __name__ == "__main__":
    main()
