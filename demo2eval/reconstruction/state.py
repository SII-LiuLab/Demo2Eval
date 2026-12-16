from __future__ import annotations

import hashlib
import json

from demo2eval.domain.contracts import Claim, SceneSpec
from demo2eval.domain.protocol import (
    EpisodeState,
    RobotInitialState,
)
from demo2eval.runtime.provenance import digest


def observed_robot_initial_state(robot, bundle) -> RobotInitialState:
    """Map first measured joints by adapter names, rather than assuming scene column order."""
    from demo2eval.adapters.datasets import command_timeline

    names = bundle.joints_per_arm[robot.name]
    if set(names) != set(robot.joints):
        raise ValueError("recorded and scene joint identities differ")
    timeline = command_timeline(bundle, robot.name, "state")
    if timeline.units != ("rad",) * len(names) + ("normalized_opening",) * len(
        robot.gripper_channels
    ):
        raise ValueError("initial state needs explicitly mapped radians and normalized opening")
    first = timeline.positions[0]
    channels = dict(zip(timeline.channels, first, strict=True))
    gripper = first[len(names) :]
    return RobotInitialState(
        joints_rad={name: float(channels[name]) for name in robot.joints},
        gripper=dict(zip(robot.gripper_channels, gripper, strict=True)),
        provenance=Claim(kind="measured", source=f"{bundle.episode}/{robot.name}/feedback/0"),
    )


def episode_instances(scene: SceneSpec, context: tuple[str, ...] = ()) -> set[str]:
    assets = {a.name: a for a in scene.assets}
    required = {*scene.task.objects, *context}
    required.update(i.name for i in scene.instances if assets[i.asset].dynamic)
    if scene.task.container:
        required.add(scene.task.container)
    if not required <= {i.name for i in scene.instances}:
        raise ValueError("episode context references an unknown instance")
    # Internal parts are derived from their assembly, never localized independently.
    return required - {j.child for j in scene.joints}


def reset_mechanism_poses(scene: SceneSpec) -> SceneSpec:
    """Derive spring rest poses at legal reset; this never runs during execution."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from demo2eval.domain.contracts import Pose

    poses = {i.name: i.pose for i in scene.instances}
    pending = list(scene.joints)
    children = {j.child for j in pending}
    resolved = set(poses) - children
    while pending:
        ready = [j for j in pending if j.parent in resolved]
        if not ready:
            raise ValueError("intrinsic assembly contains a cycle or an absent parent")
        for joint in ready:
            parent, local = poses[joint.parent], joint.parent_frame
            rotation = Rotation.from_quat(parent.quaternion_xyzw)
            poses[joint.child] = Pose(
                position_m=tuple(np.asarray(parent.position_m) + rotation.apply(local.position_m)),
                quaternion_xyzw=tuple(
                    (rotation * Rotation.from_quat(local.quaternion_xyzw)).as_quat()
                ),
            )
            resolved.add(joint.child)
            pending.remove(joint)
    return scene.model_copy(
        update={
            "instances": tuple(
                i.model_copy(update={"pose": poses[i.name]}) for i in scene.instances
            )
        }
    )


def station_signature(scene: SceneSpec, context: tuple[str, ...] = ()) -> str:
    """Bind pose inference to shared geometry/calibration, excluding appearance and resets."""
    transient = episode_instances(scene, context) | {j.child for j in scene.joints}
    assets = []
    for asset in scene.assets:
        value = asset.model_dump(
            mode="json",
            include={
                "name",
                "semantic_class",
                "shape",
                "dimensions_m",
                "parameters",
                "dynamic",
                "visual_source",
                "collision_source",
                "collision_sources",
            },
        )
        value["source_hashes"] = {
            str(p): digest(p)
            for p in (asset.visual_source, asset.collision_source, *asset.collision_sources)
            if p is not None
        }
        assets.append(value)
    value = {
        "frame": scene.world_frame,
        "assets": assets,
        "station_instances": [
            i.model_dump(mode="json") for i in scene.instances if i.name not in transient
        ],
        "robots": [
            r.model_dump(
                mode="json", include={"name", "model", "pose", "joints", "gripper_channels"}
            )
            for r in scene.robots
        ],
        "sensors": [s.model_dump(mode="json", exclude={"provenance"}) for s in scene.sensors],
        "episode_instances": sorted(transient),
    }
    if scene.joints:
        value["intrinsic_mechanisms"] = [j.model_dump(mode="json") for j in scene.joints]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def snapshot_episode_state(scene: SceneSpec, reference: EpisodeState, source: str) -> EpisodeState:
    """Bind the exact requested legal reset; never substitute a stale template layout."""
    if reference.episode != scene.case or reference.world_frame != scene.world_frame:
        raise ValueError("native reset snapshot belongs to another episode or world frame")
    names = episode_instances(scene, reference.context_instances)
    state = reference.model_copy(
        update={
            "object_poses": {i.name: i.pose for i in scene.instances if i.name in names},
            "station_sha256": station_signature(scene, reference.context_instances),
            "provenance": Claim(
                kind="derived",
                source=source,
                note="Exact pre-execution candidate reset. Original robot reset, observation "
                "reference and context retained; no new localization or native-quality claim.",
            ),
        }
    )
    initialized = apply_episode_state(scene, state)
    if initialized.robots != scene.robots or initialized.instances != scene.instances:
        raise ValueError("candidate reset differs from the original measured robot initialization")
    return state


def apply_episode_state(scene: SceneSpec, state: EpisodeState) -> SceneSpec:
    if state.world_frame != scene.world_frame:
        raise ValueError("episode initialization uses a different world frame")
    if set(state.robots) != {r.name for r in scene.robots}:
        raise ValueError("episode initialization must identify every robot")
    required = episode_instances(scene, state.context_instances)
    if state.station_sha256 is not None and state.station_sha256 != station_signature(
        scene, state.context_instances
    ):
        raise ValueError("initial state belongs to another station geometry or calibration")
    if state.version == "episode-state-2" and set(state.object_poses) != required:
        raise ValueError("bound initialization must identify exactly the declared episode objects")
    missing = required - state.object_poses.keys()
    if missing:
        raise ValueError(
            f"episode object states are missing {sorted(missing)}; do not inherit another layout"
        )
    if not state.object_poses.keys() <= {i.name for i in scene.instances}:
        raise ValueError("episode initialization contains unknown object identities")
    if state.object_poses.keys() & {j.child for j in scene.joints}:
        raise ValueError("intrinsic child poses must be derived from their assembly reset")
    robots = []
    for robot in scene.robots:
        values = state.robots[robot.name]
        if set(values.joints_rad) != set(robot.joints) or set(values.gripper) != set(
            robot.gripper_channels
        ):
            raise ValueError("episode initial state differs from named robot channels")
        robots.append(
            robot.model_copy(
                update={
                    "initial_joint_rad": tuple(values.joints_rad[n] for n in robot.joints),
                    "initial_gripper": tuple(values.gripper[n] for n in robot.gripper_channels),
                }
            )
        )
    result = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "case": state.episode,
                "robots": tuple(robots),
                "instances": tuple(
                    i.model_copy(update={"pose": state.object_poses[i.name]})
                    if i.name in state.object_poses
                    else i
                    for i in scene.instances
                ),
            }
        ).model_dump()
    )
    return reset_mechanism_poses(result)
