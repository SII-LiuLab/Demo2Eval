"""Source-only YAM initialization; explicit priors are hypotheses, never scene acceptance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import Field

from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter
from demo2eval.adapters.robots.yam import RobotModel
from demo2eval.domain.contracts import (
    ActuatorSpec,
    AssetSpec,
    Claim,
    Contract,
    Finite,
    InstanceSpec,
    PhysxSolverSpec,
    Pose,
    RenderSpec,
    RobotSpec,
    SceneSpec,
    SensorSpec,
    TaskSpec,
    write_contract,
)
from demo2eval.domain.protocol import EpisodeState, ObjectCatalog
from demo2eval.reconstruction.catalog import audit_catalog
from demo2eval.reconstruction.state import apply_episode_state


class YamSeedPriors(Contract):
    """Caller-reviewed metric station/shape hypotheses; no object reset or task overrides.

    Pose maps child into world (mounted sensor poses map into their named mount).
    Sources, uncertainty and defensible ranges belong in the estimated claims' notes;
    these nominal values do not identify physical properties or certify calibration.
    """

    world_frame: str
    robot_poses: dict[str, Pose]
    sensors: tuple[SensorSpec, ...]
    assets: tuple[AssetSpec, ...]
    station_instances: tuple[InstanceSpec, ...]
    actuators: tuple[ActuatorSpec, ...]
    gravity_compensation: bool
    physics_dt_s: Finite = Field(gt=0)
    solver: PhysxSolverSpec
    render: RenderSpec | None = None
    provenance: Claim


def _uncertain(claim: Claim) -> None:
    if claim.kind != "estimated" or not claim.source.strip() or not claim.note.strip():
        raise ValueError("seed priors need estimated provenance with a source and uncertainty note")


def _first_feedback(path: Path, width: int) -> tuple[float, ...]:
    # Map read-only; no post-frame0 values, transitions or derived poses are inspected.
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != width:
        raise ValueError(f"{path}: expected nonempty feedback with {width} named columns")
    first = values[0]
    if not np.isfinite(first).all():
        raise ValueError(f"{path}: frame0 feedback must be finite")
    return tuple(float(v) for v in first)


def seed_scene(
    episode: Path,
    models: Path,
    output: Path,
    *,
    catalog: ObjectCatalog,
    initial: EpisodeState,
    priors: YamSeedPriors,
    task: TaskSpec,
) -> SceneSpec:
    """Initialize from frame0 feedback, labelled priors and explicit object/container poses.

    The adapter supplies task/channel/camera identities. Catalog audit checks source
    references only; no image observations or later trajectory samples infer geometry.
    """
    if catalog is None or initial is None:
        raise ValueError(
            "every supported YAM task needs an explicit ObjectCatalog and EpisodeState"
        )
    if priors is None:
        raise ValueError("YAM initialization needs explicit uncertain station/shape priors")
    catalog = ObjectCatalog.model_validate(catalog.model_dump())
    initial = EpisodeState.model_validate(initial.model_dump())
    priors = YamSeedPriors.model_validate(priors.model_dump())
    bundle = NpyMp4Adapter().read(episode)
    supported = {
        "stack_blocks": ("stack", "block", "box", None),
        "stack_blocks_medium": ("stack", "block", "box", None),
        "put_the_coin_into_the_bin2": ("contain", "coin", "cylinder", "bin"),
        "put bottles in bin": ("contain", "bottle", "bottle", "bucket"),
    }
    if bundle.task_description not in supported:
        raise ValueError(
            f"unsupported task {bundle.task_description!r}; "
            "provide a case-specific reconstruction method"
        )
    if len(bundle.arms) != 2 or len(set(bundle.arms)) != 2:
        raise ValueError("this YAM hypothesis method needs two distinct arms")
    if catalog.episode != bundle.episode or initial.episode != bundle.episode:
        raise ValueError("catalog and initial state must belong to the source episode")
    if initial.world_frame != priors.world_frame or not priors.world_frame.strip():
        raise ValueError("initial state and station priors need the same explicit world frame")
    if set(priors.robot_poses) != set(bundle.arms) or set(initial.robots) != set(bundle.arms):
        raise ValueError("priors and initial state must identify every source robot")
    _uncertain(priors.provenance)

    kind, object_asset, shape, container = supported[bundle.task_description]
    objects = tuple(item.name for item in catalog.task_objects)
    if kind == "stack" and len(objects) != 3:
        raise ValueError("the supported stack tasks require three catalog objects")
    if object_asset == "coin" and len(objects) != 1:
        raise ValueError("the supported coin task requires one catalog object")
    if any(item.semantic_class != object_asset for item in catalog.task_objects):
        raise ValueError(f"this task needs catalog semantic class {object_asset!r}")
    expected_shapes = {object_asset: shape}
    if container:
        expected_shapes[container] = "coin_bin" if container == "bin" else "bucket"
    assets = {asset.name: asset for asset in priors.assets}
    if len(assets) != len(priors.assets) or not set(expected_shapes) <= set(assets):
        raise ValueError(f"provide these task shape priors: {sorted(expected_shapes)}")
    for name, expected_shape in expected_shapes.items():
        asset = assets[name]
        if (
            asset.shape != expected_shape
            or asset.dynamic != (name == object_asset)
            or asset.class_label != name
        ):
            raise ValueError(
                f"{name}: preserve the supported shape, semantic class and dynamic role"
            )
        _uncertain(asset.provenance)
        if asset.physics is not None:
            _uncertain(asset.physics.provenance)
    station_names = {instance.name for instance in priors.station_instances}
    if len(station_names) != len(priors.station_instances):
        raise ValueError("station instance identities must be distinct")
    if any(i.asset not in assets for i in priors.station_instances):
        raise ValueError("station instance refers to an absent asset")
    for asset in priors.assets:
        _uncertain(asset.provenance)
    required = set(objects) | ({container} if container else set())
    if len(required) != len(objects) + bool(container) or required & station_names:
        raise ValueError("catalog object names collide with station or container identities")
    if not set(initial.context_instances) <= station_names:
        raise ValueError("episode context must name declared station instances")
    required.update(initial.context_instances)
    required.update(i.name for i in priors.station_instances if assets[i.asset].dynamic)
    if set(initial.object_poses) != required:
        raise ValueError(
            "initial state must place exactly the catalog objects, container and episode context"
        )

    source_sensors = {s.name: s for s in bundle.sensors}
    if len({s.name for s in priors.sensors}) != len(priors.sensors) or {
        s.name for s in priors.sensors
    } != set(source_sensors):
        raise ValueError("sensor priors must cover exactly the declared source cameras")
    for sensor in priors.sensors:
        _uncertain(sensor.provenance)
        if sensor.kind != "rgb" or sensor.resolution != source_sensors[sensor.name].resolution:
            raise ValueError(
                "sensor priors must preserve source RGB identity and native resolution"
            )
        if (
            sensor.pose is None
            or sensor.intrinsics is None
            or sensor.motion not in {"fixed", "mounted"}
        ):
            raise ValueError("provide explicit uncertain camera pose, intrinsics and mount role")
        if sensor.motion == "mounted" and sensor.mount.split("/", 1)[0] not in bundle.arms:
            raise ValueError("YAM mounted camera prior needs an explicit source-arm link")
        if sensor.motion == "fixed" and sensor.mount is not None:
            raise ValueError("a fixed camera prior cannot name a robot mount")

    model = RobotModel.i2rt(models)
    slides = tuple(j.attrib["name"] for j in model.joints if j.get("type") == "slide")
    robots = []
    for arm in bundle.arms:
        joints = bundle.joints_per_arm[arm]
        expected = {**dict.fromkeys(joints, "revolute"), **dict.fromkeys(slides, "prismatic")}
        assigned = [joint for actuator in priors.actuators for joint in actuator.joints]
        if len(set(assigned)) != len(assigned) or set(assigned) != set(expected):
            raise ValueError("actuator priors must cover each source arm/finger joint exactly once")
        for actuator in priors.actuators:
            _uncertain(actuator.provenance)
            if any(expected[joint] != actuator.joint_type for joint in actuator.joints):
                raise ValueError("actuator prior units differ from the source joint types")
        q = _first_feedback(episode / f"{arm}-joint_pos.npy", len(joints))
        g = _first_feedback(episode / f"{arm}-gripper_pos.npy", 1)
        if not 0 <= g[0] <= 1:
            raise ValueError("YAM frame0 gripper feedback must be normalized opening in [0, 1]")
        reset = initial.robots[arm]
        if (
            set(reset.joints_rad) != set(joints)
            or set(reset.gripper) != {"opening"}
            or tuple(reset.joints_rad[n] for n in joints) != q
            or (reset.gripper["opening"],) != g
        ):
            raise ValueError(
                "EpisodeState robot channels/values must equal measured frame0 feedback"
            )
        robots.append(
            RobotSpec(
                name=arm,
                model="yam",
                joints=joints,
                gripper_channels=("opening",),
                pose=priors.robot_poses[arm],
                initial_joint_rad=q,
                initial_gripper=g,
                control="joint_position",
                provenance=Claim(
                    kind="estimated",
                    source=priors.provenance.source,
                    note=(
                        f"base pose: {priors.provenance.note}; joint/gripper reset is measured "
                        f"frame0 feedback from {bundle.episode}/{arm}, checked against EpisodeState"
                    ),
                ),
                actuators=priors.actuators,
                gravity_compensation=priors.gravity_compensation,
            )
        )
    instances = [
        *priors.station_instances,
        *(
            InstanceSpec(name=name, asset=object_asset, pose=initial.object_poses[name])
            for name in objects
        ),
    ]
    if container:
        instances.append(
            InstanceSpec(name=container, asset=container, pose=initial.object_poses[container])
        )
    if task.kind != kind or set(task.objects) != set(objects) or task.container != container:
        raise ValueError("frozen task identities differ from the source catalog")
    scene = SceneSpec(
        version="source-only-yam-seed-3",
        case=bundle.episode,
        world_frame=priors.world_frame,
        robots=tuple(robots),
        sensors=priors.sensors,
        assets=priors.assets,
        instances=tuple(instances),
        task=task,
        render=priors.render,
        physics_dt_s=priors.physics_dt_s,
        solver=priors.solver,
    )
    scene = apply_episode_state(scene, initial)
    audit_catalog(scene, bundle, catalog)
    write_contract(output, scene)
    return scene
