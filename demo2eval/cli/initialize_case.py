"""Bind a recording to explicit hardware. No simulator, model, or inferred extrinsics."""

from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from demo2eval.adapters.backends import validate_hardware
from demo2eval.adapters.datasets import command_timeline, read_episode
from demo2eval.adapters.robots import load_hardware
from demo2eval.domain.contracts import SceneSpec, read_contract, write_contract
from demo2eval.refinement.config import Case, write_case
from demo2eval.refinement.session import _cameras, _check_recorded_controls
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.audit import require_hard_servo


def add_parser(sub):
    cmd = sub.add_parser("init", help="bind one recording to a robot and stage a replay case")
    cmd.add_argument("recording", type=Path)
    cmd.add_argument("--embodiment", required=True, type=Path)
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--bindings", type=Path)
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--scene", type=Path, help="reviewed metric scene for this episode")
    group.add_argument(
        "--station", type=Path, help="calibrated rig for a new episode, no prior objects"
    )
    cmd.add_argument("--python", type=Path, help="Isaac interpreter, preserving venv symlinks")
    cmd.add_argument("--robodojo", type=Path, default=Path("RoboDojo"))
    cmd.add_argument("--budget", type=Path)
    cmd.add_argument(
        "--history", type=Path, action="append", default=[], help="prior replay ledger"
    )
    cmd.add_argument("--diagnostic-until-s", type=float)
    cmd.add_argument("--initial-joint-tolerance-rad", type=float, default=1e-6)


def _scene(args, bundle, draft, starts, ranges):
    if args.station:
        from demo2eval.runtime.config import resolve_document

        rig, _ = resolve_document(args.station)
        arms = rig.pop("arms")
        if not isinstance(arms, dict) or not all(isinstance(a, dict) for a in arms.values()):
            raise ValueError("station arms must map arm names to mounts")
        if set(arms) != set(starts) or set(rig) - {
            "world_frame",
            "sensors",
            "physics_dt_s",
            "solver",
        }:
            raise ValueError("a station contains only arm mounts, cameras, world frame and physics")
        robots = []
        for name, arm in arms.items():
            if (
                not {"pose", "actuators", "provenance"}
                <= arm.keys()
                <= {"pose", "actuators", "provenance", "gravity_compensation"}
            ):
                raise ValueError(
                    f"{name}: supply pose, actuators, provenance and optional gravity_compensation"
                )
            robots.append({**starts[name], **arm})
        return SceneSpec.model_validate(
            {
                **draft,
                **rig,
                "robots": robots,
                "task": dict(
                    name="station_check",
                    kind="diagnostic",
                    objects=[],
                    predicate_version="model-admission-1",
                    timeout_s=1 + max(t[-1] for t in ranges.values()),
                ),
            }
        )
    seed = read_contract(args.scene, SceneSpec)
    if seed.case != bundle.episode or {r.name for r in seed.robots} != set(starts):
        raise ValueError("scene episode and arm identities must match this recording")
    robots = []
    for r in seed.robots:
        start = starts[r.name]
        if r.model != start["model"] or list(r.joints) != start["joints"]:
            raise ValueError(f"{r.name}: scene and hardware joint identities disagree")
        robots.append(
            {
                **r.model_dump(),
                **{k: start[k] for k in ("description", "initial_gripper", "initial_joint_rad")},
            }
        )
    return SceneSpec.model_validate({**seed.model_dump(), "robots": robots})


def initialize(args):
    from demo2eval.cli.recordings import inventory

    destination = args.output.resolve()
    if destination.is_relative_to(args.recording.resolve()):
        raise ValueError("write the case outside the recording")
    if destination.exists():
        raise ValueError("choose a new case directory")
    source = args.recording.resolve(strict=True)
    bindings = args.bindings.resolve(strict=True) if args.bindings else None
    bundle = read_episode(source, bindings=bindings)
    description = args.embodiment.resolve(strict=True)
    robot = load_hardware(description)
    models = [robot.urdf, robot.usd]
    intake = inventory(bundle, "state", None)
    starts = {}
    if not bundle.arms or not bundle.sensors:
        raise ValueError("a replay needs tracked arms and original cameras")
    for arm, names in bundle.joints_per_arm.items():
        if tuple(names) != robot.arm_joints:
            raise ValueError(f"{arm}: bind recorded joints in {robot.family} order")
        track = command_timeline(bundle, arm, "state")
        if track.positions.shape[1] != len(names) + 1 or track.units[-1] != "normalized_opening":
            raise ValueError(f"{arm}: expected one measured opening after the joints")
        initial = track.positions[0].tolist()
        robot.targets(initial[-1])
        starts[arm] = dict(
            name=arm,
            model=robot.family,
            description=str(description),
            joints=list(names),
            gripper_channels=["gripper0"],
            initial_joint_rad=initial[:-1],
            initial_gripper=initial[-1:],
            control="joint_position",
        )
    resources = {description, *bundle.input_files}
    resources.update(p for p in models if p.is_file())
    intake["missing_model_files"] = [str(p) for p in models if not p.is_file()]
    if bindings:
        resources.add(bindings)
    draft = dict(
        version="seed-1",
        case=bundle.episode,
        world_frame=None,
        robots=[dict(s, pose=None, actuators=[], provenance=None) for s in starts.values()],
        sensors=[s.model_dump(mode="json", exclude_defaults=True) for s in bundle.sensors],
        execution_profile="replay",
        physics_dt_s=0.002,
        assets=[],
        instances=[],
        task=None,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        if args.scene or args.station:
            if not args.python or not args.budget:
                raise ValueError("a bound scene needs --python and --budget")
            scene = _scene(args, bundle, draft, starts, intake["camera_range_s"])
            _cameras(scene, bundle)
            sizes = {s.name: s.resolution for s in bundle.sensors}
            if any(sizes[s.name] and s.resolution != sizes[s.name] for s in scene.sensors):
                raise ValueError("camera resolution differs from the recording")
            require_hard_servo(scene, "state-trajectory")
            dynamic = {a.name for a in scene.assets if a.dynamic}
            case = Case(
                recording=source,
                initial_joint_tolerance_rad=args.initial_joint_tolerance_rad,
                bindings=bindings,
                scene=destination / "scene.yaml",
                isaac_python=args.python.absolute(),
                robodojo=args.robodojo.resolve(strict=True),
                robot_asset=models[1],
                budget=args.budget.resolve(strict=True),
                source_start=destination / "source-start.json",
                replay_source="state-trajectory",
                diagnostic=scene.task.kind == "diagnostic",
                diagnostic_until_s=args.diagnostic_until_s,
                historical_ledgers=tuple(p.resolve(strict=True) for p in args.history) or None,
                contact_subjects=tuple(i.name for i in scene.instances if i.asset in dynamic),
                capture_contacts=True,
            )
            validate_hardware(scene, case.robot_asset, case.initial_joint_tolerance_rad)
            _check_recorded_controls(case, scene, bundle, case.replay_source)
            resources.update(referenced_files(scene))
            resources.add((args.scene or args.station).resolve())
            if scene.task.sequence and scene.task.sequence.instruction != bundle.task_description:
                raise ValueError("the scene instruction differs from the recording")
            if not case.isaac_python.is_file():
                raise ValueError("Isaac interpreter not found")

            write_contract(stage / "scene.yaml", scene)
            write_case(stage / "case.yaml", case)
        else:
            (stage / "scene.draft.yaml").write_text(yaml.safe_dump(draft, sort_keys=False))
        hashes = {str(p): digest(p) for p in sorted(resources)}
        if args.scene or args.station:
            atomic_json(
                stage / "source-start.json",
                dict(
                    episode=bundle.episode, scene_sha256=digest(stage / "scene.yaml"), inputs=hashes
                ),
            )
        intake["hardware"] = dict(family=robot.family, initial=starts, sha256=hashes)
        atomic_json(stage / "intake.json", intake)
        stage.rename(destination)
    return dict(
        episode=bundle.episode,
        output=str(destination),
        status="bound" if args.scene or args.station else "draft",
        missing=bundle.missing,
        missing_model_files=intake["missing_model_files"],
    )
