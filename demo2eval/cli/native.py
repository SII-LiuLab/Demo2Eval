import json
from pathlib import Path

import yaml

from demo2eval.adapters.backends.robodojo import (
    compile_bundle,
    robot_asset_from_run,
    runtime_inputs,
    scene_inputs,
    snapshot,
)
from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter
from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.runtime.capabilities import Registry, dependency_inputs
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.simulation.audit import require_hard_servo

COMMANDS = ("native", "replay", "inspect", "optics", "evaluate")


def job_summary(result: dict) -> dict:
    keys = ("id", "state", "elapsed_s", "peak_ram_gib", "peak_gpu_gib", "cache_hit", "error", "log")
    return {
        **{key: result[key] for key in keys if key in result},
        "outputs": list(result.get("outputs", {})),
    }


def add_parsers(sub):
    for name in COMMANDS:
        command = sub.add_parser(name)
        command.set_defaults(handler=dispatch)
        command.add_argument("--scene", type=Path, required=True)
        command.add_argument("--robodojo", type=Path)
        command.add_argument("--runtime", type=Path, help="use an installed bundle runtime")
        robot = command.add_mutually_exclusive_group(required=True)
        robot.add_argument("--robot-asset", type=Path)
        robot.add_argument(
            "--robot-from-run",
            help="reuse the hash-verified robot bundle from a completed native run",
        )
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--python", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--policy-config", type=Path, help="external policy endpoint YAML")
            command.add_argument(
                "--async-config", type=Path, help="AsyncSim/ManiMux evaluation profile"
            )
            command.add_argument("--diagnostic-actions", type=int)
            command.add_argument("--layout-check", type=Path)
            command.add_argument("--fixture-mode", choices=["hold", "probe"], default="probe")
            command.add_argument("--fixture-chunk", type=int, default=1)
            command.add_argument("--no-video", action="store_true")
            command.add_argument("--tools", type=Path, default=Path("configs/tools.yaml"))
        if name == "replay":
            command.add_argument(
                "--raw",
                type=Path,
                required=True,
                help="dataset root or the scene's episode directory",
            )
            command.add_argument(
                "--source", choices=["wire", "state", "state-trajectory", "action"], required=True
            )
            command.add_argument("--gripper-source", choices=["wire", "state", "action"])
            command.add_argument(
                "--bindings", type=Path, help="explicit HDF channel/unit/timing bindings"
            )
            command.add_argument("--no-capture", action="store_true")
            command.add_argument("--capture-frames", type=int)
            command.add_argument(
                "--capture-buffers",
                action="store_true",
                help="retain dense RGB/semantics alongside complete camera videos",
            )
            command.add_argument("--diagnostic-until-s", type=float)
            command.add_argument("--contact-subjects", nargs="+")


def _runtime(args, parser, scene, endpoint):
    if args.runtime:
        runtime = args.runtime.resolve(strict=True)
        if args.robodojo:
            parser.error("choose --runtime or --robodojo")
        from demo2eval.adapters.backends.bundle import validate_installation

        installed = validate_installation(runtime, args.scene, args.robot_asset)
        if endpoint is not None:
            if endpoint.target_interpolation != installed.get("target_interpolation", "dojo_ramp"):
                raise ValueError("policy deployment differs from installed target interpolation")
    else:
        if not args.robodojo:
            parser.error("supply --robodojo or an installed --runtime")
        installed = {}
        runtime = args.output.parent / "runtime"
        snapshot(args.robodojo.resolve(), runtime, args.workbench / "ledger.sqlite")
        clock = {}
        if endpoint is not None:
            if endpoint.control_hz is None and args.async_config:
                parser.error("AsyncSim requires the policy's explicit source frequency")
            # Bare scene evaluation must preserve the same task/camera clock as
            # bundle installation, rather than inherit compile_bundle's 25-Hz default.
            if endpoint.control_hz is not None:
                clock = {
                    "observation_hz": endpoint.control_hz,
                    "camera_hz": endpoint.control_hz,
                    "quantized_control": True,
                }
        compile_bundle(scene, args.scene, runtime, args.robot_asset.resolve(), **clock)

    env = {"DEMO2EVAL_RUNTIME_ROOT": str(runtime)}
    if endpoint is None and installed.get("target_interpolation") == "direct":
        env["DEMO2EVAL_FIXTURE_DIRECT"] = "1"
    return runtime, env


def _policy(args, parser, environment, scene, settings, endpoint):
    inputs = outputs = ()
    if settings is not None:
        from demo2eval.adapters.backends.asyncsim import source_inputs

        environment["DEMO2EVAL_ASYNC_CONFIG"] = str(args.async_config.resolve())
        if settings.contact_subjects:
            environment["DEMO2EVAL_CONTACT_SUBJECTS"] = json.dumps(settings.contact_subjects)
        inputs += resolve_document(args.async_config)[1]
        inputs += (args.async_config.resolve(),)
        inputs += source_inputs(settings)
        if settings.yam_station_profile is not None:
            outputs += (
                args.output.with_name(f"{args.output.stem}-station-scene.yaml"),
                args.output.with_name("policy-actuation.npz"),
            )
        if settings.audit_native_timing and settings.response_timing == "fixed":
            outputs += (args.output.with_name("physics-intervals-ns.npy"),)
    if args.layout_check:
        from demo2eval.reconstruction.layout import LayoutCheck

        check = read_contract(args.layout_check, LayoutCheck)
        environment["DEMO2EVAL_LAYOUT_CHECK"] = str(args.layout_check.resolve())
        inputs += (args.layout_check.resolve(),) + tuple(
            view.masks.resolve() for view in check.views
        )
    if args.policy_config:
        environment["DEMO2EVAL_POLICY_CONFIG"] = str(args.policy_config.resolve())
        inputs += (args.policy_config.resolve(),)
        inputs += resolve_document(args.policy_config)[1]
        if endpoint.local_server:
            inputs += resolve_document(endpoint.local_server.configuration)[1]
    if not args.policy_config or endpoint.local_server:
        tool = endpoint.local_server.tool if args.policy_config else "policy-server"
        descriptor = Registry.load(args.tools).capabilities[tool].describe()
        inputs += dependency_inputs(descriptor)
        environment.update(
            {
                "DEMO2EVAL_POLICY_PYTHON": str(descriptor.executable),
                "DEMO2EVAL_POLICY_LIBRARIES": ":".join(map(str, descriptor.libraries)),
            }
        )
    if args.diagnostic_actions is not None:
        if args.diagnostic_actions < 1:
            parser.error("policy diagnostics require a positive action limit")
        environment["DEMO2EVAL_POLICY_ACTION_LIMIT"] = str(args.diagnostic_actions)
    if not args.no_video:
        outputs += tuple(
            args.output.parent / f"policy_camera_{i}.mp4" for i in range(len(scene.sensors))
        )

    return inputs, outputs


def _capture(args, parser, environment, scene, bundle):
    inputs = outputs = ()
    environment.update(
        {
            "DEMO2EVAL_RAW_ROOT": str(args.raw.resolve()),
            "DEMO2EVAL_REPLAY_SOURCE": args.source,
            "DEMO2EVAL_CAPTURE": "0" if args.no_capture else "1",
        }
    )
    if args.bindings:
        environment["DEMO2EVAL_EVIDENCE_BINDINGS"] = str(args.bindings.resolve())
        inputs += (args.bindings.resolve(),)
    if args.diagnostic_until_s is not None:
        import math

        if (
            not math.isfinite(args.diagnostic_until_s)
            or args.diagnostic_until_s <= 0
            or (not args.no_capture and args.capture_frames is None)
        ):
            parser.error("a finite positive cutoff requires --no-capture or --capture-frames")
        environment["DEMO2EVAL_DIAGNOSTIC_UNTIL_S"] = str(args.diagnostic_until_s)
    if args.contact_subjects:
        environment["DEMO2EVAL_CONTACT_SUBJECTS"] = json.dumps(args.contact_subjects)
    if args.capture_buffers:
        environment["DEMO2EVAL_CAPTURE_BUFFERS"] = "1"
        outputs += (args.output.parent / "frames.npz",)
    if args.gripper_source:
        environment["DEMO2EVAL_GRIPPER_SOURCE"] = args.gripper_source
    if args.capture_frames is not None:
        if args.no_capture or args.capture_frames < 1:
            parser.error("diagnostic capture needs a positive frame count and enabled capture")
        environment["DEMO2EVAL_CAPTURE_FRAMES"] = str(args.capture_frames)
    if not args.no_capture:
        outputs += (args.output.parent / "semantic.npz",)
        outputs += (
            (args.output.parent / "frames.npz",)
            if args.capture_frames is not None
            else tuple(args.output.parent / f"{sensor.name}.mp4" for sensor in scene.sensors)
        )

    return inputs + bundle.input_files, outputs


def dispatch(args, parser):
    settings = None
    if args.command == "evaluate" and args.async_config:
        from demo2eval.adapters.backends.asyncsim import check_sources, read_configuration

        if not args.policy_config:
            parser.error("AsyncSim requires --policy-config")
        try:
            settings = read_configuration(args.async_config)
            check_sources(settings)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if (
        args.command == "replay"
        and args.capture_buffers
        and (args.no_capture or args.capture_frames is not None)
    ):
        parser.error("--capture-buffers requires complete capture without --capture-frames")
    scene = read_contract(args.scene, SceneSpec)
    if args.command == "replay":
        from demo2eval.adapters.datasets import read_episode

        try:
            require_hard_servo(scene, args.source)
        except ValueError as exc:
            parser.error(str(exc))
        episode = (
            args.raw if args.raw.is_file() else NpyMp4Adapter().select_episode(args.raw, scene.case)
        )
        bundle = read_episode(
            episode,
            bindings=args.bindings,
        )
        if bundle.episode != scene.case:
            parser.error(
                "recording identity differs from the scene; provide explicit episode binding"
            )
    if args.robot_from_run:
        args.robot_asset = robot_asset_from_run(
            args.workbench / "ledger.sqlite", args.robot_from_run, scene
        )
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    endpoint = None
    if args.command == "evaluate" and args.policy_config:
        from demo2eval.simulation.policy import read_policy

        endpoint = read_policy(args.policy_config)
    runtime, environment = _runtime(args, parser, scene, endpoint)
    extra, media = (), ()
    if args.command == "evaluate":
        if not 1 <= args.fixture_chunk <= 64:
            parser.error("fixture chunk must contain 1..64 actions")
        environment["DEMO2EVAL_RECORD_VIDEO"] = "0" if args.no_video else "1"
        if not args.policy_config:
            environment.update(
                {
                    "DEMO2EVAL_FIXTURE_MODE": args.fixture_mode,
                    "DEMO2EVAL_FIXTURE_CHUNK": str(args.fixture_chunk),
                }
            )
        from demo2eval.simulation.policy import prepare_fixture

        prepare_fixture(runtime, record_video=not args.no_video)
        extra, media = _policy(args, parser, environment, scene, settings, endpoint)
    elif args.command == "replay":
        extra, media = _capture(args, parser, environment, scene, bundle)
    inputs = (
        args.scene.resolve(),
        *scene_inputs(scene, args.robot_asset.resolve()),
        *runtime_inputs(runtime),
        *extra,
    )
    outputs = (args.output, args.output.with_suffix(".npz"), *media)
    job = JobSpec(
        capability="isaac",
        version="5.1.0",
        parameters={"robot_from_run": args.robot_from_run} if args.robot_from_run else {},
        gpu=True,
        timeout_s=settings.timeout_s + 300 if settings else 1800,
        environment=environment,
        inputs=tuple(dict.fromkeys(inputs)),
        outputs=outputs,
        argv=(
            str(args.python.absolute()),
            "-u",
            "-m",
            "demo2eval.simulation.worker",
            args.command,
            "--source",
            str(args.scene.resolve()),
            "--output",
            str(args.output),
        ),
    )
    result = Runner(args.workbench).run(job)
    print(yaml.safe_dump(job_summary(result), sort_keys=False))
    if result["state"] != "completed":
        return 1
    report = yaml.safe_load(args.output.read_text())
    if args.command in {"native", "optics"} and not report["accepted"]:
        return 1
    if args.command == "evaluate" and args.diagnostic_actions is None and not report["accepted"]:
        return 1

    return 0
