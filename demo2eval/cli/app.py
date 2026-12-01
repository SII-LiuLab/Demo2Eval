"""Small, inspectable entry points for local and agent-driven jobs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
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
from demo2eval.cli import evaluation as evaluation_commands
from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.refinement.dashboard import DEFAULT_PORT, open_dashboard
from demo2eval.runtime.capabilities import Registry, dependency_inputs
from demo2eval.runtime.config import resolve_document, write_snapshot
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store


def job_summary(result: dict) -> dict:
    keys = ("id", "state", "elapsed_s", "peak_ram_gib", "peak_gpu_gib", "cache_hit", "error", "log")
    return {
        **{key: result[key] for key in keys if key in result},
        "outputs": list(result.get("outputs", {})),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="demo2eval")
    parser.add_argument("--workbench", type=Path, default=Path("workbench"))
    sub = parser.add_subparsers(dest="command", required=True)
    from demo2eval.cli import assets, atlas, background, bundles, recordings

    assets.add_parser(sub)
    atlas.add_parser(sub)
    background.add_parser(sub)
    bundles.add_parser(sub)
    recordings.add_parsers(sub)
    evaluation_commands.add_parser(sub)
    inventory = sub.add_parser("inventory")
    inventory.add_argument("source", type=Path)
    resolve = sub.add_parser(
        "resolve", help="resolve named installation paths into one immutable YAML"
    )
    resolve.add_argument("source", type=Path)
    resolve.add_argument("--output", type=Path, required=True)
    catalog = sub.add_parser("catalog")
    for name in ("scene", "episode", "catalog"):
        catalog.add_argument(f"--{name}", type=Path, required=True)
    refine = sub.add_parser("refine", help="run a bounded episode reconstruction loop")
    refine.add_argument("case", type=Path)
    refine.add_argument("--output", type=Path, required=True)
    refine.add_argument("--check", action="store_true", help="print the plan without replaying")
    refine.add_argument("--until-round", type=int, help="checkpoint at this absolute round")
    refine.add_argument("--proposal", type=Path, help="validated edit JSON for the next round")
    refine.add_argument("--tool", help="run one declared preparation tool for the next round")
    refine.add_argument(
        "--review", type=Path, help="local review JSON for the latest measured round"
    )
    refine.add_argument(
        "--dashboard-port", type=int, default=DEFAULT_PORT, help="shared local dashboard port"
    )
    dashboard_mode = refine.add_mutually_exclusive_group()
    dashboard_mode.add_argument("--no-dashboard", action="store_true")
    dashboard_mode.add_argument("--open-dashboard", action="store_true", help="open the live panel")
    dashboard = sub.add_parser("dashboard", help="open the shared local replay workbench")
    dashboard.add_argument("runs", nargs="*", type=Path, help="run directories to add or remove")
    dashboard.add_argument("--port", type=int, default=DEFAULT_PORT)
    dashboard_mode = dashboard.add_mutually_exclusive_group()
    dashboard_mode.add_argument(
        "--open", action="store_true", help="open the dashboard in a browser"
    )
    dashboard_mode.add_argument("--stop", action="store_true", help="stop the local viewer")
    dashboard_mode.add_argument("--remove", action="store_true", help="unregister run directories")
    doctor = sub.add_parser("doctor", help="check the local portable runtime")
    doctor.add_argument("--tools", type=Path)
    doctor.add_argument("--async-config", type=Path, help="check AsyncSim and ManiMux imports")
    cancel = sub.add_parser("cancel")
    cancel.add_argument("run_id")
    sub.add_parser("status")
    recovery = sub.add_parser("recover")
    recovery.add_argument("--host-process-view", action="store_true")
    recovery.add_argument("--run", action="append", help="recover only these owned run IDs")
    diagnostic = sub.add_parser("diagnose")
    diagnostic.add_argument("--scene", type=Path, required=True)
    diagnostic.add_argument("--rollout", type=Path, required=True)
    diagnostic.add_argument("--support")
    diagnostic.add_argument("--limit", type=int, default=6)
    robot = sub.add_parser("robot-source")
    robot.add_argument("source", type=Path)
    robot.add_argument("output", type=Path)
    robot.add_argument("--appearance", type=Path)
    robot.add_argument("--collision", type=Path)
    seed = sub.add_parser("seed-yam", help="explicit YAM NPY/MP4 scene-seed adapter")
    seed.add_argument("episode", type=Path)
    seed.add_argument("--model-source", type=Path, required=True)
    seed.add_argument("--output", type=Path, required=True)
    seed.add_argument("--catalog", type=Path, required=True)
    seed.add_argument("--initial-state", type=Path, required=True)
    seed.add_argument("--priors", type=Path, required=True)
    seed.add_argument("--task", type=Path, required=True)
    seed.add_argument("--initial-reference", type=Path)
    seed.add_argument("--bound-state", type=Path)
    initial = sub.add_parser("initialize")
    for name in ["scene", "masks", "output"]:
        initial.add_argument(f"--{name}", type=Path, required=True)
    for name in ["camera", "support", "asset", "prompt"]:
        initial.add_argument(f"--{name}", required=True)
    initial.add_argument("--bounds-m", nargs=6, type=float, required=True)
    initial.add_argument("--individual-shapes", action="store_true")
    initial.add_argument("--postures", nargs="+", choices=["upright", "side"], default=["upright"])
    score = sub.add_parser("score")
    score.add_argument("--episode", type=Path, required=True)
    score.add_argument("--bindings", type=Path, help="explicit HDF channel/unit/timing bindings")
    score.add_argument("--rollout", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--masks", type=Path)
    score.add_argument("--regions", type=Path)
    score.add_argument("--diagnostic", action="store_true")
    score.add_argument("--appearance-frames", type=Path)
    score.add_argument("--catalog", type=Path)
    score.add_argument("--scene", type=Path)
    video = sub.add_parser("export-video", help="export every camera, real above simulation")
    for name in ("episode", "rollout", "frames", "output"):
        video.add_argument(f"--{name}", type=Path, required=True)
    video.add_argument("--simulation", type=Path)
    video.add_argument("--bindings", type=Path)
    video.add_argument("--views", nargs="+")
    video.add_argument("--diagnostic", action="store_true")
    video.add_argument(
        "--appearance", action="store_true", help="declare offline appearance frames"
    )
    motion = sub.add_parser("motion")
    for name in ("episode", "rollout", "reference", "output"):
        motion.add_argument(f"--{name}", type=Path, required=True)
    for name in ["native", "replay", "inspect", "optics", "evaluate"]:
        command = sub.add_parser(name)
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
    args = parser.parse_args(argv)
    if args.command == "atlas":
        return atlas.dispatch(args)
    if args.command == "background":
        return background.dispatch(args)
    if args.command in {"adapt", "ingest"}:
        return recordings.dispatch(args)
    if args.command == "refine":
        from demo2eval.refinement.config import load_case
        from demo2eval.refinement.loop import run

        if args.proposal and args.tool:
            parser.error("choose --proposal or --tool for the next round")
        if args.check and (args.proposal or args.tool or args.review or args.until_round):
            parser.error("--check accepts no replay or review options")
        if not 0 <= args.dashboard_port <= 65535:
            parser.error("--dashboard-port must be between 0 and 65535")
        try:
            case = load_case(args.case)
            if not (args.check or args.no_dashboard):
                try:
                    open_dashboard(
                        [args.output], args.dashboard_port, open_browser=args.open_dashboard
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"demo2eval dashboard: {error}", file=sys.stderr)
            result = run(
                case,
                args.output,
                args.workbench,
                check=args.check,
                until_round=args.until_round,
                proposal=args.proposal,
                tool=args.tool,
                review=args.review,
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"demo2eval refine: {error}", file=sys.stderr)
            return 1
        print(yaml.safe_dump(result if args.check else result["stop"], sort_keys=False))
        return int(
            not args.check
            and result["status"] != "paused"
            and (result["status"] != "finished" or not result["best_round"])
        )
    elif args.command == "dashboard":
        if not 0 <= args.port <= 65535:
            parser.error("--port must be between 0 and 65535")
        if args.stop and args.runs:
            parser.error("--stop accepts no run directories")
        if args.remove and not args.runs:
            parser.error("--remove needs at least one run directory")
        try:
            open_dashboard(
                args.runs, args.port, open_browser=args.open, stop=args.stop, remove=args.remove
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"demo2eval dashboard: {error}", file=sys.stderr)
            return 1
    elif args.command == "doctor":
        import shutil

        report = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe")}
        if args.tools:
            report["configured_tools"] = {
                name: capability.probe()
                for name, capability in Registry.load(args.tools).capabilities.items()
            }
        if args.async_config:
            from demo2eval.adapters.backends.asyncsim import probe_controller, read_configuration

            try:
                report["controller"] = probe_controller(read_configuration(args.async_config))
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                parser.error(str(error))
        print(yaml.safe_dump(report, sort_keys=False))
        return int(not report["ffmpeg"] or not report["ffprobe"])
    elif args.command == "asset":
        print(json.dumps(assets.dispatch(args), indent=2))
    elif args.command == "resolve":
        document, inputs = resolve_document(args.source)
        write_snapshot(args.output, document)
        with Store(args.workbench / "ledger.sqlite") as store:
            store.event(
                "configuration",
                "resolved",
                {
                    "inputs_sha256": {str(p): digest(p) for p in inputs},
                    "output": str(args.output.resolve()),
                    "sha256": digest(args.output),
                },
            )
        print(args.output.resolve())
    elif args.command == "inventory":
        adapter = NpyMp4Adapter()
        results = []
        with Store(args.workbench / "ledger.sqlite") as store:
            for root in adapter.discover(args.source):
                bundle = adapter.read(root)
                audit = adapter.audit(bundle)
                store.event(bundle.episode, "evidence_inventory", audit)
                results.append(
                    {
                        "episode": bundle.episode,
                        "task": bundle.task_description,
                        "arms": bundle.arms,
                        "views": [s.name for s in bundle.sensors],
                        "duration_s": audit["clocks"][f"{bundle.arms[0]}/controller"]["duration_s"],
                    }
                )
        print(yaml.safe_dump(results, sort_keys=False))
    elif args.command == "catalog":
        from demo2eval.domain.protocol import ObjectCatalog
        from demo2eval.reconstruction.catalog import audit_catalog

        print(
            yaml.safe_dump(
                audit_catalog(
                    read_contract(args.scene, SceneSpec),
                    NpyMp4Adapter().read(args.episode),
                    read_contract(args.catalog, ObjectCatalog),
                ),
                sort_keys=False,
            )
        )
    elif args.command == "recover":
        print(
            yaml.safe_dump(
                Runner(args.workbench).recover(
                    host_process_view=args.host_process_view,
                    identities=tuple(args.run) if args.run else None,
                ),
                sort_keys=False,
            )
        )
    elif args.command == "diagnose":
        from demo2eval.simulation.diagnostics import diagnose

        print(
            yaml.safe_dump(
                diagnose(args.scene, args.rollout, support=args.support, limit=args.limit),
                sort_keys=False,
            )
        )
    elif args.command == "cancel":
        Runner(args.workbench).cancel(args.run_id)
    elif args.command == "robot-source":
        from demo2eval.adapters.robots.yam import RobotAppearance, RobotCollision, RobotModel

        appearance = read_contract(args.appearance, RobotAppearance) if args.appearance else None
        collision = read_contract(args.collision, RobotCollision) if args.collision else None
        RobotModel.i2rt(args.source).write_urdf(args.output, appearance, collision)
        print(args.output.resolve())
    elif args.command == "seed-yam":
        from demo2eval.adapters.robots.yam_seed import YamSeedPriors, seed_scene
        from demo2eval.domain.contracts import TaskSpec
        from demo2eval.domain.protocol import EpisodeState, ObjectCatalog

        if bool(args.initial_reference) != bool(args.bound_state):
            parser.error(
                "binding initialization requires both --initial-reference and --bound-state"
            )
        if args.bound_state and args.bound_state.resolve() == args.initial_state.resolve():
            parser.error("bound initial state must not overwrite its source input")
        scene = seed_scene(
            args.episode,
            args.model_source,
            args.output,
            catalog=read_contract(args.catalog, ObjectCatalog),
            initial=read_contract(args.initial_state, EpisodeState),
            priors=read_contract(args.priors, YamSeedPriors),
            task=read_contract(args.task, TaskSpec),
        )
        if args.bound_state:
            from demo2eval.domain.contracts import write_contract
            from demo2eval.reconstruction.state import station_signature

            state = read_contract(args.initial_state, EpisodeState)
            state = state.model_copy(
                update={
                    "version": "episode-state-2",
                    "station_sha256": station_signature(scene, state.context_instances),
                    "reference_sha256": digest(args.initial_reference),
                }
            )
            write_contract(args.bound_state, state)
        print(f"{scene.task.name}: initial hypothesis, not accepted")
    elif args.command == "initialize":
        args.output = args.output.resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        arguments = []
        for name in ["scene", "masks", "output", "camera", "support", "asset", "prompt"]:
            value = getattr(args, name)
            arguments.extend(
                [f"--{name}", str(value.resolve() if isinstance(value, Path) else value)]
            )
        arguments.extend(["--bounds-m", *map(str, args.bounds_m), "--postures", *args.postures])
        if args.individual_shapes:
            arguments.append("--individual-shapes")
        result = Runner(args.workbench).run(
            JobSpec(
                capability="initial-object-fit",
                version="2",
                argv=(sys.executable, "-m", "demo2eval.reconstruction.initialization", *arguments),
                inputs=(args.scene.resolve(), args.masks.resolve()),
                outputs=(args.output, args.output.with_suffix(".fit.yaml")),
                parameters={
                    "scope": "initial frame only",
                    "bounds_m": args.bounds_m,
                    "postures": args.postures,
                    "individual_shapes": args.individual_shapes,
                },
            )
        )
        print(yaml.safe_dump(job_summary(result), sort_keys=False))
        return 0 if result["state"] == "completed" else 1
    elif args.command == "motion":
        import numpy as np

        from demo2eval.rendering.metrics import instance_motion

        report, traces = instance_motion(
            NpyMp4Adapter().read(args.episode), args.reference, args.rollout
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(yaml.safe_dump(report, sort_keys=False))
        np.savez_compressed(args.output.with_suffix(".npz"), **traces)
        print(f"Compared {report['observed']} instance observations; {report['unknown']} unknown.")
    elif args.command == "export-video":
        from demo2eval.rendering.media import export_comparison

        result = export_comparison(
            args.episode,
            args.rollout,
            args.frames,
            args.output,
            bindings=args.bindings,
            views=tuple(args.views) if args.views else None,
            simulation=args.simulation,
            diagnostic=args.diagnostic,
            appearance=args.appearance,
        )
        print(
            yaml.safe_dump(
                {
                    "episode": result["episode"],
                    "layout": result["layout"],
                    "frames": result["source_frames_per_view"],
                    "text_overlay": result["text_overlay"],
                },
                sort_keys=False,
            )
        )
    elif args.command == "score":
        import numpy as np

        from demo2eval.adapters.datasets import read_episode
        from demo2eval.rendering.metrics import score_rollout

        bindings = args.bindings
        if bool(args.catalog) != bool(args.scene):
            parser.error("inventory verification needs both --catalog and --scene")
        catalog = {"verified": False, "reason": "no curated task-object inventory"}
        if args.catalog:
            from demo2eval.domain.protocol import ObjectCatalog
            from demo2eval.reconstruction.catalog import audit_catalog

            catalog = audit_catalog(
                read_contract(args.scene, SceneSpec),
                read_episode(args.episode, bindings=bindings),
                read_contract(args.catalog, ObjectCatalog),
            )

        regions = yaml.safe_load(args.regions.read_text()) if args.regions else {}
        physical = yaml.safe_load((args.rollout / "replay.yaml").read_text())
        if args.catalog and physical.get("scene_sha256") != digest(args.scene):
            raise ValueError("inventory verification requires the exact executed scene")
        visual = score_rollout(
            args.episode,
            args.rollout,
            args.output.with_name("visual.yaml"),
            args.masks,
            regions,
            diagnostic=args.diagnostic,
            appearance_frames=args.appearance_frames,
            bindings=bindings,
        )
        report = {
            "valid": physical["pose_injections_after_reset"] == 0 and visual["all_views"],
            "physical": physical,
            "visual": visual,
            "joint_rmse_rad": float(np.mean(physical["joint_rmse_rad"])),
            "task_success": bool(physical["task_outcome"]["success"]),
            "object_catalog": catalog,
            "object_catalog_sha256": digest(args.catalog) if args.catalog else None,
            "complete_task_success": bool(
                physical["task_outcome"]["success"] and catalog["verified"]
            ),
            "fidelity_certified": False,
        }
        args.output.write_text(yaml.safe_dump(report, sort_keys=False))
        print(
            f"Evaluated {len(visual['views'])} views; fidelity certification remains independent."
        )
    elif args.command in {"layout", "evaluate-batch"}:
        return evaluation_commands.dispatch(args)
    elif args.command == "bundle":
        if args.bundle_operation == "run":
            return main(bundles.run_arguments(args))
        print(yaml.safe_dump(bundles.dispatch(args), sort_keys=False))
    elif args.command in {"native", "replay", "inspect", "optics", "evaluate"}:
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

            episode = (
                args.raw
                if args.raw.is_file()
                else NpyMp4Adapter().select_episode(args.raw, scene.case)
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
        if args.runtime:
            runtime = args.runtime.resolve(strict=True)
            if args.robodojo:
                parser.error("choose --runtime or --robodojo")
            from demo2eval.adapters.backends.bundle import validate_installation

            installed = validate_installation(runtime, args.scene, args.robot_asset)
            if args.command == "evaluate" and args.policy_config:
                from demo2eval.simulation.policy import read_policy

                if read_policy(args.policy_config).target_interpolation != installed.get(
                    "target_interpolation", "dojo_ramp"
                ):
                    raise ValueError(
                        "policy deployment differs from installed target interpolation"
                    )
        else:
            if not args.robodojo:
                parser.error("supply --robodojo or an installed --runtime")
            runtime = args.output.parent / "runtime"
            snapshot(args.robodojo.resolve(), runtime, args.workbench / "ledger.sqlite")
            clock = {}
            if args.command == "evaluate" and args.policy_config:
                from demo2eval.simulation.policy import read_policy

                endpoint = read_policy(args.policy_config)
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
        environment = {"DEMO2EVAL_RUNTIME_ROOT": str(runtime)}
        if (
            args.runtime
            and not getattr(args, "policy_config", None)
            and installed.get("target_interpolation") == "direct"
        ):
            environment["DEMO2EVAL_FIXTURE_DIRECT"] = "1"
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
        inputs = (args.scene.resolve(),) + scene_inputs(scene, args.robot_asset.resolve())
        inputs += runtime_inputs(runtime)
        outputs = (args.output, args.output.with_suffix(".npz"))
        if args.command == "evaluate":
            if settings is not None:
                from demo2eval.adapters.backends.asyncsim import source_inputs

                environment["DEMO2EVAL_ASYNC_CONFIG"] = str(args.async_config.resolve())
                if settings.contact_subjects:
                    environment["DEMO2EVAL_CONTACT_SUBJECTS"] = json.dumps(
                        settings.contact_subjects
                    )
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
                from demo2eval.simulation.policy import read_policy

                endpoint = read_policy(args.policy_config)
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
        if args.command == "replay":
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
                    parser.error(
                        "a finite positive cutoff requires --no-capture or --capture-frames"
                    )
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
                    parser.error(
                        "diagnostic capture needs a positive frame count and enabled capture"
                    )
                environment["DEMO2EVAL_CAPTURE_FRAMES"] = str(args.capture_frames)
            if not args.no_capture:
                outputs += (args.output.parent / "semantic.npz",)
                outputs += (
                    (args.output.parent / "frames.npz",)
                    if args.capture_frames is not None
                    else tuple(
                        args.output.parent / f"{sensor.name}.mp4" for sensor in scene.sensors
                    )
                )
            inputs += bundle.input_files
        job = JobSpec(
            capability="isaac",
            version="5.1.0",
            parameters={"robot_from_run": args.robot_from_run} if args.robot_from_run else {},
            gpu=True,
            timeout_s=(settings.timeout_s + 300)
            if args.command == "evaluate" and args.async_config
            else 1800,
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
        if (
            args.command == "evaluate"
            and args.diagnostic_actions is None
            and not report["accepted"]
        ):
            return 1
    elif args.command == "status":
        with Store(args.workbench / "ledger.sqlite") as store:
            for row in store.db.execute(
                "SELECT id,capability,state,result FROM runs ORDER BY started"
            ):
                result = json.loads(row["result"]) if row["result"] else {}
                print(row["id"], row["capability"], row["state"], result.get("elapsed_s", ""))
            limit = Runner(args.workbench).gpu_budget_s / 3600
            print(f"GPU reservation used: {store.gpu_seconds() / 3600:.3f} / {limit:g} hours")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
