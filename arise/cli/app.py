"""Small, inspectable entry points for local and agent-driven jobs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from arise.adapters.backends.robodojo import (
    compile_bundle,
    robot_asset_from_run,
    runtime_inputs,
    scene_inputs,
    snapshot,
)
from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
from arise.cli import evaluation as evaluation_commands
from arise.domain.contracts import SceneSpec, read_contract
from arise.runtime.capabilities import Registry, dependency_inputs
from arise.runtime.config import resolve_document, write_snapshot
from arise.runtime.jobs import JobSpec, Runner
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def job_summary(result: dict) -> dict:
    keys = ("id", "state", "elapsed_s", "peak_ram_gib", "peak_gpu_gib", "cache_hit", "error", "log")
    return {
        **{key: result[key] for key in keys if key in result},
        "outputs": list(result.get("outputs", {})),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="arise")
    parser.add_argument("--workbench", type=Path, default=Path("workbench"))
    sub = parser.add_subparsers(dest="command", required=True)
    from arise.cli import assets, bundles, qualification
    from arise.cli import research as research_commands

    assets.add_parser(sub)
    bundles.add_parser(sub)
    research_commands.add_parser(sub)
    evaluation_commands.add_parser(sub)
    qualification.add_parser(sub)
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
    tools = sub.add_parser("tools")
    tools.add_argument("--config", type=Path, default=Path("configs/tools.yaml"))
    job = sub.add_parser("job")
    job.add_argument("spec", type=Path)
    job.add_argument("--tools", type=Path, default=Path("configs/tools.yaml"))
    cancel = sub.add_parser("cancel")
    cancel.add_argument("run_id")
    sub.add_parser("status")
    usage = sub.add_parser("usage", help="reconcile CLI receipts or apply explicit host coverage")
    usage.add_argument("--coverage", type=Path, help="host authorization JSON; never an exact bill")
    context = sub.add_parser("context")
    context.add_argument("--limit", type=int, default=6)
    context.add_argument(
        "--ledger", type=Path, help="read a host-provided consistent ledger snapshot"
    )
    context.add_argument("--project", type=Path, default=Path.cwd())
    recovery = sub.add_parser("recover")
    recovery.add_argument("--host-process-view", action="store_true")
    recovery.add_argument("--run", action="append", help="recover only these owned run IDs")
    diagnostic = sub.add_parser("diagnose")
    diagnostic.add_argument("--scene", type=Path, required=True)
    diagnostic.add_argument("--rollout", type=Path, required=True)
    diagnostic.add_argument("--support")
    diagnostic.add_argument("--limit", type=int, default=6)
    preview = sub.add_parser("preview")
    preview.add_argument("--data", type=Path, required=True)
    preview.add_argument("--vendor", type=Path, required=True)
    preview.add_argument("--port", type=int, default=8767)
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
    loop = sub.add_parser("loop", help="fixed-method search baseline; use rsi for agent decisions")
    loop.add_argument("--config", type=Path, required=True)
    loop.add_argument("--group", required=True)
    agent = sub.add_parser("agent", help="raw CLI debugging session; use rsi for host acceptance")
    agent.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    agent.add_argument("--experiment", required=True)
    agent.add_argument("--prompt", type=Path)
    agent.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="explicitly authorized fitting review image; repeatable",
    )
    develop = sub.add_parser(
        "develop", help="develop and compare archived methods in one Codex session"
    )
    develop.add_argument("--config", type=Path, required=True)
    develop.add_argument("--codex-config", type=Path, default=Path("configs/agent.yaml"))
    develop.add_argument("--experiment", required=True)
    develop.add_argument("--turn-slice", type=int)
    research = sub.add_parser(
        "rsi", help="run Codex decisions through host tools and frozen evaluation"
    )
    research.add_argument("--config", type=Path, required=True, help="explicit case harness YAML")
    research.add_argument("--codex-config", type=Path, default=Path("configs/agent.yaml"))
    research.add_argument("--experiment", required=True)
    research.add_argument("--group", required=True)
    research.add_argument("--prompt", type=Path)
    research.add_argument("--policy", type=Path, default=Path("configs/rsi.yaml"))
    research.add_argument(
        "--turn-slice",
        type=int,
        help="yield after this many decisions; resume with the same experiment",
    )
    research.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="explicitly authorized fitting review image; repeatable",
    )
    score = sub.add_parser("score")
    score.add_argument("--episode", type=Path, required=True)
    score.add_argument("--bindings", type=Path, help="explicit HDF channel/unit/timing bindings")
    score.add_argument("--rollout", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--masks", type=Path)
    score.add_argument("--regions", type=Path)
    score.add_argument("--group", help="select regions from a harness group")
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
    compare = sub.add_parser("compare")
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--policy", type=Path, default=Path("configs/protocols/selection.yaml"))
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
    if args.command in {"doctor", "feedback", "qualify"}:
        result = qualification.dispatch(args)
        print(yaml.safe_dump(result, sort_keys=False))
        return 0
    if args.command == "study":
        result = research_commands.dispatch(args)
        if args.study_operation in {"check", "run"} and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2))
        print(yaml.safe_dump(result, sort_keys=False))
        return 0 if result.get("ready", result.get("complete", True)) else 1
    elif args.command == "usage":
        from arise.rsi.agent import CodexConfig, CodexSession

        session = CodexSession(args.workbench, CodexConfig(executable=Path("unused")))
        claim = session.root / ".codex-token-admission"
        claim.mkdir(parents=True, exist_ok=True)
        from arise.runtime.process import control_lock

        with control_lock(claim, persistent=True):
            result = {"reconciled": session.reconcile_usage()}
            if args.coverage:
                result["coverage"] = session.cover_usage(args.coverage)
            try:
                result["budget"] = session.campaign_budget()
            except ValueError as error:
                result.update(state="needs_budget_reconciliation", reason=str(error))
            print(json.dumps(result, indent=2))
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
        from arise.domain.protocol import ObjectCatalog
        from arise.reconstruction.catalog import audit_catalog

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
        from arise.simulation.diagnostics import diagnose

        print(
            yaml.safe_dump(
                diagnose(args.scene, args.rollout, support=args.support, limit=args.limit),
                sort_keys=False,
            )
        )
    elif args.command == "preview":
        from arise.rendering.preview import serve

        serve(args.data, args.vendor, args.port)
    elif args.command == "tools":
        registry = Registry.load(args.config)
        print(
            yaml.safe_dump(
                {
                    "capabilities": {
                        name: capability.probe()
                        for name, capability in registry.capabilities.items()
                    }
                },
                sort_keys=False,
            )
        )
    elif args.command == "job":
        spec = JobSpec.model_validate(yaml.safe_load(args.spec.read_text()))
        registry = Registry.load(args.tools)
        if spec.capability not in registry.capabilities:
            raise ValueError("job capability is absent from the selected tool registry")
        spec = spec.model_copy(update={"inputs": (*spec.inputs, args.tools.resolve())})
        result = registry.capabilities[spec.capability].run(Runner(args.workbench), spec)
        print(yaml.safe_dump(job_summary(result), sort_keys=False))
        return 0 if result["state"] == "completed" else 1
    elif args.command == "cancel":
        Runner(args.workbench).cancel(args.run_id)
    elif args.command == "robot-source":
        from arise.adapters.robots.yam import RobotAppearance, RobotCollision, RobotModel

        appearance = read_contract(args.appearance, RobotAppearance) if args.appearance else None
        collision = read_contract(args.collision, RobotCollision) if args.collision else None
        RobotModel.i2rt(args.source).write_urdf(args.output, appearance, collision)
        print(args.output.resolve())
    elif args.command == "seed-yam":
        from arise.adapters.robots.yam_seed import YamSeedPriors, seed_scene
        from arise.domain.contracts import TaskSpec
        from arise.domain.protocol import EpisodeState, ObjectCatalog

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
            from arise.domain.contracts import write_contract
            from arise.reconstruction.state import station_signature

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
    elif args.command == "develop":
        from arise.rsi.agent import CodexConfig, CodexSession
        from arise.rsi.methods import DevelopmentLoop, load_develop_config

        session = CodexSession(
            args.workbench, CodexConfig.model_validate(resolve_document(args.codex_config)[0])
        )
        result = DevelopmentLoop(args.workbench, session, load_develop_config(args.config)).run(
            args.experiment, args.turn_slice
        )
        print(yaml.safe_dump(result, sort_keys=False))
        if result["state"] not in {"published", "yielded"}:
            return 1
    elif args.command == "rsi":
        from arise.rsi.brief import result_summary
        from arise.rsi.controller import run_scene

        result = run_scene(
            workbench=args.workbench,
            harness=args.config,
            group=args.group,
            experiment=args.experiment,
            agent_config=args.codex_config,
            policy_path=args.policy,
            prompt_path=args.prompt,
            images=tuple(args.image),
            turn_slice=args.turn_slice,
        )
        print(yaml.safe_dump(result_summary(result), sort_keys=False))
        if (
            not result["complete"]
            and not result.get("workflow_complete")
            and result["state"]
            not in {"yielded", "evaluated_incomplete", "budget_exhausted", "stalled"}
        ):
            return 1
    elif args.command == "agent":
        from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images

        if not args.experiment or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in args.experiment
        ):
            parser.error("experiment must use letters, digits, '-' and '_'")
        repository = Path(__file__).resolve().parents[2]
        directory = args.workbench.resolve() / "agents" / args.experiment
        prompt_path = args.prompt or (repository / "arise/rsi/prompts/development.txt")
        prompt = (
            f"The read-only ARISE repository is {repository}. Your writable proposal workspace "
            f"is {directory}. Follow the repository's AGENTS.md and skill. Use absolute paths. "
            "Keep proposals in your workspace; the independent host supervisor runs GPU jobs "
            "and accepts changes. Never modify raw evidence or frozen protocols. "
            "For recovery, use context --limit 3 --project "
            f"{repository} --ledger with the snapshot supplied below, against the central "
            f"workbench {args.workbench.resolve()}. This needs no SQLite sidecar writes.\n\n"
            + prompt_path.read_text()
        )
        protected = tuple(
            p
            for base in (repository / "cases", repository / "arise", repository / "configs")
            for p in base.rglob("*")
            if p.is_file() and p.suffix in {".yaml", ".py"}
        ) + (repository / "AGENTS.md",)
        images = stage_review_images(tuple(args.image), directory)
        result = CodexSession(
            args.workbench, CodexConfig.model_validate(resolve_document(args.config)[0])
        ).run(args.experiment, directory, prompt, protected, images=images)
        print(
            yaml.safe_dump(
                {
                    k: result[k]
                    for k in (
                        "session",
                        "state",
                        "model",
                        "effort",
                        "cli_version",
                        "usage",
                        "usage_total",
                        "elapsed_s",
                        "completed",
                        "error",
                        "messages",
                    )
                },
                sort_keys=False,
            )
        )
        if not result["completed"]:
            return 1
    elif args.command == "loop":
        from arise.rsi.baselines import Loop
        from arise.rsi.config import load_loop_config

        result = Loop(load_loop_config(args.config, args.group), args.workbench).run()
        print(yaml.safe_dump(result, sort_keys=False))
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
                argv=(sys.executable, "-m", "arise.reconstruction.initialization", *arguments),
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

        from arise.rendering.metrics import instance_motion

        report, traces = instance_motion(
            NpyMp4Adapter().read(args.episode), args.reference, args.rollout
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(yaml.safe_dump(report, sort_keys=False))
        np.savez_compressed(args.output.with_suffix(".npz"), **traces)
        print(f"Compared {report['observed']} instance observations; {report['unknown']} unknown.")
    elif args.command == "export-video":
        from arise.rendering.media import export_comparison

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

        from arise.adapters.datasets import read_episode
        from arise.rendering.metrics import score_rollout

        bindings = args.bindings
        if bool(args.catalog) != bool(args.scene):
            parser.error("inventory verification needs both --catalog and --scene")
        catalog = {"verified": False, "reason": "no curated task-object inventory"}
        if args.catalog:
            from arise.domain.protocol import ObjectCatalog
            from arise.reconstruction.catalog import audit_catalog

            catalog = audit_catalog(
                read_contract(args.scene, SceneSpec),
                read_episode(args.episode, bindings=bindings),
                read_contract(args.catalog, ObjectCatalog),
            )

        regions = yaml.safe_load(args.regions.read_text()) if args.regions else {}
        if args.group:
            if not args.regions:
                parser.error("--group requires a harness file in --regions")
            regions = regions["groups"][args.group]["regions"]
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
    elif args.command == "compare":
        from arise.rsi.comparison import compare as compare_reports

        result = compare_reports(
            yaml.safe_load(args.baseline.read_text()),
            yaml.safe_load(args.candidate.read_text()),
            yaml.safe_load(args.policy.read_text()),
        )
        print(yaml.safe_dump(result, sort_keys=False))
    elif args.command in {"layout", "evaluate-batch"}:
        return evaluation_commands.dispatch(args)
    elif args.command == "bundle":
        if args.bundle_operation == "run":
            return main(bundles.run_arguments(args))
        print(yaml.safe_dump(bundles.dispatch(args), sort_keys=False))
    elif args.command in {"native", "replay", "inspect", "optics", "evaluate"}:
        if (
            args.command == "replay"
            and args.capture_buffers
            and (args.no_capture or args.capture_frames is not None)
        ):
            parser.error("--capture-buffers requires complete capture without --capture-frames")
        scene = read_contract(args.scene, SceneSpec)
        if args.command == "replay":
            from arise.adapters.datasets import read_episode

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
            from arise.adapters.backends.bundle import validate_installation

            installed = validate_installation(runtime, args.scene, args.robot_asset)
            if args.command == "evaluate" and args.policy_config:
                from arise.simulation.policy import read_policy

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
                from arise.simulation.policy import read_policy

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
        environment = {"ARISE_RUNTIME_ROOT": str(runtime)}
        if (
            args.runtime
            and not getattr(args, "policy_config", None)
            and installed.get("target_interpolation") == "direct"
        ):
            environment["ARISE_FIXTURE_DIRECT"] = "1"
        if args.command == "evaluate":
            if not 1 <= args.fixture_chunk <= 64:
                parser.error("fixture chunk must contain 1..64 actions")
            environment["ARISE_RECORD_VIDEO"] = "0" if args.no_video else "1"
            if not args.policy_config:
                environment.update(
                    {
                        "ARISE_FIXTURE_MODE": args.fixture_mode,
                        "ARISE_FIXTURE_CHUNK": str(args.fixture_chunk),
                    }
                )
            from arise.simulation.policy import prepare_fixture

            prepare_fixture(runtime, record_video=not args.no_video)
        inputs = (args.scene.resolve(),) + scene_inputs(scene, args.robot_asset.resolve())
        inputs += runtime_inputs(runtime)
        outputs = (args.output, args.output.with_suffix(".npz"))
        if args.command == "evaluate":
            if args.async_config:
                from arise.adapters.backends.asyncsim import read_configuration, source_inputs

                if not args.policy_config:
                    parser.error("AsyncSim requires --policy-config")
                settings = read_configuration(args.async_config)
                environment["ARISE_ASYNC_CONFIG"] = str(args.async_config.resolve())
                if settings.contact_subjects:
                    environment["ARISE_CONTACT_SUBJECTS"] = json.dumps(settings.contact_subjects)
                inputs += resolve_document(args.async_config)[1]
                inputs += (args.async_config.resolve(),)
                inputs += source_inputs(settings)
            if args.layout_check:
                from arise.reconstruction.layout import LayoutCheck

                check = read_contract(args.layout_check, LayoutCheck)
                environment["ARISE_LAYOUT_CHECK"] = str(args.layout_check.resolve())
                inputs += (args.layout_check.resolve(),) + tuple(
                    view.masks.resolve() for view in check.views
                )
            if args.policy_config:
                from arise.simulation.policy import read_policy

                endpoint = read_policy(args.policy_config)
                environment["ARISE_POLICY_CONFIG"] = str(args.policy_config.resolve())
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
                        "ARISE_POLICY_PYTHON": str(descriptor.executable),
                        "ARISE_POLICY_LIBRARIES": ":".join(map(str, descriptor.libraries)),
                    }
                )
            if args.diagnostic_actions is not None:
                if args.diagnostic_actions < 1:
                    parser.error("policy diagnostics require a positive action limit")
                environment["ARISE_POLICY_ACTION_LIMIT"] = str(args.diagnostic_actions)
            if not args.no_video:
                outputs += tuple(
                    args.output.parent / f"policy_camera_{i}.mp4" for i in range(len(scene.sensors))
                )
        if args.command == "replay":
            environment.update(
                {
                    "ARISE_RAW_ROOT": str(args.raw.resolve()),
                    "ARISE_REPLAY_SOURCE": args.source,
                    "ARISE_CAPTURE": "0" if args.no_capture else "1",
                }
            )
            if args.bindings:
                environment["ARISE_EVIDENCE_BINDINGS"] = str(args.bindings.resolve())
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
                environment["ARISE_DIAGNOSTIC_UNTIL_S"] = str(args.diagnostic_until_s)
            if args.contact_subjects:
                environment["ARISE_CONTACT_SUBJECTS"] = json.dumps(args.contact_subjects)
            if args.capture_buffers:
                environment["ARISE_CAPTURE_BUFFERS"] = "1"
                outputs += (args.output.parent / "frames.npz",)
            if args.gripper_source:
                environment["ARISE_GRIPPER_SOURCE"] = args.gripper_source
            if args.capture_frames is not None:
                if args.no_capture or args.capture_frames < 1:
                    parser.error(
                        "diagnostic capture needs a positive frame count and enabled capture"
                    )
                environment["ARISE_CAPTURE_FRAMES"] = str(args.capture_frames)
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
                "arise.simulation.worker",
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
    elif args.command == "context":
        from arise.rsi.context import context as session_context

        print(
            yaml.safe_dump(
                session_context(args.workbench, args.project, args.limit, ledger=args.ledger),
                sort_keys=False,
            )
        )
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
