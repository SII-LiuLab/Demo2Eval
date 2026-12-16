"""Small, inspectable entry points for local and agent-driven jobs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from demo2eval.adapters.datasets import read_episode
from demo2eval.cli import evaluation as evaluation_commands
from demo2eval.cli import native
from demo2eval.dashboard import DEFAULT_PORT, open_dashboard
from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.runtime.capabilities import Registry
from demo2eval.runtime.config import resolve_document, write_snapshot
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store


def _verify(root, show=True, *, engineering=False):
    import sqlite3

    from demo2eval.refinement.verify import verify_run

    try:
        result = verify_run(root, engineering=engineering)
        if show:
            print(json.dumps(result))
        return 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as error:
        print(f"demo2eval verify: {error}", file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="demo2eval")
    parser.add_argument("--workbench", type=Path, default=Path("workbench"))
    sub = parser.add_subparsers(dest="command", required=True)
    from demo2eval.cli import assets, atlas, background, bundles, method, recordings

    assets.add_parser(sub)
    atlas.add_parser(sub)
    background.add_parser(sub)
    bundles.add_parser(sub)
    method.add_parser(sub)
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
    refine.add_argument(
        "--prepare-only", action="store_true", help="review a saved replay and prepare a candidate"
    )
    refine.add_argument("--proposal", type=Path, help="validated edit JSON for the next round")
    refine.add_argument("--tool", help="run one declared preparation tool for the next round")
    refine.add_argument(
        "--review", type=Path, help="local review JSON for the latest measured round"
    )
    refine.add_argument(
        "--reject-prepared", type=Path, help="archive an unlaunched draft using a preflight receipt"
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
    dashboard_mode.add_argument(
        "--export", type=Path, help="write a bilingual offline HTML snapshot"
    )
    dashboard_mode.add_argument("--stop", action="store_true", help="stop the local viewer")
    dashboard_mode.add_argument("--remove", action="store_true", help="unregister run directories")
    verify = sub.add_parser(
        "verify", help="audit completed task and camera evidence within five starts"
    )
    verify.add_argument("run", type=Path)
    verify.add_argument(
        "--engineering",
        action="store_true",
        help="audit a declared engineering result, retaining first-five eligibility",
    )
    doctor = sub.add_parser("doctor", help="check the local portable runtime")
    doctor.add_argument("--tools", type=Path)
    doctor.add_argument("--case", type=Path, help="verify recording and robot mesh conversions")
    doctor.add_argument("--require", nargs="+", help="require named capabilities from --tools")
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
    diagnostic.add_argument("--subject", help="body name in the recorded contact channels")
    diagnostic.add_argument("--window", nargs=2, type=float, metavar=("START_S", "END_S"))
    diagnostic.add_argument("--partners", nargs="+")
    diagnostic.add_argument("--palm-link")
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
    evaluation_commands.add_media_parsers(sub)
    native.add_parsers(sub)
    args = parser.parse_args(argv)
    if hasattr(args, "handler"):
        return args.handler(args, parser) or 0
    if args.command == "verify":
        return _verify(args.run, engineering=args.engineering)
    if args.command == "atlas":
        return atlas.dispatch(args)
    if args.command == "background":
        return background.dispatch(args)
    if args.command in {"init", "sample", "adapt", "ingest"}:
        return recordings.dispatch(args)
    if args.command == "refine":
        from demo2eval.refinement.config import load_case
        from demo2eval.refinement.loop import run

        if args.proposal and args.tool:
            parser.error("choose --proposal or --tool for the next round")
        replay_options = (
            args.proposal or args.tool or args.review or args.until_round or args.prepare_only
        )
        if args.check and (replay_options or args.reject_prepared):
            parser.error("--check accepts no replay or review options")
        if replay_options and args.reject_prepared:
            parser.error("--reject-prepared is a standalone checkpoint operation")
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
                prepare_only=args.prepare_only,
                reject_prepared=args.reject_prepared,
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"demo2eval refine: {error}", file=sys.stderr)
            return 1
        print(yaml.safe_dump(result if args.check else result["stop"], sort_keys=False))
        if args.check:
            return int(
                bool(case.support_instance and result["registration"]["registration_conflict"])
            )
        if args.reject_prepared:
            return 0
        if result["status"] == "finished" and result["best_round"]:
            return _verify(args.output, show=False, engineering=case.engineering)
        return int(result.get("stop", {}).get("reason") not in {"checkpoint", "awaiting_proposal"})
    elif args.command == "dashboard":
        if args.export:
            from demo2eval.dashboard import export_report

            if not args.runs:
                parser.error("--export requires at least one run")
            try:
                export_report(args.runs, args.export)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            return 0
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
        if args.require and not args.tools:
            parser.error("--require needs --tools")
        if args.case:
            from tempfile import TemporaryDirectory

            from demo2eval.refinement.config import load_case
            from demo2eval.refinement.loop import run

            try:
                case = load_case(args.case)
                with TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    report["case"] = run(case, root / "check", root, check=True)
                    report.update(report["case"].pop("registration"))
                    report["native_verified"] = False
            except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as error:
                parser.error(str(error))
        if args.async_config:
            from demo2eval.adapters.backends.asyncsim import probe_controller, read_configuration

            try:
                report["controller"] = probe_controller(read_configuration(args.async_config))
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                parser.error(str(error))
        print(yaml.safe_dump(report, sort_keys=False))
        required = args.require if args.require is not None else report.get("configured_tools", {})
        return int(
            (report.get("registration_conflict", False) and case.support_instance is not None)
            or not report["ffmpeg"]
            or not report["ffprobe"]
            or any(
                not report["configured_tools"].get(name, {}).get("available") for name in required
            )
        )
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
        from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter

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
                    read_episode(args.episode),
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

        detail = diagnose(args.scene, args.rollout, support=args.support, limit=args.limit)
        if args.window or args.subject or args.partners or args.palm_link:
            from demo2eval.refinement.tools import contact_readbacks

            if not (args.window and args.subject):
                parser.error("supply --subject and --window together")
            request = dict(
                subject=args.subject,
                start_s=args.window[0],
                end_s=args.window[1],
                partners=args.partners or [],
                palm_link=args.palm_link,
            )
            scene = read_contract(args.scene, SceneSpec)
            result = contact_readbacks(scene, args.rollout, {0: ("contact-audit", request)})[0]
            if isinstance(result, Exception):
                parser.error(str(result))
            detail.update(result)
        print(yaml.safe_dump(detail, sort_keys=False))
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
        print(yaml.safe_dump(native.job_summary(result), sort_keys=False))
        return 0 if result["state"] == "completed" else 1
    elif args.command == "bundle":
        if args.bundle_operation == "run":
            return main(bundles.run_arguments(args))
        print(yaml.safe_dump(bundles.dispatch(args), sort_keys=False))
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
