"""Prepare local metric Gaussian candidates and inspect them before native replay."""

import json
import sys
from pathlib import Path


def add_parser(sub):
    background = sub.add_parser("background", help="prepare or audit a local Gaussian field")
    commands = background.add_subparsers(dest="background_operation", required=True)
    for name, help_text in (
        ("depth", "fuse screened metric depth across fitting cameras"),
        ("audit", "render declared views and report available camera diagnostics"),
        ("flashworld", "prepare a local FlashWorld scene and record optional diagnostics"),
    ):
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("scene", type=Path)
        parser.add_argument("packet", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        if name == "audit":
            parser.add_argument("--raster", type=Path, required=True)
        elif name == "flashworld":
            parser.add_argument("--profile", type=Path, required=True)
            parser.add_argument("--raster-profile", type=Path, required=True)
            parser.add_argument("--budget", type=Path, required=True)


def dispatch(args):
    from demo2eval.domain.contracts import SceneSpec, read_contract, write_contract
    from demo2eval.refinement.background import fuse_depth, metric_audit, prepare_flashworld
    from demo2eval.runtime.jobs import Runner
    from demo2eval.runtime.layout import atomic_json
    from demo2eval.runtime.process import control_lock

    try:
        scene = read_contract(args.scene, SceneSpec)
        output = args.output.resolve()
        if args.background_operation == "audit":
            result = metric_audit(scene, args.raster.resolve(), args.packet.resolve(), output)
        else:
            output.mkdir(parents=True, exist_ok=args.background_operation == "flashworld")
            if args.background_operation == "depth":
                result = fuse_depth(scene, args.packet.resolve(), output / "field.npz")
            else:
                runner = Runner(args.workbench, budget_path=args.budget)
                if runner.gpu_budget_s <= 0 or runner.budget["gpu_accounting_only"]:
                    raise ValueError("FlashWorld needs a finite positive local GPU budget")
                with control_lock(output):
                    candidate, result = prepare_flashworld(
                        scene,
                        args.packet.resolve(),
                        args.profile.resolve(),
                        args.raster_profile.resolve(),
                        output,
                        runner,
                    )
                    write_contract(output / "scene.yaml", candidate)
            atomic_json(output / "result.json", result)
    except (KeyError, RuntimeError, OSError, ValueError) as error:
        print(f"demo2eval background: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0
