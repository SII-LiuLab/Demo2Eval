"""Layout fitting and continuous evaluation; inference algorithms stay separately governed."""

from pathlib import Path

import yaml


def add_parser(sub):
    layout = sub.add_parser("layout", help="fit supported 3D reset poses without Isaac")
    layout.add_argument("recipe", type=Path)
    layout.add_argument("--output", type=Path, required=True)
    batch = sub.add_parser("evaluate-batch", help="run/resume a fixed layout/repeat plan")
    batch.add_argument("plan", type=Path)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--limit", type=int, help="stop after this many pending trials")
    batch.add_argument("--status", action="store_true")


def dispatch(args):
    if args.command == "layout":
        from demo2eval.reconstruction.layout import read_recipe, register_layouts

        result = register_layouts(read_recipe(args.recipe), args.output.resolve())
        print(
            yaml.safe_dump(
                {
                    "output": str(args.output),
                    "layouts": len(result["layouts"]),
                    "accepted": sum(row["accepted"] for row in result["layouts"]),
                },
                sort_keys=False,
            )
        )
        return 0 if all(row["accepted"] for row in result["layouts"]) else 1
    from demo2eval.simulation.batch import batch_status, launch_batch

    if args.limit is not None and args.limit < 1:
        raise ValueError("batch trial limit must be positive")
    result = (
        batch_status(args.output)
        if args.status
        else launch_batch(args.plan, args.output, args.workbench.resolve(), limit=args.limit)
    )
    print(yaml.safe_dump({k: v for k, v in result.items() if k != "trials"}, sort_keys=False))
    return 0
