from pathlib import Path

import yaml

from demo2eval.adapters.datasets import read_episode
from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.runtime.provenance import digest


def add_parser(sub):
    layout = sub.add_parser("layout", help="fit supported 3D reset poses without Isaac")
    layout.add_argument("recipe", type=Path)
    layout.add_argument("--output", type=Path, required=True)
    batch = sub.add_parser("evaluate-batch", help="run/resume a fixed layout/repeat plan")
    batch.add_argument("plan", type=Path)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--limit", type=int, help="stop after this many pending trials")
    batch.add_argument("--status", action="store_true")
    for command in (layout, batch):
        command.set_defaults(handler=dispatch)


def dispatch(args, parser=None):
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


def add_media_parsers(sub):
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
        video.add_argument(f"--{name}", type=Path, required=name != "frames")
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
    score.set_defaults(handler=score_episode)
    video.set_defaults(handler=export_video)
    motion.set_defaults(handler=measure_motion)


def measure_motion(args, parser):
    import numpy as np

    from demo2eval.rendering.metrics import instance_motion

    report, traces = instance_motion(read_episode(args.episode), args.reference, args.rollout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(report, sort_keys=False))
    np.savez_compressed(args.output.with_suffix(".npz"), **traces)
    print(f"Compared {report['observed']} instance observations; {report['unknown']} unknown.")


def export_video(args, parser):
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


def score_episode(args, parser):
    import numpy as np

    from demo2eval.rendering.metrics import score_rollout
    from demo2eval.simulation.replay_evidence import physical_constraints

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
    outcome = physical_constraints(physical)["task_success"]
    report = {
        "valid": outcome is not None
        and physical["pose_injections_after_reset"] == 0
        and visual["all_views"],
        "physical": physical,
        "visual": visual,
        "joint_rmse_rad": float(np.mean(physical["joint_rmse_rad"])),
        "task_success": outcome,
        "object_catalog": catalog,
        "object_catalog_sha256": digest(args.catalog) if args.catalog else None,
        "complete_task_success": bool(outcome and catalog["verified"]),
        "fidelity_certified": False,
    }
    args.output.write_text(yaml.safe_dump(report, sort_keys=False))
    print(f"Evaluated {len(visual['views'])} views; fidelity certification remains independent.")
