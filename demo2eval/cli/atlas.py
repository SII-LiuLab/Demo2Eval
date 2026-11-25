"""Explicit operator entry point for one Atlas reconstruction and handoff to native replay."""

import json
import sys
from pathlib import Path


def add_parser(sub):
    atlas = sub.add_parser(
        "atlas", help="prepare, run and import a World Labs Atlas Gaussian background"
    )
    commands = atlas.add_subparsers(dest="atlas_operation", required=True)
    packet = commands.add_parser("packet", help="assemble a packet from registered local RGBD")
    packet.add_argument("--scene", type=Path, required=True)
    packet.add_argument("--views", type=Path, required=True)
    packet.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="verify a local packet and freeze a dry run")
    prepare.add_argument("packet", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument(
        "--refine", action="store_true", help="explicitly choose the Atlas refined task"
    )
    pose = commands.add_parser(
        "prepare-pose", help="freeze an RGB-only Atlas pose request without submitting"
    )
    pose.add_argument("packet", type=Path)
    pose.add_argument("--output", type=Path, required=True)
    pose.add_argument("--exclude-view", action="append", default=[])
    refined = commands.add_parser(
        "prepare-refined", help="admit a pose response and freeze one refined request"
    )
    refined.add_argument("pose_plan", type=Path)
    refined.add_argument("--state", type=Path)
    refined.add_argument("--output", type=Path, required=True)
    verified = commands.add_parser(
        "prepare-from-draft", help="keep audited posed pairs for one refined splat"
    )
    verified.add_argument("draft_plan", type=Path)
    verified.add_argument("staged", type=Path)
    verified.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="submit or resume this single Atlas job")
    run.add_argument("plan", type=Path)
    run.add_argument("--key-file", type=Path)
    run.add_argument("--wait-s", type=float, default=1800)
    run.add_argument(
        "--submit", action="store_true", help="authorize upload and the paid operation"
    )
    run.add_argument("--estimated-credits", type=int, required=True)
    run.add_argument("--credit-budget", type=int, required=True)
    stage = commands.add_parser(
        "import", help="stage downloaded SPZ in the retained demo2eval scene"
    )
    stage.add_argument("plan", type=Path)
    stage.add_argument("--state", type=Path)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--scene-version", required=True)
    stage.add_argument("--spz-site", type=Path)
    stage.add_argument("--raster-profile", type=Path)
    stage.add_argument("--background-class", action="append", default=[])
    stage.add_argument("--max-points", type=int, default=4_000_000)
    stage.add_argument("--spz-world-axes", choices=("rub", "rdf"), default="rub")
    trim = commands.add_parser(
        "trim", help="partition an imported Atlas field around native geometry"
    )
    trim.add_argument("plan", type=Path)
    trim.add_argument("staged", type=Path)
    trim.add_argument("--workspaces", type=Path, required=True)
    trim.add_argument("--output", type=Path, required=True)
    trim.add_argument("--scene-version", required=True)
    audit = commands.add_parser("audit", help="report camera diagnostics from the original views")
    audit.add_argument("plan", type=Path)
    audit.add_argument("staged", type=Path)


def dispatch(args):
    from demo2eval.adapters import atlas

    try:
        return _dispatch(args, atlas)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"demo2eval atlas: {error}", file=sys.stderr)
        return 1


def _dispatch(args, atlas):
    if args.atlas_operation == "packet":
        plan = atlas.build_packet(args.scene, args.views, args.output)
        facts = {"packet": str(args.output.resolve()), "views": len(plan["observations"])}
    elif args.atlas_operation == "prepare":
        plan = atlas.prepare(args.packet, args.output, refine=args.refine)
        facts = {
            "plan": str(args.output.resolve()),
            "case": plan["case"],
            "views": len(plan["views"]),
            "refine": args.refine,
        }
    elif args.atlas_operation == "prepare-from-draft":
        plan = atlas.prepare_from_draft(args.draft_plan, args.staged, args.output)
        facts = {
            "plan": str(args.output.resolve()),
            "case": plan["case"],
            "views": len(plan["views"]),
            "refine": True,
        }
    elif args.atlas_operation in ("prepare-pose", "prepare-refined"):
        from demo2eval.adapters import atlas_formal

        if args.atlas_operation == "prepare-pose":
            plan = atlas_formal.prepare_pose(
                args.packet, args.output, exclude=tuple(args.exclude_view)
            )
        else:
            state = args.state or args.pose_plan.with_name(args.pose_plan.stem + ".state.json")
            plan = atlas_formal.prepare_refined(args.pose_plan, state, args.output)
        facts = {
            "plan": str(args.output.resolve()),
            "case": plan["case"],
            "views": len(plan["views"]),
        }
        if "pose_check" in plan:
            facts["pose_check"] = plan["pose_check"]
    elif args.atlas_operation == "run":
        if not args.submit:
            raise ValueError("use --submit to authorize uploading the prepared inputs")
        if not 0 < args.estimated_credits <= args.credit_budget:
            raise ValueError("positive Atlas estimate must fit inside the authorized credit budget")
        result = atlas.run(
            args.plan,
            atlas.AtlasClient(atlas.api_key(args.key_file)),
            wait_s=args.wait_s,
            estimated_credits=args.estimated_credits,
            credit_budget=args.credit_budget,
        )
        facts = {"operation_id": result["operation_id"], "result": result["result"]}
    else:
        from demo2eval.reconstruction import atlas as reconstruction

        if args.atlas_operation == "import":
            state = args.state or args.plan.with_name(args.plan.stem + ".state.json")
            facts = reconstruction.stage(
                args.plan,
                state,
                args.output,
                scene_version=args.scene_version,
                decoder_site=args.spz_site,
                max_points=args.max_points,
                raster_profile=args.raster_profile,
                background_classes=tuple(args.background_class),
                spz_world_axes=args.spz_world_axes,
            )
        elif args.atlas_operation == "trim":
            facts = reconstruction.trim(
                args.plan,
                args.staged,
                args.workspaces,
                args.output,
                scene_version=args.scene_version,
            )
        else:
            facts = reconstruction.audit(args.plan, args.staged)
    print(json.dumps(facts, indent=2, allow_nan=False))
    return 0
