"""Research-study admission, explicit source-view staging and two-level execution."""

from pathlib import Path


def add_parser(sub):
    command = sub.add_parser("study", help="check or run a traceable two-level RSI study")
    operations = command.add_subparsers(dest="study_operation", required=True)
    for name in ("check", "run"):
        operation = operations.add_parser(name)
        operation.add_argument("--config", type=Path, required=True)
        operation.add_argument("--output", type=Path)
        if name == "run":
            operation.add_argument("--experiment", required=True)
            operation.add_argument("--recover-attempts", type=int, choices=range(4), default=2)
        else:
            operation.add_argument(
                "--review-output",
                type=Path,
                help="export host-only fitting/check reference overlays for every case",
            )
    stage = operations.add_parser("stage-views")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--cameras", nargs=3, required=True)
    prepare = operations.add_parser("prepare", help="stage declared views and fitting-only packets")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--recordings", type=Path, required=True)
    prepare.add_argument("--frames", type=int, default=8)
    observe = operations.add_parser("observe", help="request authorized fitting-frame annotations")
    observe.add_argument("--prepared", type=Path, required=True)
    observe.add_argument("--objects", type=Path, required=True)
    observe.add_argument("--codex-config", type=Path, default=Path("configs/agent.yaml"))
    observe.add_argument("--experiment", required=True)
    observe.add_argument("--allow-image-review", action="store_true")


def dispatch(args):
    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
    from arise.rsi.preparation import observe_prepared, prepare_study
    from arise.rsi.study import Study, check_study, load_study

    if args.study_operation == "stage-views":
        return NpyMp4Adapter().stage_views(args.source, args.output, tuple(args.cameras))
    if args.study_operation == "check":
        config = load_study(args.config)
        result = check_study(config, args.workbench)
        if args.review_output:
            from arise.adapters.datasets import read_episode
            from arise.domain.contracts import SceneSpec, read_contract
            from arise.rendering.media import reference_review
            from arise.rsi.config import load_loop_config
            from arise.rsi.workflow import WorkflowPolicy

            reviews = {}
            for group in config.groups:
                case = load_loop_config(config.harness, group)
                if case.workflow is None:
                    reviews[group] = {"state": "no staged camera reference"}
                    continue
                workflow = read_contract(case.workflow, WorkflowPolicy)
                if workflow.camera_reference is None:
                    reviews[group] = {"state": "no multiframe camera reference"}
                    continue
                scene = read_contract(case.scene, SceneSpec)
                bundle = read_episode(
                    case.recordings[scene.case], bindings=case.recording_bindings.get(scene.case)
                )
                directory = args.review_output / group
                report = reference_review(
                    bundle, (case.workflow.parent / workflow.camera_reference).resolve(), directory
                )
                reviews[group] = {
                    "manifest": str((directory / "review.json").resolve()),
                    "cameras": len(report["views"]),
                    "scope": report["scope"],
                }
            result["source_reference_reviews"] = reviews
        return result
    if args.study_operation == "prepare":
        return prepare_study(
            load_study(args.config), args.workbench, args.output, args.recordings, args.frames
        )
    if args.study_operation == "observe":
        return observe_prepared(
            args.workbench,
            args.prepared,
            args.objects,
            args.codex_config,
            args.experiment,
            allow_image_review=args.allow_image_review,
        )
    return Study(args.workbench, args.config).run(
        args.experiment, recover_attempts=args.recover_attempts
    )
