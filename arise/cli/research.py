"""Research-study admission, explicit source-view staging and two-level execution."""

from pathlib import Path

import yaml


def add_parser(sub):
    command = sub.add_parser("study", help="check or run a traceable reconstruction campaign")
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
    components = operations.add_parser(
        "configure-components", help="bind explicit local source cases and shared campaign budgets"
    )
    components.add_argument(
        "--cases-json",
        type=Path,
        required=True,
        help="JSON array of explicit harness/group/scene/images case bindings",
    )
    components.add_argument("--agent", type=Path, required=True)
    components.add_argument("--scene-policy", type=Path, required=True)
    components.add_argument("--output", type=Path, required=True)
    components.add_argument("--wall-seconds", type=float, default=1800)
    components.add_argument("--fitting-image", type=Path, action="append", default=[])
    components.add_argument("--max-codex-input-tokens", type=int)
    components.add_argument("--max-codex-output-tokens", type=int)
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
    observe.add_argument("--initial-only", action="store_true")
    export = operations.add_parser(
        "export", help="export a local case study from recorded evidence"
    )
    export.add_argument("--experiment", required=True)
    export.add_argument("--output", type=Path, required=True)


def dispatch(args):
    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
    from arise.rsi.preparation import observe_prepared, prepare_study
    from arise.rsi.study import Study, check_study, load_study

    if args.study_operation == "configure-components":
        import json

        source = args.cases_json.resolve()
        cases = json.loads(source.read_text())
        if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
            raise ValueError("component cases JSON must contain an explicit array of case objects")
        for case in cases:
            for name in ("harness", "scene", "initial_state"):
                if case.get(name) is not None:
                    case[name] = (source.parent / case[name]).resolve()
            case["images"] = {
                name: (source.parent / path).resolve() for name, path in case["images"].items()
            }
        return configure_component_development(
            args.output,
            workbench=args.workbench,
            cases=tuple(cases),
            agent=args.agent,
            scene_policy=args.scene_policy,
            wall_seconds=args.wall_seconds,
            fitting_images=tuple(args.fitting_image),
            max_codex_input_tokens=args.max_codex_input_tokens,
            max_codex_output_tokens=args.max_codex_output_tokens,
        )
    if args.study_operation == "export":
        from arise.rsi.records import export_case_study

        return export_case_study(args.workbench, args.experiment, args.output)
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
            temporal_review=not args.initial_only,
        )
    return Study(args.workbench, args.config).run(
        args.experiment, recover_attempts=args.recover_attempts
    )


def configure_component_budget(
    workbench: Path,
    *,
    max_codex_input_tokens: int | None = None,
    max_codex_output_tokens: int | None = None,
) -> dict:
    """Set only explicitly requested caps; an uncapped campaign stays accounting-only."""
    from arise.runtime.jobs import RunBudget
    from arise.runtime.process import control_lock

    requested = {
        "max_codex_input_tokens": max_codex_input_tokens,
        "max_codex_output_tokens": max_codex_output_tokens,
    }
    requested = {key: value for key, value in requested.items() if value is not None}
    if any(type(value) is not int or value < 0 for value in requested.values()):
        raise ValueError("shared token ceilings require finite nonnegative integers")
    workbench = workbench.resolve()
    lock_directory = workbench / ".component-configuration"
    lock_directory.mkdir(parents=True, exist_ok=True)
    path = workbench / "budget.yaml"
    with control_lock(lock_directory, persistent=True):
        data = yaml.safe_load(path.read_text()) if path.is_file() else {}
        budget = RunBudget.model_validate(data)
        additions = {key: value for key, value in requested.items() if getattr(budget, key) is None}
        if not path.is_file() or additions:
            # Missing caps do not renew past ledger usage or modify native allowances.
            data = {**data, **additions}
            budget = RunBudget.model_validate(data)
            temporary = path.with_name(".budget.new.yaml")
            temporary.write_text(yaml.safe_dump(budget.model_dump(mode="json")))
            temporary.replace(path)
    return {
        "path": str(path),
        "max_codex_input_tokens": budget.max_codex_input_tokens,
        "max_codex_output_tokens": budget.max_codex_output_tokens,
        "gpu_hours": budget.gpu_hours,
    }


def configure_component_development(
    output: Path,
    *,
    workbench: Path,
    cases: tuple[dict, ...],
    agent: Path,
    scene_policy: Path,
    wall_seconds: float = 1800,
    fitting_images: tuple[Path, ...] = (),
    max_codex_input_tokens: int | None = None,
    max_codex_output_tokens: int | None = None,
) -> dict:
    """Bind a prepared-scene M0 and protected native comparison to explicit local sources.

    Each case declares harness/group/scene/initial_state/images. Images are host-local
    validator resources; only the regression case may enter the developer's inputs.
    Token options fill unconfigured shared caps; existing finite ceilings stay unchanged.
    """
    import sys

    from arise.domain.contracts import SceneSpec, read_contract
    from arise.rsi.config import load_loop_config
    from arise.rsi.methods.config import Case, DevelopConfig, MethodSuite
    from arise.rsi.methods.pipeline import PipelineValidator
    from arise.runtime.artifacts import referenced_files
    from arise.runtime.capabilities import Registry
    from arise.runtime.layout import project_root, source_files

    repository = project_root()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if len(cases) < 2:
        raise ValueError("component development needs a regression and an independent later source")
    identities = [read_contract(Path(case["scene"]), SceneSpec).case for case in cases]
    if len(set(identities)) != len(identities):
        raise ValueError("component development requires distinct source episodes")
    campaign_budget = configure_component_budget(
        workbench,
        max_codex_input_tokens=max_codex_input_tokens,
        max_codex_output_tokens=max_codex_output_tokens,
    )
    bindings, resources, fitting = [], [], []
    study_groups = {}
    guards = {
        "visual.ssim_worst": {"direction": "higher", "tolerance": 0.005},
        "visual.rmse_worst": {"direction": "lower", "tolerance": 0.005},
    }
    for index, case in enumerate(cases):
        from arise.rsi.methods.native_geometry import ComponentCheck

        harness, scene = (Path(case[key]).resolve() for key in ("harness", "scene"))
        source = read_contract(scene, SceneSpec)
        for sensor in source.sensors:
            guards.setdefault(
                f"visual.{sensor.name}.ssim",
                {"direction": "higher", "tolerance": 0.005, "when_parent_known": True},
            )
            guards.setdefault(
                f"visual.{sensor.name}.rmse",
                {"direction": "lower", "tolerance": 0.005, "when_parent_known": True},
            )
        if case.get("initial_state"):
            state = Path(case["initial_state"]).resolve()
        else:
            import hashlib
            import json

            from arise.domain.contracts import Claim, write_contract
            from arise.domain.protocol import EpisodeState, RobotInitialState
            from arise.reconstruction.state import episode_instances, station_signature
            from arise.runtime.provenance import digest

            reference_sha = hashlib.sha256(
                json.dumps(
                    {name: digest(Path(path)) for name, path in sorted(case["images"].items())},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            required = episode_instances(source)
            reset = EpisodeState(
                version="episode-state-2",
                episode=source.case,
                world_frame=source.world_frame,
                robots={
                    robot.name: RobotInitialState(
                        joints_rad=dict(zip(robot.joints, robot.initial_joint_rad, strict=True)),
                        gripper=dict(
                            zip(robot.gripper_channels, robot.initial_gripper, strict=True)
                        ),
                        provenance=robot.provenance,
                    )
                    for robot in source.robots
                },
                object_poses={
                    instance.name: instance.pose
                    for instance in source.instances
                    if instance.name in required
                },
                provenance=Claim(
                    kind="estimated",
                    source="Current source-grounded M0 reset; "
                    "object poses remain hypotheses, not measured geometry",
                ),
                station_sha256=station_signature(source),
                reference_sha256=reference_sha,
            )
            state = output / f"source-{index}-initial-state.yaml"
            write_contract(state, reset)
        payload = output / f"source-{index}.yaml"
        payload.write_text(yaml.safe_dump({"scene": str(scene), "initial_state": str(state)}))
        reference = output / f"source-{index}-reference.yaml"
        config = load_loop_config(harness, case["group"])
        inputs = [scene, state, *referenced_files(source), *config.method_inputs]
        bound = {
            **config.model_dump(mode="json", exclude={"group"}),
            "scene": str(scene),
            "initial_states": {
                **{k: str(v) for k, v in config.initial_states.items()},
                source.case: str(state),
            },
            "resources": {
                **{k: str(v) for k, v in config.resources.items()},
                "input_geometry_method": str(payload),
            },
            "method_inputs": [str(path) for path in inputs],
        }
        bound_harness = output / f"source-{index}-harness.yaml"
        bound_harness.write_text(yaml.safe_dump({"runtime": {}, "groups": {case["group"]: bound}}))
        # Scheduler identities are unique even when multiple sources share one task group.
        # Preserve episode-level access/splits while rebinding only the local group key.
        from arise.runtime.config import resolve_document

        batch, _ = resolve_document(config.batch)
        study_batch = output / f"source-{index}-batch.yaml"
        study_batch.write_text(
            yaml.safe_dump({**batch, "groups": {f"source-{index}": batch["groups"][case["group"]]}})
        )
        study_groups[f"source-{index}"] = {**bound, "batch": str(study_batch)}
        check = ComponentCheck(
            harness=bound_harness,
            group=case["group"],
            workbench=workbench,
            images={name: Path(path).resolve() for name, path in case["images"].items()},
        )
        reference.write_text(yaml.safe_dump(check.model_dump(mode="json")))
        resources.extend(
            [
                harness,
                bound_harness,
                config.batch,
                study_batch,
                config.policy,
                config.scoring,
                config.tools,
                *Registry.load(config.tools).inputs,
                *check.images.values(),
                *inputs,
            ]
        )
        bindings.append(
            Case(
                name=f"source-{index}",
                split="regression" if index == 0 else "validation",
                source_identity=source.case,
                evidence=payload,
                reference=reference,
                source_files=tuple(inputs),
            )
        )
        if index == 0:
            fitting.extend([payload, scene, state])
    validator = PipelineValidator(
        version="native-source-component-1",
        argv=(
            sys.executable,
            "-m",
            "arise.rsi.methods.native_geometry",
            "{method_report}",
            "{reference}",
            "{evidence}",
            "{output}",
        ),
        code_inputs=(Path(sys.executable), *source_files(repository / "arise")),
        resource_inputs=tuple(dict.fromkeys(resources)),
        timeout_s=1200,
        memory_gib=8,
        gpu=False,
        gpu_memory_gib=1,
    )
    suite = MethodSuite(
        benchmark="native-pipeline-v1",
        objective="reconstruction",
        target_stage="research-progress",
        comparison_scope="component",
        guardrails=guards,
        timeout_s=60,
        memory_gib=2,
        cases=tuple(bindings),
        pipeline_validator=validator,
    )
    suite_path = output / "component-suite.yaml"
    suite_path.write_text(yaml.safe_dump(suite.model_dump(mode="json")))
    development = DevelopConfig(
        suite=suite_path,
        baseline=repository / "configs/methods/source-m0/package.yaml",
        prompt=repository / "arise/rsi/prompts/method-development.txt",
        fitting_inputs=tuple(fitting),
        review_images=tuple(path.resolve() for path in fitting_images),
        max_attempts=4,
        rejected_route_behavior="change-hypothesis",
        wall_seconds=wall_seconds,
    )
    development_path = output / "development.yaml"
    development_path.write_text(yaml.safe_dump(development.model_dump(mode="json")))
    from arise.runtime.config import resolve_document

    policy_path = output / "scene-policy.yaml"
    policy = {
        **resolve_document(scene_policy)[0],
        "progress_components": guards,
        "progress_minimum_gain": 0,
        "final_test": False,
        "review_images": False,
    }
    policy.setdefault("reviewer", {"max_calls": 2, "timeout_s": 60})
    policy_path.write_text(yaml.safe_dump(policy))
    harness_path = output / "harness.yaml"
    harness_path.write_text(yaml.safe_dump({"runtime": {}, "groups": study_groups}))
    study_path = output / "study.yaml"
    study_path.write_text(
        yaml.safe_dump(
            {
                "version": "two-level-study-1",
                "harness": str(harness_path),
                "agent": str(agent.resolve()),
                "scene_policy": str(policy_path),
                "development": str(development_path),
                "groups": list(study_groups),
                "cameras": list(cases[0]["images"]),
                "method_updates": 1,
                "method_update_mode": "on-demand",
                "schedule": "incremental",
                "microbatch_size": 1,
                "wall_seconds": wall_seconds,
                "phase": "warmup",
                "scope": "development",
                "starting_point": "source-evidence",
                "development_groups": ["source-0"],
                "prior_exposure": "All current source engineering and advice are M0; later source "
                "comparison is development exposure, never final test evidence.",
            }
        )
    )
    return {
        "development": str(development_path),
        "study": str(study_path),
        "suite": str(suite_path),
        "agent": str(agent.resolve()),
        "scene_policy": str(policy_path),
        "progress_components": guards,
        "workbench": str(workbench.resolve()),
        "campaign_budget": campaign_budget,
        "scope": "Ready for explicit CLI development; native first-image components only. "
        "Current method and advice are M0. Final frozen batch remains separate.",
    }
