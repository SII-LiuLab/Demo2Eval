"""Deployment bundle commands; scene compilation stays in the Dojo adapter."""

from pathlib import Path

from demo2eval.adapters.backends import bundle


def add_parser(sub):
    command = sub.add_parser("bundle", help="package and install relocatable Dojo scene inputs")
    commands = command.add_subparsers(dest="bundle_operation", required=True)
    create = commands.add_parser("create")
    create.add_argument("source", type=Path)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--robodojo", type=Path, help="include the pinned native runtime code")
    create.add_argument("--timing-profile", type=Path)
    create.add_argument("--policy-adapter", action="append", default=[])
    check = commands.add_parser("check")
    check.add_argument("source", type=Path)
    install = commands.add_parser("install")
    install.add_argument("source", type=Path)
    install.add_argument("--case", required=True)
    install.add_argument("--robodojo", type=Path, help="override the packaged native runtime")
    install.add_argument("--output", type=Path, required=True)
    install.add_argument("--render-runtime", type=Path)
    install.add_argument("--evaluation-timeout", type=float)
    install.add_argument("--execution-profile", choices=["policy", "replay"], default="policy")
    install.add_argument(
        "--initialization", type=Path, help="source-backed legal-reset instance poses"
    )
    run = commands.add_parser("run", help="use the installed task in the native evaluator")
    run.add_argument("source", type=Path)
    run.add_argument("--python", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    policy = run.add_mutually_exclusive_group(required=True)
    policy.add_argument("--policy-config", type=Path)
    policy.add_argument("--diagnostic-hold", action="store_true")
    run.add_argument("--diagnostic-actions", type=int)
    run.add_argument("--async-config", type=Path)
    run.add_argument("--fixture-mode", choices=["hold", "probe"], default="probe")
    run.add_argument("--fixture-chunk", type=int, default=1)
    run.add_argument("--no-video", action="store_true")
    run.add_argument("--tools", type=Path, help="tool profile for the local integration fixture")
    run.add_argument("--layout-check", type=Path, help="evaluator-only initial projection check")


def dispatch(args):
    if args.bundle_operation == "create":
        return bundle.create(
            args.source,
            args.output,
            project=Path.cwd(),
            robodojo=args.robodojo,
            timing_profile=args.timing_profile,
            policy_adapters=tuple(args.policy_adapter),
        )
    if args.bundle_operation == "check":
        return bundle.validate(args.source.resolve())
    return bundle.install(
        args.source,
        args.case,
        args.robodojo.resolve() if args.robodojo else None,
        args.output,
        args.workbench / "ledger.sqlite",
        render_runtime=args.render_runtime,
        initialization=args.initialization,
        evaluation_timeout_s=args.evaluation_timeout,
        execution_profile=args.execution_profile,
    )


def run_arguments(args):
    import yaml

    runtime = args.source.resolve()
    installation = yaml.safe_load((runtime / "installation.yaml").read_text())
    if installation.get("execution_profile") == "replay":
        raise ValueError("policy evaluation requires the installed policy execution profile")
    argv = [
        "--workbench",
        str(args.workbench),
        "evaluate",
        "--runtime",
        str(runtime),
        "--scene",
        installation["scene"],
        "--robot-asset",
        installation["robot_asset"],
        "--python",
        str(args.python),
        "--output",
        str(args.output),
    ]
    if args.policy_config:
        argv.extend(["--policy-config", str(args.policy_config)])
    if args.diagnostic_actions is not None:
        argv.extend(["--diagnostic-actions", str(args.diagnostic_actions)])
    if args.async_config:
        argv.extend(["--async-config", str(args.async_config)])
    argv.extend(["--fixture-mode", args.fixture_mode, "--fixture-chunk", str(args.fixture_chunk)])
    if args.no_video:
        argv.append("--no-video")
    if args.tools:
        argv.extend(["--tools", str(args.tools)])
    if args.layout_check:
        argv.extend(["--layout-check", str(args.layout_check)])
    return argv
