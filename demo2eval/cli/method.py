"""Propose a reusable procedure or check it against matched native replays."""

from pathlib import Path

from demo2eval.domain.contracts import read_contract, write_contract
from demo2eval.refinement.agent import run_agent
from demo2eval.refinement.config import Method, MethodDraft, load_case
from demo2eval.refinement.memory import observation
from demo2eval.refinement.selection import improves
from demo2eval.refinement.tools import OPERATIONS, case_toolbox
from demo2eval.runtime.layout import saved
from demo2eval.runtime.provenance import digest


def add_parser(sub):
    method = sub.add_parser("method", help="draft or validate a registered procedure")
    method.add_argument("runs", type=Path, nargs="+")
    group = method.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="request a draft from the first case's agent")
    group.add_argument("--validate", type=Path, help="reviewed draft to check on fixed cases")
    method.add_argument("--version", type=int, default=1)
    method.add_argument("--output", type=Path, required=True)
    method.set_defaults(handler=dispatch)


def _comparison(root, state, draft):
    from demo2eval.refinement.verify import verify_run

    snapshot = digest(root / "run.json")
    verify_run(root, engineering=state["plan"]["engineering"])
    if state != saved(root / "run.json"):
        raise ValueError("validation run changed")
    rows = {r["number"]: r for r in state["rounds"]}
    child = rows[state["best_round"]]
    parent = rows.get(child["parent"])
    used = [
        saved(Path(a["receipt"]))
        for a in child.get("tool_attempts", ())
        if a["operation"] == draft.operation and a["status"] == "completed"
    ]
    if not (
        parent
        and parent["task"]["status"] == draft.trigger
        and any(
            r["operation"] == draft.operation
            and r["parent_sha256"] == parent["scene_sha256"]
            and r["scene_sha256"] == child["scene_sha256"]
            for r in used
        )
        and parent["task_binding"] == child["task_binding"]
        and improves(child, parent, load_case(root / "case.yaml"))
    ):
        raise ValueError("need an adopted operation with a gain over its matched parent")
    return snapshot


def dispatch(args, parser):
    runs = {root.resolve(): saved(root / "run.json") for root in args.runs}
    if args.output.exists():
        parser.error("choose a new output path")
    if args.validate:
        draft = read_contract(args.validate, MethodDraft)
        from demo2eval.adapters.datasets import content_fingerprint, read_episode

        cases = [load_case(root / "case.yaml") for root in runs]
        recordings = {
            content_fingerprint(read_episode(c.recording, bindings=c.bindings)) for c in cases
        }
        if len({r["episode"] for r in runs.values()}) < 2 or len(recordings) < 2:
            parser.error("validation needs two distinct episodes")
        comparisons = [_comparison(root, state, draft) for root, state in runs.items()]
        result = Method(**draft.model_dump(), comparisons=comparisons).verified()
    else:
        case = load_case(next(iter(runs)) / "case.yaml")
        failures = {
            row["scene_sha256"]: dict(
                task=state["task"],
                reason=row["task"].get("reason"),
                metrics=row["physics"]["metrics"],
                evidence=observation(row),
            )
            for state in runs.values()
            for row in state["rounds"]
            if row["task"]["status"] in {"failure", "unverified"}
            and row["native_state"] == "completed"
        }
        if not case.agents or len(failures) < 2:
            parser.error("drafting requires configured agents and two distinct failed scenes")
        operations = sorted(
            {
                a.operation
                for a in case_toolbox(case).actions
                if OPERATIONS[a.operation].kind != "measure"
            }
        )
        if not operations:
            parser.error("register a preparation operation first")
        packet = dict(
            name=args.name,
            version=args.version,
            operations=operations,
            failures=list(failures.values())[-3:],
        )
        result = run_agent(
            case.agents, "method_engineer", args.output.with_suffix(".agent"), packet
        )
        if (result.name, result.version) != (
            args.name,
            args.version,
        ) or result.operation not in operations:
            parser.error("draft does not match the requested revision or inventory")
    write_contract(args.output, result)
