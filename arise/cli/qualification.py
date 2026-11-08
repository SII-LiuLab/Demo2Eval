"""Portable readiness, scoped feedback and evidence-based SimReady qualification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def add_parser(sub):
    doctor = sub.add_parser("doctor", help="inspect configured tools without model inference")
    doctor.add_argument("--tools", type=Path, default=Path("configs/tools.yaml"))
    doctor.add_argument("--probe", action="store_true", help="also inspect Python modules")
    doctor.add_argument("--output", type=Path)
    feedback = sub.add_parser("feedback", help="execute one host-bound, quota-controlled feedback")
    feedback.add_argument("--scope", type=Path, required=True)
    feedback.add_argument("--request", type=Path, required=True)
    feedback.add_argument("--campaign", required=True)
    feedback.add_argument("--tools", type=Path, default=Path("configs/tools.yaml"))
    mode = feedback.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", type=Path)
    mode.add_argument("--review", type=Path)
    mode.add_argument("--recover-native-run", help="adopt an existing completed native job")
    feedback.add_argument("--native-report", type=Path)
    feedback.add_argument("--policy", help="exact policy identity for native recovery")
    feedback.add_argument("--agent", type=Path, default=Path("configs/agent.yaml"))
    feedback.add_argument("--allow-image-review", action="store_true")
    feedback.add_argument("--output", type=Path, required=True)
    qualify = sub.add_parser("qualify", help="check scoped closure and independent SR evidence")
    qualify.add_argument("--scope", type=Path, required=True)
    qualify.add_argument("--evidence", type=Path, required=True)
    qualify.add_argument("--output", type=Path, required=True)


def dispatch(args):
    from arise.domain.contracts import read_contract
    from arise.domain.evaluation import (
        ClosureEvidence,
        EvaluationScope,
        EvaluationTrial,
        FeedbackReport,
        FeedbackRequest,
    )
    from arise.rsi.feedback import FeedbackHost, qualify, validate_feedback, verify_scope
    from arise.runtime.capabilities import Registry
    from arise.runtime.jobs import JobSpec, Runner

    if args.command == "doctor":
        registry = Registry.load(args.tools)
        tools = {}
        for name, item in registry.capabilities.items():
            description = item.describe()
            missing = [str(p) for p in description.resources if not p.is_file()]
            tools[name] = {
                "enabled": description.enabled,
                "configured": description.configuration_error is None,
                "configuration_error": description.configuration_error,
                "protocol": description.protocol,
                "remote": description.remote,
                "purpose": list(description.supports),
                "executable_exists": description.executable.is_file(),
                "missing_resources": missing,
                "inference_verified": False,
                "license": description.license,
                "source": description.source,
                **({"probe": item.probe()} if args.probe else {}),
            }
        report = {"tools": tools, "scope": "dependency readiness, not case or model acceptance"}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(yaml.safe_dump(report, sort_keys=False))
        return report
    scope = read_contract(args.scope, EvaluationScope)
    verify_scope(scope, args.scope.parent)
    if args.command == "qualify":
        data = yaml.safe_load(args.evidence.read_text())
        report = qualify(
            scope,
            tuple(EvaluationTrial.model_validate(t) for t in data.get("real", ())),
            tuple(EvaluationTrial.model_validate(t) for t in data.get("simulated", ())),
            ClosureEvidence.model_validate(data.get("closure", {})),
            behavior_aligned=data.get("behavior_aligned"),
        )
    else:
        request = read_contract(args.request, FeedbackRequest)
        host = FeedbackHost(
            args.workbench / "ledger.sqlite", args.campaign, scope, base=args.scope.parent
        )

        def execute():
            if args.review:
                from arise.rsi.review import run_review

                if request.kind != "agent-review":
                    raise ValueError("reviewer must have the agent-review feedback kind")
                if request.split != "fit":
                    raise ValueError("expert review accepts fitting evidence only")
                reviewed = run_review(
                    args.workbench,
                    args.agent,
                    args.review,
                    "review-"
                    + hashlib.sha256(
                        f"{args.campaign}/{scope.identity}/{request.id}".encode()
                    ).hexdigest()[:20],
                    allow_images=args.allow_image_review,
                )
                if reviewed["state"] != "completed":
                    raise RuntimeError(f"reviewer failed: {reviewed.get('error')}")
                if reviewed["review"]["scope"] != scope.identity:
                    raise ValueError("review manifest differs from the frozen feedback scope")
                return reviewed
            spec = read_contract(args.job, JobSpec)
            if not spec.outputs:
                raise ValueError("feedback job needs a structured report as its first output")
            if request.kind in {"policy", "layout-replay"} and spec.cacheable:
                raise ValueError("rollout feedback must execute a fresh complete episode")
            spec = spec.model_copy(
                update={
                    "inputs": tuple(
                        dict.fromkeys(
                            (
                                *spec.inputs,
                                args.scope.resolve(),
                                args.request.resolve(),
                                args.job.resolve(),
                                *verify_scope(scope, args.scope.parent),
                            )
                        )
                    )
                }
            )
            capability = Registry.load(args.tools).capabilities[spec.capability]
            result = capability.run(Runner(args.workbench), spec)
            if result["state"] != "completed":
                raise RuntimeError(f"feedback worker failed: {result.get('error')}")
            report = yaml.safe_load(spec.outputs[0].read_text())
            if not isinstance(report, dict):
                raise ValueError("feedback worker did not produce a structured report")
            parsed = FeedbackReport.model_validate(report)
            validate_feedback(scope, request, parsed, spec.outputs[0].parent)
            for rollout in parsed.rollouts:
                trace = (spec.outputs[0].parent / rollout.trajectory.path).resolve()
                if result["outputs"].get(str(trace)) != rollout.trajectory.sha256:
                    raise ValueError("rollout trace must be a fresh declared output of this job")
            return {"run": result["id"], "evidence": report, "elapsed_s": result["elapsed_s"]}

        if args.recover_native_run:
            from arise.rsi.measurements import native_feedback

            if args.native_report is None:
                raise ValueError("native recovery requires the original --native-report")
            policy = args.policy or (scope.policies[0].name if len(scope.policies) == 1 else None)
            if policy is None:
                raise ValueError("select the exact --policy identity for recovery")
            recovered = native_feedback(
                args.workbench.resolve(),
                args.recover_native_run,
                args.native_report.resolve(),
                request,
                scope,
                policy=policy,
                base=args.scope.parent,
            )
            report = host.reconcile(request, recovered, base=args.native_report.parent)
        else:
            report = host.execute(request, execute)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(report, sort_keys=False))
    print(json.dumps({"event": args.command, "report": str(args.output)}), flush=True)
    return report
