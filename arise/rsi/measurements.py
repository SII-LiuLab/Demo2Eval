"""Attach native evidence to scoped feedback without promoting its fidelity claims."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from arise.domain.evaluation import (
    ClosureEvidence,
    EvaluationScope,
    EvaluationTrial,
    FeedbackReport,
    FeedbackRequest,
    ResourcePin,
    RolloutEvidence,
)
from arise.rsi.feedback import validate_feedback
from arise.runtime.artifacts import reference_identity
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def native_feedback(
    root: Path,
    run: str,
    output: Path,
    request: FeedbackRequest,
    scope: EvaluationScope,
    *,
    policy: str,
    base: Path,
) -> FeedbackReport:
    """One complete native run is one condition, including a valid task failure.

    The caller reserves FeedbackHost quota BEFORE starting this run. This adapter
    checks its ledger/archive/trace, not a candidate-authored success assertion.
    """
    if len(request.conditions) != 1 or request.kind not in {"layout-replay", "policy"}:
        raise ValueError("one native measurement needs one bound rollout condition")
    modes = ("evaluate",) if request.kind == "policy" else ("replay", "conformance")
    with Store(root / "ledger.sqlite") as store:
        identity = reference_identity(store, root, run, output, modes=modes, include_scene=True)
        row = store.db.execute("SELECT definition,result FROM runs WHERE id=?", (run,)).fetchone()
    job, result = json.loads(row[0]), json.loads(row[1])
    trace = output.with_suffix(".npz").resolve()
    if result["outputs"].get(str(trace)) != digest(trace):
        raise ValueError("rollout trace changed or was not recorded by the native job")
    condition = next(c for c in scope.conditions if c.id == request.conditions[0])
    from arise.domain.contracts import SceneSpec

    # Recovery consumes the verified executed bytes, even if an owned working
    # candidate was subsequently edited or removed.
    scene = SceneSpec.model_validate(identity["scene"])
    layout = (base / condition.layout.path).resolve()
    layout_data = yaml.safe_load(layout.read_text())
    if layout_data.get("version") == "dojo-initialization-1":
        from arise.adapters.backends.bundle import CaseInitialization, initialize_scene

        initialization = CaseInitialization.model_validate(layout_data)
        required = set(scene.task.objects) | (
            {scene.task.container} if scene.task.container else set()
        )
        aligned = required <= initialization.instances.keys() and (
            initialize_scene(scene, initialization) == scene
        )
    else:
        # Synthetic conformance may pin a complete scene instead of a fitted reset.
        aligned = condition.layout.sha256 == identity["scene_sha256"]
    if not aligned or condition.episode != identity["case"]:
        raise ValueError("native layout/source differs from its frozen evaluation condition")
    mode = job["argv"][4]
    raw = yaml.safe_load(output.read_text())
    synthetic = raw.get("version") == "native-conformance-1"
    if mode == "evaluate":
        reported_policy = raw.get("policy")
        if isinstance(reported_policy, dict):
            reported_policy = reported_policy.get("policy")
        if reported_policy != policy:
            raise ValueError("native endpoint differs from the pinned policy identity")
        if not raw.get("complete") or not raw.get("interface_accepted"):
            raise ValueError("partial or invalid policy run cannot provide a task outcome")
        outcome = raw["native_result"]
        if "success" in outcome:
            success = outcome["success"]
        elif outcome.get("eval_time") == 1 and outcome.get("success_time") in {0, 1}:
            success = bool(outcome["success_time"])
        else:
            raise ValueError("policy job must contain exactly one interpretable task outcome")
        duration = float(raw["duration_s"])
        horizon = scene.task.timeout_s
        termination = "task-terminal" if duration < horizon - 1e-6 else "time-limit"
    else:
        if synthetic:
            if not raw.get("accepted"):
                raise ValueError("synthetic native integration checks failed")
            success, duration = raw["task_result"]["success"], raw["physical_time_s"]
            horizon = duration
        else:
            if raw.get("diagnostic_until_s") is not None:
                raise ValueError("short replay diagnostics cannot supply complete replay outcomes")
            success, duration = raw["task_outcome"]["success"], raw["duration_s"]
            horizon = raw["source_duration_s"]
        termination = "time-limit"
    if type(success) is not bool:
        raise ValueError("native task outcome is not one boolean episode outcome")
    closure = ClosureEvidence(
        legal_control=True,
        no_state_injection=raw.get("pose_injections_after_reset") == 0,
        native_readback=raw.get("object_binding_audit", {}).get("valid") is True,
    )
    if mode == "evaluate":
        trial_mode = "policy"
    else:
        control_source = raw.get("target_sources", {}).get("arm")
        trial_mode = (
            "state-replay" if control_source in {"state", "state-trajectory"} else "command-replay"
        )
    report = FeedbackReport(
        request=request.id,
        scope=scope.identity,
        kind=request.kind,
        rollouts=(
            RolloutEvidence(
                trial=EvaluationTrial(
                    id=run,
                    condition=condition.id,
                    policy=policy,
                    repeat=0,
                    mode=trial_mode,
                    state="completed",
                    success=success,
                    scope=scope.identity,
                ),
                layout=condition.layout.model_copy(
                    update={"path": (base / condition.layout.path).resolve()}
                ),
                deployment=scope.deployment.model_copy(
                    update={"path": (base / scope.deployment.path).resolve()}
                ),
                trajectory=ResourcePin(path=trace, sha256=digest(trace)),
                horizon_s=horizon,
                physical_time_s=duration,
                termination=termination,
                diagnostic=False,
                closure=closure,
            ),
        ),
        limitations=(
            raw.get("scope", "native replay; hardware equivalence remains unverified"),
            "No real/sim SR equivalence or hardware calibration is inferred.",
        ),
    )
    validate_feedback(scope, request, report, output.parent)
    return report
