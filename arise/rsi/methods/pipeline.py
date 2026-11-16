"""Host-owned downstream verification, separate from archived method preparation.

Runner supplies process limits and provenance. This is the same trusted-host contract
as method development, not a sandbox against malicious code or a writable host ledger.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

from pydantic import Field, StrictBool, StrictFloat, StrictInt, model_validator

from arise.domain.contracts import Contract
from arise.runtime.jobs import JobSpec
from arise.runtime.provenance import digest
from arise.runtime.store import Store

PLACEHOLDERS = frozenset({"{method_report}", "{reference}", "{evidence}", "{output}"})


class PipelineValidator(Contract):
    """A reviewed host command; placeholders occupy complete argv elements."""

    version: str = Field(min_length=1)
    argv: tuple[str, ...] = Field(min_length=1)
    code_inputs: tuple[Path, ...] = Field(min_length=1)
    resource_inputs: tuple[Path, ...]
    timeout_s: float = Field(gt=0, allow_inf_nan=False)
    memory_gib: float = Field(gt=0, allow_inf_nan=False)
    gpu: StrictBool
    gpu_memory_gib: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def closed_command(self):
        if self.version.lower() in {"latest", "main", "master"}:
            raise ValueError("validator requires an exact version")
        if not PLACEHOLDERS <= set(self.argv):
            raise ValueError("validator argv requires all four complete placeholders")
        if any(("{" in a or "}" in a) and a not in PLACEHOLDERS for a in self.argv):
            raise ValueError("unknown or interpolated validator placeholder")
        if not Path(self.argv[0]).is_absolute() or Path(self.argv[0]) not in self.code_inputs:
            raise ValueError("validator executable must be an explicit absolute code input")
        inputs = (*self.code_inputs, *self.resource_inputs)
        if len(set(inputs)) != len(inputs) or any(not p.is_absolute() for p in inputs):
            raise ValueError("validator inputs require distinct absolute file paths")
        for arg in self.argv[1:]:
            if Path(arg).is_absolute() and Path(arg) not in inputs:
                raise ValueError("static validator paths must be declared inputs")
        return self


class PipelineReport(Contract):
    known: StrictBool
    accepted: StrictBool
    score: StrictFloat | StrictInt | None
    scope: str = Field(min_length=1)
    metrics: dict[str, StrictFloat | StrictInt | None] = Field(default_factory=dict)
    hard_constraints: dict[str, StrictBool | None] = Field(default_factory=dict)

    research_progress: dict = Field(default_factory=dict)
    evidence: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def finite_and_consistent(self):
        values = [self.score, *self.metrics.values()]
        try:
            finite = all(v is None or math.isfinite(v) for v in values)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("validator report requires finite numbers")
        if not self.known and (self.score is not None or self.accepted):
            raise ValueError("unknown validator result requires null score and no acceptance")
        if self.accepted and self.score is None:
            raise ValueError("acceptance requires a measured score")
        return self


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate validator JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("non-finite validator JSON: " + value)


def read_report(path: Path) -> dict:
    raw = json.loads(
        path.read_text(), object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
    return PipelineReport.model_validate(raw).model_dump(mode="json")


def _run_record(dev, run_id):
    with Store(dev.ledger) as store:
        row = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("missing pipeline job")
    return row, JobSpec.model_validate_json(row["definition"]), json.loads(row["result"])


def _verified_job(dev, run_id, expected):
    row, spec, result = _run_record(dev, run_id)
    if (
        spec != expected
        or row["parent"] != spec.parent
        or row["capability"] != spec.capability
        or bool(row["gpu"]) != spec.gpu
        or result.get("id") != run_id
        or result.get("state") != row["state"]
    ):
        raise ValueError("pipeline job identity, inputs or frozen budget differs")
    if row["state"] != "completed":
        return False
    if result.get("inputs") != {str(p.resolve()): digest(p) for p in spec.inputs}:
        raise ValueError("pipeline job input evidence changed")
    if result.get("outputs") != {str(p): digest(p) for p in spec.outputs}:
        raise ValueError("pipeline report changed")
    return True


def preparation_report(dev, identity, case, run_id):
    """Re-read preparation bytes; candidate metrics never enter the decision."""
    _, spec, _ = _run_record(dev, run_id)
    if len(spec.outputs) != 1:
        raise ValueError("missing preparation report")
    output = spec.outputs[0]
    if not output.is_relative_to(dev.root / "method-comparisons"):
        raise ValueError("preparation report must belong to the host comparison")
    expected = dev._preparation_spec(identity, case, output)
    if not _verified_job(dev, run_id, expected):
        return None
    # The fixed archive worker attests execution independently of candidate claims.
    import yaml

    raw = yaml.safe_load(output.read_text())
    definition = dev._definition(identity)
    execution = raw.get("execution", {})
    if execution != {
        "archive_sha": definition["archive_sha"],
        "code_sha": definition["versions"][definition["entrypoint"].split(":")[0]],
        "evidence_sha": digest(case.evidence),
        "run": run_id,
    }:
        raise ValueError("preparation lacks archived execution attestation")
    return output


def validator_spec(dev, identity, case, preparation, report, output=None):
    validator = dev.suite.pipeline_validator
    if case.reference is None:
        raise ValueError("missing pipeline case reference")
    artifact_root = report.parent / "artifacts"
    artifacts = []
    if artifact_root.exists():
        for path in sorted(artifact_root.rglob("*")):
            if path.is_symlink():
                raise ValueError("preparation artifacts cannot contain symlinks")
            if path.is_file():
                artifacts.append(path)
        if artifact_root.is_symlink():
            raise ValueError("preparation artifacts cannot contain symlinks")
    output = output or report.parent / "validation.json"
    if (
        output.parent != report.parent
        or not output.name.startswith("validation")
        or output.suffix != ".json"
    ):
        raise ValueError("validator output must belong to the host comparison")
    substitutions = {
        "{method_report}": str(report),
        "{reference}": str(case.reference),
        "{evidence}": str(case.evidence),
        "{output}": str(output),
    }
    inputs = (
        *validator.code_inputs,
        *validator.resource_inputs,
        report,
        case.reference,
        case.evidence,
        *case.source_files,
        *artifacts,
    )
    return JobSpec(
        capability="method-pipeline-validator",
        version=validator.version,
        argv=tuple(substitutions.get(a, a) for a in validator.argv),
        inputs=tuple(dict.fromkeys(inputs)),
        outputs=(output,),
        parent=preparation,
        parameters={
            "preparation": preparation,
            "candidate": identity,
            "suite": dev.identity,
            "case": case.name,
            "source_identity": case.source_identity,
            "source_run": case.evidence_run,
        },
        timeout_s=validator.timeout_s,
        memory_gib=validator.memory_gib,
        gpu=validator.gpu,
        gpu_memory_gib=validator.gpu_memory_gib,
        environment={
            "ARISE_METHOD_OUTPUT_ROOT": str(artifact_root),
            **(
                {"ARISE_CAMPAIGN_DEADLINE_UNIX_S": str(dev.runner.deadline_unix_s)}
                if dev.runner.deadline_unix_s is not None
                else {}
            ),
            "ARISE_EVALUATED_METHOD": json.dumps(
                {
                    "name": dev._definition(identity)["name"],
                    "version": identity,
                    "suite": dev.identity,
                    "target_stage": dev.suite.target_stage,
                }
            ),
        },
    )


def run_validator(dev, identity, case, preparation):
    report = preparation_report(dev, identity, case, preparation)
    if report is None or case.reference is None:
        return None
    spec = validator_spec(
        dev,
        identity,
        case,
        preparation,
        report,
        report.parent / ("validation-" + uuid.uuid4().hex + ".json"),
    )
    # Preparation cannot seed verifier results, even with a future file timestamp.
    spec.outputs[0].unlink(missing_ok=True)
    return dev.runner.run(spec)["id"]


def measure_pipeline(dev, identity, case, preparation, verification):
    unknown = {"known": False, "accepted": False, "score": None, "scope": "native pipeline"}

    def failed(run_id, phase):
        row, _, result = _run_record(dev, run_id)
        return {
            **unknown,
            "failure_kind": "infrastructure",
            "failure": {
                "phase": phase,
                "run": run_id,
                "state": row["state"],
                "error": result.get("error"),
                "log": result.get("log"),
                "scope": "Host execution receipt; no source values or quality verdict.",
            },
        }

    report = preparation_report(dev, identity, case, preparation)
    if report is None or case.reference is None or verification is None:
        return failed(preparation, "preparation") if report is None else unknown
    _, original, _ = _run_record(dev, verification)
    if len(original.outputs) != 1:
        raise ValueError("missing validator output")
    spec = validator_spec(dev, identity, case, preparation, report, original.outputs[0])
    # A tighter current deadline cannot invalidate an unchanged completed measurement.
    environment = dict(spec.environment)
    key = "ARISE_CAMPAIGN_DEADLINE_UNIX_S"
    if key in original.environment:
        environment[key] = original.environment[key]
    else:
        environment.pop(key, None)
    spec = spec.model_copy(update={"environment": environment})
    if not _verified_job(dev, verification, spec):
        return failed(verification, "verification")
    try:
        result = read_report(spec.outputs[0])
    except (ValueError, OSError) as error:
        # Hash/lineage guards above still fail closed. An intact malformed grading
        # result is an interruption; retain its bytes and retry the verifier only.
        return {**unknown, "reason": "validator report contract: " + str(error)}
    prepared_cost = _run_record(dev, preparation)[2].get("elapsed_s")
    verified_cost = _run_record(dev, verification)[2].get("elapsed_s")
    if dev.suite.target_stage == "research-progress":
        from arise.rsi.progress import research_progress

        nested = {}
        for key, value in result["metrics"].items():
            node = nested
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        expected = research_progress(nested, result["hard_constraints"])
        if result["research_progress"] and result["research_progress"] != expected:
            raise ValueError("research progress differs from the frozen protocol")
        result["research_progress"] = expected
        if result["known"]:
            result["score"] = expected["utility"]
            result["accepted"] = expected["promotion_allowed"]
        result["scope"] += "; " + expected["scope"]
    elif dev.suite.objective == "reconstruction" and dev.suite.comparison_scope != "component":
        physical = {
            "task_success",
            "legal_control",
            "no_state_injection",
            "no_hidden_binding",
            "collision_verified",
            "full_replay",
        }
        required = {
            "calibration": {
                "native_projection_verified",
                "initial_state_verified",
                "multiframe_verified",
                "all_views",
            },
            "physics": physical,
            "appearance": physical | {"all_views"},
            "complete": physical | {"geometry_verified", "all_views"},
        }[dev.suite.target_stage]
        if any(result["hard_constraints"].get(k) is not True for k in required):
            result["accepted"] = False
            result["scope"] += "; reconstruction hard evidence missing or failed"
        if dev.suite.target_stage != "complete":
            result["scope"] += f"; {dev.suite.target_stage} stage only, not complete reconstruction"
    result["metrics"]["charged_wall_s"] = (
        prepared_cost + verified_cost
        if all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in (prepared_cost, verified_cost)
        )
        else None
    )
    result["evidence"]["cost_scope"] = (
        "preparation plus verification wall; nested native time counted once; "
        "developer CLI costs remain in campaign receipts"
    )
    if dev.suite.target_stage == "research-progress":
        result["research_progress"] = research_progress(
            result["metrics"], result["hard_constraints"]
        )
    return result
