"""Host-owned feedback quotas, binding checks and conditional SR equivalence."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import beta

from arise.domain.evaluation import (
    ClosureEvidence,
    EvaluationScope,
    EvaluationTrial,
    FeedbackReport,
    FeedbackRequest,
)
from arise.runtime.process import process_identity, resolve_process
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def verify_scope(scope: EvaluationScope, base: Path) -> tuple[Path, ...]:
    def pins(value):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                yield value
            else:
                for item in value.values():
                    yield from pins(item)
        elif isinstance(value, list):
            for item in value:
                yield from pins(item)

    resources = []
    for pin in pins(scope.model_dump(mode="json")):
        path = (base / pin["path"]).resolve()
        if not path.is_file() or digest(path) != pin["sha256"]:
            raise ValueError("fixed evaluation input is missing or changed: " + str(path))
        resources.append(path)
    return tuple(dict.fromkeys(resources))


class FeedbackHost:
    """One quota per task/campaign, independent of method versions or CLI sessions."""

    def __init__(self, ledger: Path, campaign: str, scope: EvaluationScope, *, base: Path):
        verify_scope(scope, base)
        self.ledger, self.campaign, self.scope, self.base = ledger, campaign, scope, base
        with Store(ledger) as store:
            store.db.execute("""CREATE TABLE IF NOT EXISTS feedback_trials (
                campaign TEXT, task TEXT, request TEXT, kind TEXT, definition TEXT,
                state TEXT, started REAL, ended REAL, result TEXT,
                PRIMARY KEY(campaign,task,request))""")
            store.db.commit()
            store.db.execute("BEGIN IMMEDIATE")
            entity = f"{campaign}/{scope.task}"
            old = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='feedback_scope' LIMIT 1",
                (entity,),
            ).fetchone()
            if old and json.loads(old[0])["identity"] != scope.identity:
                store.db.rollback()
                raise ValueError("campaign deployment scope changed; freeze a new comparison")
            if old is None:
                store.db.execute(
                    "INSERT INTO events(entity,kind,detail,created) VALUES(?,?,?,?)",
                    (
                        entity,
                        "feedback_scope",
                        json.dumps({"identity": scope.identity}),
                        time.time(),
                    ),
                )
            store.db.commit()

    def execute(self, request: FeedbackRequest, run: Callable[[], dict]) -> dict:
        verify_scope(self.scope, self.base)
        if request.scope != self.scope.identity or request.task != self.scope.task:
            raise ValueError("feedback request differs from the frozen policy/task scope")
        conditions = {c.id: c for c in self.scope.conditions}
        if len(set(request.conditions)) != len(request.conditions) or any(
            c not in conditions or conditions[c].split != request.split for c in request.conditions
        ):
            raise ValueError("feedback conditions differ from their frozen split")
        if request.kind == "policy" and len(request.conditions) > self.scope.policy_batch_limit:
            raise ValueError("policy evaluation exceeds its declared rollout batch limit")
        definition = request.model_dump_json()
        with Store(self.ledger) as store, store.db:
            store.db.execute("BEGIN IMMEDIATE")
            row = store.db.execute(
                "SELECT * FROM feedback_trials WHERE campaign=? AND task=? AND request=?",
                (self.campaign, request.task, request.id),
            ).fetchone()
            if row:
                if row["definition"] != definition:
                    raise ValueError("a feedback identity cannot change its scene, method or scope")
                if row["state"] == "completed":
                    return json.loads(row["result"])
                raise RuntimeError(
                    "feedback attempt is owned or unresolved; do not repeat a rollout"
                )
            previous = store.db.execute(
                "SELECT definition FROM feedback_trials "
                "WHERE campaign=? AND task=? AND kind='policy'",
                (self.campaign, request.task),
            ).fetchall()
            reserved = sum(len(json.loads(r[0])["conditions"]) for r in previous)
            if request.kind == "policy" and (
                len(previous) >= self.scope.policy_evaluation_limit
                or reserved + len(request.conditions) > self.scope.policy_rollout_limit
            ):
                raise ValueError("task policy rollout quota exhausted; sessions do not reset it")
            store.db.execute(
                "INSERT INTO feedback_trials VALUES(?,?,?,?,?,'running',?,NULL,NULL)",
                (self.campaign, request.task, request.id, request.kind, definition, time.time()),
            )
            store.db.execute(
                "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                (
                    f"{self.campaign}/{request.task}/{request.id}",
                    "feedback_owner",
                    time.time(),
                    json.dumps(process_identity(os.getpid())),
                ),
            )
        try:
            result = run()
            verify_scope(self.scope, self.base)
            if not isinstance(result, dict):
                raise ValueError("feedback worker must return a structured result")
            payload = {"request": request.model_dump(mode="json"), "result": result}
            encoded = json.dumps(payload, allow_nan=False)
        except BaseException as error:
            with Store(self.ledger) as store, store.db:
                store.db.execute(
                    "UPDATE feedback_trials SET state='failed',ended=?,result=? "
                    "WHERE campaign=? AND task=? AND request=?",
                    (
                        time.time(),
                        json.dumps({"error": str(error)[:1000]}),
                        self.campaign,
                        request.task,
                        request.id,
                    ),
                )
            raise
        with Store(self.ledger) as store, store.db:
            store.db.execute(
                "UPDATE feedback_trials SET state='completed',ended=?,result=? "
                "WHERE campaign=? AND task=? AND request=?",
                (time.time(), encoded, self.campaign, request.task, request.id),
            )
        return payload

    def reconcile(self, request: FeedbackRequest, report: FeedbackReport, *, base: Path) -> dict:
        """Adopt independently verified existing evidence after controller loss.

        Never starts a worker or refunds an attempt. CLI native recovery first
        validates the completed job's archive, outputs and trace via native_feedback.
        """
        verify_scope(self.scope, self.base)
        validate_feedback(self.scope, request, report, base)
        if request.task != self.scope.task or request.scope != self.scope.identity:
            raise ValueError("recovery changed the frozen feedback scope")
        with Store(self.ledger) as store, store.db:
            store.db.execute("BEGIN IMMEDIATE")
            row = store.db.execute(
                "SELECT * FROM feedback_trials WHERE campaign=? AND task=? AND request=?",
                (self.campaign, request.task, request.id),
            ).fetchone()
            if row is None or row["definition"] != request.model_dump_json():
                raise ValueError("recovery needs the original reserved feedback request")
            if row["state"] == "completed":
                return json.loads(row["result"])
            owner = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='feedback_owner' "
                "ORDER BY id DESC LIMIT 1",
                (f"{self.campaign}/{request.task}/{request.id}",),
            ).fetchone()
            if row["state"] == "running":
                if owner is None or json.loads(owner[0]) is None:
                    raise RuntimeError("feedback ownership is unknown; inspect the host checkpoint")
                identity = resolve_process(json.loads(owner[0]))
                if identity is not None:
                    raise RuntimeError("feedback owner is active or requires host process view")
            payload = {
                "request": request.model_dump(mode="json"),
                "result": report.model_dump(mode="json"),
                "reconciled": True,
            }
            store.db.execute(
                "UPDATE feedback_trials SET state='completed',ended=?,result=? "
                "WHERE campaign=? AND task=? AND request=?",
                (
                    time.time(),
                    json.dumps(payload, allow_nan=False),
                    self.campaign,
                    request.task,
                    request.id,
                ),
            )
        return payload

    @staticmethod
    def agent_feedback(payload: dict) -> dict:
        request = payload["request"]
        if request["split"] == "test":
            return {"state": "final-test-recorded", "feedback_available": False}
        return payload


def _interval(outcomes: list[bool], alpha: float) -> tuple[float, float]:
    n, wins = len(outcomes), sum(outcomes)
    if not n:
        return 0.0, 1.0
    return (
        float(beta.ppf(alpha / 2, wins, n - wins + 1)) if wins else 0.0,
        float(beta.ppf(1 - alpha / 2, wins + 1, n - wins)) if wins < n else 1.0,
    )


def _agreement_metrics(real, simulated):
    real, simulated = np.asarray(real, float), np.asarray(simulated, float)
    # SIMPLER's directed pair definition, including ties:
    # https://github.com/simpler-env/SimplerEnv/blob/main/simpler_env/utils/metrics.py
    disagree = (simulated[:, None] > simulated) != (real[:, None] > real)
    violations = np.abs(real[:, None] - real) * disagree
    pearson = (
        float(np.corrcoef(real, simulated)[0, 1])
        if (len(real) > 1 and np.ptp(real) > 0 and np.ptp(simulated) > 0)
        else None
    )
    return {
        "absolute_sr_mae": float(np.mean(np.abs(real - simulated))),
        "pearson": pearson,
        "mmrv": float(violations.max(axis=1).mean()),
    }


def strategy_agreement(scope, real, simulated, *, split="test", draws=1000, seed=0):
    """Fixed-condition SR and ranking feedback; never select a favorable trial window."""
    if type(draws) is not int or not 0 <= draws <= 10000:
        raise ValueError("uncertainty draws must be a finite bounded count")
    policies = sorted(p.name for p in scope.policies)
    conditions = [c for c in scope.conditions if c.split == split]
    tables, cells = [], {}
    for side, trials in (("real", real), ("simulated", simulated)):
        table = {}
        for trial in trials:
            if trial.scope != scope.identity:
                raise ValueError("strategy comparison changed its frozen evaluation scope")
            if trial.mode != "policy" or trial.state != "completed":
                continue
            key = trial.policy, trial.condition
            repeats = table.setdefault(key, {})
            if trial.repeat in repeats:
                raise ValueError("duplicate strategy trial; no window selection is allowed")
            repeats[trial.repeat] = trial.success
        tables.append(table)
        cells[side] = {
            p: [list(table.get((p, c.id), {}).values()) for c in conditions] for p in policies
        }
    missing = [
        (side, p, c.id)
        for side in cells
        for p in policies
        for c, values in zip(conditions, cells[side][p], strict=True)
        if not values
    ]
    if not policies or not conditions or missing:
        return {"known": False, "missing": missing, "metrics": None}
    weights = np.asarray([c.weight for c in conditions])
    rates = [
        np.array(
            [
                sum(w * np.mean(v) for w, v in zip(weights, cells[side][p], strict=True))
                for p in policies
            ]
        )
        for side in ("real", "simulated")
    ]
    metrics = _agreement_metrics(*rates)
    pairs = [(i, j) for i in range(len(policies)) for j in range(i + 1, len(policies))]
    contrasts = {
        f"{policies[i]} - {policies[j]}": {
            "real": float(rates[0][i] - rates[0][j]),
            "simulated": float(rates[1][i] - rates[1][j]),
            "difference": float((rates[1][i] - rates[1][j]) - (rates[0][i] - rates[0][j])),
        }
        for i, j in pairs
    }
    matrices, paired = [], True
    for table in tables:
        selected = []
        for c in conditions:
            keys = [set(table[p, c.id]) for p in policies]
            if any(k != keys[0] for k in keys) or len(keys[0]) < 2:
                paired = False
                break
            selected.append(
                np.array(
                    [[table[p, c.id][r] for p in policies] for r in sorted(keys[0])], dtype=float
                )
            )
        matrices.append(selected)
    samples = {k: [] for k in metrics}
    differences = {k: [] for k in contrasts}
    if paired and scope.sampling == "independent-conditional-trials":
        rng = np.random.default_rng(seed)
        for _ in range(draws):
            values = [
                sum(
                    w * m[rng.integers(len(m), size=len(m))].mean(axis=0)
                    for w, m in zip(weights, side, strict=True)
                )
                for side in matrices
            ]
            for key, value in _agreement_metrics(*values).items():
                if value is not None:
                    samples[key].append(value)
            for (i, j), key in zip(pairs, contrasts, strict=True):
                differences[key].append(
                    (values[1][i] - values[1][j]) - (values[0][i] - values[0][j])
                )
    alpha = (1 - scope.confidence) / 2

    def interval(values):
        return np.quantile(values, [alpha, 1 - alpha]).tolist() if values else None

    for key in contrasts:
        contrasts[key]["difference_interval"] = interval(differences[key])
    return {
        "known": True,
        "scope": scope.identity,
        "policies": policies,
        "real_sr": dict(zip(policies, rates[0].tolist(), strict=True)),
        "simulated_sr": dict(zip(policies, rates[1].tolist(), strict=True)),
        "metrics": metrics,
        "contrasts": contrasts,
        "intervals": {k: interval(v) for k, v in samples.items()},
        "valid_bootstrap_draws": {k: len(v) for k, v in samples.items()},
        "uncertainty": "conditional paired-repeat bootstrap, stratified by frozen layout; pointwise"
        if paired and scope.sampling == "independent-conditional-trials" and draws
        else "unknown: insufficient paired repeats or unverified sampling",
        "direction": {"absolute_sr_mae": "lower", "pearson": "higher", "mmrv": "lower"},
    }


def validate_feedback(
    scope: EvaluationScope, request: FeedbackRequest, report: FeedbackReport, base: Path
):
    """Validate a host worker's evidence; never infer physical success from its exit code."""
    if (report.request, report.scope, report.kind) != (request.id, request.scope, request.kind):
        raise ValueError("feedback report changed its request, scope or kind")
    if request.kind == "agent-review":
        if report.review is None or report.review.scope != scope.identity:
            raise ValueError("independent review missing or changed scope")
    if request.kind in {"policy", "layout-replay"}:
        if sorted(r.trial.condition for r in report.rollouts) != sorted(request.conditions):
            raise ValueError("rollouts must cover every requested condition exactly once")
        conditions = {c.id: c for c in scope.conditions}
        for row in report.rollouts:
            trial = row.trial
            if trial.scope != scope.identity or trial.policy not in {
                p.name for p in scope.policies
            }:
                raise ValueError("rollout changed policy or deployment scope")
            if (
                row.layout.sha256 != conditions[trial.condition].layout.sha256
                or row.deployment.sha256 != scope.deployment.sha256
            ):
                raise ValueError("rollout did not align the declared layout/deployment")
            if (request.kind == "policy") != (trial.mode == "policy"):
                raise ValueError("state/command replay and closed-loop policy evidence differ")
            for pin in (row.layout, row.deployment, row.trajectory):
                path = (base / pin.path).resolve()
                if not path.is_file() or digest(path) != pin.sha256:
                    raise ValueError("rollout evidence file missing or changed")


def qualify(
    scope: EvaluationScope,
    real: tuple[EvaluationTrial, ...],
    simulated: tuple[EvaluationTrial, ...],
    closure: ClosureEvidence,
    *,
    behavior_aligned: bool | None = None,
) -> dict:
    """A high simulator SR is neither required nor rewarded by this verifier."""
    targets = [c for c in scope.conditions if c.split == "test"]
    required = closure.model_dump()
    policies = {p.name for p in scope.policies}
    conditions = {c.id: c for c in scope.conditions}
    seen = set()
    for side, trials in (("real", real), ("simulated", simulated)):
        for trial in trials:
            key = (side, trial.policy, trial.condition, trial.repeat)
            if key in seen or trial.scope != scope.identity:
                raise ValueError("duplicate trial or changed deployment/policy scope")
            if trial.policy not in policies or trial.condition not in conditions:
                raise ValueError("trial is outside the declared policy/condition distribution")
            seen.add(key)
    results = {}
    for policy in sorted(policies):
        cells = []
        alpha = (1 - scope.confidence) / max(1, 2 * len(targets) * len(policies))
        for condition in targets:

            def samples(trials, condition=condition, policy=policy):
                return [
                    t.success
                    for t in trials
                    if t.condition == condition.id
                    and t.policy == policy
                    and t.mode == "policy"
                    and t.state == "completed"
                ]

            r, s = samples(real), samples(simulated)
            ri, si = _interval(r, alpha), _interval(s, alpha)
            cells.append(
                {
                    "condition": condition.id,
                    "group": condition.group,
                    "weight": condition.weight,
                    "n_real": len(r),
                    "n_simulated": len(s),
                    "real_sr": sum(r) / len(r) if r else None,
                    "simulated_sr": sum(s) / len(s) if s else None,
                    "delta_interval": (si[0] - ri[1], si[1] - ri[0]),
                }
            )
        complete = bool(cells) and all(c["n_real"] and c["n_simulated"] for c in cells)
        low = sum(c["weight"] * c["delta_interval"][0] for c in cells)
        high = sum(c["weight"] * c["delta_interval"][1] for c in cells)
        equivalent = (
            complete
            and -scope.sr_tolerance <= low <= high <= scope.sr_tolerance
            and all(
                -scope.sr_tolerance
                <= c["delta_interval"][0]
                <= c["delta_interval"][1]
                <= scope.sr_tolerance
                for c in cells
            )
        )
        results[policy] = {
            "conditions": cells,
            "coverage_complete": complete,
            "weighted_delta_interval": (low, high) if cells else None,
            "sr_equivalence": equivalent if scope.sampling != "unverified" else None,
        }
    passed = (
        all(v is True for v in required.values())
        and behavior_aligned is True
        and bool(results)
        and all(r["sr_equivalence"] is True for r in results.values())
    )
    return {
        "scope": scope.identity,
        "strategy_agreement": strategy_agreement(scope, real, simulated),
        "evaluation_grade_simready": passed,
        "closure": required,
        "behavior_aligned": behavior_aligned,
        "policies": results,
        "confidence": scope.confidence,
        "interval_method": "conditional exact binomial bounds with simultaneous union allocation",
        "unknown": [k for k, v in required.items() if v is None],
        "failed": [k for k, v in required.items() if v is False],
        "sampling": scope.sampling,
    }
