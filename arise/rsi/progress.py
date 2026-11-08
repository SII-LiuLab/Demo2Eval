"""Observable research progress, explicitly separate from final gated quality."""

from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import Field

from arise.domain.contracts import Contract, read_contract
from arise.rsi.reward import QualityMetric, RewardProfile, evaluate_reward, flatten_metrics

PROTOCOL = Path(__file__).resolve().parents[2] / "configs/protocols/research-progress.yaml"
UNSAFE = ("legal_control", "no_state_injection", "no_hidden_binding", "collision_verified")


class ProgressGuard(Contract):
    direction: Literal["higher", "lower"]
    tolerance: float = Field(ge=0, allow_inf_nan=False)
    when_parent_known: bool = True
    minimum_parent_ordinal: int = Field(default=0, ge=0, le=6)


class ProgressProtocol(Contract):
    version: str
    diagnostic_fraction: float = Field(gt=0, lt=1)
    tiers: dict[str, tuple[str, ...]]
    guardrails: dict[str, ProgressGuard]
    diagnostics: dict[str, dict[str, QualityMetric]]


def research_progress(metrics: dict, hard: dict, protocol: Path = PROTOCOL) -> dict:
    policy = read_contract(protocol, ProgressProtocol)
    ordinal, tier = 0, "unverified"
    stages = {}
    for name, requirements in policy.tiers.items():
        facts = [hard.get(k) for k in requirements]
        stages[name] = False if False in facts else True if all(v is True for v in facts) else None
        if ordinal == len(stages) - 1 and stages[name] is True:
            ordinal, tier = len(stages), name
    flat = flatten_metrics(metrics)
    rules = policy.diagnostics.get(tier, policy.diagnostics.get("unverified", {}))
    components = {}
    for name, rule in rules.items():
        value = flat.get(name)
        components[name] = (
            min(1.0, max(0.0, (value - rule.bad) / (rule.good - rule.bad)))
            if value is not None and isfinite(value)
            else None
        )
    # Missing diagnostics contribute no utility, and retain null raw components.
    weight = sum(rule.weight for rule in rules.values())
    diagnostic = sum(rules[k].weight * v for k, v in components.items() if v is not None)
    diagnostic = diagnostic / weight if weight else 0.0
    blocked = [k for k in UNSAFE if hard.get(k) is False]
    return {
        "version": policy.version,
        "ordinal": ordinal,
        "tier": tier,
        "utility": ordinal + policy.diagnostic_fraction * diagnostic,
        "promotion_allowed": not blocked,
        "blocked": blocked,
        "stages": stages,
        "components": components,
        "unknown": [k for keys in policy.tiers.values() for k in keys if hard.get(k) is None],
        "scope": (
            "observable research stage only; not SimReady, "
            "independent geometry or policy certification"
        ),
    }


def preserved_evidence(parent: dict, candidate: dict) -> list[str]:
    """Known parent successes cannot disappear, even when later stages remain unknown."""
    return [k for k, v in parent.items() if v is True and candidate.get(k) is not True]


def compare_progress(
    parent: dict | None,
    candidate: dict,
    protocol: Path = PROTOCOL,
    *,
    guardrails: dict | None = None,
    component_metrics: dict | None = None,
    minimum_gain: float = 0,
) -> dict:
    """Compare measured stages with the frozen protocol, never with task reward flags."""
    policy = read_contract(protocol, ProgressProtocol)
    hard = candidate["hard_constraints"]
    progress = research_progress(candidate["metrics"], hard, protocol)
    regressions = list(progress["blocked"])
    previous = None
    gains = []
    component_deltas = {}
    if parent is not None:
        previous = research_progress(parent["metrics"], parent["hard_constraints"], protocol)
        regressions += preserved_evidence(parent["hard_constraints"], hard)

        def value(row, name):
            if name == "task_success":
                fact = row["hard_constraints"].get(name)
                return int(fact) if type(fact) is bool else None
            flat = flatten_metrics(row["metrics"])
            return flat.get(name, flat.get("visual." + name))

        for name, guard in {**(guardrails or {}), **policy.guardrails}.items():
            if previous["ordinal"] < getattr(guard, "minimum_parent_ordinal", 0):
                continue
            before, after = value(parent, name), value(candidate, name)
            if (before is None or not isfinite(before)) and guard.when_parent_known:
                continue
            direction = 1 if guard.direction == "higher" else -1
            if (
                before is None
                or after is None
                or not isfinite(before)
                or not isfinite(after)
                or direction * (after - before) < -guard.tolerance
            ):
                regressions.append(name)
        costs = ("charged_wall_s", "cost_s", "cost.tokens", "cost.native_calls")
        # Raw observed components remain useful before their certification tier.
        rules = (
            component_metrics
            if component_metrics is not None
            else {
                name: rule for group in policy.diagnostics.values() for name, rule in group.items()
            }
        )
        for name, rule in rules.items():
            if name in costs:
                continue
            before, after = value(parent, name), value(candidate, name)
            if before is None or not isfinite(before):
                continue
            if after is None or not isfinite(after):
                regressions.append(name)
                continue
            delta = (1 if rule.direction == "higher" else -1) * (after - before)
            component_deltas[name] = delta
            tolerance = getattr(
                rule,
                "tolerance",
                getattr(
                    policy.guardrails.get(name, policy.guardrails.get(name.rsplit(".", 1)[-1])),
                    "tolerance",
                    0.0,
                ),
            )
            if delta < -tolerance:
                regressions.append(name)
            if delta > max(minimum_gain, tolerance, 1e-12):
                gains.append(name)
        # Cost is an improvement only alongside matched, measured quality.
        for name in costs:
            rule = rules.get(name)
            if rule is None or rule.direction != "lower":
                continue
            before, after = value(parent, name), value(candidate, name)
            if before is not None and after is not None and isfinite(before) and isfinite(after):
                component_deltas[name] = before - after
                if (
                    component_deltas
                    and any(k in rules and k not in costs for k in component_deltas)
                    and before - after > max(minimum_gain, getattr(rule, "tolerance", 0))
                ):
                    gains.append(name)
        if progress["utility"] < previous["utility"]:
            regressions.append("research_progress.utility")
    allowed = not regressions
    return {
        "version": policy.version,
        "allowed": allowed,
        "improved": allowed
        and (
            bool(gains)
            or progress["utility"] > (previous["utility"] if previous else 0) + minimum_gain
        ),
        "gains": gains,
        "component_deltas": component_deltas,
        "regressions": list(dict.fromkeys(regressions)),
        "progress": progress,
        "parent_progress": previous,
    }


def observable_reward(metrics: dict, hard: dict, final_policy: RewardProfile) -> dict:
    """Reuse frozen observable metric rules; never fill in independent geometry truth."""
    protocol = read_contract(PROTOCOL, ProgressProtocol)
    requirements = tuple(
        dict.fromkeys(
            [k for k in final_policy.hard_constraints if k != "geometry_verified"]
            + [k for keys in protocol.tiers.values() for k in keys]
        )
    )
    profile = RewardProfile(
        version="observable-" + final_policy.version,
        hard_constraints=requirements,
        metrics={k: v for k, v in final_policy.metrics.items() if not k.startswith("geometry.")},
    )
    return {
        **evaluate_reward(metrics, hard, profile),
        "scope": (
            "observable source/task/visual quality; "
            "not independent geometry or policy certification"
        ),
    }
