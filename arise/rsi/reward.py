"""Versioned diagnostic quality; unknown or failed hard evidence never earns a reward."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from arise.domain.contracts import Contract, Finite
from arise.rsi.evidence import physical_constraints


class QualityMetric(Contract):
    weight: Finite = Field(gt=0)
    direction: Literal["higher", "lower"]
    bad: Finite
    good: Finite

    @model_validator(mode="after")
    def ordered(self):
        if (self.direction == "higher" and self.good <= self.bad) or (
            self.direction == "lower" and self.good >= self.bad
        ):
            raise ValueError("quality normalization must follow the declared direction")
        return self


class RewardProfile(Contract):
    version: str
    hard_constraints: tuple[str, ...] = Field(min_length=1)
    metrics: dict[str, QualityMetric] = Field(min_length=1)


class RewardPolicy(RewardProfile):
    stage_profiles: dict[str, RewardProfile] = Field(default_factory=dict)


def flatten_metrics(value: dict, prefix: str = "") -> dict:
    result = {}
    for name, item in value.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(item, dict):
            result.update(flatten_metrics(item, key))
        elif item is None or (isinstance(item, (int, float)) and not isinstance(item, bool)):
            result[key] = item
    return result


def evaluate_reward(metrics: dict, hard: dict, policy: RewardProfile) -> dict:
    flat = flatten_metrics(metrics)
    failed = [name for name in policy.hard_constraints if hard.get(name) is False]
    unknown = [
        name
        for name in policy.hard_constraints
        if hard.get(name) is not True and hard.get(name) is not False
    ]
    components, missing = {}, []
    for name, rule in policy.metrics.items():
        value = flat.get(name)
        if value is None or not np.isfinite(value):
            components[name] = None
            missing.append(name)
        else:
            components[name] = float(np.clip((value - rule.bad) / (rule.good - rule.bad), 0, 1))
    weight = sum(rule.weight for rule in policy.metrics.values())
    known_weight = sum(
        policy.metrics[name].weight for name, v in components.items() if v is not None
    )
    diagnostic = (
        sum(policy.metrics[name].weight * v for name, v in components.items() if v is not None)
        / known_weight
        if known_weight
        else None
    )
    eligible = not failed and not unknown
    return {
        "version": policy.version,
        "eligible": eligible,
        "reward": diagnostic if eligible and not missing else None,
        "diagnostic_score": diagnostic,
        "metric_coverage": known_weight / weight,
        "failed_hard_constraints": failed,
        "unknown_hard_constraints": unknown,
        "missing_metrics": missing,
        "components": components,
    }


def registration_support(report: dict):
    if report.get("support_fraction") is not None:
        return report["support_fraction"]
    rows = report.get("observations", []) or [
        row for view in report.get("views", {}).values() for row in view.get("observations", [])
    ]
    if not rows or any(row.get("reference_status") for row in rows):
        return None
    if all("iou" in row for row in rows):
        return min((row["iou"] for row in rows if row["iou"] is not None), default=None)
    if all("error_px" in row for row in rows):
        return sum(row["error_px"] is not None for row in rows) / len(rows)
    return None


def summarize_metrics(feedback: dict, elapsed_s: float) -> tuple[dict, dict]:
    """Keep per-view/phase/region summaries; never average away a bad foreground region."""
    fit = feedback.get("fit_feedback", {})
    reports = [v["report"] for v in fit.values() if isinstance(v, dict) and "report" in v]
    if reports:
        reports = {name: v["report"] for name, v in fit.items() if "report" in v}
        combined = {name: summarize_metrics(r, elapsed_s) for name, r in reports.items()}
        metrics = {"episodes": {name: v[0] for name, v in combined.items()}}
        metrics["cost_s"] = elapsed_s
        for group in ("visual", "physics", "geometry", "registration"):
            metrics[group] = {}
            names = set().union(*(value[0].get(group, {}) for value in combined.values()))
            for name in names:
                if name in {"views", "verified"}:
                    continue
                values = [value[0].get(group, {}).get(name) for value in combined.values()]
                if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in values):
                    metrics[group][name] = None
                else:
                    reduce = min if name in {"ssim_worst", "psnr_db_worst"} else max
                    metrics[group][name] = reduce(values)
        keys = set().union(*(v[1] for v in combined.values()))
        hard = {
            k: False
            if any(v[1].get(k) is False for v in combined.values())
            else True
            if all(v[1].get(k) is True for v in combined.values())
            else None
            for k in keys
        }
        return metrics, hard
    physical = feedback.get("physical", fit.get("physical", {}))
    visual = feedback.get("visual", fit.get("visual", {}))
    observations = fit.get("observations", [])
    rmse = np.asarray(physical.get("joint_rmse_rad", []), float)
    metrics = {
        "cost_s": elapsed_s,
        "localization": {
            f"{o['sensor']}/{o['instance']}": {
                k: o[k] for k in ("iou", "symmetric_mean_px", "positive_mean_px") if k in o
            }
            for o in observations
        },
        "physics": {
            "joint_rmse_max_rad": float(rmse.max())
            if rmse.size and np.isfinite(rmse).all()
            else None,
            "penetration_max_m": physical.get("contact_penetration_max_m"),
            "gripper_rmse_normalized": physical.get("gripper_rmse_normalized"),
        },
        "visual": {"views": visual.get("views", {})},
        "geometry": feedback.get("independent_geometry", {}),
        "registration": {
            "reprojection_rmse_px": fit.get("multiframe", {}).get("reprojection_rmse_px"),
            "error_px": fit.get("multiframe", {}).get("registration_error_px"),
            "metric": fit.get("multiframe", {}).get("registration_error_metric"),
            "support_fraction": registration_support(fit.get("multiframe", {})),
            "views": fit.get("multiframe", {}).get("views", {}),
            "observations": fit.get("multiframe", {}).get("observations", []),
        },
    }
    values = {key: [] for key in ("ssim", "psnr_db", "lpips", "boundary_mean_px", "temporal_error")}

    def collect(node):
        if not isinstance(node, dict):
            return
        for key, child in node.items():
            if key in values and isinstance(child, dict):
                value = child.get("mean")
                if value is not None and np.isfinite(value):
                    values[key].append(value)
            else:
                if isinstance(child, list):
                    for part in child:
                        collect(part)
                else:
                    collect(child)

    collect(visual.get("views", {}))
    metrics["visual"].update(
        {
            key + "_worst": (min(v) if key in {"ssim", "psnr_db"} else max(v)) if v else None
            for key, v in values.items()
        }
    )
    hard = physical_constraints(physical)
    hard["all_views"] = visual.get("all_views")
    hard["visual_pass"] = feedback.get("visual_pass", fit.get("visual_pass"))
    hard["geometry_verified"] = feedback.get("independent_geometry", {}).get("verified")
    hard["native_projection_verified"] = fit.get("native_projection_verified")
    hard["initial_state_verified"] = fit.get("initial_state_verified")
    hard["multiframe_verified"] = fit.get("multiframe", {}).get("accepted")
    hard["repeatability_verified"] = feedback.get(
        "repeatability_verified", fit.get("repeatability_verified")
    )
    source = [
        hard.get(k)
        for k in ("native_projection_verified", "initial_state_verified", "multiframe_verified")
    ]
    hard["source_supported"] = (
        False
        if any(v is False for v in source)
        else True
        if all(v is True for v in source)
        else None
    )
    for role in ("foreground", "background"):
        supported = []
        for view in visual.get("views", {}).values():
            for region in view.get("regions", {}).values():
                value = (region.get("lpips") or {}).get("mean")
                if region.get("role") == role and value is not None:
                    supported.append(value)
        metrics["visual"][role + "_lpips_mean"] = float(np.mean(supported)) if supported else None
    return metrics, hard
