"""Bounded reconstruction search and separately gated reusable-method publication."""

from __future__ import annotations

import numpy as np

from arise.domain.contracts import SceneSpec
from arise.rsi.config import Method


def flatten(value, path="") -> dict:
    if isinstance(value, dict):
        return {
            k: v for key, child in value.items() for k, v in flatten(child, f"{path}/{key}").items()
        }
    if isinstance(value, list):
        return {
            k: v for i, child in enumerate(value) for k, v in flatten(child, f"{path}/{i}").items()
        }
    return {path: value}


def validate_change(base: SceneSpec, candidate: SceneSpec, method: Method) -> dict:
    before = flatten(base.model_dump(mode="json"))
    after = flatten(candidate.model_dump(mode="json"))
    allowed = {p.path: p for p in method.parameters}
    changed = {}
    for path in before.keys() | after.keys():
        if before.get(path) == after.get(path) or path == "/version":
            continue
        tokens = path.strip("/").split("/")
        if tokens[0] in {"task", "case", "world_frame", "physics_dt_s", "solver", "render"}:
            raise ValueError(f"immutable experiment boundary: {path}")
        if tokens[0] == "sensors" and tokens[2] not in {"pose", "intrinsics", "distortion"}:
            raise ValueError(f"immutable sensor protocol: {path}")
        if tokens[0] == "robots" and tokens[2] not in {"pose", "actuators", "gravity_compensation"}:
            raise ValueError(f"immutable robot protocol or measured initial state: {path}")
        if path not in allowed:
            raise ValueError(f"method modified an undeclared field: {path}")
        rule, value = allowed[path], after.get(path)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"search parameter is not numeric: {path}")
        if not rule.lower <= value <= rule.upper:
            raise ValueError(f"candidate exceeds the frozen parameter bound: {path}")
        if not rule.unit or not rule.basis or rule.lower > rule.upper:
            raise ValueError("parameter bounds need units and evidence")
        old = before.get(path)
        # Roundoff is a no-op only after the field and its frozen bounds pass validation.
        if isinstance(old, (int, float)) and np.isclose(
            old, value, rtol=8 * np.finfo(float).eps, atol=0
        ):
            continue
        changed[path] = {"before": before.get(path), "after": value, "unit": rule.unit}
    return changed


def compare(baseline: dict, candidate: dict, policy: dict) -> dict:
    """A local gain cannot offset a degraded view, trajectory or task result."""
    reasons, gains, deltas = [], [], {}
    if not candidate.get("valid"):
        return {"improved": False, "reasons": ["invalid or incomplete rollout"]}
    if baseline.get("object_catalog_sha256") != candidate.get("object_catalog_sha256"):
        return {"improved": False, "reasons": ["task-object inventory version changed"]}
    if baseline.get("view_protocol_sha256") != candidate.get("view_protocol_sha256"):
        return {"improved": False, "reasons": ["view evidence protocol changed"]}
    old_visual, new_visual = baseline["visual"], candidate["visual"]
    for name in ("metric_version", "metric_implementation_sha256", "episode", "scope"):
        if old_visual.get(name) != new_visual.get(name):
            return {"improved": False, "reasons": [f"evaluation protocol changed: {name}"]}
    if old_visual.get("sources", {}).get("masks") != new_visual.get("sources", {}).get("masks"):
        return {"improved": False, "reasons": ["semantic reference version changed"]}
    for name in ("mode", "physics_dt_s", "actuator_drive_types"):
        if baseline.get("physical", {}).get(name) != candidate.get("physical", {}).get(name):
            return {"improved": False, "reasons": [f"replay protocol changed: {name}"]}

    def render_protocol(value):
        if value is None:
            return None
        # Representation changes are admitted separately by the host scene guard.
        return {k: v for k, v in value.items() if k != "neural_background"}

    if render_protocol(baseline.get("physical", {}).get("render_profile")) != render_protocol(
        candidate.get("physical", {}).get("render_profile")
    ):
        return {"improved": False, "reasons": ["render protocol changed"]}
    legacy_predicate = {"version": "geometry-1", "boundary_tolerance_m": 0.0}
    if baseline.get("physical", {}).get("predicate_protocol", legacy_predicate) != candidate.get(
        "physical", {}
    ).get("predicate_protocol", legacy_predicate):
        return {"improved": False, "reasons": ["task predicate protocol changed; rescore both"]}
    if baseline.get("task_success") and not candidate.get("task_success"):
        reasons.append("task success regressed")
    if (
        candidate["joint_rmse_rad"]
        > baseline["joint_rmse_rad"] + policy["regression"]["joint_rmse_rad"]
    ):
        reasons.append("joint trajectory regressed")
    before, after = baseline["visual"]["views"], candidate["visual"]["views"]
    if set(before) != set(after):
        return {"improved": False, "reasons": ["view set changed"]}

    def metric_change(old, new, metric, label, *, promotion=True):
        if metric not in policy["regression"] or old is None:
            return
        if new is None:
            reasons.append(f"{label}/{metric} became unknown")
            return
        delta = new["mean"] - old["mean"]
        direction = -1 if metric in {"lpips", "boundary_mean_px", "temporal_error"} else 1
        deltas.setdefault(label, {})[metric] = delta
        if direction * delta < -policy["regression"][metric]:
            reasons.append(f"{label}/{metric} regressed")
        if promotion and direction * delta >= policy["improvement"][metric]:
            gains.append(f"{label}/{metric}")

    for view in before:
        deltas[view] = {}
        old_view, new_view = before[view], after[view]
        if old_view.get("frames") != new_view.get("frames"):
            reasons.append(f"{view}/frame coverage changed")
        old_clock = old_view.get("clock_error_max_s")
        new_clock = new_view.get("clock_error_max_s")
        if old_clock is not None and (
            new_clock is None
            or new_clock > old_clock + policy["regression"].get("clock_error_s", 0.0005)
        ):
            reasons.append(f"{view}/capture timing regressed")
        old_phases, new_phases = old_view.get("phases", []), new_view.get("phases", [])
        if len(old_phases) != len(new_phases):
            reasons.append(f"{view}/task phase coverage changed")
        for phase, (old, new) in enumerate(zip(old_phases, new_phases, strict=False)):
            for metric in ("ssim", "psnr_db", "lpips", "temporal_error"):
                metric_change(
                    old.get(metric),
                    new.get(metric),
                    metric,
                    f"{view}/phase{phase}",
                    promotion=False,
                )
        for metric in ("ssim", "psnr_db", "lpips", "temporal_error"):
            metric_change(old_view.get(metric), new_view.get(metric), metric, view)
        for label, old in before[view].get("regions", {}).items():
            new = after[view].get("regions", {}).get(label)
            if new is None or old.get("frames") != new.get("frames"):
                reasons.append(f"{view}/{label} reference disappeared")
                continue
            for metric in ("iou", "ssim", "psnr_db", "lpips", "boundary_mean_px"):
                metric_change(old.get(metric), new.get(metric), metric, f"{view}/{label}")
    old_physics, new_physics = baseline.get("physical", {}), candidate.get("physical", {})
    for name, tolerance in [
        ("contact_penetration_max_m", 1e-5),
        ("persistent_penetration_m", 1e-5),
        ("event_time_error_s", 0.004),
    ]:
        old, new = old_physics.get(name), new_physics.get(name)
        if old is not None and (new is None or new > old + tolerance):
            reasons.append(f"physical/{name} regressed")
    if new_physics.get("pose_injections_after_reset", 0) != 0:
        reasons.append("runtime pose injection")
    return {
        "improved": bool(gains) and not reasons,
        "gains": gains,
        "reasons": reasons,
        "deltas": deltas,
    }


def compare_cases(baseline: dict, candidate: dict, validation: list[str], policy: dict) -> dict:
    """A validation gain cannot hide a fitting-case or another held-case regression."""
    if set(baseline) != set(candidate) or not set(validation) <= set(candidate):
        return {"improved": False, "cases": {}, "reason": "case inventory changed"}
    comparisons = {name: compare(baseline[name], candidate[name], policy) for name in candidate}
    compatible = all(
        not result.get("reasons") and candidate[name].get("valid")
        for name, result in comparisons.items()
    )
    return {
        "improved": compatible and any(comparisons[n]["improved"] for n in validation),
        "cases": comparisons,
    }
