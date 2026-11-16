"""Fitting-only feedback projection shared by the host prompt and CLI summary."""

import json
from pathlib import Path

from arise.rsi.progress import research_progress
from arise.rsi.reward import summarize_metrics
from arise.runtime.provenance import digest


def fitting_feedback(feedback: dict) -> dict:
    """Keep numerical validation/test truth in host state, not the next coding turn."""
    return {
        key: value
        for key, value in feedback.items()
        if key
        not in {
            "reports",
            "failures",
            "assessor_state",
            "assessment",
        }
    }


def compact_feedback(feedback: dict, path: Path) -> dict:
    """An explicit factual prompt projection; full fitting values are never truncated."""
    fitting = fitting_feedback(feedback)
    result = {
        "full_fitting_feedback": {"path": str(path), "sha256": digest(path)},
        "scope": "compact fitting facts; read the owned file for all raw values and failures",
    }

    def section(name, value, limit=4096):
        # Omit whole diagnostic structures with an explicit locator, never string
        # slices or rounded scientific values. The lossless file remains protected.
        if len(json.dumps(value, allow_nan=False).encode()) <= limit:
            result[name] = value
        else:
            result[name] = {
                "inline": False,
                "details": str(path),
                "section": name,
                "count": len(value) if isinstance(value, (dict, list)) else None,
            }

    section(
        "status",
        {
            k: fitting[k]
            for k in (
                "state",
                "error",
                "retry_error",
                "complete",
                "development_only",
                "assessed_stage",
                "stage",
                "stage_passed",
                "validation_outcome",
                "error_boundary",
                "error_streak",
                "quality_improved",
                "improved",
                "reconstruction_valid",
                "measurement_valid",
                "baseline",
                "fit_validation_passed",
                "reason",
                "remaining",
                "repair",
                "next_action",
                "route",
                "required_tool",
                "scene",
                "scene_sha256",
                "initial_state_sha256",
                "id",
                "run",
                "elapsed_s",
                "previous_feedback",
            )
            if k in fitting
        },
    )
    fit = fitting.get("fit_feedback", {})
    if fitting.get("component_metrics"):
        section("component_metrics", fitting["component_metrics"])
    if fit:
        cost = fitting.get("recursion", {}).get("cumulative_s", fitting.get("elapsed_s"))
        metrics, hard = summarize_metrics({"fit_feedback": fit}, cost)
        section("hard_constraints", hard)
        section("research_progress", research_progress(metrics, hard))
        section(
            "diagnostics",
            {
                group: {
                    k: v
                    for k, v in metrics.get(group, {}).items()
                    if k not in {"views", "observations"}
                }
                for group in ("registration", "physics", "visual")
            },
        )
        # Include every fitting episode's failure list, including failed task gates.
        failures = {
            **({"stage": fit["failures"]} if "failures" in fit else {}),
            **{k: v["failures"] for k, v in fit.items() if isinstance(v, dict) and "failures" in v},
        }
        result["fitting_failure_count"] = sum(len(v) for v in failures.values())
        section("fitting_failures", failures)
        for name in (
            "automatic_checks",
            "diagnosis",
            "execution_io",
            "visual_evidence",
            "qualitative",
            "successful_runs",
            "required_successes",
        ):
            if name in fit:
                section(name, fit[name], 2048)
    recursion = fitting.get("recursion", {})
    if recursion:
        comparison = recursion.get("progress_comparison", {})
        if comparison:
            section(
                "retention",
                {
                    k: comparison[k]
                    for k in (
                        "version",
                        "allowed",
                        "improved",
                        "regressions",
                        "gains",
                        "component_deltas",
                    )
                    if k in comparison
                },
                2048,
            )
        section(
            "recursion",
            {
                k: recursion[k]
                for k in (
                    "round",
                    "candidate",
                    "parent",
                    "scene",
                    "decision",
                    "effective",
                    "cumulative_s",
                )
                if k in recursion
            },
            2048,
        )
    for name in ("outputs", "log", "summary", "review_images", "repair_stack", "intervention"):
        if name in fitting:
            section(name, fitting[name], 2048)
    return result


def result_summary(feedback: dict) -> dict:
    summary = {k: v for k, v in feedback.items() if k != "reports"}
    if "reports" in feedback:
        summary["reports"] = {
            name: {
                "valid": r.get("valid"),
                "complete_task_success": r.get("complete_task_success"),
                "run": r.get("run"),
                "views": {
                    view: {metric: data.get(metric) for metric in ("ssim", "psnr_db")}
                    for view, data in r.get("visual", {}).get("views", {}).items()
                },
            }
            for name, r in feedback["reports"].items()
        }
    return summary
