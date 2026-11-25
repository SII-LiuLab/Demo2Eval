"""Run Isaac replay once, then read its native and visual evidence independently."""

from __future__ import annotations

import json
import os
import sys
from math import isfinite
from pathlib import Path
from subprocess import TimeoutExpired

import yaml

from demo2eval.adapters.backends.robodojo import compile_bundle, runtime_inputs, scene_inputs
from demo2eval.domain.contracts import SceneSpec
from demo2eval.refinement.config import Case
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.process import spawn_process, terminate_process
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.replay_evidence import physical_constraints

# Lower is better except SSIM. Pose/contact measurements without a real reference
# describe native behavior and diagnostics, not agreement with the real trajectory.
METRICS = {
    "ssim_mean": ("visual", "min_ssim", 1),
    "joint_rmse_max_rad": ("physics", "min_joint_rmse_rad", -1),
    "penetration_max_m": ("physics", "min_penetration_m", -1),
}
STARTUP_LIMIT_S = 90
STALL_LIMIT_S = 75


def _score(case: Case, directory: Path, cameras: tuple[str, ...]) -> dict:
    """Bound decoding and scoring separately from native physics."""
    path = directory / "visual.yaml"
    visual = case.visual_evidence
    argv = [
        str(visual.executable) if visual and visual.executable else sys.executable,
        "-m",
        "demo2eval.rendering.metrics",
        "--episode",
        str(case.recording),
        "--rollout",
        str(directory),
        "--output",
        str(path),
        "--views",
        *cameras,
    ]
    if case.bindings:
        argv.extend(("--bindings", str(case.bindings)))
    if visual and visual.masks:
        argv.extend(
            (
                "--masks",
                str(visual.masks),
                "--regions",
                json.dumps(visual.regions),
                "--region-roles",
                json.dumps(visual.roles),
            )
        )
    if visual and visual.lpips_weights:
        alexnet, linear = visual.lpips_weights
        argv.extend(("--alexnet", str(alexnet), "--lpips-linear", str(linear)))
    timeout = 300 if visual and visual.lpips_weights else 180
    log_path = directory / "scoring.log"
    with log_path.open("w") as log:
        worker = spawn_process(
            argv,
            stdout=log,
            stderr=log,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        )
        try:
            if worker.wait(timeout=timeout) != 0:
                detail = log_path.read_text(errors="replace").splitlines()
                raise RuntimeError(detail[-1][:500] if detail else "visual scorer exited")
        except TimeoutExpired as error:
            raise RuntimeError(
                f"visual scorer exceeded {timeout} s; check local decoding"
            ) from error
        finally:
            terminate_process(worker)
    return yaml.safe_load(path.read_text())


def launch_replay(
    case: Case,
    scene: SceneSpec,
    directory: Path,
    backend: Path,
    bundle,
    runner: Runner,
    parent: str,
    replay_source: str,
) -> dict:
    import shutil

    runtime = directory / "runtime"
    shutil.copytree(backend, runtime, dirs_exist_ok=True)
    source = directory / "scene.yaml"
    compile_bundle(
        scene,
        source,
        runtime,
        case.robot_asset,
        initial_joint_tolerance_rad=case.initial_joint_tolerance_rad,
    )
    report = directory / "replay.yaml"
    progress = directory / "progress.json"
    options = {
        "DEMO2EVAL_RUNTIME_ROOT": str(runtime),
        "DEMO2EVAL_RAW_ROOT": str(case.recording),
        "DEMO2EVAL_REPLAY_SOURCE": replay_source,
        "DEMO2EVAL_CAPTURE": "1",
        "DEMO2EVAL_NATIVE_PROGRESS": str(progress),
        **(
            {"DEMO2EVAL_CONTACT_SUBJECTS": json.dumps(case.contact_subjects)}
            if case.contact_subjects
            else {}
        ),
        **({"DEMO2EVAL_EVIDENCE_BINDINGS": str(case.bindings)} if case.bindings else {}),
        **({"DEMO2EVAL_GRIPPER_SOURCE": case.gripper_source} if case.gripper_source else {}),
    }
    inputs = (
        source,
        *scene_inputs(scene, case.robot_asset),
        *bundle.input_files,
        *runtime_inputs(runtime),
        *((case.bindings,) if case.bindings else ()),
    )
    outputs = tuple(
        directory / name
        for name in (
            "replay.yaml",
            "replay.npz",
            "frames.npz",
            "event-frames.npz",
            "semantic.npz",
            "interaction-colliders.json",
            "interaction-colliders.npz",
            *(f"{sensor.name}.mp4" for sensor in scene.sensors),
        )
    )
    return runner.run(
        JobSpec(
            capability="isaac-refinement-replay",
            version="physx-replay-1",
            parent=parent,
            argv=(
                str(case.isaac_python),
                "-u",
                "-m",
                "demo2eval.simulation.worker",
                "replay",
                "--source",
                str(source),
                "--output",
                str(report),
            ),
            inputs=tuple(dict.fromkeys(inputs)),
            outputs=outputs,
            environment=options,
            gpu=True,
            progress_file=progress,
            startup_timeout_s=min(STARTUP_LIMIT_S, case.replay_timeout_s),
            stall_timeout_s=min(STALL_LIMIT_S, case.replay_timeout_s),
            timeout_s=case.replay_timeout_s,
        )
    )


def _number(value):
    return float(value) if type(value) in (float, int) and isfinite(value) else None


def _maximum(values):
    if isinstance(values, list) and values and all(_number(v) is not None for v in values):
        return max(values)
    return None


def _physical(report: dict, scene: SceneSpec) -> tuple[dict, dict]:
    facts = physical_constraints(report)
    outcome = report.get("task_outcome", {})
    expected = set(scene.task.objects) | ({scene.task.container} if scene.task.container else set())
    checks = {
        "full_replay": facts["full_replay"],
        "legal_control": facts["legal_control"],
        "no_state_injection": facts["no_state_injection"],
        "no_hidden_binding": facts["no_hidden_binding"],
        "collision_verified": facts["collision_verified"],
        "task_colliders_bound": expected <= set(report.get("task_collision_instances") or {}),
        "solver_settings": report.get("solver_settings", {}).get("valid"),
        "rigid_body_ccd": report.get("rigid_body_ccd", {}).get("valid"),
        "contact_observed": report.get("contact_measurement_active"),
    }
    penetration = _number(report.get("contact_penetration_max_m"))
    # Preserve the native reconstruction protocol's 1 mm guard. Contact readings
    # cover observed pairs only and cannot establish absent penetration elsewhere.
    checks["penetration_within_limit"] = (
        0 <= penetration <= 0.001
        if penetration is not None and checks["contact_observed"] is True
        else None
    )
    checks = {k: v if type(v) is bool else None for k, v in checks.items()}
    unmet = [k for k, v in checks.items() if v is not True]
    if unmet or facts["task_success"] is None:
        status = "unverified"
        reason = "Native evidence missing or failed: " + ", ".join(unmet or ["task predicate"])
    else:
        status = "success" if facts["task_success"] else "failure"
        reason = str(outcome.get("reason") or status)
    metrics = {
        "joint_rmse_max_rad": _maximum(report.get("joint_rmse_rad")),
        "gripper_rmse_max_normalized": _maximum(report.get("gripper_rmse_normalized")),
        "penetration_max_m": penetration if checks["contact_observed"] is True else None,
    }
    missing = [k for k, v in metrics.items() if v is None]
    task = {"status": status, "reason": reason, "native_outcome": outcome}
    physics = {
        "status": "partial" if missing else "measured",
        "metrics": metrics,
        "reason": "Unmeasured: " + ", ".join(missing) if missing else None,
        "checks": checks,
        "duration_s": _number(report.get("duration_s")),
        "steps": report.get("physical_steps"),
        "predicate": report.get("predicate_protocol"),
        "events": report.get("diagnostic_events", []),
        "target_sources": report.get("target_sources"),
    }
    return task, physics


def measure(case: Case, scene: SceneSpec, directory: Path, job: dict, bundle, replay_source: str):
    import numpy as np

    from demo2eval.simulation.diagnostics import contact_summary

    source = directory / "scene.yaml"
    cameras = tuple(s.name for s in scene.sensors)
    files = {
        str(Path(p).relative_to(directory)): version
        for p, version in job.get("outputs", {}).items()
        if Path(p).is_relative_to(directory) and Path(p).is_file() and digest(Path(p)) == version
    }
    error = job.get("error") or "Native report or trace unavailable"
    task = {"status": "unavailable", "reason": error, "native_outcome": None}
    physics = {"status": "unavailable", "reason": error, "metrics": {}, "checks": {}}
    visual = {"status": "unavailable", "reason": "No attested full RGB capture", "metrics": {}}
    report = None
    if "replay.yaml" in files:
        try:
            report = yaml.safe_load((directory / "replay.yaml").read_text())
            recording_hashes = {str(p): digest(p) for p in bundle.input_files}
            if (
                report["scene_sha256"] != digest(source)
                or report["source_sha256"] != recording_hashes
                or report["source_bytes_verified_after_run"] is not True
                or report["episode"] != scene.case
                or report["task"] != scene.task.name
                or report["predicate_protocol"]["version"] != scene.task.predicate_version
                or report["target_sources"]["arm"] != replay_source
                or report["target_sources"]["gripper"] != (case.gripper_source or replay_source)
            ):
                raise ValueError(
                    "native report does not match the frozen scene, source or controls"
                )
            task, physics = _physical(report, scene)
            if job["state"] != "completed" or "replay.npz" not in files:
                task.update(status="unverified", reason=error)
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as failure:
            report = None
            task["reason"] = physics["reason"] = f"Native evidence rejected: {failure}"
    if report and "replay.npz" in files:
        try:
            with np.load(directory / "replay.npz", allow_pickle=False) as trace:
                physics["contact_peaks"] = contact_summary(trace, limit=4)
        except (ValueError, KeyError, OSError) as failure:
            physics["contact_diagnostic_error"] = str(failure)
    if report and "replay.npz" in files and all(f"{n}.mp4" in files for n in cameras):
        try:
            if not report.get("all_views_recorded"):
                raise ValueError("native capture omitted recorded frames")
            path = directory / "visual.yaml"
            score = _score(case, directory, cameras)
            if not score["selection_complete"] or set(score["views"]) != set(cameras):
                raise ValueError("visual score lacks the frozen camera/frame coverage")
            views = {
                name: {
                    "ssim_mean": row["ssim"]["mean"],
                    "psnr_db_mean": row["psnr_db"]["mean"],
                    "lpips_mean": (row["lpips"] or {}).get("mean"),
                    "temporal_error_mean": (row["temporal_error"] or {}).get("mean"),
                    "frames": row["frames"],
                    "regions": row["regions"],
                }
                for name, row in score["views"].items()
            }
            visual = {
                "status": "measured",
                "reason": None,
                "views": views,
                "metrics": {
                    key: sum(row[key] for row in views.values()) / len(views)
                    if all(row[key] is not None for row in views.values())
                    else None
                    for key in ("ssim_mean", "psnr_db_mean", "lpips_mean", "temporal_error_mean")
                },
            }
            files.update({p.name: digest(p) for p in (path, path.with_suffix(".npz"))})
        except (KeyError, ValueError, OSError, RuntimeError) as failure:
            visual["reason"] = f"Image scoring unavailable: {failure}"
    return {
        "task": task,
        "visual": visual,
        "physics": physics,
        "artifacts": files,
        "scene_sha256": digest(source),
    }
