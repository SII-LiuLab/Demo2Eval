"""The host loop: edit a scene, execute a replay, score it, and return one review."""

from __future__ import annotations

import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from subprocess import SubprocessError
from uuid import uuid4

from demo2eval.adapters.backends.robodojo import scene_inputs, snapshot
from demo2eval.adapters.datasets import command_timeline, read_episode
from demo2eval.domain.contracts import (
    ExecutionProfiles,
    SceneSpec,
    apply_execution_profile,
    bind_replay_profile,
    read_contract,
    write_contract,
)
from demo2eval.refinement.agent import LocalReview, Proposal, run_agent
from demo2eval.refinement.boundaries import measure_boundaries
from demo2eval.refinement.candidate import (
    apply_edits,
    check_collision_roles,
    replay_parameters,
    scene_packet,
)
from demo2eval.refinement.closeups import capture_closeup
from demo2eval.refinement.config import Case, SourceStart
from demo2eval.refinement.evaluation import (
    METRICS,
    STALL_LIMIT_S,
    STARTUP_LIMIT_S,
    launch_replay,
    measure,
)
from demo2eval.refinement.optics import check_camera_clearance
from demo2eval.refinement.tools import actions_for, case_toolbox, prepare_tool, profile_inputs
from demo2eval.rendering.media import paired_review
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.jobs import Runner
from demo2eval.runtime.layout import atomic_json, package_root, source_files
from demo2eval.runtime.process import PauseRequested, control_lock
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store

AGENT_ERRORS = (OSError, RuntimeError, ValueError, SubprocessError)
PROTOCOL = "full-isaac-replay-v1"
JOB = "isaac-refinement-replay"


def saved(path: Path) -> dict:
    return json.loads(path.read_text())


def scores(row: dict) -> dict:
    return {key: row[group]["metrics"].get(key) for key, (group, _, _) in METRICS.items()}


def _baseline(rows: list[dict]) -> dict | None:
    return next(
        (r for r in rows if any(v is not None for v in scores(r).values())),
        rows[0] if rows else None,
    )


def compare(row: dict, reference: dict | None) -> dict | None:
    if reference is None:
        return None
    return {
        "round": reference["number"],
        "task": reference["task"]["status"],
        "delta": {
            k: None if value is None or old is None else value - old
            for (k, value), old in zip(scores(row).items(), scores(reference).values(), strict=True)
        },
    }


def improves(row: dict, best: dict | None, case: Case) -> bool:
    if row["task"]["status"] != "success":
        return False
    if best is None:
        return True
    current, previous = scores(row), scores(best)
    gains, adds_evidence = [], False
    for key, (_, threshold, sign) in METRICS.items():
        new, old = current[key], previous[key]
        if new is None:
            if old is not None:
                return False
            continue
        if old is None:
            adds_evidence = True
            continue
        limit = getattr(case.early_stop, threshold) if case.early_stop else 0.0
        gains.append((sign * (new - old), limit))
    return all(gain >= -limit for gain, limit in gains) and (
        adds_evidence or any(gain > 0 and gain >= limit for gain, limit in gains)
    )


def _score_reference(rows: list[dict]) -> dict | None:
    return max(
        (
            row
            for row in rows
            if row["task"]["status"] == "success" and scores(row)["ssim_mean"] is not None
        ),
        key=lambda row: scores(row)["ssim_mean"],
        default=None,
    )


def _selection(row: dict, incumbent: dict | None) -> str:
    if row["task"]["status"] != "success":
        return "native_checks"
    if incumbent is None:
        return "first_native_success"
    if row["visual"].get("status") != "measured":
        return "insufficient_evidence"
    if incumbent["visual"].get("status") != "measured":
        return "first_measured_visual"
    review = row["review"]
    if row.get("paired_round") != incumbent["number"] or review["status"] != "completed":
        return "insufficient_evidence"
    return {
        "candidate": "reviewer_preferred_candidate",
        "incumbent": "reviewer_preferred_incumbent",
    }.get(review.get("preference"), "insufficient_evidence")


def _select(state: dict, row: dict, previous: list[dict]) -> None:
    incumbent = next((r for r in reversed(previous) if r["new_best"]), None)
    selection = _selection(row, incumbent)
    chosen = selection in {
        "first_native_success",
        "first_measured_visual",
        "reviewer_preferred_candidate",
    }
    row.update(selection=selection, new_best=chosen)
    state["best_round"] = row["number"] if chosen else incumbent["number"] if incumbent else None


def _save_local_review(root: Path, state: dict, path: Path) -> None:
    rows = state["rounds"]
    if not rows or (state["pending"] or {}).get("scene_sha256"):
        raise ValueError("a local review requires a measured round and no pending replay")
    review = LocalReview.model_validate_json(path.read_text())
    row = rows[-1]
    scene = root / row["directory"] / "scene.yaml"
    if review.round_number != row["number"] or review.scene_sha256 != row["scene_sha256"]:
        raise ValueError("local review needs the latest round number and matching scene SHA256")
    if digest(scene) != review.scene_sha256:
        raise ValueError("the measured scene changed")
    facts = {"status": "completed", "provider": "local", **review.model_dump(mode="json")}
    if row["review"] == facts:
        return
    if row["review"]["status"] != "local_review":
        raise ValueError("the latest round already has a recorded review")
    atomic_json(scene.with_name("operator-review.json"), review.model_dump(mode="json"))
    row["review"] = facts
    _select(state, row, rows[:-1])


def stopping(state: dict, case: Case) -> dict | None:
    rows = state["rounds"]
    if not rows:
        return None
    best = next((r for r in rows if r["number"] == state["best_round"]), None)
    forward = rows[-1].get("next_review", rows[-1]["review"])
    tail = rows[-case.early_stop.patience :] if case.early_stop else []
    plateau = (
        case.early_stop
        and best
        and len(tail) == case.early_stop.patience
        and all(
            r["task"]["status"] == "success"
            and not r["new_best"]
            and not r.get("meaningful_score_gain", False)
            and all(v is not None for v in scores(r).values())
            and r["review"]["status"] == "completed"
            and r["review"].get("preference") == "incumbent"
            and r.get("paired_round") is not None
            and r.get("comparisons")
            for r in tail
        )
        and all(v is not None for v in scores(best).values())
        and forward["remaining_gain"] == "marginal"
    )
    if plateau:
        review = forward
        requested = {review.get("tool_id")} | {
            step.get("tool_id") for step in (review.get("plan") or {}).get("steps", ())
        }
        plateau = not any(item["id"] in requested for item in _untried_tools(case, state)[1])
    if len(rows) < case.max_rounds and not plateau:
        return None
    return {
        "reason": "replay_budget" if len(rows) >= case.max_rounds else "diminishing_returns",
        "replays": len(rows),
        "budget": case.max_rounds,
        "task_successes": sum(r["task"]["status"] == "success" for r in rows),
        "best_round": best["number"] if best else None,
        "best_scores": scores(best) if best else None,
        "score_best_round": state.get("score_best_round"),
        "baseline_scores": scores(_baseline(rows)),
        "latest_scores": scores(rows[-1]),
        "latest_task": rows[-1]["task"],
        "latest_review": rows[-1]["review"],
        "early_stop_rounds": [r["number"] for r in tail] if plateau else [],
    }


def _cameras(scene: SceneSpec, bundle) -> dict:
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    if not streams or set(streams) != {s.name for s in scene.sensors}:
        raise ValueError("scene cameras must match the recording's RGB stream identities")
    if any(
        not re.fullmatch(r"[A-Za-z0-9_]+", s.name) or s.resolution is None for s in scene.sensors
    ):
        raise ValueError("native cameras need alphanumeric/underscore names and explicit sizes")
    return {
        n: {
            "frames": stream.samples,
            "video": str(stream.resource) if stream.resource.suffix.lower() == ".mp4" else None,
        }
        for n, stream in streams.items()
    }


def _replay_scene(case: Case, scene: SceneSpec) -> tuple[SceneSpec, str]:
    if not case.execution_profiles:
        return scene, case.replay_source
    profiles = read_contract(case.execution_profiles, ExecutionProfiles)
    profile = next((p for p in profiles.profiles if p.name == "replay"), None)
    if profile is None:
        raise ValueError("the declared execution profiles lack a replay profile")
    return apply_execution_profile(
        scene, bind_replay_profile(scene, profile)
    ), profile.replay_source


def _check_recorded_controls(case: Case, scene: SceneSpec, bundle, arm_source: str):
    selected = {"state" if arm_source == "state-trajectory" else arm_source}
    if case.gripper_source:
        selected.add(case.gripper_source)
    for robot in scene.robots:
        for stream in sorted(selected):
            try:
                timeline = command_timeline(bundle, robot.name, stream)
                if len(timeline.units) != len(robot.joints) + len(robot.gripper_channels):
                    raise ValueError("recorded channel count differs from the embodiment")
            except (ValueError, OSError, KeyError) as error:
                raise ValueError(
                    f"{scene.case}/{robot.name}: unavailable {stream} recording controls. "
                    "Bind the actual original action or state stream explicitly before replay. "
                    f"{error}"
                ) from error


def _job(runner: Runner, parent: str) -> tuple[dict, bool] | None:
    """Recover a completed (or interrupted) launch before ever starting its successor."""
    ledger = runner.root / "ledger.sqlite"
    with Store(ledger) as store:
        row = store.db.execute(
            "SELECT id, started, result FROM runs WHERE parent=? AND capability=?",
            (parent, JOB),
        ).fetchone()
    if row is None:
        return None
    if not row["result"]:
        runner.recover(identities=(row["id"],))
        with Store(ledger) as store:
            row = store.db.execute(
                "SELECT started, result FROM runs WHERE id=?",
                (row["id"],),
            ).fetchone()
        if not row["result"]:
            raise RuntimeError("native job is still owned by another process")
    return json.loads(row["result"]), row["started"] is not None


def _review_images(row: dict, root: Path) -> tuple[Path, ...]:
    directory = root / row["directory"]
    images = []
    for view in row.get("comparisons", []):
        path = directory / view["file"]
        if view.get("scope") == "closeup" and (
            not path.is_file() or digest(path) != view["sha256"]
        ):
            continue
        images.append(path)
    return tuple(images)


def _supplemental_views(case: Case) -> tuple[Path, ...]:
    return tuple(p for p in case.assets if p.name.endswith(".review-source.jpg"))[:3]


def _source_observations(case: Case, episode: str) -> list[dict]:
    result = []
    for path in case.assets:
        if not path.name.endswith(".review-observation.json"):
            continue
        try:
            observation = saved(path) if path.stat().st_size <= 4500 else None
        except (OSError, ValueError):
            observation = None
        if not isinstance(observation, dict):
            result.append({"artifact": str(path), "status": "unavailable"})
        elif observation.get("episode") == episode:
            result.append({**observation, "artifact": str(path)})
        if len(result) == 4:
            break
    return result


def _review_context(row: dict) -> dict:
    return {
        k: value
        for k, value in row.items()
        if k
        in (
            "number",
            "change",
            "task",
            "physics",
            "visual",
            "comparison",
            "comparisons",
            "paired_round",
            "tool_attempts",
            "applied_plan",
            "plan_deviation",
            "fixture_boundary_evidence",
            "render_readback",
        )
    }


def _untried_tools(case: Case, state: dict, current: dict | None = None):
    profile = case_toolbox(case)
    rows = (*state["rounds"], current) if current is not None else state["rounds"]
    tried = {attempt["id"] for row in rows for attempt in row.get("tool_attempts", [])}
    # A cold raster timeout does not establish that the registered field is unusable.
    for action in profile.actions:
        if action.operation not in {
            "gaussian",
            "room-gaussian",
            "background-artifact",
            "observed-room",
            "room-completion",
        }:
            continue
        attempts = [
            row
            for row in rows
            if any(item["id"] == action.id for item in row.get("tool_attempts", []))
        ]
        if len(attempts) == 1 and "sensor response timed out" in (
            attempts[0].get("native_error") or ""
        ):
            tried.discard(action.id)
    return profile, actions_for(profile, tried)


def _automatic_background(case: Case, state: dict) -> str | None:
    if state["best_round"] is None:
        return None
    profile, choices = _untried_tools(case, state)
    pending = state.get("pending") or {}
    tried = {attempt["id"] for attempt in pending.get("tool_attempts", ())}
    available = {choice["id"] for choice in choices} - tried
    return next(
        (
            a.id
            for a in profile.actions
            if a.operation == "flashworld" and a.auto and a.id in available
        ),
        None,
    )


def _appearance_model(scene: SceneSpec) -> dict:
    fields = {"shape", "dimensions_m", "color_rgb", "material", "visual_asset", "visual_materials"}
    return {
        "render": scene.render.model_dump(mode="json") if scene.render else None,
        "assets": {a.name: a.model_dump(mode="json", include=fields) for a in scene.assets},
    }


def _owner_scene(scene: SceneSpec) -> dict:
    data = scene_packet(scene)
    for name in ("robots", "solver"):
        data.pop(name)
    if data["render"] is None:
        data["render"] = {"renderer": "RayTracedLighting"}
    data["render"].setdefault("area_lights", [])
    return data


def _preflight(parent: SceneSpec, candidate: SceneSpec, robot_asset: Path):
    from demo2eval.adapters.geometry.visual import load_visual

    check_camera_clearance(parent, candidate, robot_asset)
    previous = {asset.name: asset for asset in parent.assets}
    for asset in candidate.assets:
        if not asset.visual_asset:
            continue
        old = previous.get(asset.name)
        if (
            old
            and asset.visual_asset == old.visual_asset
            and asset.visual_materials == old.visual_materials
        ):
            continue
        try:
            load_visual(asset.visual_asset, overrides=asset.visual_materials)
        except (OSError, ValueError) as error:
            raise ValueError(f"{asset.name}: visual import preflight failed: {error}") from error


def _review_closeups(bundle, directory, row, reference, views, requests):
    evidence = []
    for i, request in enumerate(requests, 1):
        item = request.model_dump(mode="json")
        try:
            view = views.get(request.camera)
            if view is None or request.source_frame >= view["frames"]:
                raise ValueError("requested frame is outside the available source view")
            output = directory / "pairs" / f"closeup-{i:02}.jpg"
            capture = capture_closeup(
                bundle, request, output, (directory, row["artifacts"]), reference
            )
            row["comparisons"].append(
                {
                    "camera": request.camera,
                    "file": str(output.relative_to(directory)),
                    "sha256": capture["sha256"],
                    "pairs": capture["pairs"],
                    "scope": "closeup",
                }
            )
            item.update(status="available", **capture)
        except (OSError, ValueError, RuntimeError, KeyError, IndexError) as error:
            item.update(status="unavailable", reason=str(error)[:500])
        evidence.append(item)
    return evidence


def _review(case: Case, root: Path, row: dict, state: dict, bundle, *, feedback=None) -> dict:
    directory = root / row["directory"]
    row.pop("paired_round", None)
    row["comparisons"] = []
    incumbent = next((r for r in state["rounds"] if r["number"] == state["best_round"]), None)
    if {"replay.yaml", "replay.npz"} <= row.get("artifacts", {}).keys():
        from demo2eval.simulation.diagnostics import diagnose

        try:
            trace = diagnose(directory / "scene.yaml", directory, limit=3)
            row["physics"]["trace_summary"] = {
                "objects": trace["objects"],
                "tracking_peaks": trace["largest_target_tracking_errors"],
                "failure_components": trace.get("task_components", {}).get("failure_components"),
            }
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            row["physics"]["trace_summary_error"] = str(error)[:500]
    try:
        reference = (
            root / incumbent["directory"]
            if incumbent
            and row["visual"].get("status") == incumbent["visual"].get("status") == "measured"
            else None
        )
        if reference is not None:
            for item, folder in ((incumbent, reference), (row, directory)):
                for name in ("replay.npz", *(f"{view}.mp4" for view in state["cameras"])):
                    if digest(folder / name) != item["artifacts"].get(name):
                        raise ValueError("paired review inputs failed capture hash verification")
        packet = paired_review(
            bundle, directory, tuple(state["cameras"]), directory / "pairs", incumbent=reference
        )
        selections = []
        for camera in state["cameras"]:
            views = [item for item in packet.get("views", []) if item["camera"] == camera]
            if views:
                selections.extend((views[0], views[-1]) if len(views) > 1 else views)
        if reference is not None and {
            view["camera"] for view in selections if view.get("compared_incumbent")
        } == set(state["cameras"]):
            row["paired_round"] = incumbent["number"]
        row["comparisons"] = [
            {
                "camera": view["camera"],
                "file": str(Path(view["image"]).relative_to(directory)),
                "sha256": view["sha256"],
                "pairs": view["pairs"],
            }
            for view in selections
        ]
        row["comparison_error"] = packet.get("reason")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        row["comparison_error"] = str(error)[:1000]
    scene = read_contract(directory / "scene.yaml", SceneSpec)
    for version in (row, incumbent):
        if version is None:
            continue
        captured = root / version["directory"]
        if "replay.yaml" in version.get("artifacts", {}):
            import yaml

            try:
                sensor = (
                    yaml.safe_load((captured / "replay.yaml").read_text()).get("sensor_backend")
                    or {}
                )
                static = sensor.get("static_background_pixels")
                opaque = sensor.get("gaussian_opaque_supported_pixels")
                if static and opaque is not None:
                    version["render_readback"] = {
                        "opaque_fraction_on_native_static_labels": opaque / static,
                        "native_static_pixels": static,
                        "native_foreground_preserved_pixels": sensor.get(
                            "native_foreground_preserved_pixels"
                        ),
                    }
            except (OSError, ValueError, yaml.YAMLError):
                version["render_readback"] = {"status": "unavailable"}
        if "fixture_boundary_evidence" in version:
            continue
        try:
            edge_report = measure_boundaries(case.assets, scene.case, captured / "semantic.npz")
            if edge_report is not None:
                version["fixture_boundary_evidence"] = edge_report
        except (OSError, ValueError, KeyError) as error:
            version["fixture_boundary_evidence"] = {"status": "unavailable", "reason": str(error)}
    if case.agents is None:
        return {
            "status": "local_review",
            "reason": "Matched evidence is available for local review",
        }
    tool_choices = _untried_tools(case, state, row)[1]
    definitions = {a.name: a for a in scene.assets}
    static_boxes = {
        body.name: {
            "dimensions_m": definitions[body.asset].dimensions_m,
            "pose": body.pose.model_dump(mode="json"),
            "provenance": definitions[body.asset].provenance.model_dump(mode="json"),
        }
        for body in scene.instances
        if definitions[body.asset].shape == "box" and not definitions[body.asset].dynamic
    }
    packet = {
        "task": state["task"],
        "source_outcome": case.source_outcome,
        "early_stop": state["plan"]["early_stop"],
        "editable": "Scene objects, static context, cameras, materials and lighting. "
        "Robot assets, controls, task predicate and physics protocol are fixed.",
        "tool_choices": tool_choices,
        "remaining_replays": case.max_rounds - row["number"],
        "incumbent": _review_context(incumbent) if incumbent else None,
        "static_boxes": static_boxes,
        "appearance_model": _appearance_model(scene),
        "incumbent_appearance_model": _appearance_model(
            read_contract(root / incumbent["directory"] / "scene.yaml", SceneSpec)
        )
        if incumbent
        else None,
        "closeup_views": {
            s.name: {"frames": state["cameras"][s.name]["frames"], "resolution": s.resolution}
            for s in scene.sensors
            if s.name in state["cameras"]
            and {"replay.npz", f"{s.name}.mp4"} <= row.get("artifacts", {}).keys()
        },
        "quality_reference": case.review_reference.model_dump(mode="json")
        if case.review_reference
        else None,
        "supplemental_source_views": [str(p) for p in _supplemental_views(case)],
        "supplemental_observations": _source_observations(case, scene.case),
        "local_candidate_assets": [str(p) for p in case.assets],
        "recent": [
            {
                "round": r["number"],
                "change": r["change"],
                "task": r["task"]["status"],
                "scores": scores(r),
                "tested_plan": r.get("applied_plan"),
                "review_finding": r.get("review", {}).get("assessment"),
            }
            for r in state["rounds"][-4:]
        ],
        "earlier_experiments": [
            {
                "round": r["number"],
                "change": r["change"],
                "selection": r["selection"],
                "finding": r.get("review", {}).get("assessment", "")[:320],
            }
            for r in state["rounds"][:-4]
        ],
        "current": _review_context(row),
        "image_error": row.get("comparison_error"),
        "preparation_feedback": feedback,
    }
    images = (
        _review_images(row, root)
        + _supplemental_views(case)
        + (case.review_reference.images if case.review_reference else ())
    )
    try:
        value = run_agent(case.agents, "reviewer", directory / "reviewer", packet, images)
    except AGENT_ERRORS as error:
        return {"status": "unavailable", "reason": str(error)[:1000]}
    closeups = []
    followup_error = None
    if value.closeups:
        reference = (
            (root / incumbent["directory"], incumbent["artifacts"])
            if incumbent is not None and row.get("paired_round") == incumbent["number"]
            else None
        )
        closeups = _review_closeups(
            bundle, directory, row, reference, packet["closeup_views"], value.closeups
        )
        crops = tuple(Path(item["image"]) for item in closeups if item["status"] == "available")
        if crops:
            try:
                value = run_agent(
                    case.agents,
                    "reviewer",
                    directory / "reviewer-closeups",
                    {
                        **packet,
                        "initial_review": value.model_dump(mode="json"),
                        "closeup_results": closeups,
                    },
                    images + crops,
                )
            except AGENT_ERRORS as error:
                followup_error = str(error)[:1000]
    review = {"status": "completed", **value.model_dump(mode="json", exclude={"closeups"})}
    if closeups:
        review["closeup_results"] = closeups
    if followup_error:
        review["closeup_review_error"] = followup_error
    available = {item["id"] for item in tool_choices}
    if value.tool_id and value.tool_id not in available:
        review.update(tool_id=None, invalid_tool_id=value.tool_id)
    if plan := review.get("plan"):
        requested = set()
        for step in plan["steps"]:
            if tool := step["tool_id"]:
                if tool not in available or tool in requested:
                    review.setdefault("invalid_plan_tools", []).append(tool)
                    step["tool_id"] = None
                requested.add(tool)
    return review


def _forward_plan(case, root, state, bundle, output, *, feedback=None):
    """Prepare forward guidance separately from the measured round's original review."""
    proxy = deepcopy(state)
    latest = proxy["rounds"].pop()
    if proxy["best_round"] == latest["number"]:
        proxy["best_round"] = latest.get("paired_round")
    for row in (latest, *(r for r in proxy["rounds"] if r["number"] == proxy["best_round"])):
        dest = output / row["directory"]
        dest.mkdir(parents=True, exist_ok=True)
        for artifact in (
            "scene.yaml",
            "replay.yaml",
            "replay.npz",
            "semantic.npz",
            *(f"{c}.mp4" for c in state["cameras"]),
        ):
            actual = root / row["directory"] / artifact
            if actual.is_file() and not (dest / artifact).exists():
                os.link(actual, dest / artifact)
    result = _review(case, output, latest, proxy, bundle, feedback=feedback)
    path = output / "review.json"
    atomic_json(path, result)
    return {**result, "receipt": str(path)}


def _prepare_review_tools(case, root, state, directory, best, parent, review, steps):
    profile, choices = _untried_tools(case, state)
    available = {choice["id"] for choice in choices}
    selected = [step for step in steps if step.get("tool_id") in available]
    if not selected:
        return None, bool(steps)
    pending = state["pending"]
    pending["stage"] = "tools"
    pending.setdefault("tool_attempts", [])
    atomic_json(root / "run.json", state)
    rollout = root / best["directory"]
    parent_path = rollout / "scene.yaml"
    prepared = None
    needs_owner = len(selected) != len(steps)
    for step in selected:
        action = next(a for a in profile.actions if a.id == step["tool_id"])
        ancestry = digest(parent_path)
        tool_dir = directory / "tools" / action.id
        request = {**review, "priority": step["change"]}
        tool_args = {}
        if action.operation == "flashworld":
            tool_args["workbench"] = Path(saved(root / "inputs.json")["ledger"]).parent
        pending["tool_active"] = action.id
        atomic_json(root / "run.json", state)
        print(f"{state['task']}: preparing {action.id} for replay {pending['number']}", flush=True)
        receipt = prepare_tool(
            root / "case.yaml",
            parent_path,
            action,
            tool_dir,
            request,
            rollout=rollout,
            **tool_args,
        )
        if receipt["status"] == "failed" and "signal 15" in (receipt.get("reason") or ""):
            tool_dir /= "resume"
            receipt = prepare_tool(
                root / "case.yaml",
                parent_path,
                action,
                tool_dir,
                request,
                rollout=rollout,
                **tool_args,
            )
        pending.pop("tool_active", None)
        pending["tool_attempts"] = [a for a in pending["tool_attempts"] if a["id"] != action.id]
        pending["tool_attempts"].append(
            {
                "id": action.id,
                "operation": action.operation,
                "status": receipt["status"],
                "receipt": str(tool_dir / "receipt.json"),
                "reason": receipt.get("reason"),
                "evidence": {
                    key: receipt[key]
                    for key in (
                        "held_median_px_before",
                        "held_median_px_after",
                        "withheld_frames",
                        "field_samples",
                        "added_samples",
                        "foreground_excluded_samples",
                        "visual_assets",
                        "physical_verification",
                        "surface_preview",
                        "artifact",
                        "metric_audit",
                        "scope",
                    )
                    if key in receipt
                },
            }
        )
        atomic_json(root / "run.json", state)
        if receipt["status"] != "completed":
            # Later preparations may depend on this one. Give the owner the failed step and draft.
            needs_owner = True
            break
        candidate_path = tool_dir / "scene.yaml"
        if receipt["parent_sha256"] != ancestry or receipt["scene_sha256"] != digest(
            candidate_path
        ):
            raise ValueError("prepared tool candidate changed")
        candidate = read_contract(candidate_path, SceneSpec)
        previous = prepared or parent
        if action.operation in {"support-fit", "wrist-fit", "scene-edits"}:
            check_collision_roles(candidate, previous)
        elif action.operation == "robot-finish":
            from demo2eval.refinement.robot_finish import robot_asset

            robot_asset(case, previous, candidate, root)
            check_visual_candidate(
                previous, candidate.model_copy(update={"robots": previous.robots})
            )
        else:
            check_visual_candidate(previous, candidate)
        try:
            _preflight(parent, candidate, case.robot_asset)
        except ValueError as error:
            pending["tool_attempts"][-1].update(status="rejected_preflight", reason=str(error))
            atomic_json(root / "run.json", state)
            needs_owner = True
            break
        prepared, parent_path = candidate, candidate_path
    return prepared, needs_owner


def _propose(
    case: Case,
    root: Path,
    state: dict,
    allowed: set[Path],
    directory: Path,
    proposal: Path | None = None,
    tool: str | None = None,
):
    previous = state["rounds"][-1]
    best = next((r for r in state["rounds"] if r["number"] == state["best_round"]), None)
    score_reference = _score_reference(state["rounds"])
    parents = {
        r["number"]: read_contract(root / r["directory"] / "scene.yaml", SceneSpec)
        for r in (previous, best, score_reference)
        if r is not None
    }
    for r in (previous, best, score_reference):
        if r is not None and digest(root / r["directory"] / "scene.yaml") != r["scene_sha256"]:
            raise ValueError(f"saved parent round {r['number']} changed")
        if r is not None and any(
            digest(Path(path)) != version
            for path, version in r.get("candidate_resources", {}).items()
        ):
            raise ValueError(f"saved assets for parent round {r['number']} changed")
    measured_parents = parents.copy()
    allowed = allowed | {path for scene in parents.values() for path in referenced_files(scene)}

    def require_novel(candidate: SceneSpec) -> None:
        parameters = replay_parameters(candidate)
        if any(
            replay_parameters(
                measured_parents.get(row["number"])
                or read_contract(root / row["directory"] / "scene.yaml", SceneSpec)
            )
            == parameters
            for row in state["rounds"]
            if any(value is not None for value in scores(row).values())
        ):
            raise ValueError("scene already has a measured replay; propose a new test on it")

    if proposal is not None:
        edit = Proposal.model_validate_json(proposal.read_text())
        if edit.parent not in parents:
            raise ValueError("select a recent or retained successful scene parent")
        candidate = apply_edits(parents[edit.parent], edit, allowed)
        _preflight(parents[edit.parent], candidate, case.robot_asset)
        require_novel(candidate)
        atomic_json(directory / "operator-proposal.json", edit.model_dump(mode="json"))
        state["pending"]["operator_proposal"] = True
        return candidate, edit
    if tool is not None:
        profile = case_toolbox(case)
        action = next((a for a in profile.actions if a.id == tool), None)
        if action is None:
            raise ValueError(f"unknown tool {tool!r}; declare it in the case")
        if best is None:
            raise ValueError("tool preparation requires a successful replay")
        aim = action.aim or f"Prepare {action.id}"
        prepared, needs_owner = _prepare_review_tools(
            case,
            root,
            state,
            directory,
            best,
            parents[best["number"]],
            previous["review"],
            [{"tool_id": action.id, "change": aim}],
        )
        if prepared is None or needs_owner:
            raise ValueError(f"{action.id} did not produce a replay candidate; inspect its receipt")
        require_novel(prepared)
        return prepared, Proposal(
            parent=best["number"],
            change=aim,
            evidence=f"Local tool receipt for {action.id}",
            edits=(),
        )
    review = previous.get("next_review", previous["review"])
    plan = review.get("plan") if review["status"] == "completed" else None
    if plan:
        state["pending"]["applied_plan"] = plan
    steps = (
        plan["steps"]
        if plan
        else [{"tool_id": review["tool_id"], "change": review["priority"]}]
        if review["status"] == "completed" and review.get("tool_id")
        else []
    )
    prepared = None
    draft_parent = None
    if steps:
        tool_parent = best or previous
        draft_parent = tool_parent["number"]
        prepared, needs_owner = _prepare_review_tools(
            case,
            root,
            state,
            directory,
            tool_parent,
            parents[draft_parent],
            review,
            steps,
        )
        if prepared is not None and not needs_owner:
            try:
                require_novel(prepared)
            except ValueError as error:
                state["pending"]["tool_attempts"][-1].update(
                    status="rejected_preflight", reason=str(error)
                )
            else:
                return prepared, Proposal(
                    parent=draft_parent,
                    change=plan["goal"] if plan else f"Prepare {steps[0]['tool_id']}",
                    evidence=plan["hypothesis"] if plan else review["priority"],
                    edits=(),
                )
        if prepared is not None:
            parents[draft_parent] = prepared
            allowed |= set(referenced_files(prepared))
    state["pending"]["stage"] = "owner"
    atomic_json(root / "run.json", state)
    if case.agents is None:
        raise ValueError("supply --proposal or --tool for the next local round")
    packet = {
        "task": state["task"],
        "plan": state["plan"],
        "source_outcome": case.source_outcome,
        "remaining_replays": case.max_rounds - len(state["rounds"]),
        "latest": _review_context(previous),
        "review": review,
        "tool_preparation": state["pending"].get("tool_attempts", []),
        "prepared_parent": draft_parent if prepared is not None else None,
        "quality_reference": case.review_reference.model_dump(mode="json")
        if case.review_reference
        else None,
        "best_round": state["best_round"],
        "score_best_round": score_reference["number"] if score_reference else None,
        "history": [
            {
                "round": r["number"],
                "parent": r["parent"],
                "change": r["change"],
                "task": r["task"]["status"],
                "scores": scores(r),
            }
            for r in state["rounds"]
        ],
        "parents": {n: _owner_scene(s) for n, s in parents.items()},
        "local_assets": [
            str(p) for p in sorted(allowed) if p.suffix.lower() not in {".yaml", ".yml", ".json"}
        ],
    }
    issues = [
        issue
        for issue in state["issues"]
        if issue["round"] == previous["number"] + 1 and issue["reason"] == "owner"
    ]
    error = issues[-1]["detail"] if issues else ""
    first_attempt = 1 + 2 * len(issues)
    previews = tuple(
        path
        for tool in state["pending"].get("tool_attempts", [])
        if (preview := tool.get("evidence", {}).get("surface_preview"))
        and preview["status"] == "projected"
        and (path := Path(preview["image"])).is_file()
        and digest(path) == preview["sha256"]
    )
    evidence_images = list(_review_images(previous, root))
    for item in review.get("closeup_results", []):
        if item["status"] == "available":
            path = Path(item["image"]).resolve()
            if (
                path.is_relative_to(root.resolve())
                and path not in evidence_images
                and path.is_file()
                and digest(path) == item["sha256"]
            ):
                evidence_images.append(path)
    for attempt in (first_attempt, first_attempt + 1):
        try:
            proposed = run_agent(
                case.agents,
                "owner",
                directory / f"owner-{attempt}",
                {**packet, "previous_proposal_error": error or None},
                tuple(evidence_images)
                + previews
                + (case.review_reference.images if case.review_reference else ()),
            )
            if proposed.parent not in parents:
                raise ValueError("select one of the supplied scene parents")
            if prepared is not None and proposed.parent != draft_parent:
                raise ValueError("complete the planned experiment on the prepared scene parent")
            candidate = (
                prepared
                if prepared is not None and not proposed.edits
                else apply_edits(parents[proposed.parent], proposed, allowed)
            )
            _preflight(measured_parents[proposed.parent], candidate, case.robot_asset)
            require_novel(candidate)
            if proposed.plan_deviation:
                state["pending"]["plan_deviation"] = proposed.plan_deviation
            return candidate, proposed
        except AGENT_ERRORS as failure:
            error = str(failure)[:1000]
    raise RuntimeError(f"no valid owner proposal after two calls: {error}")


def check_visual_candidate(parent: SceneSpec, candidate: SceneSpec):
    if parent.model_dump(exclude={"assets", "render"}) != candidate.model_dump(
        exclude={"assets", "render"}
    ):
        raise ValueError("local visual operation edited a nonvisual scene field")
    keep = {"material", "color_rgb", "surface_bands", "visual_asset", "visual_materials"}
    if [a.model_dump(exclude=keep) for a in parent.assets] != [
        a.model_dump(exclude=keep) for a in candidate.assets
    ]:
        raise ValueError("local visual operation edited task geometry or physics")


def _source_start(case: Case, scene: SceneSpec, bundle) -> tuple[Path, ...]:
    if case.source_start is None:
        return ()
    receipt = read_contract(case.source_start, SourceStart)
    if receipt.episode != scene.case or receipt.scene_sha256 != digest(case.scene):
        raise ValueError("source-start receipt does not bind this baseline scene and episode")
    originals = {p.resolve() for p in bundle.input_files}
    inputs = {
        (case.source_start.parent / p).resolve(): version for p, version in receipt.inputs.items()
    }
    if not originals & inputs.keys():
        raise ValueError("source-start receipt needs direct recording evidence")
    if set(referenced_files(scene)) - inputs.keys():
        raise ValueError("initial appearance references files absent from the source-start receipt")
    if any(not p.is_file() or digest(p) != version for p, version in inputs.items()):
        raise ValueError("a direct source-start input is missing or changed")
    return (case.source_start, *inputs)


def _manifest(case: Case, scene: SceneSpec, bundle, backend: Path) -> dict:
    package = package_root()
    code = (
        p
        for p in source_files(package)
        if p.suffix == ".py"
        and (p.parent.name != "refinement" or p.name != "dashboard.py")
        and p.is_relative_to(package)
        and p.relative_to(package).parts[0]
        in {
            "adapters",
            "domain",
            "reconstruction",
            "refinement",
            "rendering",
            "runtime",
            "simulation",
        }
    )
    paths = (
        case.scene,
        case.budget,
        *((case.agents.executable,) if case.agents else ()),
        case.isaac_python,
        *_source_start(case, scene, bundle),
        *case.assets,
        *(case.review_reference.images if case.review_reference else ()),
        *(case.visual_evidence.inputs() if case.visual_evidence else ()),
        *bundle.input_files,
        *scene_inputs(scene, case.robot_asset),
        *source_files(backend),
        *code,
        *source_files(package / "refinement/prompts"),
        *(profile_inputs(case.tool_profile) if case.tool_profile else ()),
        *(p for p in (case.bindings, case.execution_profiles) if p is not None),
    )
    return {str(p): digest(p) for p in dict.fromkeys(paths)}


def _controller_versions(versions: dict) -> dict:
    # Owner/reviewer guidance and submission handling can evolve between resumes.
    # Native execution, scene contracts, scoring and all case resources stay pinned.
    code = package_root() / "refinement"
    files = {
        code / name
        for name in (
            "agent.py",
            "boundaries.py",
            "candidate.py",
            "closeups.py",
            "loop.py",
            "optics.py",
        )
    }
    files.update(
        code / name
        for name in (
            "tools.py",
            "blender_shell.py",
            "foreground.py",
            "mechanisms.py",
            "robot_finish.py",
            "room.py",
            "station.py",
            "background.py",
        )
    )
    files.add(code.parent / "runtime/jobs.py")  # Archived separately with each worker.
    files.update(
        (
            code.parent / "adapters/atlas.py",
            code.parent / "adapters/atlas_formal.py",
            code.parent / "reconstruction/atlas.py",
        )
    )
    return {
        path: version
        for path, version in versions.items()
        if Path(path) in files
        or Path(path).is_relative_to(code / "prompts")
        or Path(path).is_relative_to(code.parent / "adapters/models")
    }


def _verify_resume(config: dict, versions: dict, frozen: dict, state: dict, ledger: Path):
    previous_config = dict(frozen["config"])
    for revision in state.get("binding_repairs", []):
        if "values" in revision:
            previous_config.update(revision["values"])
        else:
            previous_config["gripper_source"] = revision["gripper_source"]
    changed = {
        k
        for k in previous_config.keys() | config.keys()
        if k != "assets" and previous_config.get(k) != config.get(k)
    }
    repair = (
        bool(changed)
        and changed <= {"gripper_source", "contact_subjects"}
        and not state.get("pending")
        and bool(state.get("rounds"))
        and all(
            r["task"]["status"] == "unavailable" and "replay.npz" not in r.get("artifacts", {})
            for r in state["rounds"]
        )
    )
    if (changed and not repair) or frozen["ledger"] != str(ledger):
        raise ValueError("run configuration or ledger changed; use a new output directory")
    previous = frozen["sha256"]
    controller = _controller_versions(versions)
    prior_controller = _controller_versions(previous)
    # A newly prepared file is a candidate input. It may be admitted for a
    # later edit, while every resource used by a prior candidate remains pinned.
    old_assets = state.get(
        "admitted_assets", {p: previous[p] for p in frozen["config"].get("assets", [])}
    )
    new_assets = set(config["assets"]) - old_assets.keys()
    if any(p not in config["assets"] or versions.get(p) != h for p, h in old_assets.items()):
        raise ValueError("a previously admitted candidate asset changed or was removed")
    additions = new_assets - previous.keys()
    if any(Path(p).is_relative_to(package_root()) for p in additions):
        raise ValueError("additional candidate assets must be outside the runtime package")
    fixed = {p: h for p, h in previous.items() if p not in prior_controller}
    current = {
        p: h
        for p, h in versions.items()
        if p not in controller and p not in additions and p not in old_assets.keys() - fixed.keys()
    }
    if fixed != current:
        raise ValueError("frozen replay/scoring inputs changed; use a new output directory")
    if repair:
        state.setdefault("binding_repairs", []).append(
            {
                "after_round": len(state["rounds"]),
                "values": {key: config[key] for key in sorted(changed)},
                "previous": {key: previous_config[key] for key in sorted(changed)},
            }
        )
    return prior_controller


def _run(
    case: Case,
    root: Path,
    runner: Runner,
    *,
    check: bool,
    until_round: int | None,
    proposal: Path | None,
    tool: str | None = None,
    review: Path | None = None,
) -> dict:
    status = root / "run.json"
    backend = root / "backend"
    scene, source = _replay_scene(case, read_contract(case.scene, SceneSpec))
    bundle = read_episode(case.recording, bindings=case.bindings)
    if scene.case != bundle.episode or scene.task.kind == "diagnostic":
        raise ValueError("refinement needs a real task scene and the matching recording")
    _check_recorded_controls(case, scene, bundle, source)
    static = {asset.name for asset in scene.assets if not asset.dynamic}
    rejected = {i.name for i in scene.instances if i.asset in static} & set(case.contact_subjects)
    if rejected:
        raise ValueError(
            f"static geometry cannot be a rigid contact subject: {', '.join(sorted(rejected))}. "
            "It is already included as a collision filter."
        )
    cameras = _cameras(scene, bundle)
    allowed = set(referenced_files(scene)) | {p.resolve() for p in case.assets}
    if runner.gpu_budget_s <= 0 or runner.budget["gpu_accounting_only"]:
        raise ValueError("set a finite positive replay GPU budget")
    config = case.model_dump(mode="json")
    plan = {
        "budget": case.max_rounds,
        "early_stop": config["early_stop"],
        "replay_source": source,
        "gripper_source": case.gripper_source or source,
        "units": {"joint_rmse_max_rad": "rad", "penetration_max_m": "m", "ssim_mean": "SSIM"},
        "selection": "paired reviewer preference after native audits",
        "agent_model": case.agents.model if case.agents else None,
        "tools": [a.id for a in case_toolbox(case).actions],
        "max_observed_penetration_m": 0.001,
        "evidence": "Full PhysX replay and all recorded RGB frames",
    }
    if case.source_start:
        plan["source_start"] = str(case.source_start)
    if check:
        _source_start(case, scene, bundle)
        native = (
            case.isaac_python,
            case.robodojo / "env/environment/task_env.py",
            case.robodojo / "XPolicyLab/LICENSE",
            case.robot_asset,
        )
        for path in (*native, *case.assets, *referenced_files(scene)):
            if not path.is_file():
                raise ValueError(f"case input is missing: {path}")
        return {
            "task": scene.task.name,
            "episode": scene.case,
            "cameras": cameras,
            "plan": plan,
            "watchdog_s": {
                "startup": STARTUP_LIMIT_S,
                "stalled": STALL_LIMIT_S,
                "total": case.replay_timeout_s,
            },
        }
    prior_controller = None
    if status.is_file():
        state = saved(status)
        frozen = saved(root / "inputs.json")
        versions = _manifest(case, scene, bundle, backend)
        prior_controller = _verify_resume(
            config, versions, frozen, state, runner.root / "ledger.sqlite"
        )
    else:
        snapshot(case.robodojo, backend, runner.root / "ledger.sqlite")
        versions = _manifest(case, scene, bundle, backend)
        atomic_json(
            root / "inputs.json",
            {
                "config": config,
                "ledger": str(runner.root / "ledger.sqlite"),
                "sha256": versions,
            },
        )
        state = {
            "protocol": PROTOCOL,
            "id": uuid4().hex,
            "status": "running",
            "started": time.time(),
            "episode": scene.case,
            "task": scene.task.name,
            "recording_outcome": case.source_outcome,
            "plan": plan,
            "cameras": cameras,
            "rounds": [],
            "pending": None,
            "best_round": None,
            "score_best_round": None,
            "stop": None,
            "issues": [],
        }
    if review is not None:
        if case.agents is not None:
            raise ValueError("--review is for runs with agents disabled")
        _save_local_review(root, state, review)
        if state["status"] == "finished":
            state["stop"] = stopping(state, case)
        atomic_json(status, state)
    if state["status"] == "finished":
        return state
    if (proposal is not None or tool is not None) and (
        not state["rounds"] or "scene_sha256" in (state.get("pending") or {})
    ):
        raise ValueError("an edit or tool requires a measured parent and an unprepared next round")
    revisions = state.setdefault("controller_revisions", [])
    if not revisions and prior_controller is not None:
        revisions.append({"after_round": 0, "sha256": prior_controller})
    controller = _controller_versions(versions)
    if not revisions or revisions[-1]["sha256"] != controller:
        revisions.append({"after_round": len(state["rounds"]), "sha256": controller})
    state["admitted_assets"] = {p: versions[p] for p in config["assets"]}
    state["plan"] = plan
    write_contract(root / "case.yaml", case)
    state["status"] = "running"
    state["stop"] = None
    atomic_json(status, state)
    print(f"{scene.task.name}: {json.dumps(plan)}", flush=True)
    while not (decision := stopping(state, case)):
        if (runner.root / "PAUSE").exists() or (
            until_round is not None and len(state["rounds"]) >= until_round
        ):
            state.update(
                status="paused", stop={"reason": "checkpoint", "round": len(state["rounds"])}
            )
            atomic_json(status, state)
            return state
        number = len(state["rounds"]) + 1
        automatic = None
        if proposal is None and tool is None and not (state["pending"] or {}).get("scene_sha256"):
            automatic = _automatic_background(case, state)
        if (
            case.agents is None
            and number > 1
            and proposal is None
            and tool is None
            and automatic is None
            and not (state["pending"] or {}).get("scene_sha256")
            and not any(
                item["after_round"] == number - 1 for item in state.get("binding_repairs", ())
            )
        ):
            state.update(status="paused", stop={"reason": "awaiting_proposal", "round": number - 1})
            atomic_json(status, state)
            return state
        relative = Path("rounds") / f"{number:03d}"
        directory = root / relative
        pending = state["pending"]
        if pending is None:
            pending = {
                "number": number,
                "directory": str(relative),
                "stage": "owner" if number > 1 else "seed",
                "attempt": 0,
            }
            state["pending"] = pending
            atomic_json(status, state)
        try:
            if "scene_sha256" not in pending:
                repair = any(
                    item["after_round"] == number - 1 for item in state.get("binding_repairs", [])
                )
                candidate, edit = (
                    (scene, None)
                    if number == 1 or repair
                    else _propose(
                        case, root, state, allowed, directory, proposal, tool or automatic
                    )
                )
                proposal = None
                tool = None
                write_contract(directory / "scene.yaml", candidate)
                pending.update(
                    scene_sha256=digest(directory / "scene.yaml"),
                    candidate_resources={
                        str(path): digest(path)
                        for path in referenced_files(candidate)
                        if path.is_relative_to(root)
                    },
                    parent=edit.parent if edit else number - 1 if repair else None,
                    change=edit.change
                    if edit
                    else (
                        "Retry the first scene after correcting replay input bindings"
                        if repair
                        else "Replay the first scene"
                    ),
                    evidence=edit.evidence if edit else str(case.scene),
                    stage="replay",
                )
                atomic_json(status, state)
            candidate_path = directory / "scene.yaml"
            if digest(candidate_path) != pending["scene_sha256"]:
                raise ValueError("candidate scene changed after preparation")
            candidate = read_contract(candidate_path, SceneSpec)
            check_collision_roles(candidate, scene)
            if candidate.robots != scene.robots:
                from demo2eval.refinement.robot_finish import robot_asset

                native_case = case.model_copy(
                    update={"robot_asset": robot_asset(case, scene, candidate, root)}
                )
            else:
                native_case = case
            parent = f"{state['id']}:{number}:{pending['attempt']}"
            native = _job(runner, parent)
            if native is None:
                print(f"{scene.task.name}: launching replay {number}/{case.max_rounds}", flush=True)
                # Candidate preparation and native execution have separate source
                # snapshots. A controller change may inform later plans while the
                # already prepared proposal and native inputs remain attested.
                if any(digest(Path(p)) != h for p, h in versions.items() if p not in controller):
                    raise ValueError("frozen inputs changed before replay")
                launch_replay(
                    native_case, candidate, directory, backend, bundle, runner, parent, source
                )
                native = _job(runner, parent)
            job, started = native
            if not started:
                pending["attempt"] += 1
                error = job.get("error") or "native replay did not start"
                if pending["attempt"] == 1 and error.startswith("job controller "):
                    state["issues"].append(
                        {
                            "round": number,
                            "reason": "interrupted_queue",
                            "detail": error,
                            "time": time.time(),
                        }
                    )
                    atomic_json(status, state)
                    continue
                raise RuntimeError(error)
        except PauseRequested:
            state.update(
                status="paused", stop={"reason": "checkpoint", "round": len(state["rounds"])}
            )
            atomic_json(status, state)
            return state
        except (OSError, ValueError, RuntimeError) as error:
            issue = {"reason": pending["stage"], "detail": str(error)[:1400]}
            state["issues"].append({"round": number, **issue, "time": time.time()})
            if (
                automatic
                and any(a["id"] == automatic for a in pending.get("tool_attempts", ()))
                and "scene_sha256" not in pending
            ):
                pending["stage"] = "owner"
                atomic_json(status, state)
                continue
            if (
                case.agents is not None
                and pending["stage"] == "owner"
                and not pending.get("owner_replanned")
                and state["rounds"]
            ):
                pending["owner_replanned"] = True
                atomic_json(status, state)
                print(
                    f"{scene.task.name}: reviewing the blocked proposal before replay {number}",
                    flush=True,
                )
                try:
                    guidance = _forward_plan(
                        case,
                        root,
                        state,
                        bundle,
                        directory / "forward-review",
                        feedback=issue["detail"],
                    )
                    if guidance["status"] == "completed" and guidance.get("plan"):
                        state["rounds"][-1]["next_review"] = guidance
                        atomic_json(status, state)
                        continue
                except AGENT_ERRORS as replan_error:
                    state["issues"][-1]["review_recovery_error"] = str(replan_error)[:1000]
            state.update(status="blocked", stop=issue)
            atomic_json(status, state)
            return state

        if "task" not in pending:
            pending.update(
                stage="scoring",
                job=job["id"],
                native_state=job["state"],
                native_elapsed_s=job.get("elapsed_s"),
                native_error=job.get("error"),
            )
            atomic_json(status, state)
            pending.update(measure(case, candidate, directory, job, bundle, source))
            rows = state["rounds"]
            best = next((r for r in rows if r["number"] == state["best_round"]), None)
            score_reference = _score_reference(rows)
            pending["comparison"] = {
                "baseline": compare(pending, _baseline(rows)),
                "previous": compare(pending, rows[-1] if rows else None),
                "best": compare(pending, best),
                "score_best": compare(pending, score_reference),
            }
            pending["meaningful_score_gain"] = improves(pending, score_reference, case)
            pending["stage"] = "review"
            atomic_json(status, state)
        pending["review"] = _review(case, root, pending, state, bundle)
        _select(state, pending, state["rounds"])
        pending.pop("stage")
        state["rounds"].append(pending)
        score_reference = _score_reference(state["rounds"])
        state["score_best_round"] = score_reference["number"] if score_reference else None
        state["pending"] = None
        atomic_json(status, state)
        print(
            f"{scene.task.name}: replay {number} {pending['task']['status']}; "
            f"{scores(pending)}; review {pending['review']['status']}",
            flush=True,
        )
    state.update(status="finished", stop=decision, finished=time.time())
    atomic_json(status, state)
    return state


def run(
    case: Case,
    output: Path,
    workbench: Path,
    *,
    check: bool = False,
    until_round: int | None = None,
    proposal: Path | None = None,
    tool: str | None = None,
    review: Path | None = None,
) -> dict:
    root = output.resolve()
    if root.is_relative_to(case.recording.resolve()):
        raise ValueError("write results outside the recording")
    runner = Runner(workbench, budget_path=case.budget)
    if until_round is not None and not 1 <= until_round <= case.max_rounds:
        raise ValueError("checkpoint round must be inside the case budget")
    if check:
        return _run(case, root, runner, check=True, until_round=None, proposal=None)
    root.mkdir(parents=True, exist_ok=True)
    with control_lock(root, persistent=True):
        return _run(
            case,
            root,
            runner,
            check=False,
            until_round=until_round,
            proposal=proposal,
            tool=tool,
            review=review,
        )
