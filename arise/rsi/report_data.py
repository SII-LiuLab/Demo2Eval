"""Canonical measurement projection; chart geometry never determines evidence identity."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from arise.runtime.provenance import digest


def read_action(event):
    detail = event["detail"]
    path = Path(detail.get("output", ""))
    if not path.is_file() or path.stat().st_size > 65536:
        return None
    if detail.get("sha256") and digest(path) != detail["sha256"]:
        return None
    try:
        value = json.loads(path.read_text())
        return value.get("action", value)
    except (OSError, ValueError):
        return None


def _number(value):
    return (
        value
        if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
        else None
    )


def _visual(metrics):
    visual = metrics.get("visual") or {}
    from arise.rsi.reward import summarize_metrics

    canonical = summarize_metrics({"visual": visual}, 0)[0]["visual"] if visual.get("views") else {}
    result = {}
    for key, source in (
        ("ssim", "ssim_worst"),
        ("psnr", "psnr_db_worst"),
        ("lpips", "lpips_worst"),
    ):
        value = metrics.get("visual." + source, visual.get(source))
        if value is None:
            value = canonical.get(source)
        result[key] = _number(value)
    result["views"] = {
        name: {
            key: _number((view.get(source) or {}).get("mean"))
            for key, source in (("ssim", "ssim"), ("psnr", "psnr_db"), ("lpips", "lpips"))
        }
        for name, view in visual.get("views", {}).items()
    }
    return result


def measurement_points(events, methods, media, *, native_results=None):
    """Unify assessed and tool-scored observations; never fill missing scores with zero."""
    labels = {m["candidate"]: m["label"] for m in methods}
    native_results = native_results or {}
    points, supplements, seen = [], {}, set()
    scored = {
        e["detail"]["run"]: e["detail"]
        for e in events
        if e["kind"] == "capture_scored" and e["detail"].get("run")
    }
    for event in events:
        d = event["detail"]
        if event["kind"] == "research_checkpoint":
            f = d.get("feedback", {})
            r = f.get("recursion", {})
            if r:
                supplements[
                    (
                        event["entity"],
                        r.get("candidate"),
                        r.get("round"),
                        f.get("assessed_stage") or r.get("stage"),
                    )
                ] = f
    for event in events:
        d = event["detail"]
        if d.get("final_test") or d.get("split", "fit") != "fit":
            continue
        if event["kind"] in {"recursion", "baseline_assessment"}:
            f = supplements.get(
                (event["entity"], d.get("candidate"), d.get("round"), d.get("stage")), {}
            )
            metrics = d.get("metrics", {})
            kind = "assessment"
            baseline_feedback = d.get("feedback", {})
            if event["kind"] == "baseline_assessment" and not (
                baseline_feedback.get("fit_feedback", {}).get("physical")
                or baseline_feedback.get("physical")
                or metrics.get("visual", {}).get("views")
                or d.get("hard_constraints", {}).get("full_replay") is not None
            ):
                kind = "unmeasured_baseline"
        elif event["kind"] == "scene_final_evaluation":
            previous = next(
                (
                    p
                    for p in reversed(points)
                    if p["entity"] == event["entity"] and p.get("scene") == d.get("scene")
                ),
                {},
            )
            d = {
                **d,
                "candidate": d.get("candidate") or previous.get("candidate"),
                "scene_sha256": d.get("scene_sha256") or previous.get("scene_sha256"),
                "intent": previous.get("intent"),
                "versions": {
                    "method": previous.get("method_pin"),
                    "capabilities": previous.get("capability_pins", {}),
                },
            }
            f, metrics, kind = d, d.get("metrics", {}), "final_capture"
        elif event["kind"] == "research_checkpoint":
            f = d.get("feedback", {})
            if f.get("recursion") or f.get("final_test"):
                continue
            metrics = f.get("component_metrics") or f.get("metrics") or {}
            visual = f.get("fit_feedback", {}).get("visual") or f.get("visual")
            if not visual and f.get("summary", {}).get("views"):
                visual = f["summary"]
            if visual:
                metrics = {**metrics, "visual": visual}
            native = native_results.get(f.get("run"))
            if native and f.get("valid") is True:
                f = {
                    **f,
                    "fit_feedback": {**f.get("fit_feedback", {}), "physical": native["facts"]},
                }
                kind = "native_observation"
            elif any(_visual(metrics).get(k) is not None for k in ("ssim", "psnr", "lpips")):
                kind = "tool_observation"
            else:
                continue
        else:
            continue
        stage = d.get("stage") or f.get("assessed_stage") or "appearance"
        if kind == "native_observation":
            stage = "physics"
        run = f.get("run") or f.get("id") or f.get("fit_feedback", {}).get("run")
        if run in scored:
            supplement = scored[run]
            native_sha = f.get("fit_feedback", {}).get("physical", {}).get("scene_sha256")
            if not native_sha and run in native_results and native_results[run]:
                native_sha = native_results[run]["facts"].get("scene_sha256")
            if native_sha and native_sha == supplement.get("native_scene_sha256"):
                metrics = {**metrics, "visual": supplement["visual"]}
        key = (
            event["entity"],
            run or d.get("candidate"),
            stage,
            d.get("round") if kind == "assessment" else json.dumps(metrics, sort_keys=True),
        )
        if kind == "final_capture" and run:
            key = (event["entity"], run, kind)
        if kind == "native_observation":
            key = (event["entity"], run, kind)
        if key in seen:
            continue
        seen.add(key)
        visual = metrics.get("visual") or {}
        scope = {
            name: {
                k: view[k]
                for k in (
                    "frames",
                    "source_frames",
                    "source_selection_sha256",
                    "source_endpoints_sampled",
                )
                if k in view
            }
            for name, view in visual.get("views", {}).items()
        }
        mode = (
            "initial"
            if stage == "calibration"
            else (
                "complete"
                if kind == "final_capture"
                or visual.get("selection_complete")
                or scope
                and all(
                    v.get("frames") is not None
                    and v.get("frames") == v.get("source_frames")
                    and v.get("source_endpoints_sampled") is True
                    for v in scope.values()
                )
                else "sampled"
                if scope
                else "unknown"
            )
        )
        target_sources = f.get("target_sources") or f.get("fit_feedback", {}).get(
            "physical", {}
        ).get("target_sources")
        protocol = {
            "capture": mode,
            "views": scope,
            "metric_version": visual.get("metric_version"),
            "roi_protocol": visual.get("roi_protocol"),
            "metric_implementation": visual.get("metric_implementation_sha256"),
            "execution_conditions": visual.get("execution_conditions"),
            "source_fingerprint": visual.get("source_fingerprint")
            or f.get("fit_feedback", {}).get("physical", {}).get("source_fingerprint"),
            "target_sources": {
                k: target_sources.get(k) for k in ("arm", "gripper", "gripper_interpolation")
            }
            if target_sources
            else None,
        }
        pin = (
            d.get("versions", {}).get("method")
            or f.get("method_pin")
            or f.get("measurement_identity", {}).get("method_pin")
        )
        constraints = d.get("hard_constraints", {})
        facts = f.get("fit_feedback", {}).get("physical", {})
        if kind == "native_observation":
            native = native_results[run]
            constraints = {
                "full_replay": native["full"],
                "task_success": native["success"] if native["full"] else None,
            }
        videos = f.get("native_videos", [])
        if kind == "native_observation" and native_results[run]["full"] and not videos:
            videos = list(Path(native_results[run]["report_path"]).parent.glob("*.mp4"))
        if kind == "final_capture" and not videos and f.get("directory"):
            videos = list(Path(f["directory"]).glob("*.mp4"))
        scope_label = {
            "initial": "首帧",
            "sampled": "采样时序",
            "complete": "完整时序",
            "unknown": "范围未记录",
        }[mode]
        if kind == "unmeasured_baseline":
            scope_label = "待原生测量"
        if kind == "native_observation":
            scope_label = (
                "完整物理重放"
                if native_results[run]["full"]
                else f"短窗 {facts.get('duration_s', '?')} 秒"
            )
        elif stage == "physics" and mode == "unknown" and constraints.get("full_replay") is True:
            scope_label = "完整物理重放"
        points.append(
            {
                "id": f"measurement:{event.get('id', event['created'])}",
                "record": event.get("id"),
                "created": event["created"],
                "entity": event["entity"],
                "round": d.get("round"),
                "stage": stage,
                "kind": kind,
                "baseline": event["kind"] == "baseline_assessment",
                "candidate": d.get("candidate") or f.get("candidate"),
                "scene": d.get("scene") or f.get("scene"),
                "scene_sha256": d.get("scene_sha256")
                or f.get("scene_sha256")
                or f.get("measurement_identity", {}).get("input_scene_sha256"),
                "method_pin": pin,
                "method": labels.get((pin or {}).get("version"), "未绑定方法"),
                "capability_pins": d.get("versions", {}).get("capabilities", {}),
                "run": run,
                "capture_scope": protocol,
                "scope_id": hashlib.sha256(
                    json.dumps(protocol, sort_keys=True).encode()
                ).hexdigest()[:16],
                "scope_label": scope_label,
                "selection_verified": bool(scope)
                and all(v.get("source_selection_sha256") for v in scope.values()),
                **_visual(metrics),
                "decision": d.get("decision"),
                "task_success": constraints.get("task_success"),
                "full_replay": constraints.get("full_replay"),
                "intent": d.get("intent"),
                "comparison": d.get("progress_comparison"),
                "images": [url for p in f.get("review_images", []) if (url := media(p))],
                "videos": [{"view": Path(p).stem, "url": url} for p in videos if (url := media(p))],
                "image_binding": f.get("measurement_identity"),
                "diagnosis": f.get("fit_feedback", {}).get("diagnosis", {}).get("qualitative"),
                "physical": {
                    k: facts.get(k)
                    for k in ("execution_profile", "duration_s", "source_duration_s")
                },
                "replay_status": (native_results.get(run) or {}).get("status"),
                "measurement_identity": {
                    "source_fingerprint": protocol["source_fingerprint"],
                    "scene_revision": d.get("candidate")
                    or f.get("candidate")
                    or f.get("scene_sha256"),
                    "native_run": run,
                    "method_pin": pin,
                    "component_pins": d.get("versions", {}).get("capabilities", {}),
                    "protocol_id": hashlib.sha256(
                        json.dumps(protocol, sort_keys=True).encode()
                    ).hexdigest(),
                },
            }
        )
    points.sort(key=lambda p: (p["created"], p["record"] or 0))
    return points


def assign_scene_versions(points):
    """S identifies a candidate, A its assessment; changing focus does not mint a scene."""

    def group(point):
        identity = point.get("identity", {})
        return (
            identity.get("episode") or point["entity"],
            identity.get("phase"),
        )

    aliases = {
        (group(p), p["scene_sha256"]): p["candidate"]
        for p in points
        if p.get("candidate") and p.get("scene_sha256")
    }
    versions = {}
    native_counts = {}
    for point in sorted(points, key=lambda p: (p.get("record") or 0, p["created"])):
        identity = group(point)
        candidate = point.get("candidate") or aliases.get((identity, point.get("scene_sha256")))
        if (
            not candidate
            and point.get("kind") == "native_observation"
            and point.get("scene_sha256")
        ):
            candidate = "input-sha256:" + point["scene_sha256"]
        known = versions.setdefault(identity, {})
        if candidate:
            known.setdefault(
                candidate,
                0 if point.get("baseline") and not known else max(known.values(), default=0) + 1,
            )
        point["scene_index"] = known.get(candidate)
        point["assessment_index"] = point.get("round")
        if point.get("kind") == "native_observation":
            native_counts[identity] = native_counts.get(identity, 0) + 1
            point["native_index"] = native_counts[identity]


def engineering_state(events, paused):
    """A report for an engineering ledger has no campaign scheduler or fabricated heartbeat."""
    latest = {}
    for event in events:
        if event["kind"] == "agent_turn":
            latest[event["entity"]] = event
    active = [
        e
        for name, e in latest.items()
        if "-review-" not in name
        and "-develop-" not in name
        and e["detail"].get("state") in {"running", "starting"}
    ]
    owner = active[-1]["detail"].get("owner") if active else None
    return {
        "state": "paused" if paused else "running" if active else "prepared",
        "phase": "困难重放修复 · 工程验证",
        "owner": owner,
        "started": events[0]["created"] if events else None,
        "tasks": {},
        "scope": "Historical fitting fixtures; this is not a new five-task study or holdout result",
    }
