"""Explain observed loop activity separately from measured quality and process liveness."""

from __future__ import annotations

from arise.rsi.config import SearchLimits
from arise.rsi.liveness import unassessed_seconds
from arise.rsi.report_data import read_action

STEPS = (
    ("observe", "源观察"),
    ("construct", "构建与细化"),
    ("replay", "物理重放"),
    ("assess", "评估与保留"),
    ("expert", "专家探索"),
    ("method", "方法比较与复用"),
)


def action_step(action):
    if not action:
        return None
    kind, tool = action.get("kind"), (action.get("tool") or {}).get("name", "")
    if kind == "review":
        return "expert"
    if kind in {"assess", "finish"}:
        return "replay" if action.get("target_stage") == "physics" else "assess"
    if tool.startswith(("capability.", "method.", "geometry.apply_method")):
        return "method"
    if tool in {
        "native.physics",
        "native.response",
        "native.render",
        "control.fit",
        "replay.diagnose",
    }:
        return "replay"
    if tool == "appearance.audit":
        return "assess"
    if tool == "recording.inspect":
        return "observe"
    return "construct" if tool or kind in {"scene", "job"} else None


def loop_health(events, points, host, jobs, now, *, limits=None, active_review=None):
    checkpoints = [e for e in events if e["kind"] == "research_checkpoint"]
    search = checkpoints[-1]["detail"].get("search", {}) if checkpoints else {}
    actions = [e for e in events if e["kind"] == "scene_action_received"]
    current = read_action(actions[-1]) if actions else None
    step = action_step(current)
    results = [e for e in events if e["kind"] == "research_result"]
    terminal = results[-1] if results else None
    latest_start = max(
        (
            e["detail"].get("started_unix_s", e["created"])
            for e in events
            if e["kind"] == "agent_turn"
        ),
        default=0,
    )
    if terminal and terminal["created"] < latest_start:
        terminal = None
    requested = {e["detail"].get("review_id"): e for e in events if e["kind"] == "review_requested"}
    settled = {e["detail"].get("review_id") for e in events if e["kind"] == "review_result"}
    pending_reviews = [e for key, e in requested.items() if key not in settled]
    last_event = events[-1]["created"] if events else None
    limits = limits or SearchLimits().model_dump()
    anchor = search.get("last_assessment_unix_s") or (
        points[-1]["created"] if points else last_event
    )
    # Paused/finished snapshots retain historical ages; report refresh never advances science.
    observation_time = min(now, terminal["created"]) if terminal else now
    active_wait = min((j["started"] for j in jobs if j.get("started")), default=None)
    if pending_reviews and active_review and active_review.get("alive") is True:
        review_start = active_review.get("started")
        if review_start:
            active_wait = min(active_wait or review_start, review_start)
    inactivity = (
        unassessed_seconds(
            {**search, "last_assessment_unix_s": anchor}, observation_time, active_wait=active_wait
        )
        if anchor
        else None
    )
    # A tool result, assessment and final capture can all reference one native run.
    full = list(
        {p.get("run") or p["id"]: p for p in points if p.get("full_replay") is True}.values()
    )
    full.sort(key=lambda p: p["created"])
    failures = 0
    for point in reversed(full):
        if point.get("task_success") is not False:
            break
        failures += 1
    status, label, reason = "unverified", "等待记录", "尚无可核实的研究活动。"
    if host.get("pause_present") or host.get("declared_state") == "paused":
        status, label, reason = "paused", "已暂停", "按暂停决定保留现场；历史失败没有被清零。"
    elif terminal:
        state = terminal["detail"].get("state")
        status = (
            "paused"
            if terminal["detail"].get("reason") == "pause_requested"
            else (
                "blocked"
                if state in {"host_failed", "protocol_failed", "agent_failed", "stalled"}
                else "settled"
            )
        )
        label = (
            "已暂停，保留待续"
            if status == "paused"
            else "需要恢复"
            if status == "blocked"
            else "本轮已收束"
        )
        reason = (
            terminal["detail"].get("error")
            or terminal["detail"].get("reason")
            or (
                "完整验收已通过。"
                if terminal["detail"].get("complete")
                else "已保存候选；未通过的重放和质量缺项仍待解决。"
            )
        )
    elif host.get("owner_alive") is False and host.get("declared_state") == "running":
        status, label, reason = (
            "blocked",
            "宿主失联",
            "运行状态记录与进程身份不一致，需要恢复宿主。",
        )
    elif jobs:
        waiting = all(j["state"] == "queued" for j in jobs)
        status, label = ("waiting", "等待资源") if waiting else ("working", "工具执行中")
        reason = "等待和工具执行都不代表质量改善；最后有效评估时间单独保留。"
    elif pending_reviews:
        status, label, reason = (
            "waiting",
            "等待专家结论",
            "评审请求已下发，但尚未完成。重放缺项仍保留；等待本身不是质量进展。",
        )
    elif inactivity is not None and inactivity >= limits["max_unassessed_seconds"]:
        status, label, reason = (
            "stalled",
            "研究停滞风险",
            "扣除已记录等待后仍长期没有有效评估，应介入换路或修复。",
        )
    elif (
        search.get("unimproved_assessments", 0)
        - search.get("method_scope", {}).get("unimproved_anchor", 0)
        >= limits["max_unimproved_assessments"]
    ):
        status, label, reason = (
            "stalled",
            "连续无改善",
            "已触及研究搜索限制，需要方法修复；进程存活不能解除此提示。",
        )
    elif events:
        status, label, reason = (
            "working",
            "推进中 · 待验证",
            "已观察到会话或动作记录；完成测量后才能判断效果。",
        )
    gains = [
        p
        for p in points
        if (p.get("comparison") or {}).get("allowed")
        and (p.get("comparison") or {}).get("improved")
    ]
    seen = {key: [] for key, _ in STEPS}
    for event in events:
        kind = event["kind"]
        key = (
            action_step(read_action(event))
            if kind == "scene_action_received"
            else (
                "assess"
                if kind in {"recursion", "baseline_assessment"}
                else "expert"
                if kind in {"review_requested", "review_result"}
                else "method"
                if kind
                in {
                    "method_used",
                    "capability_admitted",
                    "method_constructed",
                    "capability_reuse_feedback",
                }
                else "observe"
                if kind == "image_review_delivered"
                else None
            )
        )
        if key:
            if kind == "baseline_assessment" and any(
                p.get("record") == event.get("id") and p.get("kind") == "unmeasured_baseline"
                for p in points
            ):
                key = "observe"
            seen[key].append(event)
    return {
        "status": status,
        "label": label,
        "reason": reason,
        "step": step,
        "last_activity_at": last_event,
        "last_assessment_at": max(
            (p["created"] for p in points if p.get("kind") in {"assessment", "final_capture"}),
            default=None,
        ),
        "search_clock_anchor_at": anchor,
        "last_measurement_at": max(
            (
                p["created"]
                for p in points
                if p.get("kind")
                in {"assessment", "final_capture", "native_observation", "tool_observation"}
            ),
            default=None,
        ),
        "effective_unassessed_s": inactivity,
        "last_gain_at": gains[-1]["created"] if gains else None,
        "last_full_replay": full[-1] if full else None,
        "first_physical_failure": search.get("first_physical_failure"),
        "current_diagnosis": search.get("last_iteration_intent"),
        "next_experiment": (search.get("current_intervention") or {}).get("next_test")
        or (search.get("last_iteration_intent") or {}).get("next_step"),
        "recovery_plan": search.get("recovery_plan"),
        "full_replay_failures": failures,
        "full_replay_successes": sum(p.get("task_success") is True for p in full),
        "replay_status": "重放待修复"
        if failures
        else "已有完整成功记录"
        if any(p.get("task_success") for p in full)
        else "完整重放尚未验证",
        "recovery": search.get("replay_recovery"),
        "nodes": [
            {
                "id": key,
                "label": name,
                "events": len(seen[key]),
                "last_at": seen[key][-1]["created"] if seen[key] else None,
                "requested": len(requested) if key == "expert" else None,
                "completed": sum(
                    e["detail"].get("state") == "completed"
                    for e in events
                    if e["kind"] == "review_result"
                )
                if key == "expert"
                else None,
                "published": sum(e["kind"] == "capability_admitted" for e in events)
                if key == "method"
                else None,
                "applications": sum(
                    e["kind"] in {"method_used", "method_constructed", "capability_reuse_feedback"}
                    for e in events
                )
                if key == "method"
                else None,
                "state": "active"
                if key == step and status in {"working", "waiting"}
                else "observed"
                if seen[key]
                else "unvisited",
            }
            for key, name in STEPS
        ],
        "scope": "Observed workflow, not a stage gate or proof of reconstruction success",
    }
