"""Physical eligibility, diagnostic parents, score leaders and stopping conditions."""

from __future__ import annotations

from pathlib import Path

from demo2eval.domain.contracts import read_contract
from demo2eval.refinement.agent import LocalReview
from demo2eval.refinement.candidate import apply_edits, measured_scene
from demo2eval.refinement.config import Case, Method
from demo2eval.refinement.evaluation import (
    METRICS,
)
from demo2eval.refinement.tools import (
    MEASUREMENT_TOOLS,
    actions_for,
    case_toolbox,
    scene_edit_errors,
    scene_edit_proposal,
)
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest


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
        "same_task_binding": row.get("task_binding") == reference.get("task_binding"),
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
    if row["visual"].get("status") != "measured":
        return "insufficient_evidence"
    if incumbent is None:
        return "first_native_success"
    if incumbent["visual"].get("status") != "measured":
        return "first_measured_visual"
    review = row["review"]
    if row.get("paired_round") != incumbent["number"] or review["status"] != "completed":
        return "insufficient_evidence"
    return {
        "candidate": "reviewer_preferred_candidate",
        "incumbent": "reviewer_preferred_incumbent",
    }.get(review.get("preference"), "insufficient_evidence")


def retain_physical_parent(state, rows):
    def progress(item):
        physics = item["physics"]
        events = physics.get("interactions", [])
        settling = (physics.get("predicate") or {}).get("settling") or {}
        focus = physics.get("focus") or {}
        held = focus.get("unsupported_load")
        carry = (
            (held["end_s"] - held["start_s"]) / max(focus["end_s"] - focus["start_s"], 1e-6)
            if held
            else 0
        )
        return (
            sum(v is True for v in physics.get("item_checks", {}).values()),
            len(physics.get("stable_supported_pairs") or ()),
            settling.get("dwell_s", 0),
            carry,
            sum(not e["supported"] for e in events),
            -sum(e["supported"] for e in events),
            scores(item)["ssim_mean"] or 0,
        )

    eligible = (
        r
        for r in rows
        if r["task"]["status"] == "failure" and r["physics"].get("checks", {}).get("full_replay")
    )
    if retained := max(eligible, key=progress, default=None):
        state["best_diagnostic_round"] = retained["number"]


def _select(state: dict, row: dict, previous: list[dict]) -> None:
    incumbent = next((r for r in reversed(previous) if r["new_best"]), None)
    selection = _selection(row, incumbent)
    chosen = selection in {
        "first_native_success",
        "first_measured_visual",
        "reviewer_preferred_candidate",
    }
    row.update(selection=selection, new_best=chosen)
    if not incumbent and not chosen:
        retain_physical_parent(state, [*previous, row])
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


def _replay_budgets(case, state, local, total, *, verified_success=False):
    if case.recording_max_starts is not None:
        yield "recording_budget", case.recording_max_starts - total
    if not case.engineering and not (state.get("best_round") or verified_success):
        yield "first_success_limit", state.get("plan", {}).get("first_success_limit", 5) - total
    if case.max_rounds is not None:
        yield "replay_budget", case.max_rounds - local


def remaining_replays(case, state, used, status):
    success = status == "success"
    if case.stop_on_success and success:
        return 0
    local = used - int(bool(state.get("seed_evidence")))
    budgets = _replay_budgets(
        case, state, local, state.get("recording_starts", used), verified_success=success
    )
    remaining = min((remaining for _, remaining in budgets), default=None)
    return None if remaining is None else max(0, remaining)


def replay_allowance(case, state, used, status):
    remaining = remaining_replays(case, state, used, status)
    return "unlimited" if remaining is None else remaining


def stopping(state: dict, case: Case) -> dict | None:
    rows = state["rounds"]
    if not rows:
        return None
    best = next((r for r in rows if r["number"] == state["best_round"]), None)
    forward = rows[-1]["review"]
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
    total = state.get("recording_starts", len(rows))
    local = len(rows) - int(bool(state.get("seed_evidence")))
    reason = (
        "native_success"
        if case.stop_on_success and best
        else next(
            (
                label
                for label, remaining in _replay_budgets(case, state, local, total)
                if remaining <= 0
            ),
            "diminishing_returns" if plateau else None,
        )
    )
    if reason is None:
        return None
    return {
        "reason": reason,
        "replays": local,
        "recording_starts": total,
        "budget": case.max_rounds,
        "diagnostic": bool(case.diagnostic or case.diagnostic_until_s),
        "diagnostic_until_s": case.diagnostic_until_s,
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


def applicable_methods(case, scene, profile):
    operations = {a.operation for a in profile.actions}
    models = {r.model for r in scene.robots}
    methods = []
    for path in case.methods:
        method = read_contract(path, Method).verified()
        if method.operation in operations and (
            not method.embodiments or models <= set(method.embodiments)
        ):
            methods.append(
                dict(method.model_dump(mode="json", exclude={"comparisons"}), sha256=digest(path))
            )
    return methods[:3]


def candidate_parents(case, state, latest, choices):
    best = state.get("best_round")
    rows = state["rounds"]
    retained = best or state.get("best_diagnostic_round")
    bound = {choice.get("bound_parent_round") for choice in choices}
    planned = (latest.get("review", {}).get("experiment") or {}).get("parent")
    recent = rows[-3:] if case.stop_on_success and not best else ()
    options = (
        latest,
        *(r for r in rows if r["number"] == retained),
        *(r for r in recent if r.get("native_state") == "completed"),
        *(r for r in rows if r["number"] in bound),
        *(r for r in rows if r["number"] == planned and r.get("native_state") == "completed"),
    )
    return {r["number"]: r for r in options}


def _untried_tools(case: Case, state: dict, current: dict | None = None, *, root=None):
    profile = case_toolbox(case)
    rows = (*state["rounds"], current) if current is not None else state["rounds"]
    latest = rows[-1] if rows else state.get("pending") or {}
    parent = state.get("best_round") or state.get("best_diagnostic_round")
    measured = next((r for r in rows if parent is not None and r.get("number") == parent), latest)
    actions = {a.id: a for a in profile.actions}
    bound = {r.get("scene_sha256"): r for r in rows}
    tried = set()
    for row in rows:
        if row.get("native_state") == "resource_exhausted" or (
            "sensor response timed out" in (row.get("native_error") or "")
        ):
            continue
        for attempt in row.get("tool_attempts", ()):
            action = actions.get(attempt["id"])
            if action is None or action.operation in MEASUREMENT_TOOLS:
                continue  # Readbacks are keyed by their exact source and request.
            source = bound.get(action.parent_sha256, measured) if action.parent_sha256 else measured
            if attempt.get("input"):
                same_input = attempt["input"] == source.get("fingerprint")
            else:
                same_input = row is latest
            if same_input:
                tried.add(attempt["id"])
    tried.update(a.id for a in profile.actions if a.parent_sha256 and a.parent_sha256 not in bound)
    tried.update(scene_edit_errors(profile, state.get("episode")))
    choices = actions_for(
        profile, tried, measured.get("artifacts"), measurements=latest.get("artifacts") or {}
    )
    for item in choices:
        if version := item.get("parent_sha256"):
            item["bound_parent_round"] = bound[version]["number"]
    if root is not None and any(c["operation"] == "scene-edits" for c in choices):
        choices = list(_scene_edit_choices(case, state, latest, choices, root))
    return profile, choices


def _scene_edit_choices(case, state, latest, choices, root):
    parents = {}
    for number, row in candidate_parents(case, state, latest, choices).items():
        path = root / row["directory"] / "scene.yaml"
        if row.get("native_state") == "completed" and digest(path) == row["scene_sha256"]:
            scene = measured_scene(path, row["scene_sha256"])
            parents[number] = scene, set(referenced_files(scene)) | set(case.assets)
    for choice in choices:
        if choice["operation"] != "scene-edits":
            yield choice
            continue
        edit = scene_edit_proposal(Path(choice["reference"]), state["episode"])
        admissible = []
        for number, (scene, allowed) in parents.items():
            if choice.get("bound_parent_round", number) == number:
                try:
                    apply_edits(scene, edit, allowed)
                except ValueError:
                    continue
                admissible.append(number)
        if admissible:
            yield {**choice, "allowed_parent_rounds": admissible}


def _automatic_tool(case: Case, state: dict) -> str | None:
    rows = state["rounds"]
    if not rows or case.agents:
        return None
    operations = {"flashworld"} if state["best_round"] else {"mask-fit", "support-fit", "wrist-fit"}
    if not state["best_round"] and rows[-1]["task"]["status"] == "unavailable":
        return None
    profile, choices = _untried_tools(case, state)
    pending = state.get("pending") or {}
    tried = {attempt["id"] for attempt in pending.get("tool_attempts", ())}
    available = {choice["id"] for choice in choices} - tried
    preferred = {
        m["operation"]
        for m in state.get("plan", {}).get("methods", [])
        if m["trigger"] == rows[-1]["task"]["status"]
    }
    actions = sorted(profile.actions, key=lambda a: a.operation not in preferred)
    return next(
        (
            a.id
            for a in actions
            if a.operation in operations
            and a.auto
            and a.id in available
            and sum(any(t["id"] == a.id for t in r.get("tool_attempts", ())) for r in rows) < 2
        ),
        None,
    )
