"""Build the same evidence view for the live viewer and the offline report."""

from __future__ import annotations

import base64
import json
import re
import time
from functools import lru_cache
from math import dist
from pathlib import Path

import yaml

from demo2eval.refinement.responses import _usage
from demo2eval.runtime.provenance import digest

WEB = Path(__file__).with_name("web")


def _document(path: Path) -> dict:
    data = json.loads(path.read_text(), parse_constant=lambda _: None)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _ledger(root: Path) -> Path:
    return Path(json.loads((root / "inputs.json").read_text())["ledger"]).resolve()


@lru_cache(maxsize=32)
def _load(path, stamp):
    state = _document(path)
    if not state.get("task") or not state.get("status"):
        raise ValueError("run.json requires task and status")
    if any(type(row.get("number")) is not int for row in state.get("rounds", [])):
        raise ValueError("run.json requires numbered rounds")
    return state


def _read(root):
    path = root / "run.json"
    stamp = path.stat()
    return _load(path, (stamp.st_ino, stamp.st_mtime_ns, stamp.st_size))


def _progress(root, pending):
    if not pending:
        return None
    path = root / pending["directory"] / "progress.json"
    try:
        progress = _fields(_document(path), "phase step")
        progress["idle_s"] = max(0, int(time.time() - path.stat().st_mtime))
        return progress
    except (OSError, ValueError):
        return None


def media(root: Path, tokens: list[str]) -> Path | None:
    state = _read(root)
    if len(tokens) == 2 and tokens[0] == "source":
        video = state["cameras"].get(tokens[1], {}).get("video")
        return Path(video) if video and Path(video).suffix == ".mp4" else None
    if len(tokens) < 2 or not tokens[0].isdigit():
        return None
    row = next((r for r in state["rounds"] if r["number"] == int(tokens[0])), None)
    if not row:
        return None
    directory = (root / row["directory"]).resolve()
    if not directory.is_relative_to(root.resolve()):
        return None
    name = "/".join(tokens[1:])
    if name == "job-log" and name in _files(row):
        return _ledger(root).parent / "runs" / row["job"] / "run.log"
    if len(tokens) == 3 and tokens[1] == "tool":
        for attempt in row.get("tool_attempts", []):
            if attempt["id"] == tokens[2]:
                path = Path(attempt["receipt"]).resolve()
                if path.name == "receipt.json" and path.is_relative_to(directory / "tools"):
                    return path
        return None
    path = (directory / name).resolve()
    images = (v["file"] for v in row.get("comparisons", []))
    if path.is_relative_to(directory) and (name in _files(row) or name in images):
        return path
    return None


def _files(row):
    yield "scene.yaml"
    yield from row.get("artifacts", ())
    if row.get("review", {}).get("provider") == "local":
        yield "operator-review.json"
    if row.get("operator_proposal"):
        yield "operator-proposal.json"
    if re.fullmatch(r"[0-9a-f]{12}", row.get("job") or ""):
        yield "job-log"


def _fields(source, names):
    return {key: source[key] for key in names.split() if key in source}


def _architect_usage(directory):
    for path in sorted(directory.glob("scene_architect-*/receipt.json")):
        try:
            provider = _document(path).get("provider")
        except (OSError, ValueError):
            continue
        if isinstance(provider, dict) and (usage := _usage(provider.get("usage"))):
            yield usage


@lru_cache(maxsize=64)
def _clocks(path, version):
    views = yaml.safe_load(path.read_bytes())["views"]
    return {name: _fields(view, "clock_error_max_s source_frames") for name, view in views.items()}


def _views(row, directory):
    clocks = {}
    file = directory / "visual.yaml"
    version = row.get("artifacts", {}).get(file.name)
    if version and file.is_file() and digest(file) == version:
        clocks = _clocks(file, version)
    return {
        name: {**view, **clocks.get(name, {})}
        for name, view in row.get("visual", {}).get("views", {}).items()
    }


def _physics(physics):
    result = _fields(physics, "metrics checks item_checks duration_s")
    result.update(_fields(physics.get("predicate") or {}, "settling seated placement_checks"))
    trace = physics.get("trace_summary") or {}
    result["precontact"] = {
        k: _fields(m, "max_mm first_robot_s")
        for k, m in (trace.get("precontact_motion") or {}).items()
    }
    result["objects"] = {}
    for name, obj in trace.get("objects", {}).items():
        start, end, height = (obj.get(key) for key in ("initial_m", "final_m", "z_range_m"))
        if start and end and height:
            result["objects"][name] = dict(
                displacement_mm=1000 * dist(start, end), lift_mm=1000 * (height[1] - start[2])
            )
    result["contacts"] = [
        {
            **_fields(event, "subject arm start_s end_s all_fingers_s"),
            **_fields(event.get("unsupported_load") or {}, "drift_mm drift_deg"),
        }
        for event in physics.get("interactions") or ()
    ]
    result["peaks"] = [
        _fields(peak, "subject other penetration_max_m normal_force_max_N")
        for peak in physics.get("contact_peaks") or ()
    ]
    return result


def _sheet(view):
    pairs = view.get("pairs", ())
    sheet = _fields(view, "camera file scope phase")
    times = [p["native_s"] for p in pairs if p.get("native_s") is not None]
    sheet["times"] = sorted({min(times), max(times)}) if times else []
    if any(p.get("event") for p in pairs):
        sheet["scope"] = "events"
    elif any(p.get("incumbent_s") is not None for p in pairs):
        sheet["scope"] = "triple"
    return sheet


def _public_row(row, directory):
    result = _fields(row, "number change selection native_elapsed_s scoring_elapsed_s")
    result["task"] = _fields(row.get("task", {}), "status reason")
    result["seed_evidence"] = bool(row.get("seed_evidence"))
    result["artifacts"] = list(_files(row))
    result["comparisons"] = [_sheet(view) for view in row.get("comparisons", ())]
    result["physics"] = _physics(row.get("physics", {}))
    result["visual"] = dict(
        metrics=row.get("visual", {}).get("metrics", {}), views=_views(row, directory)
    )
    previous = (row.get("comparison") or {}).get("previous") or {}
    result["new_binding"] = previous.get("same_task_binding") is False
    review = row.get("review", {})
    follow = row.get("next_review") or {}
    result["review"] = _fields(review, "assessment reason evidence")
    plan = follow if follow.get("status") == "completed" else review
    result["next"] = (
        (plan.get("experiment") or {}).get("change")
        or plan.get("priority")
        or (plan.get("plan") or {}).get("goal")
    )
    result["architect_usage"] = list(_architect_usage(directory))
    result["reviewer_usage"] = [
        _usage(call["provider"]["usage"])
        for record in (review, follow)
        for call in record.get("calls", ())
        if call.get("role", "reviewer") == "reviewer" and call.get("provider", {}).get("usage")
    ]
    result["tools"] = [t["id"] for t in row.get("tool_attempts", [])]
    return result


def summary(root):
    try:
        stamp = (root / "run.json").stat().st_mtime_ns
        row = _read(root)
        current = row.get("pending") or {}
        return dict(
            task=row["task"],
            status=row["status"],
            run_label=root.parent.name,
            version=str(stamp),
            stage=current.get("stage") or row.get("active_stage"),
            progress=_progress(root, current),
            tool=current.get("tool_active"),
        )
    except FileNotFoundError:
        return dict(status="waiting", task=root.name)
    except (AttributeError, OSError, ValueError, TypeError, KeyError):
        return dict(status="record_error", task=root.name)


def detail(root, *, extra_ledgers=(), inline=False):
    from demo2eval.refinement.verify import recording_starts

    run = _read(root)
    result = _fields(run, "task episode best_round score_best_round best_diagnostic_round")
    result["plan"] = _fields(run.get("plan", {}), "diagnostic engineering")
    stop = run.get("stop") or {}
    result.update(stop=stop.get("reason"), stop_detail=stop.get("detail"))
    result["next_action"] = stop.get("next_action")
    result["cameras"] = {k: bool(v.get("video")) for k, v in run.get("cameras", {}).items()}
    starts = recording_starts(root, strict=bool(extra_ledgers), extra_ledgers=extra_ledgers)
    result["recording_starts"] = len(starts) if starts else run.get("recording_starts")
    result["rounds"] = []
    for row in run.get("rounds", ()):
        item = _public_row(row, root / "rounds" / f"{row['number']:03d}")
        item["recording_start"] = starts.get(row.get("job"))
        if inline:
            item.pop("artifacts")
            item.pop("tools")
            for sheet, raw in zip(item["comparisons"], row.get("comparisons", ()), strict=True):
                file = media(root, [str(row["number"]), *sheet.pop("file").split("/")])
                if file and file.is_file() and digest(file) == raw.get("sha256"):
                    data = base64.b64encode(file.read_bytes()).decode()
                    sheet["image"] = "data:image/jpeg;base64," + data
        result["rounds"].append(item)
    return result


def export_report(roots, path, *, extra_ledgers=()):
    """Embed only hash-verified frame sheets. The offline viewer makes no requests."""
    data = [
        {**summary(root), **detail(root, extra_ledgers=extra_ledgers, inline=True)}
        for root in roots
    ]
    report = {"at": time.strftime("%Y-%m-%d %H:%M %z"), "runs": data}
    snapshot = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    snapshot = re.sub(r'/home/[^\\\s"]+', "[local]", snapshot).replace("<", r"\u003c")
    html = (WEB / "index.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="/style.css">',
        "<style>" + (WEB / "style.css").read_text() + "</style>",
    )
    html = re.sub(
        r'<script src="/(\w+\.js)"></script>',
        lambda m: "<script>" + (WEB / m[1]).read_text() + "</script>",
        html,
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(
            html.replace("<script>", "<script>window.snapshot=" + snapshot + "</script><script>", 1)
        )
