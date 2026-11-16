"""A read-only ledger projection for people; it never schedules research work."""

from __future__ import annotations

import json
import mimetypes
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import yaml


def review_measurement(value):
    if not value.get("report"):
        return None
    path = Path(value["report"]).parent / "packet.json"
    if not path.is_file() or path.stat().st_size > 32768:
        return None
    packet = json.loads(path.read_text())
    if packet.get("split") != "fit":
        return None
    return (packet.get("replay_objective", {}).get("latest_full_replay") or {}).get("run") or (
        packet.get("feedback", {}).get("run")
    )


class ReportServer:
    def __init__(
        self,
        root: Path,
        port: int,
        *,
        host_process_view=False,
        related_reports=(),
        report_directory=None,
    ):
        self.root, self.port = root.resolve(), port
        self.native_cache = {}
        self.lock = threading.Lock()
        self.latest = {}
        self.server = None
        self.stop = threading.Event()
        self.host_process_view = host_process_view
        self.related_reports = related_reports
        self.report_directory = Path(report_directory) if report_directory else self.root / "report"

    def media(self, path):
        p = Path(path).resolve()
        if (
            p.is_relative_to(self.root)
            and p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4"}
        ):
            return "/media?path=" + quote(str(p.relative_to(self.root)))
        return None

    def snapshot(self):
        root = self.root
        state = (
            json.loads((root / "state.json").read_text()) if (root / "state.json").is_file() else {}
        )
        campaign = (
            json.loads((root / "campaign.json").read_text())
            if (root / "campaign.json").exists()
            else {}
        )
        splits = (
            json.loads((root / "splits.json").read_text())
            if (root / "splits.json").is_file()
            else {}
        )
        from arise.runtime.process import resolve_process

        owner_pid = (
            resolve_process(state["owner"], host_process_view=self.host_process_view)
            if state.get("owner")
            else -1
        )
        owner_alive = None if owner_pid == -1 else owner_pid is not None
        result = {
            "host": {
                "owner_alive": owner_alive,
                "declared_state": state.get("state"),
                "pause_present": (root / "PAUSE").exists(),
            },
            "schema_version": 2,
            "engineering_only": bool(campaign.get("engineering_tasks"))
            or campaign.get("case_adapter") == "source-cases",
            "campaign_scope": campaign.get("scope"),
            "experiment": root.name,
            "state": state,
            "report_updated": time.time(),
            "report": campaign.get("report"),
            "control": str(root / "control.sh") if (root / "control.sh").is_file() else None,
            "related_reports": self.related_reports,
            "scenes": [
                {
                    "task": task,
                    "state": state.get("tasks", {}).get(task, {}),
                    "points": [],
                    "session": None,
                    "appraisal": None,
                    "images": [],
                    "videos": [],
                    "method": "未绑定方法",
                    "round": 0,
                }
                for task in splits
            ],
            "reviews": [],
            "methods": [],
            "jobs": [],
            "method_sessions": [],
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "unsettled_calls": 0,
                "cli_calls": 0,
                "sessions": 0,
            },
            "research_health": {
                "review_requested": 0,
                "review_completed": 0,
                "review_timed_out": 0,
                "replays_with_outcome": 0,
                "task_successes": 0,
                "full_replays": 0,
            },
            "attention": None,
        }
        if (root / "attention.json").exists():
            result["attention"] = json.loads((root / "attention.json").read_text())
            message = str(result["attention"]).lower()
            result["attention_is_historical_pause"] = (
                result["host"]["pause_present"] or state.get("state") == "paused"
            ) and any(word in message for word in ("signal 15", "cancelled", "pause"))
        ledger = root / "ledger.sqlite"
        if not ledger.exists():
            return result
        db = sqlite3.connect("file:" + str(ledger) + "?mode=ro", uri=True, timeout=2)
        db.row_factory = sqlite3.Row
        events = [
            dict(x)
            for x in db.execute(
                "SELECT * FROM events WHERE kind IN "
                "('agent_turn','research_checkpoint','recursion','research_result','study_step',"
                "'review_requested','review_result','scene_action_received','method_published',"
                "'method_used','method_guidance_used','method_reuse_feedback','scene_identity',"
                "'capability_admitted','capability_inherited','method_constructed',"
                "'capability_reuse_feedback','image_review_delivered','scene_action_response',"
                "'replay_recovery','baseline_assessment','scene_final_evaluation','capture_scored',"
                "'scientific_recovery_started','review_decision','review_action_outcome') "
                "ORDER BY id"
            )
        ]
        for x in events:
            x["detail"] = json.loads(x["detail"])
        if not state:
            from arise.rsi.report_data import engineering_state

            state = engineering_state(events, (root / "PAUSE").exists())
            result["state"] = state
            pid = (
                resolve_process(state["owner"], host_process_view=self.host_process_view)
                if state.get("owner")
                else -1
            )
            result["host"].update(
                owner_alive=None if pid == -1 else pid is not None, declared_state=state["state"]
            )
        if not splits:
            splits = {
                e["detail"]["task"]: {"final_tests": []}
                for e in events
                if e["kind"] == "scene_identity" and e["detail"].get("task")
            }
        calls = [x for x in events if x["kind"] == "agent_turn"]
        result["method_sessions"] = [
            {
                "entity": x["entity"],
                **{
                    k: x["detail"].get(k)
                    for k in ("state", "session", "model", "effort", "elapsed_s")
                },
            }
            for x in calls
            if "-method-" in x["entity"] or "-develop-" in x["entity"]
        ]
        for row in calls:
            d = row["detail"]
            exact = d.get("usage")
            u = exact or d.get("usage_lower_bound") or {}
            for k in ("input_tokens", "output_tokens"):
                result["usage"][k] += u.get(k, 0)
            result["usage"]["unsettled_calls"] += exact is None
        result["usage"]["cli_calls"] = len(calls)
        result["usage"]["sessions"] = len(
            {x["detail"].get("session") for x in calls if x["detail"].get("session")}
        )
        from arise.rsi.evidence import physical_constraints, replay_status

        for row in db.execute(
            "SELECT id,definition,result FROM runs WHERE capability='isaac' AND state='completed'"
        ):
            if row["id"] in self.native_cache:
                continue
            value = None
            if "replay" not in json.loads(row["definition"]).get("argv", []):
                self.native_cache[row["id"]] = None
                continue
            for path in json.loads(row["result"]).get("outputs", {}):
                if path.endswith(".yaml") and Path(path).exists():
                    native = (
                        yaml.load(
                            Path(path).read_text(),
                            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
                        )
                        or {}
                    )
                    if "task_outcome" in native:
                        value = {
                            "success": physical_constraints(native).get("task_success"),
                            "full": physical_constraints(native).get("full_replay"),
                            "report_path": path,
                            "status": replay_status(native),
                            "facts": {
                                k: native.get(k)
                                for k in (
                                    "task_outcome",
                                    "execution_audit",
                                    "duration_s",
                                    "source_duration_s",
                                    "diagnostic_until_s",
                                    "target_sources",
                                    "capture_mode",
                                    "execution_profile",
                                    "pose_injections_after_reset",
                                    "legal_control",
                                    "scene_sha256",
                                    "source_fingerprint",
                                )
                            },
                        }
                        break
            self.native_cache[row["id"]] = value
        owners = {
            e["entity"]
            for e in events
            if e["kind"] == "scene_identity" and e["detail"].get("phase") != "source"
        }
        owners = owners or {e["entity"] for e in events if "-review-" not in e["entity"]}
        main, retained, diagnostic = [], [], []
        for value in self.native_cache.values():
            if value is None:
                continue
            path = Path(value["report_path"])
            parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
            if parts and parts[0] == "regressions":
                retained.append(value)
            elif len(parts) >= 2 and parts[0] in {"agents", "assessments"} and parts[1] in owners:
                main.append(value)
            else:
                diagnostic.append(value)
        result["research_health"]["retained_regressions"] = {
            "runs": len(retained),
            "task_successes": sum(v["success"] is True for v in retained),
        }
        result["research_health"]["other_native_diagnostics"] = len(diagnostic)
        result["research_health"]["replays_with_outcome"] = sum(
            type(v["success"]) is bool for v in main
        )
        result["research_health"]["task_successes"] = sum(
            v["success"] is True and v["full"] is True for v in main
        )
        result["research_health"]["full_replays"] = sum(v["full"] is True for v in main)
        for row in events:
            if row["kind"] == "review_requested":
                result["research_health"]["review_requested"] += 1
            if row["kind"] == "review_result":
                d = row["detail"]
                result["research_health"]["review_completed"] += d.get("state") == "completed"
                result["research_health"]["review_timed_out"] += d.get("error") == "timed_out"
                if d.get("state") in {"completed", "failed", "unavailable"}:
                    result["reviews"].append(
                        {
                            "entity": row["entity"],
                            "created": row["created"],
                            "review": d.get("review", {}),
                            "state": d.get("state"),
                            "error": d.get("error"),
                            "review_id": d.get("review_id"),
                            "measurement_run": review_measurement(d),
                            "decisions": [
                                e["detail"]
                                for e in events
                                if e["kind"] == "review_decision"
                                and e["detail"].get("review_id") == d.get("review_id")
                            ],
                            "observations": [
                                e["detail"]
                                for e in events
                                if e["kind"] == "review_action_outcome"
                                and e["detail"].get("review_id") == d.get("review_id")
                            ],
                        }
                    )
        methods = [
            dict(x)
            for x in db.execute(
                "SELECT rowid AS release_index,name,candidate,created,kind "
                "FROM method_releases ORDER BY rowid"
            )
        ]
        capability_versions = {
            x["detail"]["method"]["version"]
            for x in events
            if x["kind"] in {"capability_admitted", "capability_inherited"}
        }
        for row in methods:
            row["role"] = "capability" if row["candidate"] in capability_versions else "method"
        for row in methods:
            row["program_executions"] = sum(
                x["kind"] == "method_used"
                and x["detail"].get("version") == row["candidate"]
                and x["detail"].get("state") == "completed"
                for x in events
            )
            row["guidance_observations"] = sum(
                x["kind"] == "method_guidance_used"
                and x["detail"].get("version") == row["candidate"]
                for x in events
            )
            row["downstream_observations"] = sum(
                x["kind"] in {"method_reuse_feedback", "capability_reuse_feedback"}
                and x["detail"].get("version") == row["candidate"]
                for x in events
            )
            row["measured_benefits"] = sum(
                x["kind"] in {"method_reuse_feedback", "capability_reuse_feedback"}
                and x["detail"].get("version") == row["candidate"]
                and x["detail"].get("causal_benefit") is True
                for x in events
            )
            row["completed_uses"] = sum(
                x["kind"] in {"method_used", "method_guidance_used"}
                and x["detail"].get("version") == row["candidate"]
                and x["detail"].get("state") == "completed"
                for x in events
            )
            row["subsequent_uses"] = sum(
                x["kind"] in {"method_used", "method_guidance_used"}
                and x["detail"].get("version") == row["candidate"]
                and x["detail"].get("state") == "completed"
                and x["created"] >= row["created"]
                for x in events
            )
            result["methods"].append(
                {
                    **row,
                    "label": "M0"
                    if row["kind"] == "baseline"
                    else ("T" if row["role"] == "capability" else "M")
                    + str(
                        1
                        + sum(
                            m["kind"] != "baseline"
                            and m["role"] == row["role"]
                            and m["release_index"] < row["release_index"]
                            for m in methods
                        )
                    ),
                }
            )
        result["scenes"] = []
        for task in splits:
            own = [
                x
                for x in events
                if (
                    x["entity"].endswith("-" + task)
                    or x["entity"]
                    in {
                        e["entity"]
                        for e in events
                        if e["kind"] == "scene_identity" and e["detail"].get("task") == task
                    }
                )
                and "-review-" not in x["entity"]
            ]
            scene = {
                "task": task,
                "state": state.get("tasks", {}).get(task, {}),
                "points": [],
                "session": None,
                "appraisal": None,
                "images": [],
                "videos": [],
                "method": "未绑定方法",
                "round": 0,
            }
            from arise.rsi.report_data import measurement_points

            scene["points"] = measurement_points(
                own, result["methods"], self.media, native_results=self.native_cache
            )
            from arise.rsi.report_identity import run_views

            scene["runs"], scene["active_run"] = run_views(
                task, own, scene["points"], result["methods"], self.media
            )
            for run in scene["runs"]:
                for point in run["points"]:
                    point["identity"] = run["identity"]
            from arise.rsi.report_data import assign_scene_versions

            assign_scene_versions(scene["points"])
            for run in scene["runs"]:
                run["scene_index"] = max(
                    (p.get("scene_index") or 0 for p in run["points"]), default=0
                )
            current = next((r for r in scene["runs"] if r["entity"] == scene["active_run"]), None)
            if current:
                scene["scene_index"] = current["scene_index"]
                for key in (
                    "session",
                    "appraisal",
                    "method",
                    "round",
                    "images",
                    "videos",
                    "last_assessment_at",
                ):
                    scene[key] = current.get(key)
            result["scenes"].append(scene)
        for row in db.execute(
            "SELECT * FROM runs WHERE state IN ('queued','running') ORDER BY started"
        ):
            d = dict(row)
            spec = json.loads(d["definition"])
            progress = None
            if spec.get("progress_file") and Path(spec["progress_file"]).exists():
                progress = json.loads(Path(spec["progress_file"]).read_text())
            result["jobs"].append(
                {
                    "id": d["id"],
                    "capability": d["capability"],
                    "state": d["state"],
                    "started": d["started"],
                    "progress": progress,
                    "entity": next(
                        (
                            Path(p).relative_to(root).parts[1]
                            for p in spec.get("outputs", [])
                            if Path(p).is_relative_to(root)
                            and len(Path(p).relative_to(root).parts) > 2
                            and Path(p).relative_to(root).parts[0] in {"agents", "assessments"}
                        ),
                        None,
                    ),
                    "timeout_s": spec.get("timeout_s"),
                    "context": {
                        "phase": "test"
                        if Path(spec.get("environment", {}).get("ARISE_RAW_ROOT", "")).name
                        in {n for split in splits.values() for n in split["final_tests"]}
                        else spec.get("parameters", {}).get("phase"),
                    },
                }
            )
        from arise.rsi.report_health import loop_health

        process_cache = {}

        def alive(identity):
            if not identity:
                return None
            key = json.dumps(identity, sort_keys=True)
            if key not in process_cache:
                pid = resolve_process(identity, host_process_view=self.host_process_view)
                process_cache[key] = None if pid == -1 else pid is not None
            return process_cache[key]

        for scene in result["scenes"]:
            for run in scene["runs"]:
                reviews = [e for e in calls if e["entity"].startswith(run["entity"] + "-review-")]
                review = reviews[-1]["detail"] if reviews else {}
                review_alive = alive(review.get("worker"))
                run["health"] = loop_health(
                    [e for e in events if e["entity"] == run["entity"]],
                    run["points"],
                    result["host"],
                    [j for j in result["jobs"] if j["entity"] == run["entity"]],
                    result["report_updated"],
                    active_review={"started": review.get("started_unix_s"), "alive": review_alive},
                )
                run["health"]["activity_evidence"] = {
                    "scene_worker_alive": alive((run.get("session") or {}).get("worker")),
                    "review_worker_alive": review_alive,
                    "review_state": review.get("state"),
                    "review_items": review.get("item_counts", {}),
                    "review_session": review.get("session"),
                    "review_message": (review.get("messages") or [None])[-1],
                    "review_started_at": review.get("started_unix_s"),
                }
            active = next((r for r in scene["runs"] if r["entity"] == scene["active_run"]), None)
            scene["health"] = (
                active["health"]
                if active
                else loop_health([], [], result["host"], [], result["report_updated"])
            )
        db.close()
        return result

    def refresh(self):
        with self.lock:
            self.latest = self.snapshot()
            path = self.report_directory / "status.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".new.json")
            temporary.write_text(json.dumps(self.latest, ensure_ascii=False))
            temporary.replace(path)
        return self.latest

    def start(self):
        web = Path(__file__).with_name("web")
        self.refresh()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path in ("/api/status", "/status.json"):
                    with owner.lock:
                        body = json.dumps(owner.latest, ensure_ascii=False).encode()
                    mime = "application/json"
                elif parsed.path == "/media":
                    relative = parse_qs(parsed.query).get("path", [""])[0]
                    p = (owner.root / relative).resolve()
                    if not owner.media(p):
                        self.send_error(404)
                        return
                    body = p.read_bytes()
                    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                else:
                    name = "index.html" if parsed.path == "/" else parsed.path.lstrip("/")
                    p = (web / name).resolve()
                    if not p.is_relative_to(web.resolve()) or not p.is_file():
                        self.send_error(404)
                        return
                    body = p.read_bytes()
                    mime = mimetypes.guess_type(p.name)[0] or "text/plain"
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    mime + "; charset=utf-8"
                    if mime.startswith(("text/", "application/json"))
                    else mime,
                )
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

        def updates():
            while not self.stop.wait(5):
                try:
                    self.refresh()
                except (OSError, ValueError, sqlite3.Error) as error:
                    with self.lock:
                        self.latest["report_error"] = {
                            "at": time.time(),
                            "reason": str(error)[:500],
                        }

        threading.Thread(target=updates, daemon=True).start()

    def close(self):
        self.stop.set()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
