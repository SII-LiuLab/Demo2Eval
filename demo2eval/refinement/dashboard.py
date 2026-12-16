"""Shared read-only workbench for local refinement runs."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import mimetypes
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from demo2eval.runtime.layout import atomic_json, project_root
from demo2eval.runtime.process import isolated_environment, process_identity, resolve_process

WEB = Path(__file__).with_name("web")
DEFAULT_PORT = 8768


def _state_dir(port: int) -> Path:
    root = project_root()
    if (root / "pyproject.toml").is_file():
        return root / "workbench" / ".dashboard" / str(port)
    state = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not state.is_absolute():
        state = Path.home() / ".local" / "state"
    return state / "demo2eval" / "dashboard" / str(port)


def _runs(directory: Path) -> list[Path | None]:
    try:
        entries = json.loads((directory / "runs.json").read_text())
    except FileNotFoundError:
        return []
    if not isinstance(entries, list):
        raise ValueError("invalid dashboard run registry")
    return [Path(path) if path is not None else None for path in entries]


def _document(path: Path) -> dict:
    data = json.loads(path.read_text(), parse_constant=lambda _: None)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _ledger(root: Path) -> Path:
    return Path(json.loads((root / "inputs.json").read_text())["ledger"]).resolve()


def _job_status(root: Path, state: dict, pending: dict) -> dict | None:
    try:
        parent = f"{state['id']}:{pending['number']}:{pending['attempt']}"
        with closing(sqlite3.connect(_ledger(root).as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT id,state,result,started FROM runs WHERE parent=? "
                "ORDER BY rowid DESC LIMIT 1",
                (parent,),
            ).fetchone()
            if not row:
                return None
            wait = db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='resource_wait' "
                "ORDER BY id DESC LIMIT 1",
                (row[0],),
            ).fetchone()
        reason = json.loads(row[2] or "{}").get("error")
        if row[1] == "queued" and wait:
            reason = json.loads(wait[0]).get("reason")
        return {"state": row[1], "job": row[0], "reason": reason, "started": row[3] is not None}
    except (AttributeError, KeyError, OSError, ValueError, sqlite3.Error):
        return None


@lru_cache(maxsize=32)
def _load_state(root, stamp):
    return _document(root / "run.json")


def _read(root: Path) -> dict:
    stamp = (root / "run.json").stat()
    state = dict(_load_state(root, (stamp.st_ino, stamp.st_mtime_ns, stamp.st_size)))
    for field in ("task", "status"):
        if not isinstance(state.get(field), str) or not state[field]:
            raise ValueError(f"run.json requires a nonempty {field}")
    for field in ("cameras", "plan"):
        if not isinstance(state.get(field, {}), dict):
            raise ValueError(f"run.json {field} must be an object")
    rounds = state.get("rounds", [])
    if not isinstance(rounds, list) or any(
        not isinstance(row, dict) or type(row.get("number")) is not int for row in rounds
    ):
        raise ValueError("run.json rounds must contain numbered records")
    pending = state.get("pending")
    if pending is not None:
        if (
            not isinstance(pending, dict)
            or type(pending.get("number")) is not int
            or not isinstance(pending.get("directory"), str)
            or not isinstance(pending.get("stage"), str)
        ):
            raise ValueError("run.json pending round is incomplete")
        state["pending"] = pending = dict(pending)
        progress = root / pending["directory"] / "progress.json"
        try:
            record = _document(progress)
            if not isinstance(record.get("phase"), str) or type(record.get("step")) is not int:
                raise ValueError("progress.json requires phase and step")
            pending["progress"] = {
                **record,
                "idle_s": max(0, int(time.time() - progress.stat().st_mtime)),
            }
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            pending["progress_error"] = str(error)
        if pending["stage"] == "replay":
            pending["job_status"] = _job_status(root, state, pending)
    return state


def _media(root: Path, tokens: list[str]) -> Path | None:
    state = _read(root)
    if tokens == ["source", "start-proof"]:
        manifest = json.loads((root / "inputs.json").read_text())
        initial = manifest["config"].get("source_start")
        if initial and initial in manifest["sha256"]:
            return Path(initial)
    if len(tokens) == 2 and tokens[0] == "source":
        video = state["cameras"].get(tokens[1], {}).get("video")
        if video and Path(video).suffix == ".mp4":
            return Path(video)
    if len(tokens) >= 2 and tokens[0].isdigit():
        rows = list(state["rounds"])
        if pending := state.get("pending"):
            rows.append(pending)
        row = next((r for r in rows if r["number"] == int(tokens[0])), None)
        if row is not None:
            filename = "/".join(tokens[1:])
            if filename == "job-log" and re.fullmatch(r"[0-9a-f]{12}", row.get("job") or ""):
                return _ledger(root).parent / "runs" / row["job"] / "run.log"
            if len(tokens) in (3, 4) and tokens[1] == "tool":
                attempt = next(
                    (a for a in row.get("tool_attempts", []) if a["id"] == tokens[2]), None
                )
                if attempt:
                    receipt = Path(attempt["receipt"]).resolve()
                    tool_root = (root / row["directory"] / "tools").resolve()
                    if receipt.is_relative_to(tool_root) and receipt.name == "receipt.json":
                        if len(tokens) == 3:
                            return receipt
                        evidence = attempt.get("evidence", {})
                        target = {
                            "audit": evidence.get("metric_audit"),
                            "preview": (evidence.get("surface_preview") or {}).get("image"),
                        }.get(tokens[3])
                        if target:
                            path = Path(target).resolve()
                            expected = {".json"} if tokens[3] == "audit" else {".jpg", ".png"}
                            admitted = state.get("admitted_assets", {}).get(str(path))
                            if path.suffix not in expected:
                                return None
                            if path.is_relative_to(tool_root):
                                return path
                            if admitted and path.is_file():
                                from demo2eval.runtime.provenance import digest

                                if digest(path) == admitted:
                                    return path
            names = {
                "scene.yaml",
                *row.get("artifacts", ()),
                *(v["file"] for v in row.get("comparisons", [])),
            }
            if row.get("review", {}).get("provider") == "local":
                names.add("operator-review.json")
            if row.get("operator_proposal"):
                names.add("operator-proposal.json")
            directory = root / row["directory"]
            path = (directory / filename).resolve()
            if filename in names and path.is_relative_to(directory.resolve()):
                return path
    return None


def _fields(source, names):
    return {key: source[key] for key in names.split() if key in source}


def _architect_usage(directory):
    from demo2eval.refinement.responses import _usage

    for path in sorted(directory.glob("scene_architect-*/receipt.json")):
        try:
            provider = _document(path).get("provider")
        except (OSError, ValueError):
            continue
        if isinstance(provider, dict) and (usage := _usage(provider.get("usage"))):
            yield usage


def _public_row(row, directory):
    result = _fields(
        row,
        "number change selection paired_round new_best native_elapsed_s "
        "native_state operator_proposal job task scoring_elapsed_s seed_evidence task_binding",
    )
    result["artifacts"] = list(row.get("artifacts", {}))
    result["comparisons"] = [dict(view) for view in row.get("comparisons", [])]
    for k in ("visual", "physics"):
        result[k] = _fields(row.get(k, {}), "status metrics checks focus views item_checks")
    physics = row.get("physics", {})
    result["physics"].update(
        _fields(physics.get("predicate") or {}, "hanging settling seated placement")
    )
    result["physics"].update(_fields(physics.get("trace_summary") or {}, "precontact_motion"))
    comparisons = row.get("comparison") or {}
    if (prior := comparisons.get("previous")) and prior.get("same_task_binding") is False:
        result["new_task_binding"] = True
    result["review"] = _fields(
        row.get("review", {}),
        "status reason assessment evidence priority plan provider evidence_elapsed_s calls",
    )
    if experiment := row.get("review", {}).get("experiment"):
        result["review"]["experiment"] = _fields(experiment, "change prediction veto")
    result["next_review"] = _fields(row.get("next_review", {}), "status reason priority plan calls")
    result["architect_usage"] = list(_architect_usage(directory))
    result["tools"] = [
        _fields(t, "id status methods operation reason") for t in row.get("tool_attempts", [])
    ]
    result["measurements"] = [
        _fields(measurement, "tool status reason")
        for review in (row.get("review", {}), row.get("next_review", {}))
        for measurement in review.get("new_measurements", ())
    ]
    return result


def _summary(root):
    try:
        stamp = (root / "run.json").stat().st_mtime_ns
        row = _read(root)
        current = row.get("pending") or {}
        job = current.get("job_status") or {}
        return dict(
            task=row["task"],
            status=row["status"],
            run_label=root.parent.name,
            version=f"{stamp}:{job.get('state', '')}:{job.get('started', '')}",
            stage=current.get("stage") or row.get("active_stage"),
            progress=current.get("progress"),
            tool=current.get("tool_active"),
            job=current.get("job_status"),
        )
    except FileNotFoundError:
        return dict(status="waiting", task=root.name)
    except (OSError, ValueError, TypeError, KeyError):
        return dict(status="record_error", task=root.name)


def _detail(root, *, extra_ledgers=()):
    from demo2eval.refinement.verify import recording_starts

    run = _read(root)
    result = _fields(run, "task episode best_round score_best_round best_diagnostic_round")
    result["plan"] = _fields(
        run.get("plan", {}),
        "budget recording_max_starts diagnostic engineering replay_source "
        "gripper_source agent_model methods",
    )
    stop = run.get("stop") or {}
    result.update(stop=stop.get("reason"), stop_detail=stop.get("detail"))
    result["recovery"] = _fields(stop, "owner next_action remaining_replays gpu_remaining_s")
    result["cameras"] = {k: bool(v.get("video")) for k, v in run.get("cameras", {}).items()}
    starts = recording_starts(root, strict=bool(extra_ledgers), extra_ledgers=extra_ledgers)
    result["recording_starts"] = len(starts) if starts else run.get("recording_starts")
    result["rounds"] = [
        dict(
            _public_row(r, root / "rounds" / f"{r['number']:03d}"),
            recording_start=starts.get(r.get("job")),
        )
        for r in run.get("rounds", [])
    ]
    return result


def export_report(roots, path, *, extra_ledgers=()):
    """Self-contained read-only snapshot with attested image pairs, no video dependencies."""
    from demo2eval.runtime.provenance import digest

    data = []
    for root in roots:
        run = {**_summary(root), **_detail(root, extra_ledgers=extra_ledgers)}
        run["job"] = None
        for row in run["rounds"]:
            for view in row["comparisons"]:
                file = _media(root, [str(row["number"]), *view["file"].split("/")])
                if file and file.is_file() and digest(file) == view.get("sha256"):
                    view["image"] = (
                        "data:image/jpeg;base64," + base64.b64encode(file.read_bytes()).decode()
                    )
        data.append(run)
    html = (
        (WEB / "index.html")
        .read_text()
        .replace(
            '<link rel="stylesheet" href="/style.css">',
            "<style>" + (WEB / "style.css").read_text() + "</style>",
        )
    )
    snapshot = json.dumps(
        {"at": time.strftime("%Y-%m-%d %H:%M %z"), "runs": data}, ensure_ascii=False
    )
    snapshot = re.sub(r"/home/[^\\s\\\"]+", "[local]", snapshot).replace("<", r"\\u003c")
    body = (
        "<script>window.snapshot="
        + snapshot
        + "</script><script>"
        + (WEB / "app.js").read_text()
        + "</script>"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(html.replace('<script src="/app.js"></script>', body))


def _server(directory: Path, port: int, instance: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = unquote(urlsplit(self.path).path)
            static = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}
            if url in static:
                self.send_file(WEB / static[url])
                return
            if url == "/api/instance":
                self.send_bytes(instance.encode(), "text/plain")
                return
            if url == "/api/watch":
                data = [_summary(root) if root else None for root in _runs(directory)]
                payload = json.dumps(data, ensure_ascii=False).encode()
                etag = '"' + hashlib.sha256(payload).hexdigest() + '"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("ETag", etag)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                return
            if match := re.fullmatch(r"/api/run/(\d+)", url):
                roots = _runs(directory)
                index = int(match[1])
                if index < len(roots) and roots[index]:
                    try:
                        self.send_bytes(
                            json.dumps(_detail(roots[index])).encode(), "application/json"
                        )
                        return
                    except (OSError, ValueError, TypeError, KeyError):
                        pass
                self.send_error(404)
                return
            if url == "/api/runs":
                data = []
                for root in _runs(directory):
                    if root is None:
                        data.append(None)
                        continue
                    try:
                        row = _read(root)
                    except FileNotFoundError:
                        row = {"status": "waiting", "task": root.name}
                    except (OSError, ValueError) as error:
                        row = {"status": "record_error", "task": root.name, "error": str(error)}
                    data.append({**row, "run_label": f"{root.parent.name}/{root.name}"})
                self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), "application/json")
                return
            if url.startswith("/media/"):
                roots = _runs(directory)
                _, _, index, *tokens = url.split("/")
                if index.isdigit() and int(index) < len(roots) and roots[int(index)] is not None:
                    try:
                        file = _media(roots[int(index)], tokens)
                        if file is not None and file.is_file():
                            self.send_file(file)
                            return
                    except (AttributeError, KeyError, OSError, TypeError, ValueError):
                        pass
            self.send_error(404)

        def send_response_headers(self, status, size, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; base-uri 'none'")

        def send_bytes(self, data, mime):
            self.send_response_headers(200, len(data), mime)
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path):
            mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
            if path.suffix in {".yaml", ".yml", ".log"}:
                mime = "text/plain; charset=utf-8"
            size = path.stat().st_size
            start, stop = 0, size
            partial = self.headers_range()
            if partial:
                a, b = partial.groups()
                if a:
                    start = int(a)
                    stop = min(size, int(b) + 1) if b else size
                elif b:
                    start = max(0, size - int(b))
                if start >= stop:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response_headers(206 if partial else 200, stop - start, mime)
            self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as stream:
                    stream.seek(start)
                    remaining = stop - start
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def headers_range(self):
            return re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def _serve(directory: Path, port: int):
    instance = uuid4().hex
    with _server(directory, port, instance) as server:
        atomic_json(
            directory / "server.json",
            {
                "port": server.server_port,
                "instance": instance,
                "process": process_identity(os.getpid()),
            },
        )
        server.serve_forever()


def _running_server(directory: Path) -> dict | None:
    try:
        state = json.loads((directory / "server.json").read_text())
        with closing(HTTPConnection("127.0.0.1", state["port"], timeout=0.4)) as conn:
            conn.request("GET", "/api/instance")
            response = conn.getresponse()
            if response.status == 200 and response.read(64) == state["instance"].encode():
                return state
    except (OSError, ValueError, KeyError, TypeError, AttributeError, HTTPException):
        pass
    return None


def _start(directory: Path, port: int) -> dict:
    log = directory / "server.log"
    with log.open("a") as stream:
        worker = subprocess.Popen(
            [sys.executable, "-m", __name__, str(directory), str(port)],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
            env=isolated_environment(dict(os.environ)),
        )
    for _ in range(50):
        if worker.poll() is not None:
            raise RuntimeError(f"could not open dashboard port {port}. See {log}")
        if state := _running_server(directory):
            return state
        time.sleep(0.1)
    worker.terminate()
    raise RuntimeError(f"dashboard did not start. See {log}")


def open_dashboard(
    runs: list[Path],
    port: int = DEFAULT_PORT,
    *,
    open_browser: bool = False,
    stop: bool = False,
    remove: bool = False,
):
    directory = _state_dir(port)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = _running_server(directory)
        if stop:
            if state is None:
                print(f"No demo2eval dashboard registered on port {port}")
                return
            pid = resolve_process(state["process"])
            if pid is None or pid <= 0:
                raise RuntimeError("cannot identify the dashboard process from this terminal")
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                if _running_server(directory) is None:
                    print("demo2eval dashboard stopped")
                    return
                time.sleep(0.1)
            raise RuntimeError("dashboard did not stop")

        registered = _runs(directory)
        additions = [path.resolve() for path in runs]
        if remove:
            roots = [None if path in additions else path for path in registered]
        else:
            new = dict.fromkeys(path for path in additions if path not in registered)
            roots = [*registered, *new]
        if roots != registered:
            atomic_json(directory / "runs.json", [str(root) if root else None for root in roots])
        if remove:
            print(f"Removed {roots.count(None) - registered.count(None)} dashboard registrations")
            return
        state = state or _start(directory, port)

    url = f"http://127.0.0.1:{state['port']}/"
    if additions:
        url += f"?run={roots.index(additions[-1])}"
    print(f"demo2eval dashboard  {url}", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    _serve(args.directory, args.port)
