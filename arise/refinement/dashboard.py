"""Read-only, loopback dashboard for explicit refinement run directories."""

from __future__ import annotations

import json
import mimetypes
import re
import sqlite3
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB = Path(__file__).with_name("web")


def _ledger(root: Path) -> Path:
    return Path(json.loads((root / "inputs.json").read_text())["ledger"]).resolve()


def _job_status(root: Path, state: dict, pending: dict) -> dict | None:
    parent = f"{state['id']}:{pending['number']}:{pending['attempt']}"
    try:
        with closing(sqlite3.connect(_ledger(root).as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT id,state,result FROM runs WHERE parent=? ORDER BY rowid DESC LIMIT 1",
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
        return {"state": row[1], "job": row[0], "reason": reason}
    except (OSError, ValueError, sqlite3.Error):
        return None


def _read(root: Path) -> dict:
    state = json.loads((root / "run.json").read_text())
    pending = state.get("pending")
    if pending:
        progress = root / pending["directory"] / "progress.json"
        if progress.is_file():
            pending["progress"] = json.loads(progress.read_text())
            pending["progress"]["idle_s"] = max(0, int(time.time() - progress.stat().st_mtime))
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
            if "task" in pending:
                rows.append(pending)
        row = next((r for r in rows if r["number"] == int(tokens[0])), None)
        if row is not None:
            filename = "/".join(tokens[1:])
            if filename == "job-log" and re.fullmatch(r"[0-9a-f]{12}", row.get("job") or ""):
                return _ledger(root).parent / "runs" / row["job"] / "run.log"
            if len(tokens) == 3 and tokens[1] == "tool":
                attempt = next(
                    (a for a in row.get("tool_attempts", []) if a["id"] == tokens[2]), None
                )
                if attempt:
                    receipt = Path(attempt["receipt"]).resolve()
                    tool_root = (root / row["directory"] / "tools").resolve()
                    if receipt.is_relative_to(tool_root) and receipt.name == "receipt.json":
                        return receipt
            names = {
                "scene.yaml",
                *row["artifacts"],
                *(v["file"] for v in row.get("comparisons", [])),
            }
            directory = root / row["directory"]
            path = (directory / filename).resolve()
            if filename in names and path.is_relative_to(directory.resolve()):
                return path
    return None


def serve(runs: list[Path], port: int):
    roots = [p.resolve() for p in runs]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = unquote(urlsplit(self.path).path)
            static = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}
            if url in static:
                self.send_file(WEB / static[url])
                return
            if url == "/api/runs":
                data = []
                for root in roots:
                    try:
                        data.append(_read(root))
                    except FileNotFoundError:
                        data.append({"status": "waiting", "task": root.name})
                self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), "application/json")
                return
            if url.startswith("/media/"):
                _, _, index, *tokens = url.split("/")
                if index.isdigit() and int(index) < len(roots):
                    try:
                        file = _media(roots[int(index)], tokens)
                        if file is not None and file.is_file():
                            self.send_file(file)
                            return
                    except FileNotFoundError:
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

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"ARISE dashboard  http://127.0.0.1:{server.server_port}", flush=True)
    with server:
        server.serve_forever()
