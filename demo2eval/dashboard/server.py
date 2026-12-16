"""Serve run summaries, selected evidence and seekable local video."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.process import process_identity

from . import _runs
from .runs import WEB, detail, media, summary


def _json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def _server(directory: Path, port: int, instance: str):
    static = {
        "/": "index.html",
        **{"/" + p.name: p.name for p in WEB.iterdir() if p.suffix in (".js", ".css")},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = unquote(urlsplit(self.path).path)
            if url in static:
                return self.send_file(WEB / static[url])
            if url == "/api/instance":
                return self.send_bytes(instance.encode(), "text/plain")
            if url == "/api/watch":
                data = [summary(root) if root else None for root in _runs(directory)]
                payload = _json(data)
                etag = '"' + hashlib.sha256(payload).hexdigest() + '"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    self.end_headers()
                else:
                    self.send_response_headers(200, len(payload), "application/json")
                    self.send_header("ETag", etag)
                    self.end_headers()
                    self.wfile.write(payload)
                return
            try:
                if match := re.fullmatch(r"/(api/run|media)/(\d+)(/.*)?", url):
                    kind, index, tail = match.groups()
                    root = _runs(directory)[int(index)]
                    if root and kind == "api/run" and not tail:
                        return self.send_bytes(_json(detail(root)), "application/json")
                    if root and kind == "media" and tail:
                        file = media(root, tail[1:].split("/"))
                        if file and file.is_file():
                            return self.send_file(file)
            except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError):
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
            partial = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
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
            if not size:
                return
            try:
                with path.open("rb") as stream:
                    self.connection.sendfile(stream, offset=start, count=stop - start)
            except (BrokenPipeError, ConnectionResetError):
                pass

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    _serve(args.directory, args.port)
