"""Local-only metric scene inspection; the preview never claims to execute physics."""

from __future__ import annotations

import json
import mimetypes
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, data: Path, vendor: Path, **kwargs):
        self.data = data.resolve()
        self.vendor = vendor.resolve()
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if self.path == "/api/scenes":
            items = [
                {
                    "name": p.parent.name,
                    "url": f"/scene/{p.parent.name}/"
                    + ("scene-lod.glb" if (p.parent / "scene-lod.glb").is_file() else "scene.glb"),
                }
                for p in sorted(self.data.glob("*/scene.glb"))
            ]
            raw = json.dumps(items).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)
            return
        path = self.path.split("?", 1)[0]
        if path.startswith("/scene/"):
            root = self.data
            relative = path.removeprefix("/scene/")
        elif path.startswith("/vendor/"):
            root = self.vendor
            relative = path.removeprefix("/vendor/")
        else:
            root = Path(__file__).parent / "ui"
            relative = path.lstrip("/") or "index.html"
        target = (root / relative).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        )
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(target.read_bytes())

    def log_message(self, *args):
        pass


def serve(data: Path, vendor: Path, port: int = 8767):
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, data=data, vendor=vendor))
    print(f"ARISE preview http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
