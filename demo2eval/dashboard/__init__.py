"""Register local runs and manage a single loopback viewer per port."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from demo2eval.runtime.layout import atomic_json, project_root
from demo2eval.runtime.process import isolated_environment, resolve_process

from .runs import export_report

__all__ = ["DEFAULT_PORT", "export_report", "open_dashboard"]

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
            [sys.executable, "-m", "demo2eval.dashboard.server", str(directory), str(port)],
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
