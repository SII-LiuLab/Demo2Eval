"""Owned Linux process groups shared by tool jobs and optional coding sessions."""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


class PauseRequested(KeyboardInterrupt):
    """A deliberate pause propagates past scientific and transport retries."""


def isolated_environment(source: dict[str, str]) -> dict[str, str]:
    """Keep host policy/network settings; drop a desktop task's identity and API keys."""
    context = {
        "CODEX_APP_TOOLS_PIPE_PATH",
        "CODEX_THREAD_ID",
        "CODEX_SESSION_ID",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_TASK_WORKSPACE_VERIFYING_IDENTITY",
    }
    return {k: v for k, v in source.items() if k not in context and not k.endswith("_API_KEY")}


def spawn_process(argv, **options) -> subprocess.Popen:
    """A supervisor owns the process group even if the calling controller is killed."""
    code = r"""
import ctypes, os, signal, subprocess, sys
def stop(_number, _frame):
    os.killpg(os.getpgrp(), signal.SIGKILL)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGHUP, stop)
libc = ctypes.CDLL(None)
assert libc.prctl(1, signal.SIGTERM, 0, 0, 0) == 0, 'cannot bind worker lifetime'
assert os.getppid() == int(sys.argv[1]), 'job controller disappeared'
child = subprocess.Popen(sys.argv[2:])
result = child.wait()
# No background child may outlive a completed managed job.
for entry in os.scandir('/proc'):
    if entry.name.isdigit() and int(entry.name) != os.getpid():
        try:
            pid = int(entry.name)
            if os.getpgid(pid) == os.getpgrp():
                os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
sys.exit(result if result >= 0 else 128 - result)
"""
    if "start_new_session" in options:
        raise ValueError("managed tools cannot replace their process-group ownership")
    return subprocess.Popen(
        [sys.executable, "-c", code, str(os.getpid()), *map(str, argv)],
        start_new_session=True,
        **options,
    )


def terminate_process(process: subprocess.Popen, *, grace_s: float = 3):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def stop_owned_process(identity: dict | None, *, host_process_view: bool = False) -> bool:
    pid = resolve_process(identity, host_process_view=host_process_view)
    if pid == -1:
        raise RuntimeError("host process view required")
    if pid is None:
        return False
    try:
        if os.getpgid(pid) != pid:
            raise RuntimeError("worker group ownership unresolved")
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.monotonic() + 2
    while resolve_process(identity, host_process_view=host_process_view) not in (None, -1):
        if time.monotonic() >= deadline:
            current = resolve_process(identity, host_process_view=host_process_view)
            if current not in (None, -1):
                os.killpg(current, signal.SIGKILL)
            break
        time.sleep(0.05)
    return True


def process_memory_gib(pid: int) -> float:
    """Account for children, including tools that launch their own workers."""
    pending = [pid]
    total = 0
    while pending:
        current = pending.pop()
        root = Path(f"/proc/{current}")
        try:
            for line in (root / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
            children = root / f"task/{current}/children"
            pending.extend(int(x) for x in children.read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total / 2**30


def process_identity(pid: int) -> dict | None:
    try:
        root = Path(f"/proc/{pid}")
        if root.stat().st_uid != os.getuid():
            return None
        fields = (root / "stat").read_text().rsplit(") ", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {
            "pid": pid,
            "start_ticks": int(fields[19]),
            "namespace": os.readlink(root / "ns/pid"),
            "uid": root.stat().st_uid,
        }
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def resolve_process(identity: dict | None, *, host_process_view: bool = False) -> int | None:
    """Never trust a PID without its start tick, user and PID namespace."""
    if identity is None:
        return None
    current = os.readlink("/proc/self/ns/pid")
    if current == identity["namespace"]:
        return identity["pid"] if process_identity(identity["pid"]) == identity else None
    if not host_process_view:
        return -1
    for root in Path("/proc").iterdir():
        if not root.name.isdigit():
            continue
        actual = process_identity(int(root.name))
        if actual is None or any(
            actual[k] != identity[k] for k in ("namespace", "start_ticks", "uid")
        ):
            continue
        try:
            line = next(
                line
                for line in (root / "status").read_text().splitlines()
                if line.startswith("NSpid:")
            )
        except (FileNotFoundError, StopIteration):
            continue
        if int(line.split()[-1]) == identity["pid"]:
            return int(root.name)
    return None


@contextlib.contextmanager
def control_lock(directory: Path, *, persistent: bool = False):
    path = directory / "control.lock"
    handlers = {}

    def interrupted(number, _frame):
        raise InterruptedError(f"job controller received signal {number}")

    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGTERM, signal.SIGHUP):
                handlers[number] = signal.signal(number, interrupted)
        try:
            yield
        finally:
            for number, handler in handlers.items():
                signal.signal(number, handler)
            if not persistent:
                path.unlink(missing_ok=True)
