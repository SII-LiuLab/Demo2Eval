"""Atomic counters for actual native milestones and physical ticks, never heartbeats."""

import json
import os
import time
from pathlib import Path

_path = os.environ.get("DEMO2EVAL_NATIVE_PROGRESS")
_step = 0
_written = 0.0


def advance(phase, *, force=False):
    global _step, _written
    if not _path:
        return
    _step += 1
    now = time.monotonic()
    if not force and now - _written < 0.5:
        return
    path = Path(_path)
    temporary = path.with_suffix(".new.json")
    temporary.write_text(json.dumps({"step": _step, "phase": phase}))
    temporary.replace(path)
    _written = now
