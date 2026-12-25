import json
import os
import time
from pathlib import Path

_path: str | None = None
_step = 0
_written = 0.0


def advance(phase, *, force=False):
    global _path, _step, _written
    target = os.environ.get("DEMO2EVAL_NATIVE_PROGRESS")
    if not target:
        return
    if target != _path:
        _path = target
        _step = 0
        _written = 0.0
    _step += 1
    now = time.monotonic()
    if not force and now - _written < 0.5:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".new.json")
    temporary.write_text(json.dumps({"step": _step, "phase": phase}))
    temporary.replace(path)
    _written = now
