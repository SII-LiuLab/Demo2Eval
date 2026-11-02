from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path


def digest(path: Path) -> str:
    """Reuse unchanged local files; ctime detects same-size writes with restored mtime.

    This is a trusted-host optimization, not protection against a hostile filesystem.
    No cache or extra hash manifest is persisted.
    """
    path = path.resolve()
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _digest(path, identity)


@lru_cache(maxsize=4096)
def _digest(path: Path, identity: tuple[int, ...]) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    after = path.stat()
    if identity != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("file changed while computing its identity")
    return h.hexdigest()


def benchmark_version(scoring: str, catalog: Path) -> str:
    """Correcting an input inventory starts a new experiment, preserving old score semantics."""
    return hashlib.sha256(json.dumps([scoring, digest(catalog)]).encode()).hexdigest()
