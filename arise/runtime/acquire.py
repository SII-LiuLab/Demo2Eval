"""Bounded public artifact acquisition with pinned bytes and resumable HTTP ranges."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import threading
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024**2):
            value.update(chunk)
    return value.hexdigest()


def download(
    url: str,
    destination: Path,
    *,
    size: int,
    sha256: str,
    budget_bytes: int,
    workers: int = 6,
    chunk_bytes: int = 32 * 1024**2,
    adopt_prefix: bool = False,
) -> dict:
    """Resume only completed ranges bound to the same URL, size and SHA256.

    An existing partial sequential transfer may be explicitly adopted as a prefix. Its
    bytes are still untrusted until the final whole-file checksum passes. Progress is
    persisted only after each range is flushed; a retry can safely rewrite an unfinished
    range. The destination becomes visible atomically after full verification.
    """
    if (
        urlparse(url).scheme != "https"
        or not urlparse(url).hostname
        or not re.fullmatch(r"[a-f0-9]{64}", sha256)
        or isinstance(size, bool)
        or not isinstance(size, int)
        or not 0 < size <= budget_bytes
        or not 1 <= workers <= 16
        or chunk_bytes < 1
    ):
        raise ValueError(
            "download requires HTTPS, pinned positive size/hash and an adequate budget"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != size or file_sha256(destination) != sha256:
            raise ValueError("destination exists with different bytes; use a new versioned path")
        return {"path": str(destination), "bytes": size, "sha256": sha256, "reused": True}
    part = destination.with_suffix(destination.suffix + ".part")
    state_path = destination.with_suffix(destination.suffix + ".ranges.json")
    identity = {"url": url, "bytes": size, "sha256": sha256, "chunk_bytes": chunk_bytes}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("identity") != identity:
            raise ValueError("partial transfer does not match its pinned resource")
    else:
        prefix = part.stat().st_size if part.exists() else 0
        if prefix and (not adopt_prefix or prefix >= size):
            raise ValueError("unregistered partial transfer requires explicit prefix adoption")
        state = {"identity": identity, "prefix_bytes": prefix, "completed": []}
        # Persist the original length before preallocation; either side of a crash can resume.
        state_path.write_text(json.dumps(state))
    prefix = state["prefix_bytes"]
    if not isinstance(prefix, int) or not 0 <= prefix < size:
        raise ValueError("invalid partial transfer prefix")
    length = part.stat().st_size if part.exists() else 0
    if length < prefix or length > size or (state["completed"] and length != size):
        raise ValueError("partial file size contradicts its persisted progress")
    with part.open("ab") as stream:
        stream.truncate(size)
    ranges = [(start, min(start + chunk_bytes, size)) for start in range(prefix, size, chunk_bytes)]
    done = set(state["completed"])
    if any(not isinstance(i, int) or i < 0 or i >= len(ranges) for i in done):
        raise ValueError("partial transfer range identity is invalid")
    lock = threading.Lock()
    fd = os.open(part, os.O_RDWR)
    try:

        def transfer(index):
            start, end = ranges[index]
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            last = None
            for _attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if (
                            urlparse(response.geturl()).scheme != "https"
                            or response.status != 206
                            or response.headers.get("Content-Range")
                            != f"bytes {start}-{end - 1}/{size}"
                        ):
                            raise ValueError("server did not honor the pinned HTTPS byte range")
                        offset = start
                        while data := response.read(min(4 * 1024**2, end - offset + 1)):
                            if offset + len(data) > end:
                                raise ValueError("server exceeded its declared range")
                            view = memoryview(data)
                            while view:
                                written = os.pwrite(fd, view, offset)
                                if written <= 0:
                                    raise OSError("partial-file write made no progress")
                                offset += written
                                view = view[written:]
                        if offset != end:
                            raise ValueError("incomplete HTTP range")
                    os.fsync(fd)
                    with lock:
                        done.add(index)
                        state["completed"] = sorted(done)
                        temporary = state_path.with_suffix(".new")
                        temporary.write_text(json.dumps(state))
                        temporary.replace(state_path)
                    return
                except (OSError, ValueError) as error:
                    last = error
            raise RuntimeError(f"range {start}:{end} failed: {last}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(transfer, [i for i in range(len(ranges)) if i not in done]))
    finally:
        os.close(fd)
    if file_sha256(part) != sha256:
        raise ValueError("whole-file SHA256 mismatch; partial data retained for diagnosis")
    part.replace(destination)
    state_path.unlink()
    return {"path": str(destination), "bytes": size, "sha256": sha256, "reused": False}
