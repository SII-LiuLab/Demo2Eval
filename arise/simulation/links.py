"""Resolve native links from SDK metadata; articulation roots can themselves be joints."""

from __future__ import annotations

import os
from pathlib import Path

execution = {"calls": 0, "archive_sha": None, "code_sha": None}


def resolve(evidence: dict) -> list[dict[str, str]]:
    result = []
    for robot in evidence["robots"]:
        names, paths = robot["bodies"], robot["body_paths"]
        if not names or len(set(names)) != len(names) or len(paths) != len(names):
            raise ValueError("SDK body identities and paths disagree")
        if any(not p.startswith("/") or not p for p in paths):
            raise ValueError("SDK reported an invalid link path")
        result.append(dict(zip(names, paths, strict=True)))
    return result


def body_paths(key) -> dict[str, str]:
    evidence = {
        "robots": [
            {
                "root": key.root_physx_view.prim_paths[0],
                "bodies": key.body_names,
                "body_paths": key.root_physx_view.link_paths[0],
            }
        ]
    }
    archive = os.environ.get("ARISE_LINK_CAPSULE")
    if archive:
        from arise.runtime.artifacts import load_callable

        function, source_sha = load_callable(
            Path(archive), os.environ["ARISE_LINK_ENTRYPOINT"], os.environ["ARISE_LINK_SHA"]
        )
        execution.update(
            calls=execution["calls"] + 1,
            archive_sha=os.environ["ARISE_LINK_SHA"],
            code_sha=source_sha,
        )
    else:
        function = resolve
    result = function(evidence)[0]
    if set(result) != set(key.body_names):
        raise ValueError("link capability changed robot topology")
    return result
