from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arise.domain.protocol import (
    DevelopmentAccess,
    IndependenceError,
)
from arise.runtime.provenance import digest


def audit_episode_access(batch: Path, group: str, access: Path | None):
    if access is None:
        return
    import yaml

    from arise.domain.contracts import read_contract

    rules = read_contract(access, DevelopmentAccess)
    protected = (access.parent / rules.protected_batch).resolve()
    if digest(protected) != rules.protected_batch_sha256:
        raise IndependenceError("development access registry differs from its protected split")
    original = yaml.safe_load(protected.read_text())["groups"]
    current = yaml.safe_load(batch.read_text())["groups"][group]
    tests = {e for split in original.values() for e in split.get("test", [])}
    consumed = {use.episode for use in rules.consumed}
    if consumed & tests or set(current.get("fit", [])) & tests:
        raise IndependenceError("protected final-test episodes cannot become development fitting")
    independent = set(current.get("validation", [])) | set(current.get("test", []))
    if independent & consumed:
        raise IndependenceError(
            "independent split contains development-consumed episodes: "
            + ", ".join(sorted(independent & consumed))
        )
    declared = {e for split in original.values() for e in split.get("fit", [])} | consumed
    if not set(current.get("fit", [])) <= declared:
        raise IndependenceError("new development fitting episodes need an explicit access record")


def episode_fingerprint(bundle) -> str:
    """Content identity independent of episode labels and machine paths."""
    from arise.runtime.provenance import digest

    rows = sorted(
        (
            s.kind,
            s.name,
            digest(s.resource),
            s.dataset_key,
            digest(s.timestamps) if s.timestamps else None,
        )
        for s in bundle.streams
    )
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
