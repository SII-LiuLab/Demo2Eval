"""Archive a manual M0 foundation before scene preparation; never claim a measured gain."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from arise.rsi.methods.config import MethodPin
from arise.rsi.methods.experience import identity
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def admit_foundation(root: Path, package) -> MethodPin:
    versions = {}
    for relative in package.files:
        path = relative.resolve()
        if not path.is_relative_to(package.root.resolve()) or not path.is_file():
            raise ValueError("M0 files must belong to their declared package")
        name = str(path.relative_to(package.root.resolve()))
        versions[name] = digest(path)
        if path.suffix == ".py":
            compile(path.read_text(), str(path), "exec")
    module, _, symbol = package.entrypoint.partition(":")
    if module not in versions or not symbol.isidentifier():
        raise ValueError("M0 entrypoint must be archived")
    definition = package.model_dump(mode="json")
    definition.update(
        versions=versions,
        change=package.entrypoint,
        method_suite="manual-foundation-1",
        benchmark="manual-foundation-1",
        method_parent=None,
        execution_limits={"timeout_s": 180, "memory_gib": 8},
    )
    if not definition.get("experience"):
        definition.pop("experience", None)
    if package.plan_entrypoint is None:
        definition.pop("plan_entrypoint", None)
    candidate = identity(definition)[:24]
    archive = root / "capabilities" / f"{candidate}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with Store(root / "ledger.sqlite") as store:
        if not store.db.execute("SELECT id FROM candidates WHERE id=?", (candidate,)).fetchone():
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
                for name in versions:
                    zipped.write(package.root / name, name)
            definition.update(archive=str(archive.resolve()), archive_sha=digest(archive))
            store.candidate(candidate, None, "capability", "manual-foundation-1", definition)
        if not store.db.execute(
            "SELECT candidate FROM method_releases WHERE candidate=?", (candidate,)
        ).fetchone():
            import time

            evidence = {
                "scope": "Manual code/configuration M0; syntax checked only. "
                "Callability, native quality and improvement are separate observations.",
                "versions": versions,
            }
            store.db.execute(
                "INSERT INTO method_releases(name,candidate,created,suite,evidence,kind) "
                "VALUES(?,?,?,?,?,?)",
                (
                    package.name,
                    candidate,
                    time.time(),
                    "manual-foundation-1",
                    json.dumps(evidence),
                    "baseline",
                ),
            )
            store.db.commit()
            store.event(candidate, "method_baseline_admitted", evidence)
    return MethodPin(name=package.name, version=candidate)
