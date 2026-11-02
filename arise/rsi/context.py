"""Bounded, read-only retrieval for a fresh coding-agent session."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import yaml

from arise.rsi.experiments import implementation_version
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def agent_snapshot(ledger: Path, destination: Path, experiment: str):
    """Expose owned tool runs and session metadata, excluding host evaluation truth.

    This is an observation contract, not an OS sandbox against malicious file access.
    The original ledger, assessor checkpoints and validation/test reports stay host-owned.
    """
    source = sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    try:
        source.execute("BEGIN")
        events = source.execute(
            "SELECT * FROM events WHERE entity=? AND kind IN ('agent_turn','research_job') "
            "ORDER BY id",
            (experiment,),
        ).fetchall()
        jobs = [json.loads(row["detail"])["run"] for row in events if row["kind"] == "research_job"]
        with Store(destination) as target:
            for identity in jobs:
                row = source.execute("SELECT * FROM runs WHERE id=?", (identity,)).fetchone()
                if row is not None:
                    target.db.execute(
                        "INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)", tuple(row)
                    )
            for row in events:
                detail = json.loads(row["detail"])
                if row["kind"] == "agent_turn":
                    detail = {
                        key: detail[key]
                        for key in (
                            "session",
                            "state",
                            "model",
                            "elapsed_s",
                            "usage",
                            "usage_total",
                        )
                        if key in detail
                    }
                target.event(experiment, row["kind"], detail)
            target.db.commit()
        with sqlite3.connect(destination) as target:
            target.execute("PRAGMA journal_mode=DELETE")
    finally:
        source.close()


def context(workbench: Path, project: Path, limit: int = 6, *, ledger: Path | None = None) -> dict:
    if not 1 <= limit <= 24:
        raise ValueError("context limit must lie in [1, 24]")
    workbench, project = workbench.resolve(), project.resolve()
    result = {
        "project": str(project),
        "workbench": str(workbench),
        "frozen": {
            name: digest(project / name)
            for name in (
                "cases/index.yaml",
                "configs/protocols/scoring.yaml",
                "configs/protocols/selection.yaml",
                "configs/protocols/reward.yaml",
                "configs/rsi.yaml",
            )
            if (project / name).is_file()
        },
        "candidates": [],
        "jobs": [],
        "verification": [],
        "checkpoints": [],
        "releases": [],
        "protocols": {},
    }
    for path in sorted((project / "cases").glob("*/protocols/*.yaml")):
        protocol = yaml.safe_load(path.read_text())
        result["protocols"][path.stem] = {
            "path": str(path),
            "sha256": digest(path),
            **{
                key: protocol[key]
                for key in (
                    "version",
                    "group",
                    "episode",
                    "camera_access",
                    "unseen_view_generalization",
                )
                if key in protocol
            },
        }
    ledger = (ledger or workbench / "ledger.sqlite").resolve()
    if not ledger.is_file():
        result["state"] = "no experiment ledger"
        return result
    current_code = implementation_version()
    connection = sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        used = connection.execute(
            "SELECT COALESCE(SUM(COALESCE(ended,?)-started),0) FROM runs "
            "WHERE gpu=1 AND started IS NOT NULL",
            (time.time(),),
        ).fetchone()[0]
        result["gpu_hours_used"] = round(used / 3600, 4)
        for row in connection.execute(
            "SELECT entity,detail FROM events WHERE id IN ("
            "SELECT MAX(id) FROM events WHERE kind='checkpoint' GROUP BY entity) "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ):
            result["checkpoints"].append({"entity": row["entity"], **json.loads(row["detail"])})
        for row in connection.execute(
            "SELECT * FROM candidates ORDER BY created DESC LIMIT ?", (limit,)
        ):
            definition = json.loads(row["definition"])
            source = definition.get("source")
            candidate = {
                "id": row["id"],
                "parent": row["parent"],
                "kind": row["kind"],
                "scope": definition["scope"],
                "change": definition["change"],
            }
            versions = definition.get("versions", {})
            if versions.get("implementation"):
                candidate.update(
                    implementation_sha256=versions["implementation"],
                    current_implementation_matches=versions["implementation"] == current_code,
                    evidence_run=versions.get("evidence_run"),
                )
            if source:
                path = (project / source).resolve()
                expected = definition["versions"].get("source")
                candidate.update(
                    source=str(path),
                    source_verified=bool(path.is_file() and digest(path) == expected),
                )
            evaluation = connection.execute(
                "SELECT case_id,split,result FROM evaluations WHERE candidate=? "
                "ORDER BY created DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
            if evaluation:
                report = json.loads(evaluation["result"])
                candidate["last_evaluation"] = {
                    "case": evaluation["case_id"],
                    "split": evaluation["split"],
                    **{
                        key: report[key]
                        for key in ("accepted", "task_success", "reason", "run", "report")
                        if key in report
                    },
                }
            else:
                candidate["last_evaluation"] = "pending"
            result["candidates"].append(candidate)
        for row in connection.execute("SELECT * FROM runs ORDER BY started DESC LIMIT ?", (limit,)):
            outcome = json.loads(row["result"]) if row["result"] else {}
            result["jobs"].append(
                {
                    "id": row["id"],
                    "capability": row["capability"],
                    "state": row["state"],
                    "elapsed_s": outcome.get("elapsed_s"),
                    "error": outcome.get("error"),
                    "log": outcome.get("log"),
                    "outputs": {
                        name: {
                            "sha256": expected,
                            "verified": Path(name).is_file() and digest(Path(name)) == expected,
                        }
                        for name, expected in outcome.get("outputs", {}).items()
                    },
                }
            )
        result["releases"] = [
            dict(row)
            for row in connection.execute("SELECT name,candidate,kind FROM method_releases")
        ]
        result["legacy_releases"] = [
            dict(row) for row in connection.execute("SELECT name,candidate FROM releases")
        ]
        result["verification"] = [
            {"entity": row["entity"], **json.loads(row["detail"])}
            for row in connection.execute(
                "SELECT entity,detail FROM events WHERE kind='verification' "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        ]
    finally:
        connection.close()
    return result
