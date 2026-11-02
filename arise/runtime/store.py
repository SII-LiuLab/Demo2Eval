"""One transactional ledger replaces per-stage manifests and reflection files."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        if self.db.execute("PRAGMA user_version").fetchone()[0] > 2:
            self.db.close()
            raise ValueError("ledger schema is newer than this implementation")
        # SQLite can reject simultaneous first-time WAL upgrades without invoking
        # its busy handler. Keep this retry within the connection's existing timeout.
        deadline = time.monotonic() + 5
        while True:
            try:
                if self.db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    self.db.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as error:
                code = getattr(error, "sqlite_errorcode", 0) & 0xFF
                if (
                    code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
                    or time.monotonic() >= deadline
                ):
                    self.db.close()
                    raise
                time.sleep(0.01)
        self.db.execute("PRAGMA foreign_keys=ON")
        expected = {
            "runs",
            "run_cache",
            "candidates",
            "evaluations",
            "events",
            "event_stream",
            "releases",
            "method_releases",
        }
        existing = {r[0] for r in self.db.execute("SELECT name FROM sqlite_schema")}
        if self.db.execute("PRAGMA user_version").fetchone()[0] == 2 and expected <= existing:
            # Ordinary reads must not acquire a writer lease. Agent event streaming
            # and a native worker can share a current ledger without serial migrations.
            return
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, parent TEXT, capability TEXT NOT NULL,
                state TEXT NOT NULL, started REAL, ended REAL, gpu INTEGER NOT NULL,
                cache_key TEXT, definition TEXT NOT NULL, result TEXT
            );
            CREATE INDEX IF NOT EXISTS run_cache ON runs(cache_key, state);
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY, parent TEXT REFERENCES candidates(id),
                kind TEXT NOT NULL, scoring TEXT NOT NULL, depth INTEGER NOT NULL,
                created REAL NOT NULL, definition TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY, candidate TEXT REFERENCES candidates(id),
                case_id TEXT NOT NULL, split TEXT NOT NULL, scoring TEXT NOT NULL,
                created REAL NOT NULL, result TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, entity TEXT NOT NULL, kind TEXT NOT NULL,
                created REAL NOT NULL, detail TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_stream ON events(entity, kind, id);
            CREATE TABLE IF NOT EXISTS releases (
                name TEXT PRIMARY KEY, candidate TEXT REFERENCES candidates(id),
                created REAL NOT NULL, evidence TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS method_releases (
                name TEXT NOT NULL, candidate TEXT UNIQUE REFERENCES candidates(id),
                created REAL NOT NULL, suite TEXT NOT NULL, evidence TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'improvement',
                PRIMARY KEY(name, candidate)
            );
        """)
        # The legacy column check and ALTER must share a writer transaction: a host
        # and its first worker can open the same new ledger concurrently.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("PRAGMA user_version").fetchone()[0] > 2:
                raise ValueError("ledger schema is newer than this implementation")
            if "kind" not in {
                r["name"] for r in self.db.execute("PRAGMA table_info(method_releases)")
            }:
                self.db.execute(
                    "ALTER TABLE method_releases ADD COLUMN kind TEXT NOT NULL "
                    "DEFAULT 'improvement'"
                )
            self.db.execute("PRAGMA user_version=2")

    def close(self):
        # SQLite owns WAL checkpointing. TRUNCATE on every read/close can wait on
        # another writer for the entire busy timeout, stalling the host watchdog.
        # Contexts using ``store.db`` commit explicitly; uncommitted work rolls back.
        try:
            if self.db.in_transaction:
                self.db.rollback()
        finally:
            self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def event(self, entity: str, kind: str, detail: dict):
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                (entity, kind, time.time(), json.dumps(detail, allow_nan=False)),
            )
        return cursor.lastrowid

    def candidate(
        self,
        identity: str,
        parent: str | None,
        kind: str,
        scoring: str,
        definition: dict,
        depth: int = 0,
    ):
        if kind not in {"task", "asset", "capability", "planner"} or not 0 <= depth <= 2:
            raise ValueError("invalid modification kind or recursion depth")
        if not all(definition.get(k) for k in ("change", "basis", "scope", "versions")):
            raise ValueError("candidate must declare change, basis, scope and versions")
        if parent:
            row = self.db.execute(
                "SELECT scoring,kind FROM candidates WHERE id=?", (parent,)
            ).fetchone()
            if row is None:
                raise ValueError("unknown candidate parent")
            if row["scoring"] != scoring:
                raise ValueError("scoring changes require an independent experiment")
        with self.db:
            self.db.execute(
                "INSERT INTO candidates VALUES(?,?,?,?,?,?,?)",
                (
                    identity,
                    parent,
                    kind,
                    scoring,
                    depth,
                    time.time(),
                    json.dumps(definition, allow_nan=False),
                ),
            )

    def evaluate(self, candidate: str, case: str, split: str, scoring: str, result: dict):
        row = self.db.execute("SELECT scoring FROM candidates WHERE id=?", (candidate,)).fetchone()
        if row is None or row["scoring"] != scoring:
            raise ValueError("evaluation must use the candidate's frozen scoring version")
        if split not in {"fit", "validation", "test", "regression"}:
            raise ValueError("unknown data split")
        with self.db:
            self.db.execute(
                "INSERT INTO evaluations(candidate,case_id,split,scoring,created,result) "
                "VALUES(?,?,?,?,?,?)",
                (candidate, case, split, scoring, time.time(), json.dumps(result, allow_nan=False)),
            )

    def gpu_seconds(self) -> float:
        return float(
            self.db.execute(
                "SELECT COALESCE(SUM(COALESCE(ended,?)-started),0) FROM runs "
                "WHERE gpu=1 AND started IS NOT NULL",
                (time.time(),),
            ).fetchone()[0]
        )
