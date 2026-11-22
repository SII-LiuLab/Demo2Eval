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
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, parent TEXT, capability TEXT NOT NULL,
                state TEXT NOT NULL, started REAL, ended REAL, gpu INTEGER NOT NULL,
                cache_key TEXT, definition TEXT NOT NULL, result TEXT
            );
            CREATE INDEX IF NOT EXISTS run_cache ON runs(cache_key, state);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, entity TEXT NOT NULL, kind TEXT NOT NULL,
                created REAL NOT NULL, detail TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_stream ON events(entity, kind, id);
        """)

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

    def gpu_seconds(self) -> float:
        return float(
            self.db.execute(
                "SELECT COALESCE(SUM(COALESCE(ended,?)-started),0) FROM runs "
                "WHERE gpu=1 AND started IS NOT NULL",
                (time.time(),),
            ).fetchone()[0]
        )
