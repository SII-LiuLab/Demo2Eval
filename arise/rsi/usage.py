"""Conservative CLI accounting, separate from provider-side request enforcement."""

from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import UUID

from arise.runtime.provenance import digest
from arise.runtime.store import Store

KEYS = ("input_tokens", "output_tokens")


def charged_usage(receipt: dict, keys=KEYS) -> dict:
    """A missing terminal receipt holds its allocation; a lower bound releases nothing."""
    exact = receipt.get("usage")
    reservation = receipt.get("usage_reservation", {})
    lower = receipt.get("usage_lower_bound", {})
    result = {}
    for key in keys:
        value = exact.get(key) if isinstance(exact, dict) else None
        if value is not None and value < lower.get(key, 0):
            raise ValueError("CLI terminal usage contradicts its reported lower bound")
        if value is None:
            value = reservation.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "campaign coding usage is unknown and unreserved; reconcile saved "
                    "terminal receipts or obtain coverage before another CLI turn"
                )
            value = max(value, lower.get(key, 0))
        if type(value) is not int or value < 0:
            raise ValueError("CLI token charges must be nonnegative integers")
        result[key] = value
    return result


class UsageProgress:
    """Read only public counters from this exact CLI session, without exporting content."""

    def __init__(self, sessions: Path, session: str, previous: dict):
        self.sessions, self.session, self.previous = sessions, session, previous
        self.path, self.offset, self.buffer = None, 0, b""
        self.lower, self.reported = {}, {}
        self.discarding, self.skipped_records = False, 0

    def poll(self):
        if self.path is None:
            try:
                UUID(self.session)
            except (ValueError, AttributeError, TypeError):
                return self.lower  # Non-native test/adapter identities cannot select account logs.
            paths = list(self.sessions.glob(f"**/*{self.session}.jsonl"))
            if len(paths) != 1:
                return self.lower
            with paths[0].open("rb") as source:
                first_line = source.readline(2**20)
                if not first_line.endswith(b"\n"):
                    return self.lower  # The CLI announces the session before its log is flushed.
                try:
                    metadata = json.loads(first_line)
                except (ValueError, UnicodeError) as error:
                    raise ValueError("CLI usage transcript has invalid session metadata") from error
            if (
                metadata.get("type") != "session_meta"
                or metadata.get("payload", {}).get("id") != self.session
            ):
                raise ValueError("CLI usage transcript belongs to a different session")
            self.path = paths[0]
        with self.path.open("rb") as source:
            source.seek(self.offset)
            chunk = source.read(8 * 2**20)
            self.offset = source.tell()
        data = self.buffer + chunk
        self.buffer = b""
        position, limit = 0, 65536
        while position < len(data):
            end = data.find(b"\n", position)
            if end == -1:
                if not self.discarding:
                    if len(data) - position <= limit:
                        self.buffer = data[position:]
                    else:
                        self.discarding = True
                        self.skipped_records += 1
                break
            if self.discarding or end - position > limit:
                if not self.discarding:
                    self.skipped_records += 1
                self.discarding = False
                position = end + 1
                continue
            line = data[position:end]
            position = end + 1
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            payload = event.get("payload", {})
            if event.get("type") != "event_msg" or payload.get("type") != "token_count":
                continue
            counters = (payload.get("info") or {}).get("total_token_usage", {})
            if not all(type(counters.get(k)) is int and counters[k] >= 0 for k in KEYS):
                continue
            if any(counters[k] < self.previous.get(k, 0) for k in KEYS):
                continue  # An exact-session transcript also contains earlier turns.
            if any(counters[k] < self.reported.get(k, 0) for k in KEYS):
                raise ValueError("public CLI usage counters regressed")
            self.reported = {k: counters[k] for k in KEYS}
            self.lower = {
                k: max(self.lower.get(k, 0), counters[k] - self.previous.get(k, 0)) for k in KEYS
            }
        # Vision/session-content records can contain tens of MiB of image data.
        # They are not usage counters. Skip them incrementally, retain the source
        # transcript, and keep billing unknown until an actual counter arrives.
        return self.lower


class UsageLedger:
    """Shared accounting allocations and attested bill recovery for every CLI role."""

    def __init__(self, root: Path, config):
        self.root, self.config = root, config
        self.ledger = root / "ledger.sqlite"

    def campaign_limits(self):
        from arise.domain.contracts import read_contract
        from arise.runtime.jobs import RunBudget

        path = self.root / "budget.yaml"
        if not path.is_file():
            return {}
        budget = read_contract(path, RunBudget)
        return {
            key: limit
            for key, limit in {
                "input_tokens": budget.max_codex_input_tokens,
                "output_tokens": budget.max_codex_output_tokens,
            }.items()
            if limit is not None
        }

    def campaign_budget(self):
        limits = self.campaign_limits()
        if not limits:
            return {}
        self.reconcile_usage()
        with Store(self.ledger) as store:
            rows = [
                json.loads(r[0])
                for r in store.db.execute("SELECT detail FROM events WHERE kind='agent_turn'")
            ]
        spent = {}
        for key, limit in limits.items():
            spent[key] = sum(charged_usage(r, (key,))[key] for r in rows)
            if spent[key] >= limit:
                raise ValueError(
                    "campaign coding token budget exhausted; roles and resume do not renew it"
                )
        return {
            "limits": limits,
            "charged": spent,
            "unresolved_turns": sum(not isinstance(r.get("usage"), dict) for r in rows),
            "scope": "shared CLI accounting allocations, checked at atomic turn boundaries; "
            "unknown turns retain their whole allocation. Native CLI does not enforce a "
            "strict per-request total-token cap; public response counters drive a watchdog.",
        }

    def reconcile_usage(self):
        """Recover a saved terminal counter, never infer a final bill from partial usage."""
        with Store(self.ledger) as store:
            rows = store.db.execute(
                "SELECT id,entity,detail FROM events WHERE kind='agent_turn' ORDER BY id"
            ).fetchall()
        history = []
        recovered = []
        for row in rows:
            receipt = json.loads(row["detail"])
            source = Path(receipt.get("events_file", ""))
            if (
                receipt.get("state") != "failed"
                or receipt.get("usage") is not None
                or not receipt.get("session")
                or not source.is_file()
                or not source.resolve().is_relative_to(self.root / "agents")
                or source.stat().st_size > 8 * 2**20
            ):
                history.append(receipt)
                continue
            sha = digest(source)
            if receipt.get("events_sha256") not in (None, sha):
                raise ValueError("saved CLI usage stream changed")
            identity, total, terminals = None, None, 0
            for line in source.read_bytes().splitlines():
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if event.get("type") == "thread.started":
                    identity = event.get("thread_id")
                elif event.get("type") == "turn.completed":
                    terminals += 1
                    total = event.get("usage")
            if (
                identity != receipt["session"]
                or terminals != 1
                or not isinstance(total, dict)
                or any(type(value) is not int or value < 0 for value in total.values())
                or not all(
                    type(total.get(k)) is int and total[k] >= 0
                    for k in ("input_tokens", "output_tokens")
                )
            ):
                history.append(receipt)
                continue
            previous = [h for h in history if h.get("session") == identity]
            if receipt.get("usage_mode", "cumulative") == "cumulative":
                if previous and not isinstance(previous[-1].get("usage_reported"), dict):
                    history.append(receipt)
                    continue
                base = previous[-1]["usage_reported"] if previous else {}
                if any(value < base.get(k, 0) for k, value in total.items()):
                    raise ValueError("recovered CLI cumulative usage counters regressed")
                exact = {k: v - base.get(k, 0) for k, v in total.items()}
            else:
                exact = total
            if any(exact.get(k, -1) < v for k, v in receipt.get("usage_lower_bound", {}).items()):
                raise ValueError("recovered terminal usage contradicts its reported lower bound")
            proof = {
                "turn_event": row["id"],
                "session": identity,
                "usage": exact,
                "source": str(source),
                "sha256": sha,
                "scope": "Recovered terminal public counter; original failure retained",
            }
            with Store(self.ledger) as store, store.db:
                changed = store.db.execute(
                    "UPDATE events SET detail=json_set(detail,'$.usage',json(?),"
                    "'$.usage_reported',json(?),'$.events_sha256',?) "
                    "WHERE id=? AND json_extract(detail,'$.usage') IS NULL",
                    (json.dumps(exact), json.dumps(total), sha, row["id"]),
                ).rowcount
                if changed:
                    store.db.execute(
                        "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                        (row["entity"], "cli_usage_reconciled", time.time(), json.dumps(proof)),
                    )
            if changed:
                recovered.append(proof)
            receipt.update(usage=exact, usage_reported=total, events_sha256=sha)
            history.append(receipt)
        return recovered

    def _reservation(self, experiment, budget):
        with Store(self.ledger) as store:
            history = [
                json.loads(row[0])
                for row in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='agent_turn' ORDER BY id",
                    (experiment,),
                )
            ]
        reservation = {}
        for key, total, allocation in (
            (
                "input_tokens",
                self.config.max_input_tokens,
                self.config.turn_reservation_input_tokens,
            ),
            (
                "output_tokens",
                self.config.max_output_tokens,
                self.config.turn_reservation_output_tokens,
            ),
        ):
            campaign_limit = budget.get("limits", {}).get(key)
            if total is None and campaign_limit is None and allocation is None:
                continue
            available = []
            if total is not None:
                available.append(total - sum(charged_usage(r, (key,))[key] for r in history))
            if campaign_limit is not None:
                available.append(campaign_limit - budget["charged"][key])
            remaining = min(available) if available else allocation
            amount = min(allocation, remaining) if allocation is not None else remaining
            if amount <= 0:
                raise ValueError(
                    f"agent {key} budget exhausted or insufficient for turn allocation"
                )
            reservation[key] = amount
        return reservation

    def cover_usage(self, authorization: Path):
        """Apply explicit host coverage to an old unreserved bill; it remains unknown."""
        import hashlib

        authorization_bytes = authorization.read_bytes()
        if len(authorization_bytes) > 65536:
            raise ValueError("usage coverage authorization exceeds the bounded protocol")
        coverage = json.loads(authorization_bytes)
        if (
            set(coverage) != {"turn_event", "reservation", "authorization"}
            or not isinstance(coverage["authorization"], str)
            or len(coverage["authorization"].strip()) < 12
        ):
            raise ValueError("coverage needs a turn event, reservation and explicit host authority")
        reservation = coverage["reservation"]
        if (
            not isinstance(reservation, dict)
            or set(reservation) != set(KEYS)
            or any(type(value) is not int or value <= 0 for value in reservation.values())
        ):
            raise ValueError("usage coverage must reserve positive input and output tokens")
        with Store(self.ledger) as store, store.db:
            store.db.execute("BEGIN IMMEDIATE")
            row = store.db.execute(
                "SELECT entity,detail FROM events WHERE id=? AND kind='agent_turn'",
                (coverage["turn_event"],),
            ).fetchone()
            if row is None:
                raise ValueError("unknown CLI turn to cover")
            receipt = json.loads(row["detail"])
            if receipt.get("state") in {"starting", "running"} or receipt.get("usage") is not None:
                raise ValueError("coverage requires an inactive CLI turn with unresolved usage")
            if any(
                reservation[key]
                < max(
                    receipt.get("usage_reservation", {}).get(key, 0),
                    receipt.get("usage_lower_bound", {}).get(key, 0),
                )
                for key in KEYS
            ):
                raise ValueError(
                    "coverage cannot reduce an existing charge or reported lower bound"
                )
            proof = {
                **coverage,
                "source": str(authorization.resolve()),
                "sha256": hashlib.sha256(authorization_bytes).hexdigest(),
                "scope": "Explicit accounting coverage, not a provider bill or strict request cap",
            }
            receipt.update(usage_reservation=reservation, usage_coverage=proof)
            store.db.execute(
                "UPDATE events SET detail=? WHERE id=?",
                (json.dumps(receipt), coverage["turn_event"]),
            )
            store.db.execute(
                "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                (row["entity"], "cli_usage_coverage", time.time(), json.dumps(proof)),
            )
        return proof
