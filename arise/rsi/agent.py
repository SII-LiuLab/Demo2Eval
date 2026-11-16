"""Thin native Codex CLI adapter; decisions remain in the coding-agent session."""

from __future__ import annotations

import json
import os
import re
import selectors
import shutil
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from arise.domain.contracts import Contract
from arise.domain.evaluation import MAX_REVIEW_IMAGES
from arise.rsi.context import agent_snapshot
from arise.rsi.usage import UsageLedger, UsageProgress, charged_usage
from arise.runtime.process import (
    PauseRequested,
    control_lock,
    isolated_environment,
    process_identity,
    process_memory_gib,
    resolve_process,
    spawn_process,
    stop_owned_process,
    terminate_process,
)
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def stage_review_images(images: tuple[Path, ...], directory: Path) -> tuple[Path, ...]:
    """Copy explicitly selected, authorized still images; never discover raw files implicitly."""
    from PIL import Image

    if len(images) > MAX_REVIEW_IMAGES:
        raise ValueError(f"select at most {MAX_REVIEW_IMAGES} review images per coding turn")
    result = []
    for path in images:
        if (
            not path.is_file()
            or path.stat().st_size > 20 * 1024**2
            or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
        ):
            raise ValueError("review image is missing or exceeds20 MiB")
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("review images must be PNG, JPEG or WebP")
            image.verify()
        target = (
            directory / "review" / f"{len(result):02d}-{digest(path)[:12]}{path.suffix.lower()}"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(path, target)
        if digest(target) != digest(path):
            raise ValueError("staged review image changed")
        metadata = path.with_suffix(".json")
        if metadata.is_file() and metadata.stat().st_size <= 65536:
            shutil.copyfile(metadata, target.with_suffix(".json"))
        result.append(target.resolve())
    return tuple(result)


class CodexConfig(Contract):
    executable: Path
    model: str = Field(default="gpt-6.1-sol", min_length=1, pattern=r"^[a-zA-Z0-9_.:/-]+$")
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "max"
    timeout_s: float = Field(default=43200, gt=0)
    max_turns: int = Field(default=128, ge=1, le=512)
    memory_gib: float = Field(default=24, gt=0)
    workspace: Path | None = None
    session_turns: int = Field(default=16, ge=1, le=128)
    startup_timeout_s: float = Field(default=180, gt=0)
    idle_timeout_s: float = Field(default=1800, gt=0)
    network_timeout_s: float = Field(default=180, gt=0)
    transport: Literal["auto", "sse"] = "auto"
    transport_mib: int = Field(default=128, ge=8, le=512)
    usage_mode: Literal["per-turn", "cumulative"] = "cumulative"
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    turn_reservation_input_tokens: int | None = Field(default=None, gt=0)
    turn_reservation_output_tokens: int | None = Field(default=None, gt=0)

    @field_validator("workspace")
    @classmethod
    def existing_workspace(cls, value):
        if value is not None and (not value.is_absolute() or not value.is_dir()):
            raise ValueError("workspace must be an existing absolute directory")
        return value.resolve() if value is not None else None


def child_environment(source: dict[str, str]) -> dict[str, str]:
    """Use the saved coding-plan account without borrowing a desktop task's identity.

    Permission/sandbox policy and network configuration remain inherited. Desktop
    task IDs and its app-tool pipe belong to the parent, not a standalone CLI session.
    """
    return isolated_environment(source)


def command(
    config: CodexConfig,
    session: str | None = None,
    images: tuple[Path, ...] = (),
    *,
    output: Path | None = None,
    schema: Path | None = None,
) -> list[str]:
    argv = [str(config.executable), "exec"]
    if session:
        argv += ["resume", session]
    argv += [
        "--model",
        config.model,
        "--config",
        f'model_reasoning_effort="{config.effort}"',
        "--config",
        'sandbox_mode="workspace-write"',
        "--json",
        "--skip-git-repo-check",
    ]
    if config.transport == "sse":
        # Built-in provider IDs cannot be overridden. Keep Codex's OpenAI auth/base
        # URL selection while changing only the transport of this managed process.
        argv += [
            "--config",
            'model_provider="arise-openai-sse"',
            "--config",
            'model_providers.arise-openai-sse={name="OpenAI",'
            'requires_openai_auth=true,supports_websockets=false,wire_api="responses"}',
        ]
    for path in images:
        argv += ["--image", str(path)]
    if schema is not None:
        argv += ["--output-schema", str(schema)]
    if output is not None:
        argv += ["--output-last-message", str(output)]
    argv.append("-")
    return argv


class CodexSession:
    def __init__(self, workbench: Path, config: CodexConfig, *, resume_from: str | None = None):
        self.root, self.config = workbench.resolve(), config
        self.ledger = self.root / "ledger.sqlite"
        self.accounting = UsageLedger(self.root, config)
        self.resume_from = resume_from

    def probe(self, *, timeout_s: float = 30) -> dict:
        deadline = time.monotonic() + timeout_s

        def invoke(arguments):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("CLI preflight exhausted its launch budget")
            process = spawn_process(
                [str(self.config.executable), *arguments],
                env=child_environment(dict(os.environ)),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                stdout, stderr = process.communicate(timeout=min(15, remaining))
                return (
                    process.returncode,
                    stdout.decode(errors="replace"),
                    stderr.decode(errors="replace"),
                )
            except subprocess.TimeoutExpired as error:
                raise ValueError("CLI preflight timed out") from error
            finally:
                terminate_process(process)
                process.stdout.close()
                process.stderr.close()

        code, version, _ = invoke(["--version"])
        if code != 0:
            raise ValueError("CLI version preflight failed")
        code, stdout, stderr = invoke(["login", "status"])
        return {
            "version": version.strip(),
            "chatgpt_login": code == 0 and "ChatGPT" in stderr + stdout,
            "model": self.config.model,
            "requested_effort": self.config.effort,
        }

    def _save(self, event_id: int, result: dict):
        with Store(self.ledger) as store, store.db:
            store.db.execute(
                "UPDATE events SET detail=? WHERE id=?",
                (json.dumps(result, allow_nan=False), event_id),
            )

    def _previous(self, experiment: str):
        with Store(self.ledger) as store:
            return store.db.execute(
                "SELECT id,detail FROM events WHERE entity=? AND kind='agent_turn' ORDER BY id",
                (experiment,),
            ).fetchall()

    def _closed_checkpoint(self, experiment: str, receipt: dict) -> bool:
        """A delivered host checkpoint can outlive an uncooperative CLI shutdown."""
        if receipt.get("state") != "failed" or receipt.get("error") != "cancelled":
            return False
        directory = Path(receipt["directory"]).resolve()
        response = directory / ".scene-channel/response.json"
        if not directory.is_relative_to(self.root / "agents") or not response.is_file():
            return False
        with Store(self.ledger) as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='scene_action_response' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
        if row is None or response.stat().st_size > 70000:
            return False
        event = json.loads(row["detail"])
        if (
            event.get("terminal") is not True
            or event.get("response") != str(response)
            or event.get("sha256") != digest(response)
        ):
            return False
        reply = json.loads(response.read_text())
        return (
            reply.get("id") == event.get("request_id")
            and reply.get("state") == "closed"
            and reply.get("result") is not None
        )

    def _recover(self, experiment: str, *, host_process_view: bool = False):
        rows = self._previous(experiment)
        if self.resume_from == experiment:
            raise ValueError("coding continuation must name a distinct parent experiment")
        if not rows:
            return
        previous = json.loads(rows[-1]["detail"])
        if previous.get("state") not in {"starting", "running"}:
            return
        owner = resolve_process(previous.get("owner"), host_process_view=host_process_view)
        if owner == -1:
            raise RuntimeError("host process view required for coding-session recovery")
        if owner is not None:
            raise RuntimeError("coding-session controller is still active")
        stop_owned_process(previous.get("worker"), host_process_view=host_process_view)
        previous.update(
            state="failed", completed=False, error="controller disappeared; owned worker reconciled"
        )
        self._save(rows[-1]["id"], previous)

    def recover(self, experiment: str, *, host_process_view: bool = False):
        rows = self._previous(experiment)
        if not rows:
            return
        directory = Path(json.loads(rows[-1]["detail"])["directory"])
        self._directory(directory)
        with control_lock(directory, persistent=True):
            self._recover(experiment, host_process_view=host_process_view)

    def _directory(self, directory: Path):
        if not directory.resolve().is_relative_to(self.root / "agents"):
            raise ValueError("coding proposals must run in an isolated workbench/agents directory")
        directory.mkdir(parents=True, exist_ok=True)

    def campaign_limits(self):
        return self.accounting.campaign_limits()

    def campaign_budget(self):
        return self.accounting.campaign_budget()

    def reconcile_usage(self):
        return self.accounting.reconcile_usage()

    def _reservation(self, experiment, budget):
        return self.accounting._reservation(experiment, budget)

    def cover_usage(self, authorization: Path):
        return self.accounting.cover_usage(authorization)

    def run(
        self,
        experiment: str,
        directory: Path,
        prompt: str,
        protected: tuple[Path, ...],
        *,
        images: tuple[Path, ...] = (),
        deadline_unix_s: float | None = None,
        output: Path | None = None,
        schema: Path | None = None,
    ) -> dict:
        """Nothing launches during discovery; callers explicitly authorize each session."""
        if (self.root / "PAUSE").exists():
            raise PauseRequested("experiment is deliberately paused")
        directory = directory.resolve()
        self._directory(directory)
        for target in (output, schema):
            if target is not None and (
                not target.is_absolute() or not target.resolve().is_relative_to(directory)
            ):
                raise ValueError("structured action paths must be inside the proposal workspace")
        if schema is not None and (not schema.is_file() or schema.stat().st_size > 65536):
            raise ValueError("structured action schema is missing or exceeds 64 KiB")
        if len(prompt.encode()) > 65536:
            raise ValueError("coding prompt exceeds the bounded input protocol")
        if len(images) > MAX_REVIEW_IMAGES:
            raise ValueError(f"a coding turn supports at most {MAX_REVIEW_IMAGES} review images")
        for path in images:
            if (
                not path.is_absolute()
                or not path.resolve().is_relative_to(directory)
                or not path.is_file()
                or path.stat().st_size > 20 * 1024**2
                or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            ):
                raise ValueError(
                    "review images must be bounded image files inside the proposal workspace"
                )
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
        with control_lock(directory, persistent=True):
            self._recover(experiment)
            claim = self.root / ".codex-token-admission"
            configured = bool(self.campaign_limits())
            if configured:
                claim.mkdir(exist_ok=True)
            with control_lock(claim, persistent=True) if configured else nullcontext():
                budget = self.campaign_budget()
                if budget:
                    with Store(self.ledger) as store:
                        store.event(experiment, "campaign_token_budget", budget)
                reservation = self._reservation(experiment, budget)
                return self._turn(
                    experiment,
                    directory,
                    prompt,
                    protected,
                    images,
                    deadline_unix_s,
                    output=output,
                    schema=schema,
                    reservation=reservation,
                )

    def _turn(
        self,
        experiment,
        directory,
        prompt,
        protected,
        images=(),
        deadline_unix_s=None,
        *,
        output=None,
        schema=None,
        reservation=None,
    ):
        started = time.monotonic()
        if deadline_unix_s is not None and time.time() >= deadline_unix_s:
            raise ValueError("experiment wall-clock budget exhausted")
        rows = self._previous(experiment)
        parent_rows = self._previous(self.resume_from) if self.resume_from else []
        seen_parents = {experiment, self.resume_from}
        ancestor = (
            json.loads(parent_rows[-1]["detail"]).get("continued_from_experiment")
            if parent_rows
            else None
        )
        while ancestor:
            if ancestor in seen_parents:
                raise ValueError("coding continuation ancestry must not contain a cycle")
            seen_parents.add(ancestor)
            older = self._previous(ancestor)
            if not older:
                raise ValueError("coding continuation ancestor is missing")
            parent_rows = [*older, *parent_rows]
            ancestor = json.loads(older[-1]["detail"]).get("continued_from_experiment")
        if self.resume_from and not parent_rows:
            raise ValueError("explicit coding continuation has no parent session")
        if len(rows) + len(parent_rows) >= self.config.max_turns:
            raise ValueError("agent turn budget exhausted")
        parent = json.loads(parent_rows[-1]["detail"]) if parent_rows else None
        if parent:
            if (
                parent.get("model") != self.config.model
                or parent.get("effort") != self.config.effort
            ):
                raise ValueError("coding continuation cannot change model or effort")
            settled = (
                parent.get("state") == "completed" and parent.get("completed") is True
            ) or self._closed_checkpoint(self.resume_from, parent)
            if resolve_process(parent.get("worker")) is not None or (
                not settled and resolve_process(parent.get("owner")) is not None
            ):
                raise ValueError("coding continuation parent is still active or unverified")
        previous = json.loads(rows[-1]["detail"]) if rows else None
        if previous and previous["directory"] != str(directory):
            raise ValueError("resume must use the same experiment workspace")
        workspace = str(self.config.workspace or directory)
        if previous and previous.get("workspace", previous["directory"]) != workspace:
            raise ValueError("resume must use the same CLI workspace scope")
        session = previous.get("session") if previous else parent.get("session") if parent else None
        parent_session = parent.get("session") if parent else None
        all_rows = [*parent_rows, *rows]
        history = [json.loads(row["detail"]) for row in all_rows]
        counter_parent = previous or parent or {}
        counter = counter_parent.get("usage_reported") or counter_parent.get("usage_counter_total")
        accounting_only = (
            self.config.max_input_tokens is None
            and self.config.max_output_tokens is None
            and not self.campaign_limits()
        )
        known_open_counter = bool(
            session
            and isinstance(counter, dict)
            and all(
                type(counter.get(k)) is int and counter[k] >= 0
                for k in ("input_tokens", "output_tokens")
            )
            and self.config.max_input_tokens is None
            and self.config.max_output_tokens is None
        )
        for key, ceiling in (
            ("input_tokens", self.config.max_input_tokens),
            ("output_tokens", self.config.max_output_tokens),
        ):
            if (
                ceiling is not None
                and sum(charged_usage(row, (key,))[key] for row in history) >= ceiling
            ):
                raise ValueError(f"agent {key} budget exhausted; a new session does not reset it")
        if session and (
            (
                not isinstance(counter_parent.get("usage"), dict)
                and not known_open_counter
                and not accounting_only
            )
            or sum(row.get("session") == session for row in history) >= self.config.session_turns
            or any(
                token in str(counter_parent.get("error", "")).lower()
                for token in ("context window", "session not found", "context_length")
            )
        ):
            parent_session, session = session, None
            prompt += (
                "\nThe host rolled over the logical session. Continue the same experiment, "
                "method and original deadline from the current host brief and owned artifacts. "
                "Previous session: "
                + parent_session
                + ". Last assistant summary: "
                + "\n".join(counter_parent.get("messages", ()))[-4000:]
            )
        previous_usage = next(
            (
                saved.get("usage_reported", saved.get("usage_total", saved.get("usage")))
                for row in reversed(all_rows)
                if (saved := json.loads(row["detail"])).get("session") == session
                and isinstance(
                    saved.get("usage_reported", saved.get("usage_total", saved.get("usage"))), dict
                )
            ),
            {},
        )
        counter_only = bool(
            session and known_open_counter and not isinstance(counter_parent.get("usage"), dict)
        )
        if counter_only:
            previous_usage = dict(counter)
        snapshot = directory / f"ledger-{len(rows) + 1:03d}.snapshot.sqlite"
        temporary = directory / "ledger.snapshot.new.sqlite"
        temporary.unlink(missing_ok=True)
        agent_snapshot(self.ledger, temporary, experiment)
        temporary.replace(snapshot)
        versions = {str(p.resolve()): digest(p) for p in (*protected, *images, snapshot)}
        if schema is not None:
            versions[str(schema)] = digest(schema)
        prompt += (
            f"\n\nThis turn's experiment-scoped read-only ledger snapshot is {snapshot}. "
            "It contains owned tool runs and session metadata, not the host's evaluation ledger. "
            "Read only the explicitly provided fitting inputs. Do not inspect central ledgers, "
            "assessor state, validation/test observations or host assessment directories."
        )
        # Include rollover context and the host footer in the actual transport limit.
        # A file-backed stdin cannot deadlock if the child fills stderr before reading.
        payload = prompt.encode()
        if len(payload) > 65536:
            raise ValueError("assembled coding prompt exceeds the bounded input protocol")
        prompt_path = directory / f"prompt-{len(rows) + 1:03d}.txt"
        prompt_path.write_bytes(payload)
        versions[str(prompt_path)] = digest(prompt_path)
        remaining = self.config.timeout_s - (time.monotonic() - started)
        if deadline_unix_s is not None:
            remaining = min(remaining, deadline_unix_s - time.time())
        runtime = self.probe(timeout_s=remaining)
        if not runtime["chatgpt_login"]:
            raise ValueError("the requested saved ChatGPT login is unavailable")
        argv = command(self.config, session, images, output=output, schema=schema)
        if self.resume_from:
            argv[1:1] = ["--cd", workspace]
        env = child_environment(dict(os.environ))
        if time.monotonic() - started >= self.config.timeout_s or (
            deadline_unix_s is not None and time.time() >= deadline_unix_s
        ):
            raise ValueError("agent budget exhausted during launch preparation")
        result = {
            "session": session,
            "directory": str(directory),
            "workspace": str(self.config.workspace or directory),
            "state": "starting",
            "model": self.config.model,
            "effort": self.config.effort,
            "cli_version": runtime["version"],
            "environment_policy": "coding-plan-parent-context-isolation-1",
            "usage": None,
            "usage_total": None,
            "usage_reservation": reservation or {},
            "usage_lower_bound": {},
            "messages": [],
            "item_counts": {},
            "elapsed_s": 0,
            "started_unix_s": time.time(),
            "completed": False,
            "error": None,
            "returncode": None,
            "protected": versions,
            "argv": argv,
            "prompt": prompt,
            "ledger_snapshot": str(snapshot),
            "review_images": {str(p): digest(p) for p in images},
            "owner": process_identity(os.getpid()),
            "worker": None,
            "parent_session": parent_session,
            "continued_from_experiment": self.resume_from,
            "usage_mode": self.config.usage_mode,
            "prompt_file": str(prompt_path),
        }
        with Store(self.ledger) as store:
            event_id = store.event(experiment, "agent_turn", result)
        launch = {
            "event": "agent.launch",
            "experiment": experiment,
            "turn": len(rows) + 1,
            "model": self.config.model,
            "effort": self.config.effort,
            "cli_version": runtime["version"],
            "cwd": workspace,
            "argv": argv,
            "resume_session": session,
            "parent_session": parent_session,
            "continued_from_experiment": self.resume_from,
            "deadline_unix_s": deadline_unix_s,
            "usage_mode": self.config.usage_mode,
            "usage_reservation": result["usage_reservation"],
            "timeout_s": self.config.timeout_s,
            "images": list(result["review_images"]),
            "output": str(output) if output else None,
            "prompt_file": str(prompt_path),
            "prompt_sha256": versions[str(prompt_path)],
        }
        (directory / f"launch-{len(rows) + 1:03d}.json").write_text(json.dumps(launch, indent=2))
        print(json.dumps(launch), flush=True)
        events_path = directory / f"events-{len(rows) + 1:03d}.jsonl"
        result["events_file"] = str(events_path)
        process, buffered, stderr_tail, turn_completed = None, b"", b"", False
        last_activity = started
        event_started = False
        transport_bytes = 0
        activity_events = {"thread.started", "turn.started", "turn.completed", "turn.failed"}
        seen_events = set()
        usage_progress = None
        network_started = None

        def consume(line):
            nonlocal turn_completed, last_activity, event_started, network_started
            if result["error"] is not None:
                return
            if time.monotonic() - started >= self.config.timeout_s:
                result["error"] = "timed_out"
                return
            if deadline_unix_s is not None and time.time() >= deadline_unix_s:
                result["error"] = "experiment_budget_exhausted"
                return
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return
            if not isinstance(event, dict):
                raise ValueError("CLI event must be an object")
            kind = event.get("type")
            # Unknown events/heartbeats and duplicate lifecycle items do not renew
            # the idle lease. Actual tool/message items can renew it once per event.
            identity = (
                kind,
                event.get("item", {}).get("id"),
                event.get("thread_id"),
                line,
            )
            useful = kind in activity_events or kind in {"item.started", "item.completed"}
            if useful:
                if identity in seen_events:
                    return
                seen_events.add(identity)
                last_activity, event_started = time.monotonic(), True
                network_started = None
            if kind == "item.completed":
                item_type = event.get("item", {}).get("type", "unknown")
                result["item_counts"][item_type] = result["item_counts"].get(item_type, 0) + 1
            if kind == "thread.started":
                if result["session"] is not None and event["thread_id"] != result["session"]:
                    raise ValueError("CLI resumed a different session")
                result["session"] = event["thread_id"]
                self._save(event_id, result)
            elif kind == "turn.completed":
                total = event.get("usage")
                if isinstance(total, dict):
                    if any(type(v) is not int or v < 0 for v in total.values()):
                        raise ValueError("CLI usage counters must be nonnegative integers")
                    if self.config.usage_mode == "cumulative":
                        if any(v < previous_usage.get(k, 0) for k, v in total.items()):
                            raise ValueError("CLI cumulative usage counters regressed")
                        result["usage"] = {
                            k: v - previous_usage.get(k, 0)
                            for k, v in total.items()
                            if not counter_only or k in previous_usage
                        }
                        if counter_only:
                            result["usage_basis"] = (
                                "Reported counter delta from the explicit "
                                "parent lower bound; unavailable cached breakdown is omitted."
                            )
                    else:
                        result["usage"] = total
                    result["usage_total"] = {
                        key: sum(row["usage"][key] for row in history) + value
                        if all(
                            isinstance(row.get("usage"), dict) and key in row["usage"]
                            for row in history
                        )
                        else None
                        for key, value in result["usage"].items()
                    }
                result["usage_reported"], turn_completed = total, True
                self._save(event_id, result)
            elif kind == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                message = event["item"].get("text")
                if not isinstance(message, str):
                    raise ValueError("CLI assistant message must be text")
                if sum(len(m.encode()) for m in result["messages"]) + len(message.encode()) > 2**20:
                    raise ValueError("CLI assistant messages exceed the bounded result size")
                result["messages"].append(message)
                self._save(event_id, result)
            elif kind == "error" and re.fullmatch(
                r"Reconnecting\.\.\. (?:\d+/\d+ \(stream disconnected before completion: .+\)"
                r"|waiting for network \(Connection failed: error sending request.*\))",
                str(event.get("message", "")),
            ):
                # The CLI is still retrying. Preserve its notice without renewing
                # startup/idle/wall leases or killing its ongoing session.
                notices = result.setdefault("reconnect_notices", [])
                if network_started is None:
                    network_started = time.monotonic()
                notices.append({"at": time.time(), "message": event["message"][:500]})
                del notices[:-20]
                self._save(event_id, result)
            elif kind in {"turn.failed", "error"}:
                result["error"] = str(event.get("error", event.get("message", "CLI failure")))[:500]

        try:
            with prompt_path.open("rb") as stdin:
                process = spawn_process(
                    argv,
                    cwd=self.config.workspace or directory,
                    env=env,
                    stdin=stdin,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            result.update(state="running", worker=process_identity(process.pid))
            self._save(event_id, result)
            launched = time.monotonic()
            last_activity = launched
            with events_path.open("wb") as events, selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ, "out")
                selector.register(process.stderr, selectors.EVENT_READ, "err")
                while selector.get_map():
                    if (
                        network_started is not None
                        and time.monotonic() - network_started >= self.config.network_timeout_s
                        and not getattr(self, "managed_wait", lambda: False)()
                    ):
                        result["error"] = "transport_stalled: waiting for network"
                        break
                    if getattr(self, "managed_wait", lambda: False)():
                        # A blocked host-tool command is transport liveness, not research progress.
                        last_activity = time.monotonic()
                    if result["session"] is not None and self.config.usage_mode == "cumulative":
                        if usage_progress is None:
                            config_root = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
                            usage_progress = UsageProgress(
                                config_root / "sessions", result["session"], previous_usage
                            )
                        lower = usage_progress.poll()
                        if usage_progress.skipped_records != result.get(
                            "usage_content_records_skipped", 0
                        ):
                            result["usage_content_records_skipped"] = usage_progress.skipped_records
                            self._save(event_id, result)
                        if lower != result["usage_lower_bound"]:
                            result["usage_lower_bound"] = dict(lower)
                            result["usage_counter_total"] = dict(usage_progress.reported)
                            result["usage_counter_source"] = str(usage_progress.path)
                            self._save(event_id, result)
                        if any(lower.get(k, 0) >= v for k, v in (reservation or {}).items()):
                            result["error"] = "token_allocation_exhausted"
                            break
                    if (
                        not event_started
                        and time.monotonic() - launched >= self.config.startup_timeout_s
                    ):
                        result["error"] = "startup_stalled"
                        break
                    if (
                        event_started
                        and not getattr(self, "managed_wait", lambda: False)()
                        and time.monotonic() - last_activity >= self.config.idle_timeout_s
                    ):
                        result["error"] = "transport_stalled"
                        break
                    if time.monotonic() - started > self.config.timeout_s:
                        result["error"] = "timed_out"
                        break
                    if deadline_unix_s is not None and time.time() >= deadline_unix_s:
                        result["error"] = "experiment_budget_exhausted"
                        break
                    if process_memory_gib(process.pid) > self.config.memory_gib:
                        result["error"] = "memory_limit"
                        break
                    if (directory / "cancel").exists() or (self.root / "PAUSE").exists():
                        result["error"] = "cancelled"
                        break
                    for key, _ in selector.select(timeout=0.2):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        transport_bytes += len(chunk)
                        if transport_bytes > self.config.transport_mib * 2**20:
                            raise ValueError("CLI transport exceeds the bounded turn size")
                        if not chunk:
                            selector.unregister(key.fileobj)
                        elif key.data == "err":
                            stderr_tail = (stderr_tail + chunk)[-1000:]
                        else:
                            events.write(chunk)
                            events.flush()
                            buffered += chunk
                            while b"\n" in buffered:
                                line, buffered = buffered.split(b"\n", 1)
                                consume(line)
                            if len(buffered) > 2**20:
                                raise ValueError("CLI event exceeds the bounded protocol size")
                    if result["error"] is not None:
                        break
            if buffered:
                consume(buffered)
            if result["error"] is None:
                remaining = self.config.timeout_s - (time.monotonic() - started)
                if deadline_unix_s is not None:
                    remaining = min(remaining, deadline_unix_s - time.time())
                try:
                    process.wait(timeout=max(0, min(10, remaining)))
                except subprocess.TimeoutExpired:
                    result["error"] = "CLI_exit_stalled"
                last_reconnect = (result.get("reconnect_notices") or [{}])[-1].get("message")
                if result["error"] is None and process.returncode != 0:
                    result["error"] = (
                        stderr_tail.decode(errors="replace")[-500:]
                        or last_reconnect
                        or "CLI failed"
                    )
                elif result["error"] is None and not turn_completed:
                    result["error"] = "CLI exited without a completed turn" + (
                        ": " + last_reconnect if last_reconnect else ""
                    )
        except BaseException as error:
            result["error"] = f"{type(error).__name__}: {error}"[:500]
            raise
        finally:
            if process is not None:
                terminate_process(process)
                result["returncode"] = process.returncode
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None and not stream.closed:
                        stream.close()
            (directory / "cancel").unlink(missing_ok=True)
            if usage_progress is not None:
                try:
                    result["usage_lower_bound"] = dict(usage_progress.poll())
                    result["usage_counter_total"] = dict(usage_progress.reported)
                    result["usage_counter_source"] = str(usage_progress.path)
                except (ValueError, OSError) as error:
                    result["usage_recovery_error"] = str(error)[:500]
            if process is None:
                result["usage"] = {"input_tokens": 0, "output_tokens": 0}
                result["usage_basis"] = "no CLI worker was launched"
            if result["usage"] is not None and any(
                result["usage"].get(k, -1) < v for k, v in result["usage_lower_bound"].items()
            ):
                result["usage"] = None
                result["error"] = "terminal usage contradicts reported lower bound"
            changed = [
                p for p, h in versions.items() if not Path(p).is_file() or digest(Path(p)) != h
            ]
            if changed:
                result["error"] = "protected evaluator, evidence or task files changed"
                result["guard_changes"] = changed
            result["elapsed_s"] = time.monotonic() - started
            result["ended_unix_s"] = time.time()
            if events_path.is_file():
                result["events_sha256"] = digest(events_path)
            result["completed"] = bool(
                turn_completed and result["returncode"] == 0 and result["error"] is None
            )
            result["state"] = "completed" if result["completed"] else "failed"
            self._save(event_id, result)
        return result

    def cancel(self, experiment: str):
        rows = self._previous(experiment)
        if not rows:
            raise ValueError("unknown coding experiment")
        previous = json.loads(rows[-1]["detail"])
        if previous.get("state") not in {"starting", "running"}:
            raise ValueError("coding session is not active")
        directory = Path(previous["directory"])
        self._directory(directory)
        (directory / "cancel").touch()


def recoverable_transport(error) -> bool:
    """Settled I/O failure, never a budget, integrity or permission exception."""
    text = str(error or "").lower()
    if any(word in text for word in ("budget", "usage is unknown", "permission", "protected")):
        return False
    return any(
        word in text
        for word in (
            "connection reset",
            "stream disconnected",
            "tls handshake",
            "temporarily unavailable",
            "timed out",
            "timed_out",
            "waiting for network",
            "transport_stalled",
            "cli_exit_stalled",
            "connection failed",
            "workspace routing discovery failed",
            "rate limit",
        )
    )
