"""One scene CLI can wait for host tools without surrendering its working context."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from pathlib import Path

from arise.rsi.agent import CodexSession
from arise.runtime.process import PauseRequested, process_identity, resolve_process
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def atomic(path: Path, value):
    temporary = path.with_suffix(".new.json")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def submit(directory: Path, action: Path, timeout_s: float = 43200) -> dict:
    """A CLI command waits for one scoped action; it never executes a native tool."""
    directory, action = directory.resolve(), action.resolve()
    if not action.is_relative_to(directory) or action.stat().st_size > 65536:
        raise ValueError("submit an owned action JSON no larger than 64 KiB")
    value = json.loads(action.read_text())
    if not isinstance(value, dict):
        raise ValueError("action must be a JSON object")
    channel = directory / ".scene-channel"
    if not (channel / "active.json").is_file():
        raise ValueError("the scene host is not accepting actions")
    with (channel / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = uuid.uuid4().hex
        atomic(channel / "request.json", {"id": identity, "action": value, "created": time.time()})
        deadline = time.monotonic() + timeout_s
        while True:
            response = channel / "response.json"
            if response.is_file():
                result = json.loads(response.read_text())
                if result["id"] == identity:
                    break
            if (directory / "cancel").exists() or (directory.parents[1] / "PAUSE").exists():
                raise InterruptedError("the experiment is paused")
            active = channel / "active.json"
            if not active.is_file():
                raise ConnectionError("host controller disappeared; keep the action checkpoint")
            owner = json.loads(active.read_text()).get("owner")
            if isinstance(owner, dict) and resolve_process(owner) is None:
                raise ConnectionError("host controller disappeared; keep the action checkpoint")
            expires = json.loads(active.read_text()).get("lease_expires_unix_s")
            if expires is not None and time.time() > expires:
                raise ConnectionError("host controller disappeared; transport lease expired")
            if time.monotonic() >= deadline:
                raise TimeoutError("host action response did not arrive within its original lease")
            time.sleep(0.2)
    if result.get("state") == "closed":
        result["next_action"] = "The host ended this scene. Summarize the saved result and exit."
    return result


class SceneSession(CodexSession):
    """Adapt the existing action loop to one long CLI; scientific decisions stay there."""

    persistent = True

    def __init__(self, *args, **kwargs):
        self.role_instruction = kwargs.pop("role_instruction", None)
        self.accept_action = kwargs.pop("accept_action", None)
        self.validate_action = kwargs.pop("validate_action", None)
        super().__init__(*args, **kwargs)
        self._future = None
        self._pending = None
        self._directory_path = None
        self._experiment = None
        self._last_instruction = None
        self._heartbeat_due = 0.0

    def managed_wait(self):
        if self._directory_path is not None and time.monotonic() >= self._heartbeat_due:
            self._heartbeat_due = time.monotonic() + 10
            atomic(
                self._directory_path / ".scene-channel/active.json",
                {
                    "owner": process_identity(os.getpid()),
                    "experiment": self._experiment,
                    "lease_expires_unix_s": time.time() + 90,
                },
            )
        return self._pending is not None

    def _event(self, kind, detail):
        with Store(self.ledger) as store:
            store.event(self._experiment, kind, detail)

    def reconnect(self):
        """Resume a settled transport failure, never replay an in-flight host action."""
        from arise.rsi.agent import recoverable_transport

        if self._pending is not None or self._future is None or not self._future.done():
            return False
        result = self._future.result()
        if result.get("completed") or not recoverable_transport(result.get("error")):
            return False
        notices = " ".join(n.get("message", "") for n in result.get("reconnect_notices", []))
        if self.config.transport == "auto" and "websocket" in notices.lower():
            self.config = self.config.model_copy(update={"transport": "sse"})
        self._event(
            "transport_reconnect_requested",
            {
                "previous_session": result.get("session"),
                "error": result.get("error"),
                "transport": self.config.transport,
                "scope": "Same SID, evidence, clock and paid history; no host tool replay",
            },
        )
        self._future = None
        return True

    def _reply(self, instruction, *, terminal=None, next_output=None):
        if self._pending is None:
            return
        tail = instruction.split("Previous verified feedback: ", 1)[-1]
        response = self._directory_path / ".scene-channel" / "response.json"
        atomic(
            response,
            {
                "id": self._pending["id"],
                "state": "closed" if terminal is not None else "continue",
                "host_brief": tail,
                "result": terminal,
                "next_action_json": str(next_output) if next_output is not None else None,
                "tool_output_directory": str(
                    self._directory_path / "tools" / next_output.stem.removeprefix("request-")
                )
                if next_output is not None
                else None,
                "memory": str(self._directory_path / "memory.json"),
            },
        )
        self._event(
            "scene_action_response",
            {
                "request_id": self._pending["id"],
                "response": str(response),
                "sha256": digest(response),
                "terminal": terminal is not None,
            },
        )
        self._pending = None

    def run(
        self,
        experiment,
        directory,
        prompt,
        protected,
        *,
        images=(),
        deadline_unix_s=None,
        output=None,
        schema=None,
    ):
        if output is None or schema is None:
            raise ValueError("a persistent scene requires the existing typed action protocol")
        directory = directory.resolve()
        channel = directory / ".scene-channel"
        channel.mkdir(exist_ok=True)
        self._directory_path, self._experiment = directory, experiment
        self._last_instruction = prompt
        self._reply(prompt, next_output=output)
        # A source checkpoint may have committed after the last action but before its reply.
        delivered = channel / "delivered.json"
        response = channel / "response.json"
        if delivered.is_file():
            prior = json.loads(delivered.read_text())
            replied = json.loads(response.read_text())["id"] if response.exists() else None
            if prior["id"] != replied and Path(prior["output"]).name < output.name:
                self._pending = prior
                self._reply(prompt, next_output=output)
        if self._future is None:
            atomic(
                channel / "active.json",
                {"owner": process_identity(os.getpid()), "experiment": experiment},
            )
            transport = shlex.join(
                [
                    sys.executable,
                    "-m",
                    "arise.rsi.session",
                    "submit",
                    "--directory",
                    str(directory),
                    "--action",
                    "ACTION_JSON",
                ]
            )
            instruction = (
                prompt + "\n\nPersistent scene ownership:\n"
                "Complete a substantial reconstruction in this single CLI. Do not exit after "
                "one tool, measurement or review. Write the same structured action JSON into "
                "an owned file, then execute: " + transport + ". Replace ACTION_JSON with that "
                "absolute file. The command waits while the existing harness executes the "
                "action and returns the next verified host brief. Continue using that result. "
                "Keep only one submission pending. If your command tool yields a running "
                "process, poll that same process until its reply; do not submit another action "
                "or change in-flight candidate inputs while the host is using them. "
                "Use long managed waits/polls for native work and expertise, rather than rapid "
                "empty polling. The host and live report track the pending operation. "
                "The next tool output directory is declared in each returned brief. Use the "
                "native view_image tool to actually inspect newly supplied fitting images. "
                "Keep candidate construction, visual/physical diagnosis, appearance refinement "
                "and replay repair in this conversation. Build at least a complete runnable "
                "scene, pursue demonstrated task replay and realistic three-view appearance, "
                "and preserve a best measured parent. Treat metrics as feedback, not gates. "
                "Request an expert when a concrete discrepancy remains, then apply or reject "
                "its plan explicitly. Maintain concise owned notes with hypotheses, fixed "
                "facts, unresolved issues and artifact paths. Request kind=finish only after "
                "a complete attempt or a concrete, documented blocker. On a closed response, "
                "return your final structured action and summary without another tool request."
            )
            if self.role_instruction:
                instruction = (
                    prompt + "\n\n" + self.role_instruction + "\nWrite the requested JSON into an "
                    "owned file and execute "
                    + transport
                    + ". Native operation requests use the same "
                    "channel as documented. Submit one request at a time. Poll the same command "
                    "until its response; after a closed response, finish without more tools."
                )
            self._future = Future()

            def worker():
                try:
                    result = super(SceneSession, self).run(
                        experiment,
                        directory,
                        instruction,
                        protected,
                        images=images,
                        deadline_unix_s=deadline_unix_s,
                        output=directory / "scene-terminal.json",
                        schema=schema,
                    )
                    self._future.set_result(result)
                except BaseException as error:
                    self._future.set_exception(error)

            threading.Thread(target=worker, name=f"scene-{experiment}", daemon=True).start()
        while True:
            if (self.root / "PAUSE").exists():
                raise PauseRequested("experiment pause requested")
            request = channel / "request.json"
            if request.exists():
                if request.stat().st_size > 70000:
                    raise ValueError("scene channel action exceeds its transport bound")
                packet = json.loads(request.read_text())
                replied = json.loads(response.read_text())["id"] if response.exists() else None
                if packet["id"] != replied and (
                    self.accept_action is None or self.accept_action(packet["action"])
                ):
                    if self.validate_action is not None:
                        try:
                            self.validate_action(packet["action"])
                        except ValueError as error:
                            self._event("scene_action_rejected", {"error": str(error)[:2000]})
                            self._pending = packet
                            self._reply(
                                "Correct this checkpoint in the same conversation: "
                                + str(error)[:2000]
                                + ". The original evidence scope and deadline still apply."
                            )
                            continue
                    atomic(output, packet["action"])
                    atomic(
                        delivered,
                        {"id": packet["id"], "output": str(output), "sha256": digest(output)},
                    )
                    self._pending = packet
                    self._event(
                        "scene_action_received",
                        {
                            "request_id": packet["id"],
                            "output": str(output),
                            "sha256": digest(output),
                        },
                    )
                    # This is a proposal receipt, not a fabricated completed model turn.
                    return {
                        "completed": True,
                        "transport": "persistent-scene-action",
                        "messages": [],
                        "usage": None,
                    }
            if self._future.done():
                result = self._future.result()
                terminal = directory / "scene-terminal.json"
                if result.get("completed") and terminal.is_file():
                    output.write_bytes(terminal.read_bytes())
                return result
            time.sleep(0.1)

    def close(self, result=None):
        if self._future is None:
            return
        directory = self._directory_path
        if result is None:
            (directory / "cancel").touch()
        else:
            self._reply(self._last_instruction or "", terminal=result)
        try:
            self._future.result(timeout=90 if result is not None else 1)
        except Exception:
            (directory / "cancel").touch()
            try:
                self._future.result(timeout=5)
            except Exception:
                pass
        (directory / ".scene-channel" / "active.json").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["submit"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--action", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(submit(args.directory, args.action), ensure_ascii=False))
