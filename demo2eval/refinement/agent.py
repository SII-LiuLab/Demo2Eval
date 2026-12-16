"""One structured Codex turn per role, with locally retained inputs and receipts."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from demo2eval.domain.contracts import Contract, Finite
from demo2eval.refinement.config import Agents
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.process import isolated_environment, spawn_process, terminate_process
from demo2eval.runtime.provenance import digest


class Edit(Contract):
    path: str = Field(min_length=1, max_length=300)
    value_json: str = Field(max_length=16000)


class Proposal(Contract):
    parent: int = Field(ge=1)
    change: str = Field(min_length=1, max_length=500)
    evidence: str = Field(min_length=1, max_length=1200)
    edits: tuple[Edit, ...] = Field(max_length=24)
    plan_deviation: str | None = Field(default=None, max_length=600)


class ReconstructionStep(Contract):
    change: str = Field(min_length=1, max_length=800)
    tool_id: str | None = None


class ReconstructionPlan(Contract):
    goal: str = Field(min_length=1, max_length=320)
    hypothesis: str = Field(min_length=1, max_length=540)
    alternative: str = Field(min_length=1, max_length=380)
    steps: tuple[ReconstructionStep, ...] = Field(min_length=1, max_length=3)
    check: str = Field(min_length=1, max_length=1100)
    if_rejected: str = Field(min_length=1, max_length=800)


class ContactWindow(Contract):
    subject: str = Field(min_length=1)
    start_s: Finite = Field(ge=0)
    end_s: Finite = Field(gt=0)
    partners: tuple[str, ...] = ()
    palm_link: str | None = None
    opening_threshold: Finite | None = Field(default=None, ge=0, le=1)
    reference_axis_local: tuple[Finite, ...] | None = Field(
        default=None, min_length=3, max_length=3
    )

    @model_validator(mode="after")
    def chronological(self):
        if self.end_s <= self.start_s or len(set(self.partners)) != len(self.partners):
            raise ValueError("contact window needs increasing times and distinct partners")
        if self.reference_axis_local == (0, 0, 0):
            raise ValueError("contact reference axis must have nonzero length")
        return self


class ImageCrop(Contract):
    x0: int = Field(ge=0)
    y0: int = Field(ge=0)
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)


class Closeup(Contract):
    camera: str = Field(min_length=1)
    source_frame: int = Field(ge=0)
    crop: ImageCrop | None = None
    question: str = Field(min_length=1, max_length=320)


class Review(Contract):
    assessment: str = Field(min_length=1, max_length=1600)
    evidence: str = Field(min_length=1, max_length=2400)
    priority: str = Field(min_length=1, max_length=600)
    remaining_gain: Literal["meaningful", "marginal", "unknown"]
    tool_id: str | None = None
    preference: Literal["candidate", "incumbent", "insufficient_evidence"] = "insufficient_evidence"
    plan: ReconstructionPlan | None = None
    reference_finish: Literal["matched", "below_reference", "insufficient_evidence"] | None = None
    reference_gap: str | None = Field(default=None, max_length=540)
    closeups: tuple[Closeup, ...] = Field(default=(), max_length=2)


class LocalReview(Review):
    round_number: int = Field(ge=1, strict=True)
    scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TextureResult(Contract):
    image_path: str | None


SCHEMAS = {"owner": Proposal, "reviewer": Review, "texture": TextureResult}
PROMPTS = Path(__file__).parent / "prompts"


def _schema(model):
    """Keep the response schema portable; the host validates bounds after decoding."""
    omit = {
        "title",
        "description",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minimum",
        "default",
    }

    def clean(value):
        if isinstance(value, dict):
            visible = {k: clean(v) for k, v in value.items() if k not in omit}
            if value.get("type") == "object" and "properties" in value:
                visible["required"] = list(value["properties"])
            return visible
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    return clean(model.model_json_schema())


def _decode_response(model, response: Path):
    """Keep structured edits strict while admitting an overlong prose response."""
    value = json.loads(response.read_text())
    trimmed = []
    try:
        return model.model_validate(value), trimmed
    except ValidationError as error:
        prose = {
            "assessment",
            "evidence",
            "priority",
            "change",
            "plan_deviation",
            "alternative",
            "hypothesis",
            "goal",
            "check",
            "if_rejected",
            "reference_gap",
            "question",
        }
        for item in error.errors():
            location = item["loc"]
            if item["type"] != "string_too_long" or not location or location[-1] not in prose:
                raise
            container = value
            for key in location[:-1]:
                container = container[key]
            field = location[-1]
            text = container[field]
            maximum = item["ctx"]["max_length"]
            limited = text[: maximum - 1].rstrip()
            cut = limited.rfind(" ")
            if cut >= maximum * 0.90:
                limited = limited[:cut]
            container[field] = limited + "…"
            trimmed.append(".".join(map(str, location)))
        return model.model_validate(value), trimmed


def run_agent(
    config: Agents,
    role: Literal["owner", "reviewer", "texture"],
    directory: Path,
    packet: dict,
    images: tuple[Path, ...] = (),
):
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / "receipt.json"
    response = directory / "response.json"
    schema = directory / "schema.json"
    prompt = directory / "prompt.txt"
    transcript = directory / "events.jsonl"
    model = SCHEMAS[role]
    prompt_text = (
        (PROMPTS / f"{role}.txt").read_text()
        + "\n\n"
        + json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    image_hashes = {str(p): digest(p) for p in images}
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt["state"] == "completed" and digest(response) == receipt["response_sha256"]:
            if (
                prompt.read_text() != prompt_text
                or digest(prompt) != receipt["prompt_sha256"]
                or image_hashes != receipt["image_sha256"]
                or receipt["model"] != config.model
            ):
                raise ValueError("saved agent response belongs to different review inputs")
            return _decode_response(model, response)[0]
        raise RuntimeError(receipt.get("error") or f"{role} session interrupted")

    atomic_json(schema, _schema(model))
    prompt.write_text(prompt_text)
    effort = config.owner_effort if role == "owner" else config.reviewer_effort
    timeout = max(config.timeout_s, 420) if role == "texture" else config.timeout_s
    argv = [
        str(config.executable),
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "--model",
        config.model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "--disable",
        "multi_agent",
        "--disable",
        "unified_exec",
        "--disable",
        "shell_tool",
        "--disable",
        "plugins",
        "--enable" if role == "texture" else "--disable",
        "image_generation",
        "--output-schema",
        str(schema),
        "--output-last-message",
        str(response),
    ]
    for image in images:
        argv += ["--image", str(image)]
    argv.append("-")
    version = subprocess.run(
        [str(config.executable), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    ).stdout.strip()
    receipt = {
        "state": "running",
        "role": role,
        "model": config.model,
        "effort": effort,
        "cli": version,
        "cwd": str(directory),
        "argv": argv,
        "started": time.time(),
        "timeout_s": timeout,
        "prompt_sha256": digest(prompt),
        "schema_sha256": digest(schema),
        "image_sha256": image_hashes,
    }
    atomic_json(receipt_path, receipt)
    started = time.monotonic()
    try:
        import os

        with (
            prompt.open("rb") as stdin,
            transcript.open("wb") as stdout,
            (directory / "stderr.log").open("wb") as stderr,
        ):
            worker = spawn_process(
                argv,
                cwd=directory,
                env=isolated_environment(dict(os.environ)),
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
            )
            try:
                result = worker.wait(timeout=timeout)
            finally:
                terminate_process(worker)
        if result:
            stderr = (directory / "stderr.log").read_text(errors="replace")
            if "failed to initialize in-process app-server client: Read-only file system" in stderr:
                raise RuntimeError(
                    f"{role} CLI could not initialize its authenticated local state "
                    "in this environment. See the retained stderr log."
                )
            raise RuntimeError(f"{role} CLI exited with code {result}")
        value, trimmed = _decode_response(model, response)
        if any(digest(Path(p)) != h for p, h in receipt["image_sha256"].items()):
            raise ValueError("review image bytes changed during agent turn")
        receipt.update(state="completed", response_sha256=digest(response))
        if trimmed:
            receipt["shortened_prose_fields"] = trimmed
        return value
    except BaseException as error:
        receipt.update(state="failed", error=f"{type(error).__name__}: {error}"[:1000])
        raise
    finally:
        receipt["elapsed_s"] = time.monotonic() - started
        for line in (
            transcript.read_text(errors="replace").splitlines() if transcript.exists() else ()
        ):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started":
                receipt["session_id"] = event.get("thread_id")
            if event.get("type") == "turn.completed":
                receipt["usage"] = event.get("usage")
            if event.get("type") == "error":
                receipt["cli_error"] = str(event.get("message"))[:1000]
        atomic_json(receipt_path, receipt)


def _packet_text(packet):
    return json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
