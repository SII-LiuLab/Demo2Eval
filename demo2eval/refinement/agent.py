"""One structured Codex turn per role, with locally retained inputs and receipts."""

from __future__ import annotations

import json
import os
import subprocess
import time
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Contract, Finite
from demo2eval.refinement.config import Agents, MethodDraft
from demo2eval.runtime.layout import atomic_json, saved
from demo2eval.runtime.process import isolated_environment, spawn_process, terminate_process
from demo2eval.runtime.provenance import digest


class Edit(Contract):
    path: str = Field(min_length=1, max_length=300)
    value_json: str = Field(max_length=16000)


class Proposal(Contract):
    parent: int = Field(ge=1)
    change: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    edits: tuple[Edit, ...] = Field(max_length=24)
    tool_id: str | None = None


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
    question: str = Field(min_length=1)


class Measurement(Contract):
    tool_id: str
    contact_window: ContactWindow | None = None
    measurement_rounds: tuple[int, ...] = Field(default=(), max_length=2)


class Experiment(Contract):
    parent: int = Field(ge=1)
    change: str = Field(min_length=1)
    tool_id: str | None = None
    edits: tuple[Edit, ...] = Field(default=(), max_length=12)
    prediction: str = Field(min_length=1)
    veto: str = Field(min_length=1)

    @model_validator(mode="after")
    def actionable(self):
        if not (self.tool_id or self.edits):
            raise ValueError("an experiment needs a preparation or at least one edit")
        return self


class Decision(Contract):
    """A turn may ask for data or propose an experiment. It cannot do both."""

    kind: Literal["observe", "propose", "stop"]
    evidence: str = Field(min_length=1)
    trial_verdict: Literal["supported", "refuted", "mixed", "unmeasured"] = "unmeasured"
    experiment: Experiment | None = None
    measurements: tuple[Measurement, ...] = Field(default=(), max_length=2)
    closeups: tuple[Closeup, ...] = Field(default=(), max_length=2)

    @model_validator(mode="after")
    def one_action(self):
        if (self.kind == "observe") != bool(self.measurements or self.closeups):
            raise ValueError("only observe accepts nonempty evidence requests")
        if (self.kind == "propose") != bool(self.experiment):
            raise ValueError("only propose accepts an experiment")
        return self


class Review(Contract):
    camera: str | None = None
    source_frame: int | None = Field(default=None, ge=0)
    preference: Literal["candidate", "incumbent", "insufficient_evidence"]
    evidence: str = Field(min_length=1)


class VisualTurn(Contract):
    result: Review | Decision


class LocalReview(Review):
    assessment: str
    priority: str
    remaining_gain: Literal["meaningful", "marginal", "unknown"]
    round_number: int = Field(ge=1, strict=True)
    scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TextureResult(Contract):
    image_path: str | None


class SourceRead(Contract):
    observed_motion: str = Field(min_length=1)
    transition: str = Field(min_length=1)
    ambiguity: str = Field(min_length=1)
    distinguishing_observation: str = Field(min_length=1)


AGENT_ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)

SCHEMAS = {
    "method_engineer": MethodDraft,
    "scene_architect": Decision,
    "reviewer": Review,
    "visual": VisualTurn,
    "source": SourceRead,
    "texture": TextureResult,
}
PROMPTS = Path(__file__).parent / "prompts"


@cache
def _schema(model):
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


def _role_effort(config, role):
    return (
        config.architect_effort
        if role in {"scene_architect", "method_engineer"}
        else config.reviewer_effort
    )


def _matches_role(config, role, receipt):
    return (
        receipt.get("role") == role
        and receipt.get("model") == config.model
        and receipt.get("effort") == _role_effort(config, role)
        and receipt.get("transport", "cli") == config.transport
    )


def _materialize_response(response, receipt):
    if "received_value" in receipt:
        atomic_json(response, receipt["received_value"])
        receipt["response_sha256"] = digest(response)
        del receipt["received_value"]


def _saved_answer(config, role, directory, receipt):
    if not _matches_role(config, role, receipt):
        raise ValueError("saved agent response belongs to different review inputs")
    if config.transport == "responses":
        provider = receipt.get("provider") or {}
        if (provider.get("model"), provider.get("effort")) != (
            config.model,
            _role_effort(config, role),
        ):
            raise ValueError("saved response lacks the requested provider attestation")
    inputs = {
        **receipt.get("image_sha256", {}),
        str(directory / "prompt.md"): receipt.get("prompt_sha256"),
        str(directory / "schema.json"): receipt.get("schema_sha256"),
    }
    if any(not version or digest(Path(name)) != version for name, version in inputs.items()):
        raise ValueError("saved agent response belongs to different review inputs")
    response = directory / "response.json"
    received = receipt["state"] == "received"
    if received:
        _materialize_response(response, receipt)
    if receipt.get("response_sha256") != digest(response):
        raise ValueError("saved agent response changed")
    value = SCHEMAS[role].model_validate_json(response.read_bytes())
    if received:
        receipt["state"] = "completed"
        atomic_json(directory / "receipt.json", receipt)
    return value


def _packet_text(packet):
    return json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def _prompt_parts(role, packet):
    header = (PROMPTS / f"{role}.md").read_text().strip() + "\n\n"
    data = {k: v for k, v in packet.items() if v is not None}
    limit = 24000 if role in {"scene_architect", "visual"} else 12000
    for optional in ("examples", "supplemental", "appearance", "registration", None):
        body = _packet_text(data)
        if len((header + body).encode()) <= limit:
            return header, body, data
        data.pop(optional, None)
    raise ValueError(f"{role} evidence exceeds {limit} bytes")


def bounded_prompt(role, packet):
    header, body, _ = _prompt_parts(role, packet)
    return header + body


def _split_evidence(packet):
    rest = dict(packet)

    def take(*keys):
        chunk = {k: rest.pop(k) for k in keys if k in rest}
        return _packet_text(chunk) if chunk else ""

    context = (
        take("physics_fields", "tool_choices"),
        take("task", "recorded_instruction", "source_channels", "source_outcome"),
        take("first_image", "cameras", "native_finger_filters"),
    )
    feedback = take("feedback", "previous_proposal_error")
    return tuple(filter(None, context)), _packet_text(rest), feedback


def run_agent(
    config: Agents,
    role: Literal["method_engineer", "scene_architect", "reviewer", "texture", "source", "visual"],
    directory: Path,
    packet: dict,
    images: tuple[Path, ...] = (),
):
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / "receipt.json"
    response = directory / "response.json"
    schema = directory / "schema.json"
    prompt = directory / "prompt.md"
    transcript = directory / "events.jsonl"
    model = SCHEMAS[role]
    effort = _role_effort(config, role)
    schema_value = _schema(model)
    header, evidence, bounded = _prompt_parts(role, packet)
    prompt_text = header + evidence
    by_digest = {}
    for path in dict.fromkeys(images):
        by_digest.setdefault(digest(path), path)
    images = tuple(by_digest.values())
    image_hashes = {str(path): value for value, path in by_digest.items()}
    if receipt_path.is_file():
        receipt = saved(receipt_path)
        # A complete response can outlive a stricter local text validator.
        if receipt["state"] in {"completed", "received"} or (
            receipt["state"] == "failed"
            and receipt.get("response_sha256")
            and (receipt.get("provider") or {}).get("http_status") == 200
            and receipt.get("error", "").startswith("ValidationError:")
        ):
            if (
                prompt.read_text() != prompt_text
                or saved(schema) != schema_value
                or list(image_hashes.items()) != list(receipt["image_sha256"].items())
            ):
                raise ValueError("saved agent response belongs to different review inputs")
            return _saved_answer(config, role, directory, receipt)
        raise RuntimeError(receipt.get("error") or f"{role} session interrupted")

    atomic_json(schema, schema_value)
    prompt.write_text(prompt_text)
    timeout = max(config.timeout_s, 420) if role == "texture" else config.timeout_s
    receipt = dict(
        state="running",
        role=role,
        model=config.model,
        effort=effort,
        transport=config.transport,
        started=time.time(),
        timeout_s=timeout,
        prompt_sha256=digest(prompt),
        schema_sha256=digest(schema),
        image_sha256=image_hashes,
        prompt_bytes=prompt.stat().st_size,
    )
    atomic_json(receipt_path, receipt)
    started = time.monotonic()
    try:
        if config.transport == "responses":
            from demo2eval.refinement.responses import provider_limit, request

            if role == "texture":
                raise ValueError("texture generation requires the CLI image tool")
            context, current, feedback = _split_evidence(bounded)
            receipt["provider"] = telemetry = {}
            try:
                result, _ = request(
                    current,
                    images,
                    config.model,
                    effort,
                    timeout=timeout,
                    schema=schema_value,
                    developer=header,
                    context=context,
                    feedback=feedback,
                    new_images=bounded.get("feedback", {}).get("new_image_count", 0),
                    telemetry=telemetry,
                )
            except AGENT_ERRORS as error:
                telemetry["failure"] = provider_limit(str(error)) or type(error).__name__
                raise
            finally:
                receipt["cache_prefix"] = telemetry.pop("cache_prefix", None)
            receipt.update(
                state="received",
                received_value=result,
                elapsed_s=time.monotonic() - started,
            )
            atomic_json(receipt_path, receipt)
            _materialize_response(response, receipt)
        else:
            if not config.executable:
                raise ValueError("CLI agent needs an executable")
            receipt["cli"] = subprocess.check_output(
                [config.executable, "--version"],
                env=isolated_environment(dict(os.environ)),
                timeout=15,
                text=True,
            ).strip()
            argv = [
                config.executable,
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
            ]
            for feature in ("multi_agent", "unified_exec", "shell_tool", "plugins"):
                argv.extend(["--disable", feature])
            argv.extend(
                [
                    "--enable" if role == "texture" else "--disable",
                    "image_generation",
                    "--output-schema",
                    schema,
                    "--output-last-message",
                    response,
                ]
            )
            for image in images:
                argv.extend(["--image", image])
            with (
                prompt.open("rb") as src,
                transcript.open("wb") as log,
                (directory / "stderr.log").open("wb") as err,
            ):
                worker = spawn_process(
                    [*argv, "-"],
                    cwd=directory,
                    env=isolated_environment(dict(os.environ)),
                    stdin=src,
                    stdout=log,
                    stderr=err,
                )
                try:
                    if code := worker.wait(timeout=timeout):
                        raise RuntimeError(f"{role} CLI exited with code {code}")
                finally:
                    terminate_process(worker)

        value = model.model_validate_json(response.read_bytes())
        if any(digest(Path(p)) != h for p, h in receipt["image_sha256"].items()):
            raise ValueError("review image bytes changed during agent turn")
        receipt.update(state="completed", response_sha256=digest(response))
        return value
    except BaseException as error:
        if "received_value" not in receipt:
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
        if receipt["state"] == "completed" and transcript.is_file():
            transcript.unlink()
