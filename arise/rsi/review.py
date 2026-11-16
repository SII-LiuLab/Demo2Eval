"""Bounded independent expertise over explicitly selected fitting evidence."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from pydantic import Field

from arise.domain.contracts import Contract
from arise.domain.evaluation import MAX_REVIEW_IMAGES, AgentReview, ResourcePin
from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
from arise.runtime.config import resolve_document
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store

PROMPT = Path(__file__).with_name("prompts") / "expert-review.txt"
_TEXT = {".json", ".yaml", ".yml", ".txt", ".md", ".py"}


def select_fitting_review_inputs(root: Path, packet: dict, images: tuple[Path, ...]):
    """Attach explicitly referenced owned images, including a selected JSON's image list."""
    import copy

    packet = copy.deepcopy(packet)
    owner = (root / "agents" / packet["experiment"]).resolve()
    selected = {digest(Path(p)): Path(p) for p in images}
    image_names = []
    pattern = r"""(/[^\s"'<>]+\.(?:png|jpg|jpeg|webp|json))"""
    pending = list(dict.fromkeys(re.findall(pattern, packet.get("question", ""))))
    for name in pending:
        path = Path(name).resolve()
        if not path.is_relative_to(owner) or not path.is_file():
            continue
        if path.suffix.lower() == ".json" and path.stat().st_size <= 512 * 1024:
            document = json.loads(path.read_text())
            _fitting_only(document)
            if len(packet.setdefault("files", {})) < 8:
                packet["files"][str(path)] = digest(path)
                # Follow only image references in this explicitly selected owned JSON.
                image_names.extend(re.findall(pattern, json.dumps(document)))
        else:
            image_names.append(name)
    added = []
    for name in image_names:
        path = Path(name).resolve()
        if (
            len(selected) < MAX_REVIEW_IMAGES
            and path.is_relative_to(owner)
            and path.is_file()
            and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            and path.stat().st_size <= 20 * 1024**2
        ):
            sha = digest(path)
            if sha not in selected:
                selected[sha] = path
                added.append({"path": str(path), "sha256": sha})
    packet["owned_visual_additions"] = added
    return packet, tuple(selected.values())


class ReviewRequest(Contract):
    scope: str
    question: str = Field(min_length=8)
    images: tuple[ResourcePin, ...] = Field(default=(), max_length=MAX_REVIEW_IMAGES)
    labels: tuple[str, ...] = ()
    files: tuple[ResourcePin, ...] = Field(default=(), max_length=8)
    context: dict = Field(default_factory=dict)


def _encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _fitting_only(value):
    if isinstance(value, dict):
        if value.get("split", "fit") != "fit" or value.get("final_test") is True:
            raise ValueError("expert review accepts fitting evidence only")
        for key, child in value.items():
            if key in {"validation", "test", "held_out", "heldout"} and isinstance(
                child, (dict, list)
            ):
                raise ValueError("held-out observations cannot enter an expert fitting packet")
            _fitting_only(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _fitting_only(child)


def _schema(packet=None, image_versions=None, *, actionable=False):
    value = AgentReview.model_json_schema()
    value["required"] = list(value["properties"])
    for field in value["properties"].values():
        field.pop("default", None)
    if packet is not None:
        references = set(packet.get("evidence", ())) | set(packet.get("files", {}))
        references.update("image:" + sha for sha in (image_versions or {}).values() if sha)
        value["properties"]["scope"]["enum"] = [str(packet.get("scope", ""))]
        value["properties"]["evidence"]["items"] = {"type": "string", "enum": sorted(references)}
    if actionable:
        value["properties"]["assessment"] = {"type": "string", "minLength": 40, "maxLength": 3000}
        value["properties"]["intervention"] = {"$ref": "#/$defs/ReviewIntervention"}
    return value


def _validate_review(value, packet, references, *, actionable=False, directory=None):
    review = AgentReview.model_validate(value)
    if actionable and (
        not review.assessment or len(review.assessment.strip()) < 40 or review.intervention is None
    ):
        raise ValueError(
            "Lead review needs preserved facts, bottleneck and an executable intervention"
        )
    if review.scope != packet["scope"]:
        raise ValueError("reviewer changed the evidence scope")
    if not review.evidence or not set(review.evidence) <= references:
        raise ValueError("expert review must cite only supplied fitting references")
    if (
        (
            not review.root_causes
            and (review.verdict != "insufficient-evidence" or not review.unknowns)
        )
        or len({item.strip().casefold() for item in review.hypotheses if item.strip()}) < 2
        or not review.expected_impact
        or len(review.next_test.strip()) < 8
        or not review.applicability
    ):
        raise ValueError(
            "expert review needs causes, competing explanations, impact and a scoped test"
        )
    if review.method_question is not None and len(review.method_question.strip()) < 8:
        raise ValueError("a method opportunity must state a reusable research question")
    if directory is not None and review.intervention and review.intervention.proposal:
        proposed = Path(review.intervention.proposal).resolve()
        if not proposed.is_relative_to(directory.resolve()) or not proposed.is_file():
            raise ValueError("expert intervention proposal must be an existing owned artifact")
    if review.intervention and review.intervention.tool_plan:
        from arise.rsi.tools import ARGUMENTS

        for step in review.intervention.tool_plan:
            if step.name not in ARGUMENTS:
                raise ValueError("expert plan names an unregistered owner tool: " + step.name)
            ARGUMENTS[step.name].model_validate(json.loads(step.arguments_json))
    if actionable and review.intervention and not review.intervention.tool_plan:
        raise ValueError("lead expert checkpoint needs a schema-valid tool_plan for the owner")
    return review


def review_counts(rows):
    """Scientific feedback and failed transport have separate, retained allowances."""
    terminal = {v["review_id"]: v for kind, v in rows if kind == "review_result"}
    requested = {v["review_id"] for kind, v in rows if kind == "review_requested"}
    technical = sum(terminal.get(rid, {}).get("failure_kind") == "technical" for rid in requested)
    return {
        "requested": sum(kind == "review_requested" for kind, _ in rows),
        "used": len(requested) - technical,
        "technical": technical,
    }


def review_fitting(root, session, packet, *, retry_technical=False, **options):
    """Retry a settled technical failure once within its original recorded lease."""
    from arise.rsi.expert import snapshot_review_inputs

    packet = snapshot_review_inputs(Path(root).resolve(), packet)
    result = _review_fitting_once(root, session, packet, retry_technical=retry_technical, **options)
    if (
        retry_technical
        and result.get("state") == "failed"
        and result.get("failure_kind") == "technical"
        and not result.get("cached")
    ):
        result = _review_fitting_once(root, session, packet, retry_technical=True, **options)
    return result


def _review_fitting_once(
    root: Path,
    session,
    packet: dict,
    *,
    images: tuple[Path, ...] = (),
    deadline_unix_s: float | None = None,
    max_seconds: float = 7200,
    max_calls: int | None = None,
    diagnostics=None,
    retry_technical: bool = False,
    prior_experiments: tuple[str, ...] = (),
) -> dict:
    """The caller selects fitting facts and already-authorized images; no file discovery."""
    root = root.resolve()
    from arise.rsi.expert import compact_review_packet, snapshot_review_inputs

    admission_error = None
    try:
        _fitting_only(packet)
    except (ValueError, TypeError) as error:
        admission_error = str(error)
    if admission_error is None:
        packet = compact_review_packet(root, packet)
    packet = snapshot_review_inputs(root, packet)
    if diagnostics is not None:
        packet = {
            **packet,
            "evidence": [
                *packet.get("evidence", ()),
                "managed-diagnostics:" + str(packet.get("scope", "")),
            ],
        }
    payload = _encoded(packet)
    experiment = packet.get("experiment", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", experiment):
        raise ValueError("expert review requires a valid parent experiment identity")
    entities = tuple(dict.fromkeys((*prior_experiments, experiment)))
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", e) for e in entities):
        raise ValueError("invalid host review lineage")
    config = session.config
    actionable = type(session) is CodexSession
    configuration = config.model_dump(mode="json")
    configuration.pop("workspace", None)
    paths = tuple(Path(path).resolve() for path in images)
    from arise.rsi.expert import DiagnosticBridge, resource_versions

    resources = resource_versions(packet)
    snapshot_index = packet.get("input_snapshot", {}).get("index")
    if snapshot_index:
        path = Path(snapshot_index["path"])
        if not path.is_file() or digest(path) != snapshot_index["sha256"]:
            raise ValueError("review snapshot index changed")
        resources[str(path)] = snapshot_index["sha256"]
    image_versions = {str(p): digest(p) if p.is_file() else None for p in paths}
    files = packet.get("files", {})
    file_versions = (
        {str(name): digest(Path(name)) if Path(name).is_file() else None for name in files}
        if isinstance(files, dict) and len(files) <= 8
        else {}
    )
    prompt_bytes = PROMPT.read_bytes()
    prompt_sha = hashlib.sha256(prompt_bytes).hexdigest()
    definition = {
        "packet": packet,
        "images": image_versions,
        "files": file_versions,
        "configuration": configuration,
        "max_seconds": max_seconds,
        "diagnostics_enabled": diagnostics is not None,
        "prompt_sha256": prompt_sha,
        "protocol_sha256": digest(Path(__file__)),
        "schema": _schema(packet, image_versions, actionable=actionable),
    }
    identity = hashlib.sha256(_encoded(definition)).hexdigest()
    directory = root / "agents" / f"{experiment}-review-{identity[:16]}"
    directory.mkdir(parents=True, exist_ok=True)
    controller = directory / ".review-controller"
    controller.mkdir(exist_ok=True)
    prompt_snapshot = controller / "expert-prompt.txt"
    if prompt_snapshot.exists():
        if digest(prompt_snapshot) != prompt_sha:
            raise ValueError("archived expert prompt changed")
    else:
        prompt_snapshot.write_bytes(prompt_bytes)

    def event(kind, detail):
        with Store(root / "ledger.sqlite") as store:
            return store.event(experiment, kind, {"review_id": identity, **detail})

    def failed(error, *, state="failed", details=None):
        integrity = any(word in str(error).lower() for word in ("changed", "hash", "protected"))
        result = {
            "review_id": identity,
            "state": state,
            "error": str(error)[:1000],
            "cached": False,
            "failure_kind": "integrity" if integrity else "technical",
            "scope": "Expert advice unavailable; continue the parent or other work",
        }
        if details:
            result.update(
                {
                    k: details[k]
                    for k in ("session", "elapsed_s", "usage", "guard_changes")
                    if k in details
                }
            )
        event("review_result", result)
        return result

    try:
        with control_lock(controller, persistent=True):
            with Store(root / "ledger.sqlite") as store:
                rows = [
                    (r["kind"], json.loads(r["detail"]))
                    for r in store.db.execute(
                        "SELECT kind,detail FROM events WHERE entity IN ("
                        + ",".join("?" for _ in entities)
                        + ") AND kind IN ('review_requested','review_result') ORDER BY id",
                        entities,
                    )
                ]
            matching = [(kind, value) for kind, value in rows if value.get("review_id") == identity]
            cached = next(
                (value for kind, value in reversed(matching) if kind == "review_result"), None
            )
            attempts = [v for k, v in matching if k == "review_requested"]
            retrying = bool(
                cached is not None
                and retry_technical
                and cached.get("failure_kind") == "technical"
                and cached.get("state") == "failed"
                and len(attempts) < 2
                and attempts
                and attempts[0].get("lease_deadline_unix_s", 0) > time.time()
            )
            if cached is not None and not retrying:
                event("review_cache_hit", {"state": cached["state"]})
                return {**cached, "cached": True}
            if matching and cached is None:
                if type(session) is CodexSession:
                    try:
                        session.recover(directory.name)
                    except (ValueError, RuntimeError, OSError) as error:
                        return failed(error)
                return failed("interrupted review is retained; do not repeat its unresolved call")
            with Store(root / "ledger.sqlite") as store, store.db:
                store.db.execute("BEGIN IMMEDIATE")
                # Failed transport/format attempts remain paid records, not accepted
                # scientific feedback. Legacy failures retain their original reservation.
                counts = review_counts(rows)
                used, technical = counts["used"], counts["technical"]
                admitted = retrying or max_calls is None or 0 <= used < max_calls
                if not retrying and max_calls is not None and technical >= max(2, max_calls):
                    admitted = False
                lease_deadline = (
                    attempts[0]["lease_deadline_unix_s"] if retrying else time.time() + max_seconds
                )
                if deadline_unix_s is not None:
                    lease_deadline = min(lease_deadline, deadline_unix_s)
                if admitted:
                    store.db.execute(
                        "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                        (
                            experiment,
                            "review_requested",
                            time.time(),
                            json.dumps(
                                {
                                    "review_id": identity,
                                    "definition": definition,
                                    "packet_sha256": hashlib.sha256(payload).hexdigest(),
                                    "lease_deadline_unix_s": lease_deadline,
                                    "attempt": len(attempts) + 1,
                                    "technical_retry": retrying,
                                }
                            ),
                        ),
                    )
            if not admitted:
                event("review_deferred", {"reason": "expert call allowance exhausted"})
                return failed("expert call allowance exhausted", state="unavailable")
            try:
                if admission_error:
                    raise ValueError(admission_error)
                if len(payload) > 32768 or packet.get("split") != "fit":
                    raise ValueError("review packet must be explicit fitting JSON within 32 KiB")
                _fitting_only(packet)
                if not packet.get("scope") or len(str(packet.get("question", ""))) < 8:
                    raise ValueError("review needs an evidence scope and a research question")
                if not isinstance(files, dict) or len(files) > 8:
                    raise ValueError("review files must be an explicit bounded path/hash mapping")
                protected_files = []
                for name, sha in files.items():
                    path = Path(name)
                    if (
                        not path.is_absolute()
                        or path.suffix.lower() not in _TEXT
                        or not path.is_file()
                        or path.stat().st_size > 8 * 1024 * 1024
                        or file_versions.get(name) != sha
                    ):
                        raise ValueError(
                            "review fitting text/code file is unbound, changed or oversized"
                        )
                    protected_files.append(path)
                if any(image_versions[str(p)] is None for p in paths):
                    raise ValueError("selected review image is missing")
                if not 0 < max_seconds <= 7200:
                    raise ValueError("expert review lease must be within 7200 seconds")
                deadline = lease_deadline
                if deadline <= time.time():
                    return failed(
                        "expert review budget exhausted before launch", state="unavailable"
                    )
                if type(session) is CodexSession:
                    if session.root != root:
                        raise ValueError("reviewer must share the parent's workbench ledger")
                    from arise.rsi.session import SceneSession

                    previous = next(
                        (
                            v
                            for kind, v in reversed(rows)
                            if kind == "review_result"
                            and v.get("state") == "completed"
                            and v.get("report")
                            and v.get("session")
                        ),
                        None,
                    )
                    parent = Path(previous["report"]).parent if previous else None
                    if parent and not parent.resolve().is_relative_to((root / "agents").resolve()):
                        raise ValueError("expert continuation belongs to another workbench")
                    session = SceneSession(
                        root,
                        config.model_copy(
                            update={
                                "workspace": None,
                                "timeout_s": max_seconds,
                                "startup_timeout_s": min(config.startup_timeout_s, max_seconds),
                                "idle_timeout_s": min(max(config.idle_timeout_s, 900), max_seconds),
                                "network_timeout_s": min(
                                    max(config.network_timeout_s, 900), max_seconds
                                ),
                            }
                        ),
                        **({"resume_from": parent.name} if parent else {}),
                        accept_action=lambda value: "verdict" in value,
                        validate_action=lambda value: _validate_review(
                            value, packet, references, actionable=True, directory=directory
                        ),
                        role_instruction="You are the lead expert consultant. Deliver one "
                        "AgentReview checkpoint as soon as the leading causal decision, preserved "
                        "work and executable next action are supported. Do not wait to solve the "
                        "whole reconstruction or exhaust optional metrology before delivering. "
                        "The checkpoint must include a concrete intervention and uncertainty. "
                        "The host validates it and returns control to the same scene owner.",
                    )
                    if parent:
                        event(
                            "review_continuation",
                            {
                                "previous_review": previous["review_id"],
                                "parent_entity": parent.name,
                                "session": previous["session"],
                                "scope": "Same owner/expert; current evidence governs. "
                                "Original quota, deadline and cost retained.",
                            },
                        )
                staged = stage_review_images(paths, directory)
                if any(digest(p) != image_versions[str(p)] for p in paths):
                    raise ValueError("selected review image changed while staging")
                references = set(packet.get("evidence", ())) | set(files)
                image_refs = ["image:" + image_versions[str(p)] for p in paths]
                references.update(image_refs)
                if not references or any(not isinstance(ref, str) for ref in references):
                    raise ValueError("review requires explicit fitting evidence references")
                packet_file, schema_file, output = (
                    directory / name for name in ("packet.json", "schema.json", "review.json")
                )
                packet_file.write_bytes(payload)
                schema_file.write_text(json.dumps(definition["schema"]))
                if retrying and output.exists():
                    output.rename(directory / f"review-attempt-{len(attempts)}.json")
                prompt = (
                    prompt_bytes.decode()
                    + "\nFitting packet:\n"
                    + payload.decode()
                    + "\nAttached images:\n"
                    + json.dumps(
                        [
                            {"reference": ref, "path": str(path)}
                            for ref, path in zip(image_refs, staged, strict=True)
                        ]
                    )
                )
                if retrying:
                    prompt += (
                        "\nThe previous attempt ended with a technical error: "
                        + cached["error"]
                        + ". Reuse its owned calculations and finish the structured report. "
                        "The original lease and all prior costs remain in force."
                    )
                protected = (
                    prompt_snapshot,
                    packet_file,
                    schema_file,
                    *protected_files,
                    *paths,
                    *staged,
                    *(Path(p) for p in resources),
                )
                if diagnostics is not None:
                    import shlex
                    import sys

                    prompt += (
                        "\nManaged exploration: use the pinned tool_catalog. Write an owned JSON "
                        'of the form {"operation":"tool",'
                        '"tool":{"name":OPERATION,"arguments":{...}}}. '
                        "Tools marked managed_tool can inspect, retrieve, generate or edit assets, "
                        "prepare/refine appearance and test owned alternatives "
                        "through the same host. "
                        "Unavailable resources are reported, never acquired implicitly. "
                        "Owner_intervention entries need a structured handoff for method "
                        "development/adoption, not a nested controller. "
                        "For native diagnostics you may also use operation "
                        "inspect/response/replay/fit_response and optional until_s. "
                        "An alternative may include "
                        "source plus source_basis; the host preserves hardware/reset/task and "
                        "requires an owned plant-role proposal. An effective replay snapshot "
                        "cannot be silently treated as an identified plant. The host "
                        "checks "
                        "admitted resources. Never edit the original candidate. Then run "
                        + shlex.join(
                            [
                                sys.executable,
                                "-m",
                                "arise.rsi.session",
                                "submit",
                                "--directory",
                                str(directory),
                                "--action",
                                "REQUEST_JSON",
                            ]
                        )
                        + ". Poll that same process until its result. At most four native "
                        "probes (native.*, control.fit, initialization/calibration through tool); "
                        "asset/CPU "
                        "exploration does not consume that allowance. All operations retain "
                        "the original experiment time/cost and review lease. Busy GPU tools "
                        "defer; choose useful other work. No direct GPU process. "
                        "Inspect produced images with view_image. Return useful artifact paths "
                        "in your intervention; the owner must copy/adopt and assess them. "
                        " Cite managed-diagnostics:"
                        + str(packet["scope"])
                        + " for new native results. diagnostics/index.json records their receipts."
                    )
                with DiagnosticBridge(root, directory, experiment, diagnostics) as bridge:
                    if diagnostics is not None:
                        session.managed_wait = bridge.managed_wait
                    response = session.run(
                        directory.name,
                        directory,
                        prompt,
                        protected,
                        images=staged,
                        deadline_unix_s=deadline,
                        output=output,
                        schema=schema_file,
                    )
                    if getattr(session, "persistent", False):
                        checkpoint = response.get("transport") == "persistent-scene-action"
                        session.close({"state": "expert_checkpoint_accepted"})
                        rows = session._previous(directory.name)
                        if rows:
                            receipt = json.loads(rows[-1]["detail"])
                            response = {
                                **response,
                                **{k: receipt.get(k) for k in ("session", "elapsed_s", "usage")},
                                "cli_state": receipt.get("state"),
                                "completion_basis": "verified-interactive-checkpoint"
                                if checkpoint
                                else "terminal",
                            }
                            if any(
                                word in str(receipt.get("error", "")).lower()
                                for word in ("protected", "frozen", "changed")
                            ):
                                response.update(completed=False, error=receipt["error"])
                if not response.get("completed"):
                    return failed(
                        response.get("error") or "expert reviewer did not complete",
                        details=response,
                    )
                if not output.is_file() or output.stat().st_size > 32768:
                    raise ValueError("expert reviewer needs one bounded structured report")
                if digest(prompt_snapshot) != prompt_sha:
                    raise ValueError("archived expert prompt changed")
                if any(digest(p) != image_versions[str(p)] for p in paths) or any(
                    digest(Path(p)) != sha for p, sha in {**files, **resources}.items()
                ):
                    raise ValueError("review fitting evidence changed during execution")
                review = _validate_review(
                    json.loads(output.read_text()),
                    packet,
                    references,
                    actionable=actionable,
                    directory=directory,
                )
                result = {
                    "review_id": identity,
                    "state": "completed",
                    "review": review.model_dump(mode="json"),
                    "cached": False,
                    "report": str(output),
                    "report_sha256": digest(output),
                    "session": response.get("session"),
                    "elapsed_s": response.get("elapsed_s"),
                    "usage": response.get("usage"),
                    "cli_state": response.get("cli_state"),
                    "completion_basis": response.get("completion_basis", "terminal"),
                    "scope": "Independent fitting advice only; adoption, execution and measured "
                    "benefit remain separate",
                }
                index = directory / "diagnostics/index.json"
                if index.is_file():
                    result["diagnostics"] = {"index": str(index), "sha256": digest(index)}
                produced = []
                if index.is_file():
                    produced.append(index)
                    for receipt in json.loads(index.read_text()):
                        for name, sha in (
                            receipt.get("result", {}).get("artifact_versions", {}).items()
                        ):
                            path = Path(name).resolve()
                            if (
                                path.is_relative_to(directory.resolve())
                                and path.is_file()
                                and path.stat().st_size <= 32 * 1024**2
                                and digest(path) == sha
                            ):
                                produced.append(path)
                for folder in (directory, directory / "review", directory / "analysis"):
                    if not folder.exists():
                        continue
                    for path in folder.iterdir():
                        if (
                            path.is_file()
                            and path.suffix
                            in {
                                ".py",
                                ".json",
                                ".npz",
                                ".csv",
                                ".png",
                                ".jpg",
                                ".yaml",
                                ".yml",
                                ".md",
                                ".txt",
                            }
                            and path.name not in {"packet.json", "schema.json", "review.json"}
                            and not re.match(r"^\d{2}-[0-9a-f]{12}\.", path.name)
                            and path.stat().st_size <= 32 * 1024**2
                        ):
                            produced.append(path)
                result["artifacts"] = {str(p): digest(p) for p in dict.fromkeys(produced[:128])}
                event("review_result", result)
                return result
            except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
                return failed(error)
    except BlockingIOError:
        event("review_deferred", {"reason": "the identical review is already owned"})
        return {
            "review_id": identity,
            "state": "unavailable",
            "cached": True,
            "error": "the identical review is already owned",
        }


def run_review(
    workbench: Path,
    agent: Path,
    source: Path,
    experiment: str,
    *,
    allow_images: bool,
    deadline_unix_s: float | None = None,
) -> dict:
    request = ReviewRequest.model_validate_json(source.read_text())
    _fitting_only(request.context)
    if request.images and not allow_images:
        raise ValueError("image review needs explicit selected-image authorization")
    if len(request.labels) != len(request.images):
        raise ValueError("each reviewed image requires its own source/candidate identity")
    paths = tuple((source.parent / pin.path).resolve() for pin in request.images)
    if any(
        not p.is_file() or digest(p) != pin.sha256
        for p, pin in zip(paths, request.images, strict=True)
    ):
        raise ValueError("selected review images changed")
    packet = {
        **request.context,
        "experiment": experiment,
        "scope": request.scope,
        "question": request.question,
        "split": "fit",
        "evidence": list(dict.fromkeys([*request.context.get("evidence", ()), *request.labels])),
        "files": {str((source.parent / pin.path).resolve()): pin.sha256 for pin in request.files},
    }
    session = CodexSession(workbench, CodexConfig.model_validate(resolve_document(agent)[0]))
    return review_fitting(workbench, session, packet, images=paths, deadline_unix_s=deadline_unix_s)


def review_experience(root: Path, source_ids=None) -> list[dict]:
    """Only fitting advice enters learning; each entry retains its original version binding."""
    latest = {}
    with Store(root / "ledger.sqlite") as store:
        for row in store.db.execute(
            "SELECT detail FROM events WHERE kind='review_experience' ORDER BY id"
        ):
            value = json.loads(row[0])
            if value.get("split") != "fit" or not value.get("learning"):
                continue
            if source_ids is not None and value.get("source_identity") not in source_ids:
                continue
            latest[value["entry"]["key"]] = value["entry"]
    return list(latest.values())


class ReviewTrail:
    """Advice, decisions and observations stay separate from measured causal benefit."""

    def __init__(
        self,
        root,
        experiment,
        directory,
        *,
        method=None,
        learning=True,
        source_identity=None,
        limits=None,
        conditions=None,
    ):
        self.root, self.experiment, self.directory = root, experiment, directory
        self.method, self.learning, self.source_identity = method, learning, source_identity
        self.ledger = root / "ledger.sqlite"
        self.memory = None
        self.limits = limits
        self.conditions = conditions or {}

    def rows(self, kind):
        from arise.rsi.memory import fitting_lineage

        entities = (
            [self.experiment]
            if kind == "review_playbook_snapshot"
            else fitting_lineage(self.ledger, self.experiment)
        )
        with Store(self.ledger) as store:
            return [
                json.loads(r[0])
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE entity IN ("
                    + ",".join("?" for _ in entities)
                    + ") AND kind=? ORDER BY id",
                    (*entities, kind),
                )
            ]

    def event(self, kind, value):
        with Store(self.ledger) as store:
            return store.event(self.experiment, kind, value)

    def snapshot(self):
        from arise.rsi.methods import experience

        saved = self.rows("review_playbook_snapshot")
        if saved:
            value = saved[0]
            if value["sha256"] != experience.identity(value["entries"]) or value[
                "retriever_sha256"
            ] != digest(Path(experience.__file__)):
                raise ValueError("frozen expert experience snapshot changed")
        else:
            entries = review_experience(self.root) if self.learning else []
            value = {
                "entries": entries[-128:],
                "method": self.method,
                "retriever": experience.RETRIEVER,
                "retriever_sha256": digest(Path(experience.__file__)),
            }
            value["sha256"] = experience.identity(value["entries"])
            self.event("review_playbook_snapshot", value)
        self.memory = value
        return value["sha256"]

    def brief(self, query=""):
        from arise.rsi.methods import experience

        if self.memory is None:
            self.snapshot()
        selected = experience.retrieve(
            self.memory["entries"],
            query,
            max_entries=4,
            byte_limit=6000,
            conditions=self.conditions,
        )
        complete = [r for r in self.rows("review_result") if r.get("state") == "completed"]
        advice = complete[-1] if complete else None
        observations = []
        for row in self.rows("review_action_outcome")[-2:]:
            facts = row["feedback"]
            observations.append(
                {
                    "review_id": row["review_id"],
                    "action_event": row["action_event"],
                    "run": facts.get("run"),
                    "measurement_valid": facts.get("measurement_valid"),
                    "comparison": facts.get("recursion", {}).get("progress_comparison"),
                    "causal_benefit": None,
                }
            )
        result = {
            "advice": advice,
            "decisions": self.rows("review_decision")[-2:],
            "observations": observations,
            "experience_snapshot": self.memory["sha256"],
            "experience": selected,
            "scope": "Fitting expert hypotheses; reading or adopting advice proves no benefit.",
            "last_attempt": (
                {k: self.rows("review_result")[-1].get(k) for k in ("review_id", "state", "error")}
                if self.rows("review_result")
                else None
            ),
            "deferred": self.rows("review_deferred")[-1:],
            "allowance": {
                "limits": self.limits,
                "used_requests": len({r["review_id"] for r in self.rows("review_requested")}),
                "counts": review_counts(
                    [("review_requested", v) for v in self.rows("review_requested")]
                    + [("review_result", v) for v in self.rows("review_result")]
                ),
                "continuation": "Cached failures are not retried; "
                "retain the parent or choose other work.",
            },
        }
        if len(_encoded(result)) > 14000 and advice:
            result["advice"] = {
                "review_id": advice["review_id"],
                "report": advice.get("report"),
                "review": {
                    k: advice["review"].get(k)
                    for k in (
                        "assessment",
                        "intervention",
                        "root_causes",
                        "next_test",
                        "method_question",
                        "unknowns",
                    )
                },
            }
            if len(_encoded(result)) > 14000:
                result["advice"] = {
                    "review_id": advice["review_id"],
                    "report": advice.get("report"),
                }
        if selected:
            self.event(
                "review_experience_retrieved",
                {
                    "snapshot": self.memory["sha256"],
                    "entries": [e["key"] for e in selected],
                    "applied": None,
                    "causal_benefit": None,
                },
            )
        return result

    def write(self):
        value = self.brief()
        path = self.directory / "expert-review.json"
        path.write_text(json.dumps(value, indent=2, allow_nan=False))

    def choose(self, action, turn):
        reviews = [r for r in self.rows("review_result") if r.get("state") == "completed"]
        explicit = action.review_decision
        decisions = self.rows("review_decision")
        if explicit is None:
            active = decisions[-1] if decisions else None
            if (
                active
                and active["decision"] in {"adopt", "partial"}
                and active["route"] == action.route
            ):
                return self._link(active["review_id"], action, turn)
            if not reviews or any(d["review_id"] == reviews[-1]["review_id"] for d in decisions):
                return None
            value = {
                "review_id": reviews[-1]["review_id"],
                "decision": "defer",
                "reason": action.rationale,
                "route": action.route,
                "turn": turn,
            }
            self.event("review_decision", value)
            self.write()
            return None
        match = next((r for r in reviews if r["review_id"] == explicit.review_id), None)
        if match is None:
            raise ValueError("review decision references no completed review in this experiment")
        value = {**explicit.model_dump(), "route": action.route, "turn": turn}
        self.event("review_decision", value)
        self._remember(match, value)
        if (
            explicit.decision in {"adopt", "partial"}
            and self.learning
            and match["review"].get("method_question")
        ):
            from arise.rsi.opportunities import MethodOpportunity

            review = match["review"]
            proposal = MethodOpportunity(
                kind="review-hypothesis",
                family=review["method_question"],
                component=review.get("component") or "cross-layer",
                observation="Expert hypothesis, not a measured verdict: "
                + " ".join(review["root_causes"] or review["hypotheses"]),
                evidence=tuple([f"review:{match['review_id']}", *review["evidence"]][:12]),
                proposed_test=review["next_test"],
                applicability="; ".join(review["applicability"]),
            )
            self.event(
                "method_opportunity",
                {
                    "opportunity": proposal.model_dump(mode="json"),
                    "review_id": match["review_id"],
                    "review_decision": value,
                    "support_kind": "advisory",
                    "split": "fit",
                    "method": self.method,
                    "causal_benefit": None,
                },
            )
        self.write()
        return (
            self._link(match["review_id"], action, turn) if explicit.decision != "reject" else None
        )

    def _link(self, identity, action, turn):
        value = {
            "review_id": identity,
            "turn": turn,
            "route": action.route,
            "action": action.model_dump(mode="json"),
            "method": self.method,
            "scope": "Chosen action, not proof of execution or benefit",
        }
        return self.event("review_action", value)

    def outcome(self, action_event, feedback):
        try:
            self._outcome(action_event, feedback)
        except (ValueError, TypeError, KeyError, OSError) as error:
            self.event(
                "review_processing_error",
                {"stage": "outcome", "action_event": action_event, "error": str(error)[:1000]},
            )

    def _outcome(self, action_event, feedback):
        if action_event is None:
            return
        with Store(self.ledger) as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE id=?", (action_event,)
            ).fetchone()
        action = json.loads(row[0])
        if feedback.get("final_test") or feedback.get("split") in {"validation", "test"}:
            return
        from arise.rsi.brief import fitting_feedback

        observation = fitting_feedback(feedback)
        value = {
            "review_id": action["review_id"],
            "action_event": action_event,
            "feedback": observation,
            "method": self.method,
            "causal_benefit": None,
            "scope": "Observed fitting result after a linked action; advice causality unisolated",
        }
        result_event = self.event("review_action_outcome", value)
        match = next(
            r
            for r in self.rows("review_result")
            if r.get("state") == "completed" and r["review_id"] == action["review_id"]
        )
        decision = next(
            d
            for d in reversed(self.rows("review_decision"))
            if d["review_id"] == action["review_id"]
        )
        self._remember(match, decision, result_event, observation)
        self.write()

    def _remember(self, response, decision, result_event=None, observation=None):
        try:
            self._remember_entry(response, decision, result_event, observation)
        except (ValueError, TypeError, KeyError, OSError) as error:
            self.event(
                "review_processing_error",
                {
                    "review_id": response.get("review_id"),
                    "stage": "experience",
                    "error": str(error)[:1000],
                    "causal_benefit": None,
                },
            )

    def _remember_entry(self, response, decision, result_event=None, observation=None):
        if not self.learning:
            return
        from arise.rsi.methods import experience
        from arise.rsi.methods.config import Experience

        review = response["review"]
        evidence = [
            f"review:{response['review_id']}",
            f"decision:{self.experiment}:{decision['turn']}",
        ]
        if result_event is not None:
            evidence.append(f"event:{result_event}")
        limits = (
            "Expert hypothesis; no native/SR certification or advice-specific causal benefit. "
            f"Decision {decision['decision']}: {decision['reason']}. "
            f"Method binding: {self.method}. " + " ".join(review.get("unknowns", ()))
        )
        if observation:
            comparison = observation.get("recursion", {}).get("progress_comparison", {})
            limits += (
                f" Linked fitting observation only: improvement={comparison.get('improved')}; "
                "effect attribution remains unknown."
            )
        value = Experience(
            key="expert:" + response["review_id"],
            version="review:" + experience.identity([decision, result_event, observation]),
            context="Observed symptoms and candidate causes: "
            + " ".join(review["defects"] + review["root_causes"] + review["hypotheses"])
            + " Research question: "
            + (review.get("method_question") or "not yet identified"),
            applicability=tuple(review["applicability"]),
            conditions=self.conditions,
            procedure=review["next_test"],
            evidence=tuple(evidence),
            limits=limits,
            outcome="unmeasured",
            program=self.method["version"] if self.method else None,
        ).model_dump(mode="json")
        self.event(
            "review_experience",
            {
                "entry": value,
                "split": "fit",
                "learning": True,
                "source_identity": self.source_identity,
                "method": self.method,
                "review_id": response["review_id"],
            },
        )
