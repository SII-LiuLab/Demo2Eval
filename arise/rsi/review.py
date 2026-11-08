"""Bounded independent expertise over explicitly selected fitting evidence."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from pydantic import Field

from arise.domain.contracts import Contract
from arise.domain.evaluation import AgentReview, ResourcePin
from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
from arise.runtime.config import resolve_document
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store

PROMPT = Path(__file__).with_name("prompts") / "expert-review.txt"
_TEXT = {".json", ".yaml", ".yml", ".txt", ".md", ".py"}


class ReviewRequest(Contract):
    scope: str
    question: str = Field(min_length=8)
    images: tuple[ResourcePin, ...] = Field(default=(), max_length=10)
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


def _schema():
    value = AgentReview.model_json_schema()
    value["required"] = list(value["properties"])
    for field in value["properties"].values():
        field.pop("default", None)
    return value


def _validate_review(value, packet, references):
    review = AgentReview.model_validate(value)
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
    return review


def review_fitting(
    root: Path,
    session,
    packet: dict,
    *,
    images: tuple[Path, ...] = (),
    deadline_unix_s: float | None = None,
    max_seconds: float = 60,
    max_calls: int | None = None,
) -> dict:
    """The caller selects fitting facts and already-authorized images; no file discovery."""
    root = root.resolve()
    payload = _encoded(packet)
    experiment = packet.get("experiment", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", experiment):
        raise ValueError("expert review requires a valid parent experiment identity")
    config = session.config
    configuration = config.model_dump(mode="json")
    configuration.pop("workspace", None)
    paths = tuple(Path(path).resolve() for path in images)
    image_versions = {str(p): digest(p) if p.is_file() else None for p in paths}
    files = packet.get("files", {})
    file_versions = (
        {str(name): digest(Path(name)) if Path(name).is_file() else None for name in files}
        if isinstance(files, dict) and len(files) <= 8
        else {}
    )
    definition = {
        "packet": packet,
        "images": image_versions,
        "files": file_versions,
        "configuration": configuration,
        "max_seconds": max_seconds,
        "prompt_sha256": digest(PROMPT),
        "protocol_sha256": digest(Path(__file__)),
        "schema": _schema(),
    }
    identity = hashlib.sha256(_encoded(definition)).hexdigest()
    directory = root / "agents" / f"{experiment}-review-{identity[:16]}"
    directory.mkdir(parents=True, exist_ok=True)
    controller = directory / ".review-controller"
    controller.mkdir(exist_ok=True)

    def event(kind, detail):
        with Store(root / "ledger.sqlite") as store:
            return store.event(experiment, kind, {"review_id": identity, **detail})

    def failed(error, *, state="failed"):
        result = {
            "review_id": identity,
            "state": state,
            "error": str(error)[:1000],
            "cached": False,
            "scope": "Expert advice unavailable; continue the parent or other work",
        }
        event("review_result", result)
        return result

    try:
        with control_lock(controller, persistent=True):
            with Store(root / "ledger.sqlite") as store:
                rows = [
                    (r["kind"], json.loads(r["detail"]))
                    for r in store.db.execute(
                        "SELECT kind,detail FROM events WHERE entity=? AND "
                        "kind IN ('review_requested','review_result') ORDER BY id",
                        (experiment,),
                    )
                ]
            matching = [(kind, value) for kind, value in rows if value.get("review_id") == identity]
            cached = next(
                (value for kind, value in reversed(matching) if kind == "review_result"), None
            )
            if cached is not None:
                event("review_cache_hit", {"state": cached["state"]})
                return {**cached, "cached": True}
            if matching:
                if type(session) is CodexSession:
                    try:
                        session.recover(directory.name)
                    except (ValueError, RuntimeError, OSError) as error:
                        return failed(error)
                return failed("interrupted review is retained; do not repeat its unresolved call")
            with Store(root / "ledger.sqlite") as store, store.db:
                store.db.execute("BEGIN IMMEDIATE")
                used = store.db.execute(
                    "SELECT COUNT(*) FROM events WHERE entity=? AND kind='review_requested'",
                    (experiment,),
                ).fetchone()[0]
                admitted = max_calls is None or 0 <= used < max_calls <= 3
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
                                }
                            ),
                        ),
                    )
            if not admitted:
                event("review_deferred", {"reason": "expert call allowance exhausted"})
                return failed("expert call allowance exhausted", state="unavailable")
            try:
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
                        or path.stat().st_size > 512 * 1024
                        or file_versions.get(name) != sha
                    ):
                        raise ValueError(
                            "review fitting text/code file is unbound, changed or oversized"
                        )
                    protected_files.append(path)
                if any(image_versions[str(p)] is None for p in paths):
                    raise ValueError("selected review image is missing")
                if not 0 < max_seconds <= 180:
                    raise ValueError("expert review lease must be within 180 seconds")
                deadline = min(
                    time.time() + max_seconds,
                    time.time() + config.timeout_s,
                    deadline_unix_s if deadline_unix_s is not None else float("inf"),
                )
                if deadline <= time.time():
                    return failed(
                        "expert review budget exhausted before launch", state="unavailable"
                    )
                if type(session) is CodexSession:
                    if session.root != root:
                        raise ValueError("reviewer must share the parent's workbench ledger")
                    session = CodexSession(
                        root,
                        config.model_copy(
                            update={
                                "workspace": None,
                                "max_turns": 1,
                                "timeout_s": min(config.timeout_s, max_seconds),
                                "startup_timeout_s": min(config.startup_timeout_s, max_seconds),
                                "idle_timeout_s": min(config.idle_timeout_s, max_seconds),
                            }
                        ),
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
                schema_file.write_text(json.dumps(_schema()))
                prompt = (
                    PROMPT.read_text()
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
                protected = (PROMPT, packet_file, schema_file, *protected_files, *paths, *staged)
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
                if not response.get("completed"):
                    return failed(response.get("error") or "expert reviewer did not complete")
                if not output.is_file() or output.stat().st_size > 32768:
                    raise ValueError("expert reviewer needs one bounded structured report")
                if any(digest(p) != image_versions[str(p)] for p in paths) or any(
                    digest(Path(p)) != sha for p, sha in files.items()
                ):
                    raise ValueError("review fitting evidence changed during execution")
                review = _validate_review(json.loads(output.read_text()), packet, references)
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
                    "scope": "Independent fitting advice only; adoption, execution and measured "
                    "benefit remain separate",
                }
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
    ):
        self.root, self.experiment, self.directory = root, experiment, directory
        self.method, self.learning, self.source_identity = method, learning, source_identity
        self.ledger = root / "ledger.sqlite"
        self.memory = None
        self.limits = limits

    def rows(self, kind):
        with Store(self.ledger) as store:
            return [
                json.loads(r[0])
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind=? ORDER BY id",
                    (self.experiment, kind),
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
            self.memory["entries"], query, max_entries=4, byte_limit=6000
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
                    for k in ("root_causes", "next_test", "method_question", "unknowns")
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
