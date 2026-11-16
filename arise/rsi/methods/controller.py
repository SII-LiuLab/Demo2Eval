"""Persistent Codex development sessions and host-owned method generations."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from arise.rsi.agent import recoverable_transport, stage_review_images
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store

from .config import DevelopConfig, MethodPackage, load_package
from .evolution import (
    InheritedMethod,
    MethodDevelopment,
)


def append_fitting_evidence(root, experiment, packet):
    """Append a versioned fitting delta without rewriting the definition or clock."""
    from arise.rsi.expert import resource_versions

    value = json.loads(packet.read_text())
    files = {str(packet): digest(packet), **value.get("files", {}), **resource_versions(value)}
    if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in files.items()):
        raise ValueError("development followup evidence changed before admission")
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    with Store(root / "ledger.sqlite") as store:
        if not store.db.execute(
            "SELECT id FROM events WHERE entity=? AND kind='development_fitting_update' "
            "AND json_extract(detail,'$.identity')=?",
            (experiment, identity),
        ).fetchone():
            store.event(
                experiment,
                "development_fitting_update",
                {
                    "identity": identity,
                    "packet": str(packet),
                    "files": files,
                    "scope": "New fitting evidence only; suite, pending proposal, history "
                    "and original deadline unchanged",
                },
            )


class DevelopmentLoop:
    """One CodexSession experiment across generations and controller invocations."""

    def __init__(self, root, session, config: DevelopConfig):
        self.started_unix_s = time.time()
        self.root, self.session, self.config = root.resolve(), session, config
        self.development = MethodDevelopment(self.root, config.suite)

    def counts(self, history):
        published = {r["candidate"] for r in history if r["state"] == "published"}
        with Store(self.development.ledger) as saved:
            uses = [
                json.loads(r[0])
                for r in saved.db.execute(
                    "SELECT detail FROM events WHERE kind IN ('method_used','method_guidance_used')"
                )
            ]
        used = {r.get("version") for r in uses if r.get("state") == "completed"}
        return {
            "method_attempts": len(history),
            "evaluated_candidates": sum(self.evaluated(r) for r in history),
            "published_versions": len(published),
            "method_generations": len(published & used),
        }

    def _budget_checkpoint(
        self,
        experiment,
        request,
        directory,
        history,
        *,
        phase="agent",
        candidate=None,
        parent=None,
        comparison=None,
    ):
        result = {"state": "budget_exhausted", "phase": phase, **self.counts(history)}
        if candidate is not None:
            result.update(candidate=candidate, parent_method=parent)
            with Store(self.development.ledger) as store:
                rows = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='method_case_execution' "
                    "ORDER BY id",
                    (candidate,),
                ).fetchall()
                completed = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='method_comparison' "
                    "ORDER BY id DESC LIMIT 1",
                    (candidate,),
                ).fetchone()
                decision = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='method_comparison_cases' "
                    "ORDER BY id DESC LIMIT 1",
                    (candidate,),
                ).fetchone()
            result["case_executions"] = [json.loads(row[0]) for row in rows]
            if comparison is not None or completed is not None:
                result["comparison"] = comparison or json.loads(completed[0])
            elif decision is not None:
                result["phase"] = "decision"
                result["comparison_cases"] = json.loads(decision[0])
        if request.is_file() and request.stat().st_size <= 65536:
            pending = {
                "request": str(request),
                "sha256": digest(request),
                "scope": "Retained proposal only; no evaluation, adoption or benefit claim",
            }
            try:
                manifest = Path(json.loads(request.read_text())["package"])
                if not manifest.resolve().is_relative_to(directory):
                    raise ValueError("submission manifest is outside its owned workspace")
                package = load_package(manifest)
                if (
                    not package.root.is_relative_to(directory)
                    or len(package.files) > 64
                    or any(
                        not p.resolve().is_relative_to(directory)
                        or not p.is_file()
                        or p.stat().st_size > 2**20
                        for p in package.files
                    )
                ):
                    raise ValueError("pending program exceeds the bounded owned-file protocol")
                pending.update(
                    manifest=str(manifest),
                    manifest_sha256=digest(manifest),
                    files={str(p): digest(p) for p in package.files},
                )
            except (ValueError, KeyError, OSError, TypeError) as error:
                pending["validation_error"] = str(error)[:500]
            result["pending_submission"] = pending
        with Store(self.development.ledger) as store:
            store.event(experiment, "development_budget_checkpoint", result)
        return result

    def _record_generation(self, experiment, result, history):
        """A completion receipt may be replayed after its release was committed."""
        result.update(self.counts([*history, result]))
        counters = set(self.counts([])) | {"publication_reconciled"}
        with Store(self.development.ledger) as store, store.db:
            store.db.execute("BEGIN IMMEDIATE")
            rows = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_generation'",
                (experiment,),
            ).fetchall()
            for row in rows:
                previous = json.loads(row[0])
                if previous["generation"] == result["generation"]:
                    if {k: v for k, v in previous.items() if k not in counters} != {
                        k: v for k, v in result.items() if k not in counters
                    }:
                        raise ValueError("generation completion conflicts with its saved receipt")
                    return previous
            store.db.execute(
                "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                (experiment, "method_generation", time.time(), json.dumps(result)),
            )
        return result

    def _recover_publication(self, experiment, baseline, history):
        with Store(self.development.ledger) as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_generation_pending' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
        pending = json.loads(row[0]) if row else None
        if pending is None or pending["generation"] != len(history) + 1:
            return None
        released = self.development.publication(pending["candidate"])
        if released is None:
            return None
        comparison = released["comparison"]
        if comparison["baseline"] != baseline:
            raise ValueError("published generation belongs to another parent")
        result = {
            "generation": pending["generation"],
            "state": "published",
            "candidate": pending["candidate"],
            "parent_method": baseline,
            "hypothesis_family": self.development._definition(pending["candidate"]).get(
                "hypothesis_family"
            ),
            "accepted": True,
            "comparison": comparison,
            "method": released["method"],
            "publication_reconciled": True,
        }
        return self._record_generation(experiment, result, history)

    @staticmethod
    def evaluated(row):
        cases = row.get("comparison", {}).get("cases", ())
        return bool(cases) and all(
            case[arm].get("known") is True for case in cases for arm in ("A0", "A1")
        )

    @staticmethod
    def unproductive(history):
        evaluated = [row for row in history if DevelopmentLoop.evaluated(row)]
        if len(evaluated) < 2:
            return False
        family = evaluated[-1].get("hypothesis_family")
        if not family:
            return False
        related = [row for row in evaluated if row.get("hypothesis_family") == family]
        return len(related) >= 2 and all(row["state"] == "rejected" for row in related[-2:])

    def feedback(self, history):
        """Return fitting results and a release verdict, never independent-source scores."""
        fitting = {case.name for case in self.development.suite.cases if case.split == "regression"}
        visible = []
        for row in history:
            item = {key: value for key, value in row.items() if key != "comparison"}
            if comparison := row.get("comparison"):
                held = [case for case in comparison["cases"] if case["case"] not in fitting]
                item["comparison"] = {
                    "accepted": comparison["accepted"],
                    "fitting_cases": [c for c in comparison["cases"] if c["case"] in fitting],
                    "independent_validation_passed": all(c["accepted"] for c in held),
                    "independent_validation_known": all(
                        c[arm].get("known") is True for c in held for arm in ("A0", "A1")
                    ),
                }
            visible.append(item)
        return visible

    def prompt_feedback(self, history, path):
        """Keep lossless fitting feedback protected; bound only its prompt projection."""
        visible = self.feedback(history)
        path.write_text(json.dumps(visible, indent=2))
        decisions = []
        for index, row in enumerate(visible):
            item = {
                key: row[key]
                for key in (
                    "generation",
                    "state",
                    "candidate",
                    "parent_method",
                    "accepted",
                    "failure_kind",
                    "hypothesis_family",
                )
                if key in row
            }
            if "reason" in row:
                reason = row["reason"]
                item["reason"] = (
                    reason
                    if len(json.dumps(reason).encode()) <= 2048
                    else {
                        "inline": False,
                        "details": str(path),
                        "generation": row.get("generation"),
                    }
                )
            if comparison := row.get("comparison"):
                item["comparison"] = {
                    key: comparison[key]
                    for key in (
                        "accepted",
                        "independent_validation_passed",
                        "independent_validation_known",
                    )
                    if key in comparison
                }
                if index == len(visible) - 1:
                    fitting = []
                    for case in comparison["fitting_cases"]:
                        summary = {
                            key: case[key]
                            for key in ("case", "accepted", "metric_regressions")
                            if key in case
                        }
                        for arm in ("A0", "A1"):
                            result = case[arm]
                            summary[arm] = {
                                key: result[key]
                                for key in ("known", "accepted", "score", "hard_constraints")
                                if key in result
                            }
                            summary[arm]["research_progress"] = {
                                key: value
                                for key, value in result.get("research_progress", {}).items()
                                if key
                                in ("version", "ordinal", "tier", "utility", "promotion_allowed")
                            }
                            summary[arm]["metrics"] = {
                                key: value
                                for key, value in result.get("metrics", {}).items()
                                if key
                                in (
                                    "task_success",
                                    "charged_wall_s",
                                    "ssim_worst",
                                    "lpips_worst",
                                    "registration.error_px",
                                    "registration.support_fraction",
                                    "physics.joint_rmse_max_rad",
                                    "physics.penetration_max_m",
                                )
                                or key in getattr(self.development.suite, "guardrails", {})
                            }
                        fitting.append(summary)
                    item["comparison"]["fitting_cases"] = fitting
            decisions.append(item)
        result = {
            "full_fitting_feedback": str(path),
            "decisions": decisions,
            "scope": "Factual projection; read the protected file for complete fitting "
            "details. Independent source values and images remain host-owned.",
        }
        if len(json.dumps(result).encode()) > 24_000:
            result["decisions"] = {"inline": False, "count": len(decisions), "details": str(path)}
        return result

    def run(self, experiment: str, turn_slice: int | None = None) -> dict:
        if not experiment or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in experiment
        ):
            raise ValueError("invalid experiment name")
        if turn_slice is not None and turn_slice < 1:
            raise ValueError("turn slice must be positive")
        directory = self.root / "agents" / experiment
        self.session._directory(directory)
        controller = directory / ".development"
        controller.mkdir(exist_ok=True)
        with control_lock(controller, persistent=True):
            return self._run(experiment, directory, turn_slice)

    def _run(self, experiment, directory, turn_slice):
        dev, config = self.development, self.config
        with Store(dev.ledger) as store:
            previous = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='development_definition'",
                (experiment,),
            ).fetchone()
        saved = json.loads(previous[0]) if previous else None
        if saved and (
            saved["definition"]["suite"] != dev.identity
            or saved["definition"]["config"] != config.model_dump(mode="json")
            or saved["definition"]["session"] != self.session.config.model_dump(mode="json")
        ):
            raise ValueError("development definition changed; resume cannot reset suite or budget")
        if config.baseline_release is not None:
            inherited = InheritedMethod(self.root, config.baseline_release, dev.runner)
            baseline = dev.adopt_published(config.baseline_release)
            definition = dev._definition(baseline)
            baseline_files = (Path(definition["archive"]),)
            baseline_context = "Published immutable parent archive: " + str(baseline_files[0])
            inherited.loaded(experiment)
        else:
            package = load_package(config.baseline)
            baseline = saved["definition"]["baseline"] if saved else dev.propose(package)
            dev._definition(baseline)
            baseline_files = (config.baseline, *package.files)
            baseline_context = "Baseline package: " + str(config.baseline)
        protected = {
            **dev.frozen,
            **{
                str(p): digest(p)
                for p in (
                    config.prompt,
                    *baseline_files,
                    *config.fitting_inputs,
                    *config.review_images,
                )
            },
        }
        with Store(dev.ledger) as store:
            updates = [
                json.loads(r[0])
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? "
                    "AND kind='development_fitting_update' ORDER BY id",
                    (experiment,),
                )
            ]
        for update in updates:
            protected.update(update["files"])
        if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in protected.items()):
            raise ValueError("frozen development inputs changed")
        from arise.rsi.expert import resource_versions
        from arise.runtime.layout import guidance_files

        for manifest in config.fitting_manifests:
            protected[str(manifest)] = digest(manifest)
            protected.update(
                resource_versions(
                    {"resource_manifest": {"path": str(manifest), "sha256": digest(manifest)}}
                )
            )
        protected.update(
            {str(p): digest(p) for p in guidance_files(Path(__file__).resolve().parents[3])}
        )
        from arise.domain.control_alignment import ControlFitArguments
        from arise.rsi.methods.geometry import PreparedScene

        contracts = directory / "host-contracts.json"
        encoded = json.dumps(
            {
                "version": "controlled-preparation-1",
                "prepared_output": PreparedScene.model_json_schema(),
                "source_response_arguments": ControlFitArguments.model_json_schema(),
                "execution": "Host binds source/reset and executes the same controlled tools "
                "during comparison and later use. CPU programs never launch native jobs.",
            },
            sort_keys=True,
            indent=2,
        )
        if contracts.exists() and contracts.read_text() != encoded:
            raise ValueError("frozen host method contract changed; retain the original definition")
        contracts.write_text(encoded)
        protected[str(contracts)] = digest(contracts)
        definition = {
            "config": config.model_dump(mode="json"),
            "suite": dev.identity,
            "protected": protected,
            "baseline": baseline,
            "session": self.session.config.model_dump(mode="json"),
        }
        with Store(dev.ledger) as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='development_definition'",
                (experiment,),
            ).fetchone()
            if row and json.loads(row[0])["definition"] != definition:
                raise ValueError(
                    "development definition changed; resume cannot reset suite or budget"
                )
            state = (
                json.loads(row[0])
                if row
                else {"definition": definition, "started": self.started_unix_s}
            )
            if not row:
                store.event(experiment, "development_definition", state)
            rows = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_generation' ORDER BY id",
                (experiment,),
            ).fetchall()
        history = [json.loads(r[0]) for r in rows]
        if history and history[-1]["state"] == "published":
            released = dev.publication(history[-1]["candidate"])
            if released is None or (
                released["method"] != history[-1]["method"]
                or released["comparison"] != history[-1]["comparison"]
            ):
                raise ValueError("generation receipt differs from its persisted release")
            return {**history[-1], **self.counts(history)}
        if recovered := self._recover_publication(experiment, baseline, history):
            return {**recovered, **self.counts([*history, recovered])}
        if config.rejected_route_behavior == "stop" and self.unproductive(history):
            return {"state": "stopped_unproductive", **self.counts(history)}
        deadline = state["started"] + config.wall_seconds
        if config.deadline_unix_s is not None:
            deadline = min(deadline, config.deadline_unix_s)
        dev.runner.deadline_unix_s = deadline

        def stopped(phase, error, candidate=None, comparison=None):
            dev.guard(check_deadline=False)
            if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in protected.items()):
                raise ValueError("frozen development inputs changed") from error
            if time.time() >= deadline:
                return self._budget_checkpoint(
                    experiment,
                    directory / f"method-{len(history) + 1:03d}.json",
                    directory,
                    history,
                    phase=phase,
                    candidate=candidate,
                    parent=baseline,
                    comparison=comparison,
                )
            return {
                "state": "interrupted",
                "phase": phase,
                "reason": str(error),
                **({"candidate": candidate} if candidate is not None else {}),
                **self.counts(history),
            }

        if time.time() >= deadline:
            with Store(dev.ledger) as store:
                saved = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? "
                    "AND kind='development_budget_checkpoint' ORDER BY id DESC LIMIT 1",
                    (experiment,),
                ).fetchone()
            return {
                **(json.loads(saved[0]) if saved else {}),
                "state": "budget_exhausted",
                **self.counts(history),
            }
        try:
            preflight = dev.reference_preflight()
        except (ValueError, RuntimeError, OSError) as error:
            return stopped("reference_preflight", error)
        if not preflight["ready"]:
            return {"state": "needs_input", **self.counts(history), **preflight}
        with Store(dev.ledger) as store:
            parent_checked = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_parent_preflight' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
        if parent_checked is None or not json.loads(parent_checked[0])["ready"]:
            try:
                checked = dev.baseline_preflight(baseline)
            except (ValueError, RuntimeError, OSError) as error:
                return stopped("parent_preflight", error)
            with Store(dev.ledger) as store:
                store.event(experiment, "method_parent_preflight", checked)
        else:
            checked = json.loads(parent_checked[0])
        if not checked["ready"]:
            return {
                "state": "needs_input",
                "reason": "parent method lacks a known measured result",
                "failed_cases": [r["case"] for r in checked["cases"] if not r["result"]["known"]],
                **self.counts(history),
            }
        images = stage_review_images(config.review_images, directory)
        start = len(history)
        for generation in range(start, config.max_attempts):
            if time.time() >= deadline:
                return stopped("proposal", RuntimeError("method execution lease exhausted"))
            if turn_slice is not None and generation - start >= turn_slice:
                return {"state": "yielded", **self.counts(history)}
            if any(digest(Path(p)) != sha for p, sha in protected.items()):
                raise ValueError("frozen development inputs changed")
            request = directory / f"method-{generation + 1:03d}.json"
            feedback_path = directory / ".development" / f"feedback-{generation + 1:03d}.json"
            feedback = self.prompt_feedback(history, feedback_path)
            prompt = (
                config.prompt.read_text()
                + '\nSubmit one JSON object {"package": "/absolute/package.yaml"}'
                f" to {request}. Package files must stay within {directory}. "
                "Do not read host references, scoring or comparison directories. "
                "Only the host executes comparisons and publishes. "
                f"Baseline archive identity: {baseline}. {baseline_context}. "
                f"Read the exact host preparation/tool contracts at {contracts}. "
                "The baseline source files are permitted read-only method context: "
                + json.dumps([str(p) for p in baseline_files])
                + "\nExplicitly permitted fitting inputs: "
                + json.dumps([str(p) for p in config.fitting_inputs])
                + "\nVersioned fitting updates (original inputs and budget remain unchanged): "
                + json.dumps([{"identity": u["identity"], "packet": u["packet"]} for u in updates])
                + "\nExplicit fitting resource manifests (their path/hash entries are also "
                "permitted read-only inputs, verified by the host): "
                + json.dumps([str(p) for p in config.fitting_manifests])
                + "\nOnly explicitly attached review images are authorized for remote visual "
                "viewing. Other image paths are for local CPU programs only: do not open them "
                "with viewers or image tools, attach/upload them, or encode their pixels into "
                "messages. Local aggregate measurements may be reported."
                + "\nPackage schema: "
                + json.dumps(MethodPackage.model_json_schema())
                + "\nPrevious method decisions: "
                + json.dumps(feedback)
                + "\nRelevant archived procedures and counterexamples: "
                + dev.experience_context(
                    config.prompt.read_text() + json.dumps(feedback), experiment, parent=baseline
                )
                + "\nMethod generations are separate from scene-candidate counts."
                + (
                    "\nTwo rejected versions closed the previous hypothesis: choose a different "
                    "hypothesis, combine supported partial gains, or hand off. Preserve history."
                    if self.unproductive(history)
                    else ""
                )
            )
            with Store(dev.ledger) as store:
                pending_row = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='method_generation_pending' "
                    "ORDER BY id DESC LIMIT 1",
                    (experiment,),
                ).fetchone()
            pending = json.loads(pending_row[0]) if pending_row else None
            pending = pending if pending and pending["generation"] == generation + 1 else None
            if pending is None:
                request.unlink(missing_ok=True)
                try:
                    response = self.session.run(
                        experiment,
                        directory,
                        prompt,
                        (*tuple(Path(p) for p in protected), feedback_path),
                        deadline_unix_s=deadline,
                        **({"images": images} if images else {}),
                    )
                except ValueError as error:
                    dev.guard(check_deadline=False)
                    if any(digest(Path(p)) != sha for p, sha in protected.items()):
                        raise ValueError("frozen development inputs changed") from error
                    if time.time() >= deadline:
                        return self._budget_checkpoint(experiment, request, directory, history)
                    return {
                        "state": "agent_failed",
                        "error": str(error),
                        **self.counts(history),
                    }
                dev.guard(check_deadline=False)
                if any(digest(Path(p)) != sha for p, sha in protected.items()):
                    raise ValueError("frozen development inputs changed")
                if time.time() >= deadline:
                    return self._budget_checkpoint(experiment, request, directory, history)
                if not response["completed"] and not (
                    recoverable_transport(response.get("error"))
                    and request.is_file()
                    and request.stat().st_size <= 65536
                ):
                    return {
                        "state": "agent_failed",
                        "error": response.get("error"),
                        **self.counts(history),
                    }
                if not response["completed"]:
                    with Store(dev.ledger) as store:
                        store.event(
                            experiment,
                            "development_proposal_recovered",
                            {
                                "generation": generation + 1,
                                "session": response.get("session"),
                                "request": str(request),
                                "sha256": digest(request),
                                "error": response.get("error"),
                                "scope": "Owned proposal only; failed CLI and its costs retained. "
                                "Host validation and independent comparison still required.",
                            },
                        )
            result = {"generation": generation + 1, "state": "rejected"}
            candidate, comparison, phase = None, None, "proposal"
            try:
                if pending is not None:
                    candidate = pending["candidate"]
                    dev._definition(candidate)
                else:
                    if not request.is_file() or request.stat().st_size > 65536:
                        raise ValueError("missing bounded method submission")
                    submission = json.loads(request.read_text())
                    if set(submission) != {"package"}:
                        raise ValueError("submission requires only a package path")
                    manifest = Path(submission["package"])
                    if not manifest.is_absolute() or not manifest.resolve().is_relative_to(
                        directory
                    ):
                        raise ValueError("package manifest must belong to the proposal workspace")
                    proposal = load_package(manifest)
                    if not proposal.root.is_relative_to(directory) or any(
                        not p.is_relative_to(directory) for p in proposal.files
                    ):
                        raise ValueError("method files must belong to the proposal workspace")
                    if not proposal.hypothesis_family:
                        raise ValueError("development proposal requires a stable hypothesis_family")
                    candidate = dev.propose(proposal, parent=baseline)

                    def behavior(identity):
                        definition = dev._definition(identity)
                        return {
                            key: definition.get(key)
                            for key in (
                                "versions",
                                "entrypoint",
                                "plan_entrypoint",
                                "context_files",
                                "experience_snapshot",
                            )
                        }

                    previous_candidates = [
                        baseline,
                        *(r["candidate"] for r in history if r.get("candidate")),
                    ]
                    if any(behavior(c) == behavior(candidate) for c in previous_candidates):
                        raise ValueError(
                            "duplicate method behavior is not a new evaluated hypothesis"
                        )
                    with Store(dev.ledger) as store:
                        store.event(
                            experiment,
                            "method_generation_pending",
                            {
                                "generation": generation + 1,
                                "candidate": candidate,
                            },
                        )
                result.update(
                    candidate=candidate,
                    parent_method=baseline,
                    hypothesis_family=dev._definition(candidate).get("hypothesis_family"),
                )
                phase = "comparison"
                comparison = dev.compare(
                    baseline, candidate, baseline_evidence=checked, resume=True
                )
                result.update(
                    candidate=candidate,
                    accepted=comparison["accepted"],
                    comparison=comparison,
                    parent_method=baseline,
                )
                with Store(dev.ledger) as store:
                    store.event(
                        experiment,
                        "development_comparison_checkpoint",
                        {
                            "generation": generation + 1,
                            "candidate": candidate,
                            "parent_method": baseline,
                            "suite": dev.identity,
                            "comparison": comparison,
                        },
                    )
                phase = "decision"
                if time.time() >= deadline:
                    return stopped(
                        phase,
                        RuntimeError("method execution lease exhausted"),
                        candidate,
                        comparison,
                    )
                if not self.evaluated({"comparison": comparison}):
                    technical = directory / ".development" / "technical-interruption.json"
                    visible = self.feedback([{"comparison": comparison}])[0]["comparison"]
                    receipt = {
                        "version": "method-comparison-interruption-1",
                        "candidate": candidate,
                        "parent_method": baseline,
                        "suite": dev.identity,
                        "fitting_cases": visible["fitting_cases"],
                        "independent_validation_known": visible["independent_validation_known"],
                        "scope": "Host comparison interrupted; retain this archived proposal. "
                        "Recover the failed host step before requesting another developer. "
                        "Independent source details remain host-owned.",
                    }
                    technical.write_text(json.dumps(receipt, indent=2))
                    return {
                        "state": "interrupted",
                        "failure_kind": "infrastructure",
                        "phase": "comparison",
                        "reason": "comparison infrastructure/evidence unknown",
                        "candidate": candidate,
                        "technical_failure": {"path": str(technical), "sha256": digest(technical)},
                        **self.counts(history),
                    }
                if comparison["accepted"]:
                    phase = "publication"
                    result.update(state="published", method=dev.publish(candidate))
                else:
                    result["reason"] = "regression or no measured gain"
                    result["failure_kind"] = "hypothesis_rejected"
            except (ValueError, OSError, RuntimeError) as error:
                interruption = stopped(phase, error, candidate, comparison)
                if phase != "proposal" or interruption["state"] == "budget_exhausted":
                    return interruption
                result["reason"] = str(error)
                result["failure_kind"] = "package_or_format"
            dev.guard(check_deadline=False)
            if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in protected.items()):
                raise ValueError("frozen development inputs changed")
            result = self._record_generation(experiment, result, history)
            history.append(result)
            if result["state"] == "published":
                return result
            if config.rejected_route_behavior == "stop" and self.unproductive(history):
                return {"state": "stopped_unproductive", **self.counts(history)}
        return {"state": "attempt_limit", **self.counts(history)}
