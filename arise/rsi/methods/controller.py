"""Persistent Codex development sessions and host-owned method generations."""

from __future__ import annotations

import json
import time
from pathlib import Path

from arise.rsi.agent import stage_review_images
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store

from .config import DevelopConfig, MethodPackage, load_package
from .evolution import (
    InheritedMethod,
    MethodDevelopment,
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

    @staticmethod
    def evaluated(row):
        cases = row.get("comparison", {}).get("cases", ())
        return bool(cases) and all(
            case[arm].get("known") is True for case in cases for arm in ("A0", "A1")
        )

    @staticmethod
    def unproductive(history):
        evaluated = [row for row in history if DevelopmentLoop.evaluated(row)]
        return len(evaluated) >= 2 and all(row["state"] == "rejected" for row in evaluated[-2:])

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
        if config.baseline_release is not None:
            inherited = InheritedMethod(self.root, config.baseline_release, dev.runner)
            baseline = dev.adopt_published(config.baseline_release)
            definition = dev._definition(baseline)
            baseline_files = (Path(definition["archive"]),)
            baseline_context = "Published immutable parent archive: " + str(baseline_files[0])
            inherited.loaded(experiment)
        else:
            package = load_package(config.baseline)
            baseline = dev.propose(package)
            baseline_files = (config.baseline, *package.files)
            baseline_context = "Baseline package: " + str(config.baseline)
        protected = {
            **dev.frozen,
            **{str(p): digest(p) for p in (config.prompt, *baseline_files, *config.fitting_inputs)},
        }
        from arise.runtime.layout import guidance_files

        protected.update(
            {str(p): digest(p) for p in guidance_files(Path(__file__).resolve().parents[3])}
        )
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
            return {**history[-1], **self.counts(history)}
        if config.rejected_route_behavior == "stop" and self.unproductive(history):
            return {"state": "stopped_unproductive", **self.counts(history)}
        deadline = state["started"] + config.wall_seconds
        dev.runner.deadline_unix_s = deadline
        if time.time() >= deadline:
            return {"state": "budget_exhausted", **self.counts(history)}
        try:
            preflight = dev.reference_preflight()
        except (ValueError, RuntimeError, OSError) as error:
            return {
                "state": "interrupted",
                "phase": "reference_preflight",
                "reason": str(error),
                **self.counts(history),
            }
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
                return {
                    "state": "interrupted",
                    "phase": "parent_preflight",
                    "reason": str(error),
                    **self.counts(history),
                }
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
        images = stage_review_images(
            tuple(
                p
                for p in config.fitting_inputs
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            )[-10:],
            directory,
        )
        start = len(history)
        for generation in range(start, config.max_attempts):
            if time.time() >= deadline:
                return {"state": "budget_exhausted", **self.counts(history)}
            if turn_slice is not None and generation - start >= turn_slice:
                return {"state": "yielded", **self.counts(history)}
            if any(digest(Path(p)) != sha for p, sha in protected.items()):
                raise ValueError("frozen development inputs changed")
            request = directory / f"method-{generation + 1:03d}.json"
            request.unlink(missing_ok=True)
            feedback_path = directory / ".development" / f"feedback-{generation + 1:03d}.json"
            feedback = self.prompt_feedback(history, feedback_path)
            prompt = (
                config.prompt.read_text()
                + '\nSubmit one JSON object {"package": "/absolute/package.yaml"}'
                f" to {request}. Package files must stay within {directory}. "
                "Do not read host references, scoring or comparison directories. "
                "Only the host executes comparisons and publishes. "
                f"Baseline archive identity: {baseline}. {baseline_context}. "
                "The baseline source files are permitted read-only method context: "
                + json.dumps([str(p) for p in baseline_files])
                + "\nExplicitly permitted fitting inputs: "
                + json.dumps([str(p) for p in config.fitting_inputs])
                + "\nPackage schema: "
                + json.dumps(MethodPackage.model_json_schema())
                + "\nPrevious method decisions: "
                + json.dumps(feedback)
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
                    dev.guard()
                    if any(digest(Path(p)) != sha for p, sha in protected.items()):
                        raise ValueError("frozen development inputs changed") from error
                    return {
                        "state": "agent_failed",
                        "error": str(error),
                        **self.counts(history),
                    }
                dev.guard()
                if any(digest(Path(p)) != sha for p, sha in protected.items()):
                    raise ValueError("frozen development inputs changed")
                if not response["completed"]:
                    return {
                        "state": "agent_failed",
                        "error": response.get("error"),
                        **self.counts(history),
                    }
            result = {"generation": generation + 1, "state": "rejected"}
            comparing = False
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
                    candidate = dev.propose(proposal, parent=baseline)
                    versions = dev._definition(candidate)["versions"]
                    previous_candidates = [
                        baseline,
                        *(r["candidate"] for r in history if r.get("candidate")),
                    ]
                    if any(dev._definition(c)["versions"] == versions for c in previous_candidates):
                        raise ValueError(
                            "duplicate method bytes are not a new evaluated hypothesis"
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
                result.update(candidate=candidate, parent_method=baseline)
                comparing = True
                comparison = dev.compare(
                    baseline, candidate, baseline_evidence=checked, resume=True
                )
                result.update(
                    candidate=candidate,
                    accepted=comparison["accepted"],
                    comparison=comparison,
                    parent_method=baseline,
                )
                if not self.evaluated({"comparison": comparison}):
                    return {
                        "state": "interrupted",
                        "reason": "comparison infrastructure/evidence unknown",
                        "candidate": candidate,
                        **self.counts(history),
                    }
                if comparison["accepted"]:
                    result.update(state="published", method=dev.publish(candidate))
                else:
                    result["reason"] = "regression, unknown result or no measured gain"
            except (ValueError, OSError, RuntimeError) as error:
                dev.guard()  # Evidence failures cannot become a successful rejection/default.
                if comparing:
                    return {
                        "state": "interrupted",
                        "reason": str(error),
                        "candidate": candidate,
                        **self.counts(history),
                    }
                result["reason"] = str(error)
                result["failure_kind"] = "package_or_format"
            result.update(self.counts([*history, result]))
            with Store(dev.ledger) as store:
                store.event(experiment, "method_generation", result)
            history.append(result)
            if result["state"] == "published":
                return result
            if config.rejected_route_behavior == "stop" and self.unproductive(history):
                return {"state": "stopped_unproductive", **self.counts(history)}
        return {"state": "attempt_limit", **self.counts(history)}
