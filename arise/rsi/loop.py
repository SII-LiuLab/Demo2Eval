"""Coding-agent decisions with host-owned tools, evidence and completion checks."""

from __future__ import annotations

import hashlib
import inspect
import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from arise.domain.contracts import read_contract
from arise.rsi.agent import CodexSession, stage_review_images
from arise.rsi.brief import compact_feedback, fitting_feedback
from arise.rsi.config import ResearchPolicy, SearchLimits
from arise.rsi.liveness import SearchWatchdog, action_identity
from arise.rsi.progress import compare_progress, research_progress
from arise.rsi.protocol import (
    BenchmarkNeedsInput,
    ResearchAction,
    decode_action,
    request_schema,
    structured_request_schema,
)
from arise.rsi.records import RecursionLedger, candidate_fingerprint
from arise.rsi.replay_progress import replay_objective
from arise.rsi.review import ReviewTrail
from arise.rsi.reward import RewardPolicy, summarize_metrics
from arise.rsi.tools import HostTools
from arise.runtime.capabilities import Registry
from arise.runtime.jobs import Runner
from arise.runtime.process import PauseRequested, control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def performance_targets(count, elapsed, policy, result):
    within_budget = count >= policy.minimum_effective_iterations and elapsed <= policy.wall_seconds
    return {
        "performance_target_met": within_budget and result.get("complete") is True,
        "observable_performance_target_met": (
            within_budget and result.get("observable_reconstruction_complete") is True
        ),
        "performance_target_scope": "legacy strict complete; observable goal reported separately",
    }


def tool_boundary(call):
    name = "tool/" + call.name
    if call.name in {"model.infer", "provider.generate"}:
        name += "/" + str(
            call.arguments.get("capability", call.arguments.get("provider", "unknown"))
        )
        return name
    if call.name == "capability.repair":
        return name  # The repair service already isolates exact host definitions.
    action = ResearchAction(
        kind="tool", tool=call, route="request-boundary", rationale="Isolate this tool input"
    )
    return name + "/" + request_identity(action)[:16]


def request_identity(action):
    try:
        return action_identity(action)
    except (ValueError, OSError, TypeError):
        # Malformed requests also need an input-specific error boundary.
        value = action.model_dump_json(exclude={"route", "rationale"})
        return hashlib.sha256(value.encode()).hexdigest()


def job_boundary(action):
    return f"job/{action.job.capability}/" + request_identity(action)[:16]


class ResearchLoop:
    def __init__(
        self,
        root: Path,
        session: CodexSession,
        registry: Registry,
        assess: Callable[[Path, Path], dict],
        protected: tuple[Path, ...],
        *,
        images: tuple[Path, ...] = (),
        turn_slice: int | None = None,
        policy: ResearchPolicy | None = None,
        started_unix_s: float | None = None,
        method_instance=None,
        deadline_unix_s: float | None = None,
        review_session=None,
        finalization_continuation: dict | None = None,
        development_factory=None,
    ):
        self.root, self.session, self.registry = root.resolve(), session, registry
        self.review_session = review_session
        self.finalization_continuation = finalization_continuation
        self.development_factory = development_factory
        self.runner = Runner(self.root)
        self.assess = assess
        from arise.rsi.methods.experience import scene_conditions

        self.experience_conditions = (
            scene_conditions(assess.config, assess.template)
            if hasattr(assess, "config") and hasattr(getattr(assess, "template", None), "robots")
            else {}
        )
        self.method = None
        if policy is not None and policy.method is not None:
            from arise.rsi.methods import InheritedMethod

            if method_instance is not None and method_instance.pin != policy.method:
                raise ValueError("evaluated method differs from the scene policy")
            self.method = method_instance or InheritedMethod(self.root, policy.method, self.runner)
            protected = (*protected, Path(self.method.definition["archive"]))
        review_cameras = policy.review_cameras if policy and policy.review_images else ()
        self.tools = HostTools(registry, self.runner, assess, self.method, review_cameras)
        if policy and getattr(policy, "capability_pins", {}):
            from arise.rsi.methods import InheritedMethod

            for name, pin in policy.capability_pins.items():
                capability = InheritedMethod(self.root, pin, self.runner)
                self.tools.capabilities[name] = capability
                protected = (*protected, Path(capability.definition["archive"]))
        self.protected = (*protected, policy.reward.resolve()) if policy is not None else protected
        self.reward_policy = read_contract(policy.reward, RewardPolicy) if policy else None
        self.images = images
        self.policy, self.started_unix_s = policy, started_unix_s
        self.deadline_unix_s = None
        self.host_deadline_unix_s = deadline_unix_s
        self.progress_scope = {
            "component_metrics": policy.progress_components if policy else None,
            "minimum_gain": policy.progress_minimum_gain if policy else 0,
        }
        self.decision_deadline_unix_s = None
        if turn_slice is not None and (isinstance(turn_slice, bool) or turn_slice < 1):
            raise ValueError("turn slice must be a positive integer")
        self.turn_slice = turn_slice
        self.versions = {str(p.resolve()): digest(p) for p in (*self.protected, *images)}

    def _guard(self):
        if any(not Path(p).is_file() or digest(Path(p)) != h for p, h in self.versions.items()):
            raise ValueError("frozen implementation, evidence or evaluation protocol changed")

    def _managed_wait(self, experiment, identity, started, reason):
        if identity and getattr(self, "search", None) is not None:
            ended = time.time()
            self.search.credit_wait(identity, started, ended, reason=reason)
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    experiment,
                    "search_managed_wait",
                    {
                        "identity": identity,
                        "started": started,
                        "ended": ended,
                        "reason": reason,
                        "scope": "search inactivity only; wall/cost unchanged",
                    },
                )

    def _method_intervention(
        self, experiment, directory, objective, capability="scene.procedure", *, reproduction=None
    ):
        handler = self.tools.repair_handler
        if handler is None or capability not in handler.names:
            return None
        before = self.tools.capabilities.get(capability)
        previous = before.pin.version if before else None
        try:
            result = handler(
                capability,
                objective,
                directory,
                directory / "intervention",
                **({"reproduction": reproduction} if reproduction is not None else {}),
            )
        except (ValueError, RuntimeError, OSError) as error:
            if any(
                word in str(error).lower()
                for word in ("changed", "protected", "frozen", "signature")
            ):
                raise
            result = {
                "state": "unavailable",
                "error": str(error),
                "scope": "Retain parent; admitted development route could not execute",
            }
        if (
            result.get("state") == "completed"
            and result.get("method", {}).get("version") != previous
        ):
            self.search.method_branch(result["method"]["version"])
        self.reviews.event("method_intervention", {"objective": objective, "result": result})
        return result

    def _expert(self, action, feedback, experiment, directory, closed):
        from arise.rsi.consultation import review_scene, start_review

        if self.policy and self.policy.review_mode == "async":
            return start_review(self, action, feedback, experiment, directory, closed)
        return review_scene(self, action, feedback, experiment, directory, closed)

    def _review_replay_failure(self, feedback, experiment, directory, closed):
        if feedback.get("final_test"):
            return
        interval = self.policy.review_after_failed_assessments if self.policy else 0
        from arise.rsi.replay_progress import record_failure

        due = record_failure(self.search.state, feedback, interval)
        if due and self.policy and self.policy.reviewer:
            if (turn := getattr(self, "_active_turn", None)) is not None:
                # Commit facts and closed hypotheses before the long expert call.
                self._checkpoint(experiment, directory, turn, feedback, closed)
            response = self._expert(
                ResearchAction(
                    kind="review",
                    route="first-physical-divergence",
                    rationale="Valid full replays still fail. Reconcile prior advice with these "
                    "measurements and the source demo's observed outcome. Diagnose the important "
                    "divergence across geometry, contact, execution and tool/representation. "
                    "Use admitted tools for a decisive probe or prototype when useful; choose "
                    "an executable repair, reusable method intervention or useful parallel "
                    "appearance refinement. Preserve the working parent/prefix, reject "
                    "disproved routes, and do not make perfect replay a barrier to other work.",
                ),
                feedback,
                experiment,
                directory,
                closed,
            )

            if response and response.get("state") == "completed":
                return response
            if response and response.get("state") == "pending":
                return response
            if not hasattr(self, "tools"):
                return response
            # An unavailable review is not consent to block the owner on full development.
            development = (
                {
                    "tool": "capability.repair",
                    "capabilities": list(self.tools.repair_handler.names),
                    "scope": "Owner may submit a concrete reusable gap; no developer was started",
                }
                if self.tools.repair_handler is not None
                else None
            )
            recovery = {
                "state": "replay_recovery",
                "review": response,
                "development_opportunity": development,
                "next_action": "Preserve the strongest parent and working prefix. Use retained "
                "evidence for the next changed repair/measurement, or request the explicit "
                "reusable gap through capability.repair. Do not wait for another review.",
                "scope": "Recovery decision, not task success or measured improvement",
            }
            self.search.state["replay_recovery"] = recovery
            self.reviews.event("replay_recovery", recovery)
            return recovery

    def _permitted_images(self, feedback, directory):
        images = self.images
        if self.policy and self.policy.review_images and feedback.get("review_images"):
            paths = tuple(Path(p) for p in feedback["review_images"])
            for path in paths:
                allowed = (directory, self.root / "assessments" / directory.name)
                if not any(path.resolve().is_relative_to(root.resolve()) for root in allowed):
                    raise ValueError("preview is outside this experiment's fitting evidence")
            reviewed = stage_review_images(paths, directory)
            images = tuple(dict.fromkeys((*reviewed, *images)))[:10]
        return images

    @staticmethod
    def _inside(path: Path, directory: Path):
        if not path.is_absolute():
            raise ValueError("coding action paths must be absolute")
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("coding actions must write only inside their proposal workspace")

    def _action_scope(self, action: ResearchAction, directory: Path):
        if action.kind == "job":
            if self.policy is not None and self.policy.role == "runtime":
                raise ValueError(
                    "runtime proposals use registered high-level tools; arbitrary code jobs "
                    "need a separate development experiment and regression"
                )
            if any(not p.is_absolute() for p in action.job.inputs):
                raise ValueError("managed research inputs must use absolute paths")
            if not action.job.outputs:
                raise ValueError("managed research jobs must declare reviewable outputs")
            for path in action.job.outputs:
                self._inside(path, directory)
        if action.kind in {"assess", "finish", "return"}:
            if self.policy and self.policy.review_images:
                with Store(self.root / "ledger.sqlite") as store:
                    seen = store.db.execute(
                        "SELECT id FROM events WHERE entity=? AND kind='image_review_delivered'",
                        (directory.name,),
                    ).fetchone()
                if seen is None:
                    raise ValueError("request fitting source review before proposing an assessment")
            if (
                self.policy is not None
                and self.policy.require_iteration_intent
                and (action.kind == "assess" and action.iteration is None)
            ):
                raise ValueError("assessment needs an iteration intent with competing hypotheses")
            if action.iteration is not None and action.iteration.parent_candidate is not None:
                known = {
                    r["candidate"]
                    for r in RecursionLedger(self.root / "ledger.sqlite", directory.name).rows()
                }
                if hasattr(self.assess, "config") and hasattr(self.assess.config, "scene"):
                    known.add(candidate_fingerprint(self.assess.config.scene))
                if action.iteration.parent_candidate not in known:
                    raise ValueError("unknown parent candidate; use a supplied lineage identity")
            self._inside(action.scene, directory)
            if not action.scene.is_file():
                raise ValueError("candidate scene is missing; complete its managed tool job first")
            if action.initial_state is not None:
                self._inside(action.initial_state, directory)
                if not action.initial_state.is_file():
                    raise ValueError("explicit initialization needs an owned state file")
                prepare = getattr(self.assess, "prepare", None)
                if not callable(prepare):
                    raise ValueError("evaluator does not support explicit initialization")
                try:
                    inspect.signature(prepare).bind(
                        action.scene, initial_state=action.initial_state
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "evaluator preparation contract does not support explicit initialization"
                    ) from error
        if action.kind == "return" and not hasattr(self.assess, "return_repair"):
            raise ValueError("return requires a staged repair subproblem")

    def run(self, experiment: str, prompt: str) -> dict:
        directory = self.root / "agents" / experiment
        self.session._directory(directory)
        # A session lock covers one CLI turn; this lock also covers host tools and assessment.
        controller = directory / ".supervisor"
        controller.mkdir(exist_ok=True)
        with control_lock(controller, persistent=True):
            if (
                self.policy
                and self.policy.learn_experience
                and not self.policy.final_test
                and (
                    self.development_factory
                    or getattr(getattr(self.assess, "config", None), "capability_development", {})
                )
            ):
                from arise.rsi.development import CapabilityRepair

                self.tools.repair_handler = CapabilityRepair(
                    self, experiment, self.development_factory
                )
            try:
                return self._run(experiment, prompt, directory)
            except PauseRequested as error:
                result = {
                    "state": "interrupted",
                    "complete": False,
                    "reason": "pause_requested",
                    "detail": str(error),
                    "owner_unavailable_since": time.time(),
                    "scope": "Deliberate pause; retain the existing checkpoint, clock and costs",
                }
                with Store(self.root / "ledger.sqlite") as store:
                    store.event(experiment, "research_result", result)
                return result
            except (ValueError, OSError, RuntimeError):
                # Admission/integrity errors remain explicit caller failures.
                raise
            except Exception as error:
                # Programming failures are not failed scientific hypotheses and must
                # never trigger another expensive action or a blind model retry.
                failure = self.root / "failures" / experiment / "host.txt"
                failure.parent.mkdir(parents=True, exist_ok=True)
                failure.write_text(traceback.format_exc())
                result = {
                    "state": "host_failed",
                    "complete": False,
                    "error": f"{type(error).__name__}: {error}"[:1500],
                    "traceback": str(failure),
                    "scope": "host implementation failure; no scientific verdict",
                }
                with Store(self.root / "ledger.sqlite") as store:
                    store.event(experiment, "research_result", result)
                return result

    def _run(self, experiment: str, prompt: str, directory: Path) -> dict:
        ledger = self.root / "ledger.sqlite"
        recursions = RecursionLedger(ledger, experiment)
        self.reviews = ReviewTrail(
            self.root,
            experiment,
            directory,
            method=self.method.pin.model_dump() if self.method else None,
            learning=self.policy is not None
            and self.policy.learn_experience
            and not self.policy.final_test,
            source_identity=getattr(getattr(self.assess, "template", None), "case", None),
            conditions=self.experience_conditions,
            limits=self.policy.reviewer.model_dump()
            if self.policy and self.policy.reviewer
            else None,
        )
        playbook = self.reviews.snapshot()
        if self.finalization_continuation and self.finalization_continuation.get("resume_search"):
            parent = self.finalization_continuation
            prompt += (
                "\nExplicit engineering continuation of the same fitting source. "
                "Use this new action channel/workspace; retain the original deadline and "
                "closed routes. Parent fitting feedback is read-only previous-version "
                "evidence, not a current verdict: "
                + parent["checkpoint"]["feedback_path"]
                + ". Parent owned notes/memory remain in "
                + str(self.root / "agents" / parent["experiment"])
                + ". Copy any selected parent scene/reset into this owned workspace before "
                "submitting it to tools. Keep its working prefix and source binding; do not "
                "restart geometry from the unmeasured seed. Measure the candidate under "
                "this implementation before claiming gains."
            )
            if parent.get("repair_note"):
                prompt += (
                    "\nRead the scoped infrastructure/source-outcome note: " + parent["repair_note"]
                )
        if self.method is not None:
            self.method.loaded(experiment)
            prompt += (
                "\nSelected archived method "
                + self.method.pin.version
                + "; use its admitted high-level operation for archived execution.\n"
            )

        def finish(result):
            from arise.rsi.native_memory import frontier

            result["native_frontier"] = frontier(self.root, experiment)
            result["replay_objective"] = replay_objective(
                self.search.state if hasattr(self, "search") else {}
            )
            if self.policy and self.policy.continuous:
                retained = recursions.best_runnable(
                    getattr(self.assess, "config", None), **self.progress_scope
                )
                if retained is not None:
                    result["retained_candidate"] = retained
            if self.deadline_unix_s is not None:
                elapsed = time.time() - self.started_unix_s
                count = sum(r["effective"] for r in recursions.rows())
                result["budget"] = {
                    "elapsed_s": elapsed,
                    "remaining_s": max(0, self.deadline_unix_s - time.time()),
                    "effective_iterations": count,
                    "target_iterations": self.policy.minimum_effective_iterations,
                    **performance_targets(count, elapsed, self.policy, result),
                }
            with Store(ledger) as store:
                store.event(experiment, "research_result", result)
            return result

        session_config = self.session.config
        definition = {
            "route_accounting": "stage-hypothesis-3-with-search-watchdog",
            "protected": self.versions,
            "benchmark": self.assess.frozen.identity if hasattr(self.assess, "frozen") else None,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "session": session_config.model_dump(mode="json")
            if hasattr(session_config, "model_dump")
            else vars(session_config),
            "tools": {
                name: tool.describe().model_dump(mode="json")
                for name, tool in self.registry.capabilities.items()
            },
            "images": {str(p): digest(p) for p in self.images},
            "research_policy": self.policy.model_dump(mode="json") if self.policy else None,
            "review_playbook": playbook,
        }
        if self.finalization_continuation:
            definition["finalization_continuation"] = self.finalization_continuation
        with Store(ledger) as store:
            existing = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='research_definition' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
            if existing and json.loads(existing[0]) != definition:
                raise ValueError("research definition changed; start a new experiment")
            if not existing:
                store.event(experiment, "research_definition", definition)
            if self.policy is not None:
                clock = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='research_budget' "
                    "ORDER BY id LIMIT 1",
                    (experiment,),
                ).fetchone()
                if clock:
                    self.started_unix_s = json.loads(clock[0])["started_unix_s"]
                else:
                    self.started_unix_s = self.started_unix_s or time.time()
                    store.event(
                        experiment,
                        "research_budget",
                        {
                            "started_unix_s": self.started_unix_s,
                            "wall_seconds": self.policy.wall_seconds,
                        },
                    )
                self.deadline_unix_s = self.started_unix_s + self.policy.wall_seconds
                deadline = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='campaign_deadline' "
                    "ORDER BY id DESC LIMIT 1",
                    (experiment,),
                ).fetchone()
                if deadline:
                    self.deadline_unix_s = min(
                        self.deadline_unix_s, json.loads(deadline[0])["deadline_unix_s"]
                    )
                if self.host_deadline_unix_s is not None:
                    self.deadline_unix_s = min(self.deadline_unix_s, self.host_deadline_unix_s)
                    if (
                        not deadline
                        or self.deadline_unix_s < json.loads(deadline[0])["deadline_unix_s"]
                    ):
                        store.event(
                            experiment,
                            "campaign_deadline",
                            {"deadline_unix_s": self.deadline_unix_s},
                        )
                self.decision_deadline_unix_s = (
                    self.deadline_unix_s - self.policy.final_capture_reserve_s
                )
                self.runner.deadline_unix_s = self.decision_deadline_unix_s
                if hasattr(self.assess, "frozen"):
                    self.assess.frozen.runner.deadline_unix_s = self.decision_deadline_unix_s
            terminal = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='research_result' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
            if terminal:
                result = json.loads(terminal[0])
                if result["state"] in {
                    "complete",
                    "protocol_failed",
                    "final_test_failed",
                    "milestone_reached",
                    "evaluated_incomplete",
                    "budget_exhausted",
                    "stalled",
                    "needs_attention",
                    "turn_limit",
                    "host_failed",
                }:
                    return result
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='research_checkpoint' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
        checkpoint = json.loads(row[0]) if row else {"turn": 0, "feedback": {}, "routes": {}}
        inherited_finalization = row is None and self.finalization_continuation is not None
        resumed_search = bool(
            inherited_finalization and self.finalization_continuation.get("resume_search")
        )
        if inherited_finalization:
            checkpoint = self.finalization_continuation["checkpoint"]
        self.search = SearchWatchdog(
            self.policy.search_limits if self.policy else SearchLimits(), checkpoint.get("search")
        )
        latest = checkpoint.get("latest_proposal")
        if latest and all(
            Path(latest[k]).resolve().is_relative_to(directory)
            for k in ("scene", "initial_state", "native_feedback")
        ):
            self.tools.latest_proposal = latest
        self.feedback_path = Path(checkpoint["feedback_path"]) if row else None
        self.action_errors = checkpoint.get("action_errors", {})
        self.action_error_streaks = checkpoint.get(
            "action_error_streaks", self.action_errors.copy()
        )
        self.unavailable_tools = checkpoint.get("unavailable_tools", {})
        for boundary in list(self.unavailable_tools):
            if (
                boundary.startswith(("tool/", "job/"))
                and boundary.count("/") == 1
                and (boundary != "tool/capability.repair")
            ):
                previous = self.unavailable_tools.pop(boundary)
                self.action_error_streaks.pop(boundary, None)
                with Store(ledger) as store:
                    store.event(
                        experiment,
                        "tool_failure_scope_restored",
                        {
                            "boundary": boundary,
                            "previous_error": previous,
                            "scope": "Old failure retained; corrected input is executable. "
                            "New errors are isolated by input identity, not the entire tool.",
                        },
                    )
        repair_boundary = "tool/capability.repair"
        old_admission = self.unavailable_tools.get(repair_boundary, {})
        if (
            not self.search.state.get("repair_comparison_migrated")
            and old_admission.get("development", {}).get("reason")
            == "comparison infrastructure/evidence unknown"
        ):
            self.unavailable_tools.pop(repair_boundary)
            previous_streak = self.action_error_streaks.pop(repair_boundary, None)
            self.search.state["repair_comparison_migrated"] = True
            with Store(ledger) as store:
                store.event(
                    experiment,
                    "repair_comparison_restored",
                    {
                        "previous_error": old_admission,
                        "previous_streak": previous_streak,
                        "cumulative_errors": self.action_errors.get(repair_boundary, 0),
                        "scope": "Host comparison failures are blocked per unchanged definition; "
                        "they do not disable all method development. Old evidence/costs retained.",
                    },
                )
            old_admission = {}
        if (
            not self.search.state.get("repair_admission_migrated")
            and old_admission.get("state") == "invalid_tool"
            and str(old_admission.get("error", "")).startswith(
                ("repair context files", "repair reproduction needs")
            )
        ):
            self.unavailable_tools.pop(repair_boundary)
            prior_streak = self.action_error_streaks.pop(repair_boundary, None)
            self.search.state["repair_admission_migrated"] = True
            with Store(ledger) as store:
                store.event(
                    experiment,
                    "repair_invocation_restored",
                    {
                        "previous_error": old_admission,
                        "previous_streak": prior_streak,
                        "cumulative_errors": self.action_errors.get(repair_boundary, 0),
                        "scope": "Corrected input admission, not an unavailable tool or "
                        "failed scientific route. Original calls/costs/search history retained.",
                    },
                )
        expired = self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s
        recovery = expired and (directory / "final/capture.json").is_file()
        if expired and not recovery:
            return finish(
                {
                    "state": "budget_exhausted",
                    "complete": False,
                    **(
                        {
                            "reason": "original scene deadline expired; no fresh allowance",
                            "continued_from": self.finalization_continuation["experiment"],
                        }
                        if inherited_finalization
                        else {}
                    ),
                }
            )
        if inherited_finalization:
            if digest(Path(checkpoint["feedback_path"])) != checkpoint["feedback_sha256"]:
                raise ValueError("parent feedback evidence changed")
        if resumed_search:
            checkpoint = dict(checkpoint)
            checkpoint.pop("assessor_state", None)
            checkpoint["feedback"] = {
                "measurement_valid": None,
                "reconstruction_valid": False,
                "parent_fitting_checkpoint": self.finalization_continuation["checkpoint"][
                    "feedback_path"
                ],
                "scope": "Previous fitting context retained; current implementation unmeasured",
            }
            with Store(ledger) as store:
                store.event(
                    experiment,
                    "research_continuation",
                    {
                        "parent_experiment": self.finalization_continuation["experiment"],
                        "checkpoint_event": self.finalization_continuation["checkpoint_event"],
                        "started_unix_s": self.started_unix_s,
                        "deadline_unix_s": self.deadline_unix_s,
                        "search": self.search.state,
                        "scope": "Search/route history and CLI context continue; parent assessor "
                        "state is not restored and prior measurements are not re-signed.",
                    },
                )
        elif inherited_finalization:
            # Keep the original assessment clock/routes; deliberately do not restore an
            # old FrozenCase identity or call the model/reviewer in this export-only path.
            with Store(ledger) as store:
                store.event(
                    experiment,
                    "research_finalization_continued",
                    {
                        "parent": self.finalization_continuation["experiment"],
                        "checkpoint_event": self.finalization_continuation["checkpoint_event"],
                        "search": self.search.state,
                        "started_unix_s": self.started_unix_s,
                        "deadline_unix_s": self.deadline_unix_s,
                        "new_search_or_review_allowed": False,
                    },
                )
            return finish(self._finalize_best(experiment, directory, recursions))
        if recovery and row is None:
            return finish(
                {
                    "state": "interrupted",
                    "complete": False,
                    "reason": "retained capture has no trusted scene checkpoint",
                }
            )
        if row is None and self.policy is not None and hasattr(self.assess, "measure_baseline"):
            # Measure the actual starting scene; the first edited candidate is not a baseline.
            try:
                baseline_scene, baseline = self.assess.measure_baseline(
                    self.root / "assessments" / experiment / "baseline"
                )
            except (BenchmarkNeedsInput, ValueError, OSError, RuntimeError) as error:
                return finish(
                    {
                        "state": "needs_input",
                        "complete": False,
                        "reason": str(error),
                        "phase": "baseline_assessment",
                    }
                )
            cumulative = time.time() - self.started_unix_s
            metrics, hard = summarize_metrics(baseline, cumulative)
            with Store(ledger) as store:
                store.event(
                    experiment,
                    "baseline_assessment",
                    {
                        "candidate": candidate_fingerprint(baseline_scene),
                        "stage": baseline.get("assessed_stage", "acceptance"),
                        "metrics": metrics,
                        "scene": str(baseline_scene),
                        "research_progress": research_progress(metrics, hard),
                        "hard_constraints": hard,
                        "cumulative_s": cumulative,
                        "feedback": baseline,
                    },
                )
            checkpoint["feedback"] = baseline
            if resumed_search:
                baseline["parent_fitting_checkpoint"] = self.finalization_continuation[
                    "checkpoint"
                ]["feedback_path"]
            if hasattr(self.assess, "snapshot"):
                checkpoint["assessor_state"] = self.assess.snapshot()
            self._checkpoint(
                experiment,
                directory,
                checkpoint["turn"] - 1 if resumed_search else -1,
                baseline,
                checkpoint.get("routes", {}) if resumed_search else {},
            )
        if row:
            feedback_path = Path(checkpoint["feedback_path"])
            if digest(feedback_path) != checkpoint["feedback_sha256"]:
                raise ValueError("checkpoint feedback evidence changed")
            if "assessor_state" in checkpoint and hasattr(self.assess, "restore"):
                self.assess.restore(checkpoint["assessor_state"])
        feedback, closed = checkpoint["feedback"], checkpoint["routes"]
        if recovery:
            # Search stays closed. The assessor checks the retained capture's exact
            # scene/state/source identity before grading, and cannot run another capture.
            return finish(self._finalize_best(experiment, directory, recursions, recovery=True))

        def action_error(boundary, detail, turn):
            transient = detail.get("state") in {"queued", "deferred"} or (
                detail.get("execution_started") is not True
                and "GPU queue wait exceeded budget" in str(detail.get("error", ""))
            )
            if transient:
                detail.setdefault("failure_kind", "resource_wait")
                detail.update(
                    retryable=True,
                    next_action="defer this tool or retry within the unchanged experiment budget",
                )
                self.search.deferred(action, stage=getattr(self.assess, "stage", "acceptance"))
                self._checkpoint(experiment, directory, turn, detail, closed)
                return None
            # Bound bad requests/execution independently of scientific route verdicts.
            # Stable host boundaries prevent a changed route label from resetting retries.
            self.action_errors[boundary] = self.action_errors.get(boundary, 0) + 1
            if boundary == "tool/capability.repair" and (
                detail.get("failure_kind") == "infrastructure"
            ):
                # The repair service pins and blocks this exact failed host definition.
                # Rewording a problem must not spawn developers or suspend other repairs.
                self._checkpoint(experiment, directory, turn, detail, closed)
                return None
            self.action_error_streaks[boundary] = self.action_error_streaks.get(boundary, 0) + 1
            detail["error_boundary"] = boundary
            detail["error_streak"] = self.action_error_streaks[boundary]
            optional = boundary.startswith(("tool/", "job/"))
            if self.policy and self.policy.continuous and optional:
                if self.action_error_streaks[boundary] >= 2:
                    self.unavailable_tools[boundary] = detail.copy()
                    detail["next_action"] = "use an available alternative; this route is suspended"
            self._checkpoint(experiment, directory, turn, detail, closed)
            if self.action_error_streaks[boundary] >= (
                2 if optional else self.policy.protocol_error_limit if self.policy else 2
            ):
                if self.policy and self.policy.continuous and optional:
                    return None
                return finish({"state": "protocol_failed", "complete": False, "feedback": detail})
            return None

        def action_resolved(*boundaries):
            # Resolve only the retry streak; cumulative history and scientific routes stay intact.
            for boundary in boundaries:
                self.action_error_streaks.pop(boundary, None)

        if any(
            count
            >= (
                2
                if boundary.startswith(("tool/", "job/"))
                else self.policy.protocol_error_limit
                if self.policy
                else 2
            )
            and boundary not in self.unavailable_tools
            for boundary, count in self.action_error_streaks.items()
        ):
            # Also cover interruption after the checkpoint and before the terminal result.
            return finish({"state": "protocol_failed", "complete": False, "feedback": feedback})
        for turn in range(checkpoint["turn"], self.session.config.max_turns):
            self._active_turn = turn
            from arise.rsi.consultation import poll_review

            advice = poll_review(self, experiment)
            if advice:
                feedback = {**feedback, "expert_intervention": advice}
                self._checkpoint(experiment, directory, turn - 1, feedback, closed)
            if (
                self.policy
                and self.policy.final_capture_reserve_s
                and (time.time() >= self.decision_deadline_unix_s)
            ):
                return finish(self._finalize_best(experiment, directory, recursions))
            if self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s:
                return finish(
                    {"state": "budget_exhausted", "complete": False, "feedback": feedback}
                )
            if self.turn_slice is not None and turn - checkpoint["turn"] >= self.turn_slice:
                return finish({"state": "yielded", "complete": False, "feedback": feedback})
            if reason := self.search.stop_reason():
                from arise.rsi.recovery import recover_stall

                recovered = recover_stall(self, reason, feedback, experiment, directory, closed)
                if recovered is not None:
                    feedback = recovered
                    self._checkpoint(experiment, directory, turn - 1, feedback, closed)
                    reason = None
            if reason:
                signature = json.dumps(
                    {name: m.pin.model_dump() for name, m in self.tools.capabilities.items()},
                    sort_keys=True,
                )
                attempted = self.search.state.setdefault("stall_interventions", [])
                if signature not in attempted and self.tools.repair_handler is not None:
                    attempted.append(signature)
                    problem = (
                        "The current reconstruction search stalled: " + reason + ". Use the "
                        "preserved fitting graph, native traces and expert plans to repair "
                        "a reusable procedure. Do not just extend search or return diagnosis only; "
                        "compare an executable construction/control/registration procedure on its "
                        "admitted source suite; return here for invocation and measurement. "
                        "Preserve the strongest physical parent and visual work; raw commands, "
                        "clocks, task criteria and hardware ceilings stay fixed."
                    )
                    intervention = self._method_intervention(experiment, directory, problem)
                    if (
                        intervention
                        and intervention.get("state") == "completed"
                        and not self.search.stop_reason()
                    ):
                        feedback = {
                            "state": "method_intervention_ready",
                            "intervention": intervention,
                            "next_action": "Invoke the exact new capability, consume its output, "
                            "then measure it in this CLI. Publication is not a gain.",
                        }
                        self._checkpoint(experiment, directory, turn - 1, feedback, closed)
                        reason = None
            if reason:
                detail = {
                    "reason": reason,
                    "search": self.search.brief(),
                    "last_fitting_feedback": str(self.feedback_path),
                    "next_action": "bounded method development or explicit new experiment",
                }
                if self.policy and self.policy.final_capture_reserve_s:
                    result = self._finalize_best(experiment, directory, recursions)
                    result["handoff"] = detail
                else:
                    result = {"state": "stalled", "complete": False, "handoff": detail}
                return finish(result)
            self.search.begin_turn()
            self._guard()
            request = directory / f"request-{turn + 1:03d}.json"
            request.unlink(missing_ok=True)
            structured = (
                self.policy is not None
                and self.policy.role == "runtime"
                and isinstance(self.session, CodexSession)
            )
            # Checkpoint files already contain the lossless fitting-only projection.
            # Reuse that one record rather than adding another file for every turn.
            fitting_path = self.feedback_path or directory / "feedback-000.json"
            if self.feedback_path is None:
                fitting_path.write_text(
                    json.dumps(fitting_feedback(feedback), indent=2, allow_nan=False)
                )
            instruction = (
                prompt
                + "\n\nChoose one action and write "
                + str(request)
                + ". The host independently executes and evaluates it. No direct GPU calls.\n"
                + "Use absolute paths for every file, script and candidate.\n"
                + "This turn's host tool output directory is "
                + str(directory / "tools" / f"{turn + 1:03d}")
                + ". "
                "Put destination files that require tool-owned output inside that exact directory. "
                "Validate owned scene/state contracts locally before submitting an assessment; "
                "CPU validation is not a native trial.\n"
                + (
                    ""
                    if structured
                    else json.dumps(
                        request_schema(
                            self.policy.role if self.policy else "development",
                            review_enabled=bool(self.policy and self.policy.reviewer),
                        )
                    )
                )
                + "\nPrevious verified feedback: "
                + json.dumps(compact_feedback(feedback, fitting_path), allow_nan=False)
                + "\nClosed unsuccessful routes: "
                + json.dumps(closed)
                + "\nHost search watchdog: "
                + json.dumps(self.search.brief())
                + "\nPersistent physical task objective:\n"
                + json.dumps(replay_objective(self.search.state))
                + "\nIndependent expert advice and conditional experience:\n"
                + json.dumps(
                    self.reviews.brief(
                        prompt + json.dumps(compact_feedback(feedback, fitting_path))
                    ),
                    allow_nan=False,
                )
            )
            if self.policy and self.policy.reviewer:
                instruction += (
                    "\nRequest bounded independent expertise with kind=review and a specific "
                    "question in rationale. It is optional and cannot certify native/SR facts. "
                    "On a subsequent action, review_decision may record adopt/reject/partial "
                    "with review_id and a reason. Unreferenced advice earns no use/benefit credit."
                )
            if self.method is not None:
                instruction += self.method.context_for(
                    json.dumps(compact_feedback(feedback, fitting_path), allow_nan=False)
                    if feedback
                    else prompt,
                    experiment,
                    conditions=self.experience_conditions,
                )
            if structured:
                instruction += (
                    "\nThe supplied schema defines each scene-channel action and your final "
                    "response. Submit actions through the channel and keep this CLI alive "
                    "until the host closes the scene."
                    if getattr(self.session, "persistent", False)
                    else "\nReturn the supplied output schema as your final response: one root "
                    "action object containing the ResearchAction. The CLI writes the requested "
                    "file. Do not execute a command merely to write this JSON."
                )
            if hasattr(self.assess, "agent_brief"):
                instruction += "\nSelected task and permitted evidence:\n" + json.dumps(
                    self.assess.agent_brief(), allow_nan=False
                )
            protected = (*self.protected, fitting_path)
            if self.policy is None or self.policy.role == "development":
                instruction += "\nRegistered host tools:\n" + json.dumps(
                    {
                        name: {
                            "version": tool.describe().version,
                            "executable": str(tool.describe().executable),
                            "supports": tool.describe().supports,
                        }
                        for name, tool in self.registry.capabilities.items()
                    }
                )
            if self.policy is not None:
                instruction += "\nHost budget and role:\n" + json.dumps(
                    {
                        "role": self.policy.role,
                        "remaining_s": max(0, self.deadline_unix_s - time.time()),
                        "effective_iterations": sum(r["effective"] for r in recursions.rows()),
                        "target_iterations": self.policy.minimum_effective_iterations,
                        "arbitrary_code_jobs_allowed": self.policy.role == "development",
                    }
                )
                catalog = self.tools.catalog()
                active = {
                    name: tool
                    for name, tool in catalog.items()
                    if tool["available"] and f"tool/{name}" not in self.unavailable_tools
                }
                catalog_bytes = json.dumps(active, indent=2) + "\n"
                catalog_path = directory / (
                    "host-tool-catalog-"
                    + hashlib.sha256(catalog_bytes.encode()).hexdigest()[:12]
                    + ".json"
                )
                self._inside(catalog_path, directory)
                catalog_path.write_text(catalog_bytes)
                protected = (*protected, catalog_path)
                instruction += "\nAvailable host tools: " + json.dumps(tuple(active))
                instruction += "\nSuspended optional routes: " + json.dumps(self.unavailable_tools)
                instruction += (
                    f"\nExact tool schemas are in the host-owned {catalog_path}. "
                    "Read the needed schema before using a tool; reuse schemas already in "
                    "this session's context. Do not print the full catalog on every turn."
                )
                instruction += "\nUnavailable operations: " + json.dumps(
                    {
                        name: {
                            k: value[k] for k in ("description", "source_admission") if k in value
                        }
                        for name, value in catalog.items()
                        if not value["available"]
                    }
                )
                instruction += "\nImage review permission:\n" + json.dumps(
                    {
                        "enabled": self.policy.review_images,
                        "cameras": self.policy.review_cameras,
                        "scope": "explicit fitting RGB/candidate previews only; no held evidence",
                    }
                )
            try:
                # CodexSession also adds its scoped-ledger notice after its own 64 KiB
                # check. Reserve its bounded footer/path overhead as well as checking
                # the fully rendered host instruction, before any model startup.
                prompt_bytes = len(instruction.encode())
                footer_reserve = 1024 + len(str(directory).encode())
                if prompt_bytes + footer_reserve > 65536:
                    raise ValueError(
                        f"rendered coding prompt is {prompt_bytes} bytes plus "
                        f"{footer_reserve} reserved footer bytes; exceeds 65536-byte protocol"
                    )
                options = {"deadline_unix_s": self.decision_deadline_unix_s} if self.policy else {}
                if structured:
                    schema_text = json.dumps(
                        structured_request_schema(
                            tuple(active), review_enabled=bool(self.policy.reviewer)
                        ),
                        indent=2,
                    )
                    schema = directory / (
                        "request-"
                        + hashlib.sha256(schema_text.encode()).hexdigest()[:12]
                        + ".schema.json"
                    )
                    self._inside(schema, directory)
                    schema.write_text(schema_text)
                    options.update(output=request, schema=schema)
                images = self._permitted_images(feedback, directory)
                turn_protected = {str(p): digest(p) for p in (*protected, *images)}
                if images:
                    response = self.session.run(
                        experiment,
                        directory,
                        instruction,
                        protected,
                        images=images,
                        **options,
                    )
                else:
                    response = self.session.run(
                        experiment, directory, instruction, protected, **options
                    )
                if images and response["completed"] and self.policy and self.policy.review_images:
                    with Store(ledger) as store:
                        store.event(
                            experiment,
                            "image_review_delivered",
                            {
                                "cameras": list(self.policy.review_cameras),
                                "files": [str(p) for p in images],
                                "scope": "authorized fitting RGB/candidate previews; "
                                "no held evidence",
                            },
                        )
            except ValueError as error:
                retry = {**feedback, "retry_error": str(error)}
                if result := action_error("agent", retry, turn):
                    return result
                return finish({"state": "agent_failed", "complete": False, "error": str(error)})
            self._guard()
            partial_action = None
            if not response["completed"]:
                from arise.rsi.agent import recoverable_transport

                recoverable = recoverable_transport(response.get("error")) or response.get(
                    "error"
                ) in {
                    "timed_out",
                    "startup_stalled",
                    "transport_stalled",
                    "CLI_exit_stalled",
                    "CLI exited without a completed turn",
                }
                unchanged = all(
                    Path(p).is_file() and digest(Path(p)) == expected
                    for p, expected in turn_protected.items()
                )
                if (
                    recoverable
                    and unchanged
                    and request.is_file()
                    and (
                        request.resolve().is_relative_to(directory)
                        and request.stat().st_size <= 65536
                    )
                ):
                    try:
                        partial_action = decode_action(request.read_text(), structured=structured)
                    except (ValueError, UnicodeError):
                        pass
                if partial_action is not None:
                    self.action_errors["agent"] = self.action_errors.get("agent", 0) + 1
                    with Store(ledger) as store:
                        store.event(
                            experiment,
                            "agent_partial_action_recovered",
                            {
                                "error": response["error"],
                                "request": str(request),
                                "request_sha256": digest(request),
                                "kind": partial_action.kind,
                                "scope": "Typed artifact only; CLI remains failed and charged. "
                                "Host scope and evaluation checks still apply.",
                            },
                        )
            if not response["completed"] and partial_action is None:
                # Retry the last verified tool result, including pending authorized images.
                # Transport failure is recorded separately, never a replacement observation.
                feedback = {**feedback, "retry_error": str(response["error"])[:1500]}
                if result := action_error("agent", feedback, turn):
                    return result
                reconnect = getattr(self.session, "reconnect", None)
                if (
                    recoverable
                    and self.action_error_streaks.get("agent", 0) <= 2
                    and reconnect
                    and reconnect()
                ):
                    continue
                if (
                    self.policy
                    and self.policy.final_capture_reserve_s
                    and (time.time() >= self.decision_deadline_unix_s)
                ):
                    return finish(self._finalize_best(experiment, directory, recursions))
                return finish(
                    {"state": "agent_failed", "complete": False, "error": response["error"]}
                )
            if response["completed"]:
                action_resolved("agent")
            try:
                if not request.is_file() or request.stat().st_size > 65536:
                    raise ValueError("coding turn needs one bounded request JSON")
                action = partial_action or decode_action(request.read_text(), structured=structured)
            except (ValueError, UnicodeError) as error:
                feedback = {
                    "state": "invalid_action",
                    "error": str(error)[:1500],
                    "repair": "Write one valid typed action; do not execute tools directly.",
                }
                if result := action_error("action", feedback, turn):
                    return result
                continue
            action_resolved("action")
            if action.iteration is not None:
                self.search.state["last_iteration_intent"] = action.iteration.model_dump()
            if action.kind == "review":
                response = self._expert(action, feedback, experiment, directory, closed)
                if response and response.get("state") == "completed":
                    feedback = {**feedback, "expert_intervention": response}
                self._checkpoint(experiment, directory, turn, feedback, closed)
                continue
            try:
                self._action_scope(action, directory)
                boundary = (
                    tool_boundary(action.tool)
                    if action.kind == "tool"
                    else job_boundary(action)
                    if action.kind == "job"
                    else None
                )
                if boundary in self.unavailable_tools:
                    feedback = {
                        "state": "route_unavailable",
                        "boundary": boundary,
                        "next_action": "choose another available tool or retain the candidate",
                    }
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    continue
                if action.target_stage is not None and action.kind == "assess":
                    if not hasattr(self.assess, "select_focus"):
                        raise ValueError("this evaluator has no selectable feedback focus")
                    self.assess.select_focus(action.target_stage)
                if action.kind in {"assess", "finish", "return"} and hasattr(
                    self.assess, "prepare"
                ):
                    self.assess.prepare(action.scene, initial_state=action.initial_state)
                duplicate = self.search.admit(
                    action,
                    directory / f"feedback-{turn + 1:03d}.json",
                    stage=getattr(self.assess, "stage", "acceptance"),
                )
                if duplicate is not None:
                    feedback = duplicate
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    continue
            except (ValueError, OSError) as error:
                feedback = {"state": "invalid_action", "error": str(error)[:1500]}
                boundary = (
                    "candidate"
                    if action.kind in {"assess", "finish", "return"}
                    else tool_boundary(action.tool)
                    if action.kind == "tool"
                    else job_boundary(action)
                    if action.kind == "job"
                    else "action"
                )
                if result := action_error(boundary, feedback, turn):
                    return result
                continue
            if self.method is not None and action.kind in {"finish", "handoff"}:
                with Store(ledger) as store:
                    uses = [
                        json.loads(r[0])
                        for r in store.db.execute(
                            "SELECT detail FROM events WHERE entity=? "
                            "AND kind IN ('method_used','method_guidance_used')",
                            (experiment,),
                        )
                    ]
                attempts = [u for u in uses if u.get("version") == self.method.pin.version]
                if (
                    not self.method.has_guidance
                    and not any(u.get("state") == "completed" for u in attempts)
                    and (action.kind == "finish" or not attempts)
                ):
                    feedback = {
                        "state": "required_method_not_used",
                        "required_tool": "method.invoke",
                        "reason": "the pinned method must execute before completion or an "
                        "unsupported-method handoff; context loading is insufficient",
                    }
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    continue
            try:
                review_action = self.reviews.choose(action, turn)
            except (ValueError, TypeError, KeyError, OSError) as error:
                self.reviews.event(
                    "review_processing_error",
                    {"stage": "decision", "error": str(error)[:1000], "turn": turn},
                )
                review_action = None
            if action.opportunity is not None:
                measured = recursions.rows()
                with Store(ledger) as store:
                    store.event(
                        experiment,
                        "method_opportunity",
                        {
                            "opportunity": action.opportunity.model_dump(mode="json"),
                            "source_experiment": experiment,
                            "turn": turn,
                            "episode": getattr(
                                getattr(self.assess, "template", None), "case", None
                            ),
                            "proposed_scene_sha256": digest(action.scene) if action.scene else None,
                            "previous_host_measurement": {
                                k: measured[-1].get(k)
                                for k in (
                                    "candidate",
                                    "metrics",
                                    "hard_constraints",
                                    "run_evidence",
                                    "cumulative_s",
                                )
                            }
                            if measured
                            else None,
                            "scope": "agent learning proposal; previous host measurements remain "
                            "distinct from current unassessed claims",
                        },
                    )
            stages = (
                getattr(
                    self.assess, "assessment_stages", (getattr(self.assess, "stage", "acceptance"),)
                )
                if action.kind == "assess"
                else (getattr(self.assess, "stage", "acceptance"),)
            )
            closed_stage = next(
                (stage for stage in stages if closed.get(f"{stage}/{action.route}", 0) >= 2), None
            )
            if closed_stage is not None and action.kind in {"assess", "finish"}:
                if self.policy and self.policy.closed_route_behavior == "change-hypothesis":
                    feedback = {
                        "state": "route_closed",
                        "route": action.route,
                        "assessed_stage": closed_stage,
                        "next_action": (
                            "change hypothesis, backtrack or handoff; this route is closed"
                        ),
                    }
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    continue
                return finish(
                    {
                        "state": "protocol_failed",
                        "complete": False,
                        "reason": "two unsuccessful validations closed this route",
                        "route": action.route,
                        "assessed_stage": closed_stage,
                    }
                )
            if action.kind == "tool":
                tool_started = time.time()
                previous_capability = self.tools.capabilities.get(
                    action.tool.arguments.get("capability")
                )
                try:
                    feedback = self.tools.execute(
                        action.tool, directory, directory / "tools" / f"{turn + 1:03d}"
                    )
                except (KeyError, ValueError, OSError, RuntimeError) as error:
                    feedback = {"state": "invalid_tool", "error": str(error)[:1500]}
                identity = feedback.get("id", feedback.get("run", feedback.get("method_run")))
                if identity:
                    self._managed_wait(
                        experiment, "job:" + identity, tool_started, action.tool.name
                    )
                    with Store(ledger) as store:
                        store.event(experiment, "research_job", {"run": identity})
                self._guard()
                tool_failed = (
                    feedback.get("state") not in {"completed", None}
                    or feedback.get("valid") is False
                )
                if not tool_failed:
                    action_resolved(tool_boundary(action.tool))
                    if (
                        action.tool.name == "capability.repair"
                        and feedback.get("method", {}).get("version")
                        and feedback["method"]["version"]
                        != (previous_capability.pin.version if previous_capability else None)
                    ):
                        self.search.method_branch(feedback["method"]["version"])
                if not tool_failed and action.tool.name in {"native.physics", "native.render"}:
                    import yaml

                    path = Path(feedback.get("report_path", ""))
                    if path.is_file():
                        native = yaml.safe_load(path.read_text())
                        observed = {
                            "scene": feedback.get("proposal_scene")
                            or action.tool.arguments["source"],
                            "run": feedback.get("run"),
                            "initial_state": feedback.get("proposal_initial_state"),
                            "report_path": feedback.get("report_path"),
                            "cached": feedback.get("cached"),
                            "reused_physics": feedback.get("reused_physics"),
                            "fit_feedback": {
                                "physical": native,
                                "diagnosis": feedback.get("diagnostics", {}).get("motion", {}),
                            },
                            "review_images": feedback.get("review_images", []),
                        }
                        # Persist the native result before a long review. A review
                        # interruption must not erase the owner's latest observation.
                        self._checkpoint(experiment, directory, turn, feedback, closed)
                        intervention = self._review_replay_failure(
                            observed, experiment, directory, closed
                        )
                        if intervention:
                            feedback["intervention"] = intervention
                if hasattr(self.assess, "tool_milestone"):
                    milestone = self.assess.tool_milestone(self.root, experiment)
                    if milestone.get("workflow_complete"):
                        self._checkpoint(experiment, directory, turn, milestone, closed)
                        return finish({"state": "milestone_reached", **milestone})
                if tool_failed:
                    self.reviews.outcome(review_action, feedback)
                    boundary = (
                        "repair_admission"
                        if action.tool.name == "capability.repair"
                        and feedback.get("state") == "invalid_tool"
                        else tool_boundary(action.tool)
                    )
                    if result := action_error(boundary, feedback, turn):
                        return result
                    continue
            elif action.kind == "job":
                job_started = time.time()
                try:
                    tool = self.registry.capabilities[action.job.capability]
                    feedback = tool.run(self.runner, action.job)
                except (KeyError, ValueError, OSError) as error:
                    feedback = {"state": "invalid_tool", "error": str(error)[:1500]}
                if "id" in feedback:
                    self._managed_wait(
                        experiment, "job:" + feedback["id"], job_started, action.job.capability
                    )
                    with Store(ledger) as store:
                        store.event(experiment, "research_job", {"run": feedback["id"]})
                feedback = {
                    k: feedback[k]
                    for k in ("id", "state", "error", "outputs", "elapsed_s", "log")
                    if k in feedback
                }
                self._guard()
                if feedback.get("state") != "completed":
                    if result := action_error(job_boundary(action), feedback, turn):
                        return result
                    continue
                action_resolved(job_boundary(action))
            elif action.kind in {"assess", "finish", "return"}:
                if action.kind == "finish" and self.policy and self.policy.final_capture_reserve_s:
                    return finish(
                        self._finalize_best(
                            experiment,
                            directory,
                            recursions,
                            selected_scene=action.scene,
                            selected_initial_state=action.initial_state,
                        )
                    )
                evaluator = (
                    getattr(self.assess, "finish" if action.kind == "finish" else "return_repair")
                    if action.kind in {"finish", "return"}
                    and hasattr(
                        self.assess, "finish" if action.kind == "finish" else "return_repair"
                    )
                    else self.assess
                )
                try:
                    kwargs = {"initial_state": action.initial_state} if action.initial_state else {}
                    if action.kind == "return":
                        feedback = evaluator(action.scene, **kwargs)
                    else:
                        feedback = evaluator(
                            action.scene,
                            self.root / "assessments" / experiment / f"{turn + 1:03d}",
                            **kwargs,
                        )
                except BenchmarkNeedsInput as error:
                    result = {"state": "needs_input", "complete": False, "reason": str(error)}
                    self._checkpoint(experiment, directory, turn, result, closed)
                    return finish(result)
                except (ValueError, OSError, RuntimeError) as error:
                    if self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s:
                        result = {
                            "state": "budget_exhausted",
                            "complete": False,
                            "reason": str(error),
                        }
                        self._checkpoint(experiment, directory, turn, result, closed)
                        return finish(result)
                    contract_error = isinstance(error, ValueError)
                    feedback = {
                        "state": "invalid_candidate" if contract_error else "assessment_error",
                        "error": str(error)[:1500],
                    }
                    boundary = "candidate" if contract_error else "assessment"
                    if result := action_error(boundary, feedback, turn):
                        return result
                    continue
                execution_error = feedback.get("validation_outcome") == "execution_error"
                if action.kind == "assess" and action.target_stage == "appearance":
                    self._visual_visit(
                        "native.render", feedback.get("reconstruction_valid") is True
                    )
                measured_physics = feedback.get("reconstruction_valid") is True and bool(
                    feedback.get("fit_feedback", {}).get("physical")
                )
                if execution_error and not measured_physics:
                    if result := action_error("assessment", feedback, turn):
                        return result
                    continue
                action_resolved("candidate")
                if not execution_error and (
                    action.kind == "assess"
                    or feedback.get("validation_outcome") in {"passed", "failed", "pending"}
                    or feedback.get("final_test")
                ):
                    action_resolved("assessment")
                if action.kind == "assess" and action.iteration is not None and self.policy:
                    cumulative = time.time() - self.started_unix_s
                    record = recursions.record(
                        action,
                        feedback,
                        elapsed_s=cumulative - recursions.previous_cost_s(),
                        cumulative_s=cumulative,
                        policy=self.reward_policy,
                        versions={
                            "protocol": digest(self.policy.reward),
                            "benchmark": definition["benchmark"],
                            "method": self.method.pin.model_dump() if self.method else None,
                            "capabilities": {
                                name: method.pin.model_dump()
                                for name, method in self.tools.capabilities.items()
                            },
                            "baseline_candidate": candidate_fingerprint(self.assess.config.scene)
                            if hasattr(self.assess, "config")
                            else None,
                        },
                        **self.progress_scope,
                    )
                    feedback["recursion"] = {
                        k: record[k]
                        for k in (
                            "round",
                            "candidate",
                            "parent",
                            "scene",
                            "decision",
                            "effective",
                            "metrics",
                            "reward",
                            "progress_comparison",
                            "cumulative_s",
                        )
                    }
                    for name, capability in self.tools.capabilities.items():
                        with Store(ledger) as store:
                            used = store.db.execute(
                                "SELECT id FROM events WHERE entity=? AND kind='method_used' "
                                "AND json_extract(detail,'$.version')=? "
                                "AND json_extract(detail,'$.state')='completed' "
                                "ORDER BY id DESC LIMIT 1",
                                (experiment, capability.pin.version),
                            ).fetchone()
                            if used:
                                store.event(
                                    experiment,
                                    "capability_reuse_feedback",
                                    {
                                        "capability": name,
                                        **capability.pin.model_dump(),
                                        "execution_event": used["id"],
                                        "candidate": record["candidate"],
                                        "comparison": record["progress_comparison"],
                                        "metrics": record["metrics"],
                                        "causal_benefit": None,
                                        "scope": "Measurement after exact capability use; "
                                        "causal benefit requires matched comparison",
                                    },
                                )
                    if self.method is not None:
                        with Store(ledger) as store:
                            store.event(
                                experiment,
                                "method_reuse_feedback",
                                {
                                    **self.method.pin.model_dump(),
                                    "candidate": record["candidate"],
                                    "comparison": record["progress_comparison"],
                                    "metrics": record["metrics"],
                                    "cumulative_s": cumulative,
                                    "causal_benefit": None,
                                    "scope": "subsequent scene observation; execution receipts and "
                                    "paired method comparisons remain separate evidence",
                                },
                            )
                    if self.method is not None and self.method.has_guidance and record["effective"]:
                        runs = tuple(
                            key
                            for key, value in record["run_evidence"].items()
                            if value["state"] == "completed"
                            and value["capability"] in {"isaac", "gpu-silhouette"}
                        )
                        if runs:
                            self.method.guidance_used(experiment, record["candidate"], runs)
                if execution_error:
                    # Preserve the completed native verdict/round before bounding scoring retries.
                    if result := action_error("assessment", feedback, turn):
                        return result
                    continue
                outcome = feedback.get("validation_outcome")
                failed = (
                    outcome == "failed"
                    if outcome is not None
                    else (not feedback.get("improved") and not feedback.get("baseline"))
                )
                component = feedback.get("recursion", {}).get("progress_comparison", {})
                if (
                    self.policy
                    and self.policy.progress_components is not None
                    and component.get("allowed")
                    and component.get("improved")
                ):
                    failed = False
                if (
                    failed
                    and action.kind != "return"
                    and not feedback.get("complete")
                    and not feedback.get("workflow_complete")
                ):
                    # Automatic assessment can fail downstream of its starting stage.
                    stage = feedback.get("assessed_stage", "acceptance")
                    route = f"{stage}/{action.route}"
                    closed[route] = closed.get(route, 0) + 1
                self.search.assessed(feedback, kind=action.kind)
                self.reviews.outcome(review_action, feedback)
                intervention = self._review_replay_failure(feedback, experiment, directory, closed)
                if intervention:
                    feedback["intervention"] = intervention
                if feedback.get("complete") is True:
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    result = {"state": "complete", "complete": True, "assessment": feedback}
                    return finish(result)
                if feedback.get("workflow_complete") is True:
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    return finish(
                        {
                            "state": "milestone_reached",
                            "complete": False,
                            "workflow_complete": True,
                            "assessment": feedback,
                        }
                    )
                if feedback.get("final_test"):
                    # Never optimize again from final-test feedback in the same experiment.
                    result = {
                        "state": "final_test_failed",
                        "complete": False,
                        "assessment": feedback,
                    }
                    self._checkpoint(experiment, directory, turn, feedback, closed)
                    return finish(result)
            elif action.kind in {"repair", "backtrack"}:
                try:
                    if not hasattr(self.assess, "repair"):
                        raise ValueError("bounded repair requires a staged workflow")
                    feedback = (
                        self.assess.repair(action.target_stage, action.rationale)
                        if action.kind == "repair"
                        else self.assess.backtrack(action.rationale)
                    )
                except ValueError as error:
                    feedback = {"state": "invalid_repair", "error": str(error)}
                    if result := action_error("repair", feedback, turn):
                        return result
                    continue
                action_resolved("repair")
            else:
                self._checkpoint(
                    experiment,
                    directory,
                    turn,
                    {"state": "needs_attention", "reason": action.rationale},
                    closed,
                )
                if self.policy and self.policy.final_capture_reserve_s:
                    result = self._finalize_best(experiment, directory, recursions)
                    result["handoff"] = action.rationale
                    return finish(result)
                return finish(
                    {"state": "needs_attention", "complete": False, "reason": action.rationale}
                )
            if action.kind not in {"assess", "finish", "return"}:
                self.reviews.outcome(review_action, feedback)
            self._checkpoint(experiment, directory, turn, feedback, closed)
        if self.policy and self.policy.final_capture_reserve_s:
            return finish(self._finalize_best(experiment, directory, recursions))
        return finish({"state": "turn_limit", "complete": False, "feedback": feedback})

    def _finalize_best(
        self,
        experiment,
        directory,
        recursions,
        *,
        recovery=False,
        selected_scene=None,
        selected_initial_state=None,
    ):
        if not hasattr(self.assess, "finalize_best"):
            raise ValueError("reserved full capture requires a staged scene evaluator")
        self._guard()
        execution_deadline = (
            time.time() + self.policy.captured_result_recovery_s
            if recovery
            else self.deadline_unix_s
        )
        self.runner.deadline_unix_s = execution_deadline
        self.assess.frozen.runner.deadline_unix_s = execution_deadline
        if recovery:
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    experiment,
                    "captured_result_recovery",
                    {
                        "search_deadline_unix_s": self.deadline_unix_s,
                        "recovery_deadline_unix_s": execution_deadline,
                        "scope": "grade/export the same frozen capture; "
                        "no new model/candidate/simulation",
                    },
                )
        measured = recursions.rows()
        rows = [
            r
            for r in measured
            if r.get("measurement_valid", r.get("reconstruction_valid"))
            and Path(r["scene"]).is_file()
            and candidate_fingerprint(Path(r["scene"])) == r["candidate"]
        ]

        with Store(self.root / "ledger.sqlite") as store:
            baseline_row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='baseline_assessment' "
                "ORDER BY id DESC LIMIT 1",
                (experiment,),
            ).fetchone()
        baseline = json.loads(baseline_row[0]) if baseline_row else None
        if baseline and baseline["candidate"] == candidate_fingerprint(self.assess.config.scene):
            baseline["scene"] = str(self.assess.config.scene)
            rows.insert(0, baseline)
        else:
            baseline = None

        lineage = {r["candidate"]: r for r in measured}
        if baseline:
            lineage[baseline["candidate"]] = baseline
        best = None
        for row in rows:
            parent = lineage.get(row.get("parent"))
            if (
                parent is not None
                and not compare_progress(parent, row, **getattr(self, "progress_scope", {}))[
                    "allowed"
                ]
            ):
                continue
            comparison = compare_progress(best, row, **getattr(self, "progress_scope", {}))
            if comparison["allowed"] and (
                best is None
                or comparison["improved"]
                or row["candidate"] == best["candidate"]
                and row.get("measurement_valid", row.get("reconstruction_valid"))
            ):
                best = row
        source = Path(best["scene"]) if best else self.assess.config.scene
        state = best.get("initial_state") if best else None
        initial = (
            Path(state) if state else self.assess.config.initial_states[self.assess.template.case]
        )
        selection = "best recorded assessed candidate"
        if selected_scene is not None:
            source = Path(selected_scene)
            initial = Path(selected_initial_state) if selected_initial_state else initial
            selection = "explicit owner finish selection; quality comparison remains unproven"
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    experiment,
                    "scene_export_selection",
                    {
                        "scene": str(source),
                        "sha256": digest(source),
                        "initial_state": str(initial),
                        "scope": selection,
                    },
                )
        try:
            result = self.assess.finalize_best(source, directory / "final", initial_state=initial)
        except (ValueError, RuntimeError, OSError) as error:
            return {
                "state": "interrupted",
                "complete": False,
                "phase": "final_capture_or_grading",
                "reason": str(error),
                "scene": str(source),
                "resume": "same session, clock and retained capture",
            }
        if result.get("research_complete") is False:
            return {
                "state": "interrupted",
                "complete": False,
                "phase": "final_capture",
                "failure": result,
            }
        return {
            "state": "complete" if result["complete"] else "evaluated_incomplete",
            "complete": result["complete"],
            "observable_reconstruction_complete": result.get("observable_reconstruction_complete"),
            "geometry_verified": result.get("geometry_verified"),
            "policy_ready": result.get("policy_ready"),
            "assessment": result,
            "capture_selection": selection,
            "scope": "fitting search and reserved full capture; study owns independent evaluation",
        }

    def _checkpoint(self, experiment, directory, turn, feedback, closed):
        from arise.rsi.native_memory import frontier

        checkpoint = {
            "turn": turn + 1,
            "feedback": feedback,
            "routes": closed,
            "action_errors": getattr(self, "action_errors", {}),
            "action_error_streaks": getattr(self, "action_error_streaks", {}),
            "unavailable_tools": getattr(self, "unavailable_tools", {}),
            "search": self.search.state,
            "latest_proposal": getattr(self.tools, "latest_proposal", None),
            "capabilities": {
                name: method.pin.model_dump() for name, method in self.tools.capabilities.items()
            },
        }
        feedback_path = directory / f"feedback-{turn + 1:03d}.json"
        feedback_path.write_text(json.dumps(fitting_feedback(feedback), indent=2, allow_nan=False))
        checkpoint["feedback_path"] = str(feedback_path)
        checkpoint["feedback_sha256"] = digest(feedback_path)
        self.feedback_path = feedback_path
        # Compact, fitting-only continuation memory; raw evidence stays immutable.
        memory = {
            "experiment": experiment,
            "action_index": turn + 1,
            "feedback": str(feedback_path),
            "feedback_sha256": checkpoint["feedback_sha256"],
            "method": self.method.pin.model_dump() if self.method else None,
            "capabilities": {
                name: method.pin.model_dump() for name, method in self.tools.capabilities.items()
            },
            "closed_routes": closed,
            "native_frontier": frontier(self.root, experiment),
            "replay_objective": replay_objective(self.search.state),
            "unavailable_tools": getattr(self, "unavailable_tools", {}),
            "expert_advice": self.reviews.brief("") if hasattr(self, "reviews") else {},
            "scope": "Fitting continuation facts and advisory claims; no held-out observations",
        }
        from arise.rsi.memory import case_graph, write_graph

        graph_path = directory / "memory-graph.json"
        write_graph(graph_path, case_graph(self.root / "ledger.sqlite", experiment))
        memory["graph"] = {"path": str(graph_path), "sha256": digest(graph_path)}
        temporary = directory / "memory.new.json"
        temporary.write_text(json.dumps(memory, indent=2, allow_nan=False))
        temporary.replace(directory / "memory.json")
        if hasattr(self.assess, "snapshot"):
            checkpoint["assessor_state"] = self.assess.snapshot()
        with Store(self.root / "ledger.sqlite") as store:
            store.event(experiment, "research_checkpoint", checkpoint)
