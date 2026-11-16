"""Pinned fitting evidence and executable expert consultation for a continuing scene owner."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import yaml

from arise.rsi.agent import CodexSession
from arise.rsi.brief import compact_feedback, fitting_feedback
from arise.rsi.review import review_fitting, select_fitting_review_inputs
from arise.runtime.jobs import Runner
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def start_review(loop, action, feedback, experiment, directory, closed):
    """One advisory worker over a frozen owner snapshot; the scene loop keeps running."""
    if getattr(loop, "_review_future", None) is not None or loop.search.state.get("pending_review"):
        return {
            "state": "pending",
            "next_action": "Expertise is in flight. Continue a different "
            "useful measurement/repair from the retained evidence; do not request it again.",
        }
    frozen = copy.copy(loop)
    frozen.assess = copy.copy(loop.assess)
    if hasattr(frozen.assess, "last"):
        frozen.assess.last = copy.deepcopy(frozen.assess.last)
    frozen.tools = copy.copy(loop.tools)
    frozen.tools.latest_proposal = copy.deepcopy(getattr(loop.tools, "latest_proposal", {}))
    frozen.search = copy.copy(loop.search)
    frozen.search.state = copy.deepcopy(loop.search.state)
    # The owner is working: concurrent expert time is charged, never excluded as owner idle time.
    frozen._managed_wait = lambda *_a, **_k: None
    with Store(loop.root / "ledger.sqlite") as store:
        cursor = store.db.execute("SELECT coalesce(max(id),0) FROM events").fetchone()[0]
    import os

    from arise.runtime.process import process_identity

    pending = {
        "after_event": cursor,
        "started": time.time(),
        "state": "running",
        "owner": process_identity(os.getpid()),
    }
    loop.search.state["pending_review"] = pending
    loop._review_future = future = Future()
    facts, routes = copy.deepcopy(feedback), closed.copy()

    def work():
        try:
            future.set_result(review_scene(frozen, action, facts, experiment, directory, routes))
        except BaseException as error:
            future.set_result(
                {"state": "failed", "error": str(error), "failure_kind": "expert_infrastructure"}
            )

    threading.Thread(target=work, name="expert-" + experiment, daemon=True).start()
    loop.reviews.event("review_async_started", pending)
    return {
        "state": "pending",
        "next_action": "The expert is working on pinned earlier evidence. "
        "Continue independent construction/diagnosis in this same owner; adopt/reject its "
        "checkpoint when returned. Preserve the reviewed candidate as an immutable parent.",
    }


def poll_review(loop, experiment):
    future = getattr(loop, "_review_future", None)
    pending = loop.search.state.get("pending_review")
    if future is not None:
        if not future.done():
            return None
        result = future.result() or {"state": "unavailable"}
        loop._review_future = None
    elif pending:
        # An interrupted host may recover a committed expert result without another CLI.
        with Store(loop.root / "ledger.sqlite") as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='review_result' "
                "AND id>? ORDER BY id DESC LIMIT 1",
                (experiment, pending["after_event"]),
            ).fetchone()
        if row is None:
            from arise.runtime.process import resolve_process

            if pending.get("owner") and resolve_process(pending["owner"]) is None:
                result = {
                    "state": "interrupted",
                    "failure_kind": "expert_transport",
                    "error": "Previous advisory host disappeared; retain its pinned evidence",
                }
            else:
                return None
        else:
            result = json.loads(row[0])
    else:
        return None
    loop.search.state.pop("pending_review", None)
    if result.get("state") == "completed" and result.get("review", {}).get("intervention"):
        loop.search.state["current_intervention"] = {
            "review_id": result["review_id"],
            **result["review"]["intervention"],
        }
    loop.reviews.event(
        "review_async_delivered",
        {
            "review_id": result.get("review_id"),
            "state": result.get("state"),
            "scope": "Advisory checkpoint on its pinned measurement; no automatic adoption or gain",
        },
    )
    return result


def review_scene(loop, action, feedback, experiment, directory, closed):
    policy = loop.policy.reviewer if loop.policy else None
    if policy is None or policy.max_calls == 0 or feedback.get("final_test"):
        loop.reviews.event("review_deferred", {"reason": "review is unavailable in this scope"})
        return
    measured = getattr(loop.assess, "last", {})
    latest = getattr(loop.tools, "latest_proposal", {}) or {}
    # Schema-validation output must not replace substantive scene evidence.
    if not feedback.get("fit_feedback") and latest.get("native_feedback"):
        report_path = Path(latest["native_feedback"])
        if not report_path.resolve().is_relative_to(loop.root.resolve()):
            raise ValueError("latest native feedback is outside the owned fitting workspace")
        native = yaml.safe_load(report_path.read_text())
        if not isinstance(native, dict):
            raise ValueError("latest native feedback is not a report")
        facts = {
            "scene": latest["scene"],
            "initial_state": latest.get("initial_state"),
            "run": latest.get("run"),
            "report_path": str(report_path),
            "fit_feedback": {"physical": native},
            "review_images": latest.get("review_images", []),
            "recent_tool_feedback": fitting_feedback(feedback),
        }
    elif not feedback.get("fit_feedback") and measured.get("fit_feedback"):
        facts = {
            **fitting_feedback(measured),
            "recent_tool_feedback": fitting_feedback(feedback),
        }
    else:
        facts = fitting_feedback(feedback)
    facts.pop("expert_intervention", None)
    payload = json.dumps(facts, sort_keys=True, allow_nan=False)
    evidence_id = hashlib.sha256(payload.encode()).hexdigest()
    evidence = directory / f"review-evidence-{evidence_id[:16]}.json"
    if not evidence.exists():
        evidence.write_text(payload)
    files = {str(evidence): digest(evidence)}
    from arise.rsi.memory import case_graph, write_graph

    graph = case_graph(loop.root / "ledger.sqlite", experiment)
    graph_id = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()[:16]
    graph_path = directory / f"review-memory-{graph_id}.json"
    write_graph(graph_path, graph)
    files[str(graph_path)] = digest(graph_path)
    from arise.rsi.exploration import review_catalog

    catalog = json.dumps(review_catalog(loop.tools), sort_keys=True, allow_nan=False)
    catalog_id = hashlib.sha256(catalog.encode()).hexdigest()[:16]
    catalog_path = directory / f"review-tools-{catalog_id}.json"
    if not catalog_path.exists():
        catalog_path.write_text(catalog)
    files[str(catalog_path)] = digest(catalog_path)
    scene = facts.get("scene") or getattr(getattr(loop.assess, "config", None), "scene", None)
    if scene and Path(scene).is_file() and Path(scene).suffix in {".yaml", ".yml"}:
        files[str(Path(scene).resolve())] = digest(Path(scene))
        from arise.domain.contracts import (
            ExecutionProfiles,
            SceneSpec,
            apply_execution_profile,
            bind_replay_profile,
            read_contract,
        )

        candidate = read_contract(Path(scene), SceneSpec)
        from arise.rsi.evaluation import execution_references

        config = getattr(loop.assess, "config", None)
        profiles = getattr(config, "execution_profiles", None)
        effective = candidate
        if profiles:
            profile = next(
                p for p in read_contract(profiles, ExecutionProfiles).profiles if p.name == "replay"
            )
            baseline = read_contract(config.scene, SceneSpec)
            effective = apply_execution_profile(candidate, bind_replay_profile(baseline, profile))
        execution = directory / "review-execution.json"
        execution.write_text(
            json.dumps(
                {
                    "scope": "Declared effective replay configuration; native readback is separate",
                    "execution_references": execution_references(config),
                    "profile": str(profiles) if profiles else None,
                    "task": candidate.task.model_dump(mode="json"),
                    "intrinsic_mechanisms": [j.model_dump(mode="json") for j in candidate.joints],
                    "plant_drives": {
                        r.name: [a.model_dump(mode="json") for a in r.actuators]
                        for r in candidate.robots
                    },
                    "effective_replay_drives": {
                        r.name: [a.model_dump(mode="json") for a in r.actuators]
                        for r in effective.robots
                    },
                },
                indent=2,
            )
        )
        execution_sha = digest(execution)
        snapshot = directory / f"review-execution-{execution_sha[:16]}.json"
        if not snapshot.exists():
            snapshot.write_bytes(execution.read_bytes())
        execution.unlink()
        files[str(snapshot)] = execution_sha
    visual = facts.get("fit_feedback", {}).get("visual_evidence", {})
    if visual.get("manifest"):
        manifest = Path(visual["manifest"]).resolve()
        allowed = (directory, loop.root / "assessments" / experiment)
        if any(manifest.is_relative_to(p.resolve()) for p in allowed):
            files[str(manifest)] = digest(manifest)
    packet = {
        "experiment": experiment,
        "split": "fit",
        "scope": evidence_id,
        "question": action.rationale,
        "evidence": [f"fitting:{evidence_id}"],
        "files": files,
        "candidate": feedback.get("candidate"),
        "method": loop.method.pin.model_dump() if loop.method else None,
        "routes": closed,
        "unavailable_routes": loop.unavailable_tools,
        "tool_catalog": str(catalog_path),
        "costs": {k: facts.get(k) for k in ("elapsed_s", "cumulative_s", "cost_s")},
        "feedback": compact_feedback(facts, evidence),
    }
    from arise.rsi.replay_progress import replay_objective

    packet["replay_objective"] = replay_objective(loop.search.state)
    source_summary = getattr(getattr(loop.assess, "config", None), "resources", {}).get(
        "summary_source"
    )
    source_outcome = None
    if source_summary and Path(source_summary).is_file():
        source_outcome = yaml.safe_load(Path(source_summary).read_text()).get("source_outcome")
    packet["decision_context"] = {
        "source_outcome": source_outcome,
        "source_outcome_scope": "Source observation/inference; "
        "absent confidence or terminal visibility stays unknown",
        "latest_full_replay": loop.search.state.get("latest_full_replay"),
        "best_qualified_replay": loop.search.state.get("best_successful_replay"),
        "last_iteration": loop.search.state.get("last_iteration_intent"),
        "previous_advice_and_results": {
            k: v
            for k, v in loop.reviews.brief("").items()
            if k in {"advice", "decisions", "observations"}
        },
        "owner_workspace": str(directory),
        "authority": "Owner may edit owned, source-supported geometry/layout/camera estimates, "
        "contact representations and CPU asset programs. Measured hardware, actions/clocks, "
        "task predicates and splits stay fixed. Shared implementation uses capability.repair.",
    }
    diagnostics = None
    evaluator = getattr(getattr(loop.assess, "frozen", None), "evaluate", None)
    if scene and evaluator is not None and hasattr(evaluator, "phase"):
        from arise.rsi.evaluation import NativeEvaluator
        from arise.rsi.expert import fitting_resources

        resource_path = directory / f"expert-resources-{evidence_id[:16]}.json"
        fitting_resources(
            loop.root, experiment, loop.assess, Path(scene), resource_path, method=loop.method
        )
        files[str(resource_path)] = digest(resource_path)
        packet["resource_manifest"] = {
            "path": str(resource_path),
            "sha256": digest(resource_path),
        }
        # A review's worker must not share the mutable final-capture deadline.
        # Otherwise a late in-flight review job can inherit the owner's reserve.
        review_deadline = time.time() + policy.timeout_s
        if loop.decision_deadline_unix_s is not None:
            review_deadline = min(review_deadline, loop.decision_deadline_unix_s)
        diagnostic_evaluator = evaluator
        if isinstance(evaluator, NativeEvaluator):
            review_runner = Runner(loop.root, defer_if_busy=True)
            review_runner.deadline_unix_s = review_deadline
            diagnostic_evaluator = NativeEvaluator(evaluator.config, review_runner)

        diagnostic_directories = set()
        from arise.rsi.exploration import ExplorationTools

        exploration = ExplorationTools(
            loop.tools,
            diagnostic_evaluator,
            read_contract(Path(scene), SceneSpec),
            source=Path(scene),
        )

        def diagnostics(request, destination):
            diagnostic_directories.add(destination.resolve())
            if time.time() >= review_deadline:
                raise RuntimeError("expert diagnostic lease expired before launch")
            original = read_contract(Path(scene), SceneSpec)
            candidate = original
            if request.get("source"):
                from arise.rsi.expert import guard_counterfactual

                path = Path(request["source"])
                candidate = guard_counterfactual(
                    original,
                    read_contract(path, SceneSpec),
                    path,
                    destination.parent.parent,
                    loop.assess,
                )
            operation = request["operation"]
            if operation == "tool":
                return exploration.execute(request["tool"], destination)
            if operation == "fit_response":
                from arise.domain.contracts import write_contract
                from arise.domain.control_alignment import ControlFitArguments
                from arise.rsi.control_recipe import prepare, replay_candidate
                from arise.rsi.evaluation import requested_scene_fingerprint

                bound = destination.with_name(destination.name + "-input.yaml")
                write_contract(bound, candidate)
                arguments = ControlFitArguments.model_validate(
                    {
                        **request["response"],
                        "source": bound,
                    }
                )
                recipe = prepare(
                    loop.assess, arguments, destination.with_name(destination.name + "-source")
                )
                fitted = diagnostic_evaluator.control_fit(recipe, destination, defer_if_busy=True)
                if fitted["state"] == "completed" and arguments.target_profile == "replay":
                    fitted = replay_candidate(
                        recipe.parent / "original-scene.yaml", fitted, destination
                    )
                return {
                    **{
                        k: fitted.get(k)
                        for k in (
                            "state",
                            "run",
                            "error",
                            "execution_started",
                            "report_path",
                            "candidate_scene",
                        )
                    },
                    "valid": fitted["state"] == "completed",
                    "recommendation": (fitted.get("report") or {}).get("recommendation"),
                    "requested_scene_fingerprint": requested_scene_fingerprint(candidate),
                    "scope": "Source-response probe; task success remains unmeasured",
                }
            result = diagnostic_evaluator.phase(
                candidate,
                loop.assess.episodes[candidate.case],
                destination,
                "inspect" if operation == "inspect" else "physics",
                frames=12,
                diagnostic_until_s=request.get("until_s"),
                execution_profile="plant" if operation == "response" else "replay",
                capture_contacts=operation != "inspect",
                defer_if_busy=True,
            )
            return {
                "valid": result.get("valid"),
                "run": result.get("run"),
                "error": result.get("error"),
                "state": result.get("state"),
                "execution_started": result.get("execution_started"),
                "report_path": str(
                    destination / ("inspect.yaml" if operation == "inspect" else "replay.yaml")
                ),
                "task_outcome": result.get("report", {}).get("task_outcome"),
                "requested_scene_fingerprint": result.get("requested_scene_fingerprint"),
                "captured_scene_sha256": result.get("captured_scene_sha256"),
                "purpose": "expert-counterfactual"
                if request.get("source")
                else "expert-inspection",
            }

        def cancel_diagnostics():
            if isinstance(diagnostic_evaluator, NativeEvaluator):
                diagnostic_evaluator.runner.deadline_unix_s = time.time()
                import os

                from arise.runtime.process import process_identity

                with Store(loop.root / "ledger.sqlite") as store:
                    active = store.db.execute(
                        "SELECT id,definition FROM runs WHERE state IN ('queued','running')"
                    ).fetchall()
                    for row in active:
                        spec = json.loads(row["definition"])
                        if not any(
                            Path(p).resolve().is_relative_to(folder)
                            for p in spec["outputs"]
                            for folder in diagnostic_directories
                        ):
                            continue
                        owner = store.db.execute(
                            "SELECT detail FROM events WHERE entity=? AND kind='job_owner' "
                            "ORDER BY id DESC LIMIT 1",
                            (row["id"],),
                        ).fetchone()
                        if owner and json.loads(owner[0]) == process_identity(os.getpid()):
                            try:
                                diagnostic_evaluator.runner.cancel(row["id"])
                            except ValueError:
                                pass  # The recorded owned job completed between read/cancel.

        diagnostics.cancel = cancel_diagnostics

    session = loop.review_session or CodexSession(loop.root, loop.session.config)
    review_started, response = time.time(), None
    try:
        selected_images = loop._permitted_images(facts, directory)
        packet, selected_images = select_fitting_review_inputs(loop.root, packet, selected_images)
        packet["visual_evidence"] = (
            "explicit fitting/source and candidate selections"
            if selected_images
            else "unknown: no authorized pixels attached"
        )
        packet["native_visual_inventory"] = visual
        from arise.rsi.expert import snapshot_review_inputs

        packet = snapshot_review_inputs(loop.root, packet)
        files = packet["files"]
        response = review_fitting(
            loop.root,
            session,
            packet,
            images=selected_images,
            deadline_unix_s=loop.decision_deadline_unix_s,
            max_seconds=policy.timeout_s,
            max_calls=policy.max_calls,
            retry_technical=True,
            prior_experiments=tuple(
                (loop.finalization_continuation or {}).get("review_ancestors", ())
            ),
            **({"diagnostics": diagnostics} if diagnostics is not None else {}),
        )
    except (ValueError, RuntimeError, OSError, TypeError) as error:
        loop.reviews.event("review_deferred", {"reason": str(error)[:1000]})
    finally:
        if response and not response.get("cached"):
            loop._managed_wait(
                experiment, "review:" + response["review_id"], review_started, "expert-review"
            )
    loop._guard()
    if response and response.get("state") == "completed" and not response.get("cached"):
        # The next streak measures failed repairs after this new expert intervention.
        # Cumulative failures, search assessments, wall time and charges stay unchanged.
        loop.search.state["failed_full_replays"] = 0
    if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in files.items()):
        raise ValueError("expert review changed bound fitting evidence or candidate")
    loop.reviews.write()
    if response and response.get("state") == "completed":
        plan = response["review"].get("intervention")
        if plan:
            loop.search.state["current_intervention"] = {
                "review_id": response["review_id"],
                **plan,
            }
            response["executable_tools"] = [
                {
                    "name": step["name"],
                    "arguments": json.loads(step["arguments_json"]),
                    "expected_observation": step["expected_observation"],
                }
                for step in plan.get("tool_plan", [])
            ]
            seen = loop.search.state.setdefault("handled_intervention_reviews", [])
            if plan["route"] == "method" and response["review_id"] not in seen:
                seen.append(response["review_id"])
                reproduction = None
                if plan.get("proposal"):
                    proposal = Path(plan["proposal"])
                    if proposal.suffix in {".json", ".yaml", ".yml"}:
                        value = yaml.safe_load(proposal.read_text())
                        if (
                            isinstance(value, dict)
                            and value.get("version") == "repair-reproduction-1"
                        ):
                            latest = getattr(loop.tools, "latest_proposal", {})
                            reproduction = {
                                "scene": value.get("scene") or latest.get("scene"),
                                "initial_state": value.get("initial_state")
                                or latest.get("initial_state"),
                                "fitting": value.get("fitting", {}),
                            }
                response["development_request"] = {
                    "name": "capability.repair",
                    "arguments": {
                        "capability": plan["capability"] or "scene.procedure",
                        "problem": plan["objective"]
                        + "\nPreserve: "
                        + str(plan["preserve"])
                        + "\nTest: "
                        + plan["next_test"],
                        **(
                            {
                                "reproduction": str(
                                    directory
                                    / ("review-reproduction-" + response["review_id"] + ".json")
                                )
                            }
                            if reproduction is not None
                            else {}
                        ),
                    },
                    "scope": "Owner chooses adoption and submits this request; expert advice "
                    "does not synchronously start development or block the owner",
                }
                if reproduction is not None:
                    path = Path(response["development_request"]["arguments"]["reproduction"])
                    path.write_text(
                        json.dumps({"version": "repair-reproduction-1", **reproduction})
                    )
    return response
