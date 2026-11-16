"""Bounded fitting-memory graphs projected from the existing immutable ledger."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from arise.runtime.provenance import digest


def owned_fitting_work(directory: Path):
    """Expose bounded case programs/notes so experts and method authors can reuse work."""
    root = directory.resolve()
    reserved = re.compile(
        r"^(memory|feedback|request|action|launch|host-|ledger|expert-|review-|scene-terminal)"
    )
    selected = []
    for folder in (root, root / "analysis", root / ".candidate-programs"):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if (
                path.is_file()
                and path.resolve().is_relative_to(root)
                and path.suffix in {".py", ".md", ".json"}
                and not reserved.match(path.name)
                and path.stat().st_size <= 256 * 1024
            ):
                selected.append(path)
    return sorted(selected, key=lambda p: p.stat().st_mtime, reverse=True)[:64]


def fitting_lineage(ledger: Path, experiment: str):
    """Only explicit host-admitted same-source continuations share case artifacts."""
    lineage = [experiment]
    if not ledger.exists():
        return lineage
    with sqlite3.connect(f"file:{ledger.resolve()}?mode=ro", uri=True) as db:
        while True:
            row = db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='research_continuation' "
                "ORDER BY id DESC LIMIT 1",
                (lineage[-1],),
            ).fetchone()
            parent = json.loads(row[0]).get("parent_experiment") if row else None
            if not parent:
                return lineage
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", parent) or parent in lineage:
                raise ValueError("invalid fitting-memory continuation lineage")
            lineage.append(parent)


def case_graph(ledger: Path, experiment: str, *, limit=12):
    """Keep observations, proposed causes, advice and actual method use distinct."""
    objective_keys = (
        "first_physical_failure",
        "latest_full_replay",
        "best_successful_replay",
        "observed_successful_replay",
        "last_iteration_intent",
        "current_intervention",
        "recovery_plan",
        "evidence_scopes",
    )
    graph = {
        "version": "fitting-memory-graph-1",
        "experiment": experiment,
        "scope": "Fitting only. Advice and hypotheses are not measured causes or benefits.",
        "nodes": [],
        "edges": [],
        "persistent_objective": {
            "closed_hypotheses": {},
            **dict.fromkeys(objective_keys),
            "scope": "Retained outside the recent-node window; "
            "observations and proposed causes stay distinct",
        },
    }
    if not ledger.exists():
        return graph
    kinds = (
        "recursion",
        "baseline_assessment",
        "research_checkpoint",
        "review_result",
        "review_diagnostic_result",
        "review_diagnostic_failed",
        "review_decision",
        "scene_action_received",
        "method_used",
        "method_constructed",
        "method_guidance_used",
        "capability_admitted",
        "capability_inherited",
        "capability_reuse_feedback",
        "native_physics_observed",
        "native_phase_observed",
    )
    with sqlite3.connect(f"file:{ledger.resolve()}?mode=ro", uri=True) as db:
        lineage = fitting_lineage(ledger, experiment)
        graph["lineage"] = lineage
        rows = db.execute(
            "SELECT id,entity,kind,created,detail FROM events WHERE entity IN ("
            + ",".join("?" for _ in lineage)
            + ") AND kind IN ("
            + ",".join("?" for _ in kinds)
            + ") ORDER BY id DESC LIMIT ?",
            (*lineage, *kinds, limit * len(kinds)),
        ).fetchall()
        critical = db.execute(
            "SELECT detail FROM events WHERE entity IN ("
            + ",".join("?" for _ in lineage)
            + ") AND kind='research_checkpoint' ORDER BY id DESC LIMIT 1",
            lineage,
        ).fetchone()
    if critical:
        checkpoint = json.loads(critical[0])
        search = checkpoint.get("search", {})
        graph["persistent_objective"] = {
            "closed_hypotheses": checkpoint.get("routes", {}),
            **{k: search.get(k) for k in objective_keys},
            "scope": "Retained outside the recent-node window; "
            "observations and proposed causes stay distinct",
        }
    counts = {}
    selected = []
    reviews = {}
    for _, _, kind, _, raw in rows:
        detail = json.loads(raw)
        if kind == "review_result" and detail.get("state") == "completed" and detail.get("report"):
            reviews.setdefault(str(Path(detail["report"]).parent), detail["review_id"])
    for identity, entity, kind, created, raw in rows:
        owner = (ledger.parent / "agents" / entity).resolve()
        detail = json.loads(raw)
        if detail.get("final_test") or detail.get("split", "fit") != "fit":
            continue
        counts[kind] = counts.get(kind, 0) + 1
        if counts[kind] > limit:
            continue
        node = {
            "id": f"event:{identity}",
            "created": created,
            "record": identity,
            "origin_experiment": entity,
            "historical_context": entity != experiment,
        }
        if kind in {"recursion", "baseline_assessment"}:
            candidate = detail.get("candidate")
            if not candidate:
                continue
            node.update(
                id="candidate:" + candidate,
                type="candidate_measurement",
                candidate=candidate,
                status=detail.get("decision"),
                stage=detail.get("stage"),
                round=detail.get("round"),
                scene=detail.get("scene"),
                metrics=detail.get("metrics", {}),
                measured_facts=detail.get("hard_constraints", {}),
                comparison=detail.get("progress_comparison", {}),
                hypothesis=detail.get("intent"),
                run_evidence=detail.get("run_evidence", {}),
            )
            if detail.get("parent"):
                graph["edges"].append(
                    {
                        "from": node["id"],
                        "to": "candidate:" + detail["parent"],
                        "relation": "compared_with_parent",
                    }
                )
        elif kind == "research_checkpoint":
            feedback = detail.get("feedback", {})
            if not feedback.get("run"):
                continue
            node.update(
                type="tool_observation",
                status="observed" if feedback.get("valid") else "execution_failed",
                run=feedback["run"],
                report=feedback.get("report_path"),
                captured_scene=feedback.get("captured_scene"),
                facts=feedback.get("diagnostics", {}),
                scope="Native/tool readback; not an assessed candidate or method gain",
            )
        elif kind == "review_result":
            if detail.get("state") != "completed":
                continue
            review = detail.get("review", {})
            node.update(
                id="review:" + detail["review_id"],
                type="expert_advice",
                status="advisory",
                assessment=review.get("assessment"),
                repair_plan=review.get("repair_plan"),
                verification=review.get("verification"),
                hypotheses=review.get("hypotheses"),
                unknowns=review.get("unknowns"),
                evidence=review.get("evidence"),
                intervention=review.get("intervention"),
                method_question=review.get("method_question"),
                diagnostics=detail.get("diagnostics"),
            )
        elif kind in {"review_diagnostic_result", "review_diagnostic_failed"}:
            result = detail.get("result", {})
            node.update(
                id="exploration:" + str(detail.get("request") or identity),
                type="expert_exploration",
                status="failed" if kind.endswith("failed") else result.get("state", "observed"),
                action=detail.get("action"),
                result=result,
                error=detail.get("error"),
                directory=detail.get("directory"),
                scope="Expert probe/prototype; owner adoption and downstream benefit are separate",
            )
            review_id = reviews.get(detail.get("directory"))
            if review_id:
                graph["edges"].append(
                    {
                        "from": "review:" + review_id,
                        "to": node["id"],
                        "relation": "informed_by_exploration",
                    }
                )
        elif kind == "review_decision":
            node.update(
                type="advice_decision", status=detail.get("decision"), reason=detail.get("reason")
            )
            if detail.get("review_id"):
                graph["edges"].append(
                    {
                        "from": node["id"],
                        "to": "review:" + detail["review_id"],
                        "relation": "evaluates_advice",
                    }
                )
        elif kind == "scene_action_received":
            path = Path(detail.get("output", "")).resolve()
            if (
                not path.is_relative_to(owner)
                or not path.is_file()
                or path.stat().st_size > 65536
                or digest(path) != detail.get("sha256")
            ):
                continue
            try:
                action = json.loads(path.read_text())
            except (ValueError, OSError):
                continue
            action = action.get("action", action)
            node.update(
                type="owner_hypothesis",
                status="proposed",
                rationale=action.get("rationale"),
                intent=action.get("iteration"),
                action=action.get("kind"),
                artifact=str(path),
            )
        elif kind in {"native_physics_observed", "native_phase_observed"}:
            result = detail["result"]
            node.update(
                type="native_phase_observation",
                status="measured",
                run=result.get("run"),
                scene=result.get("captured_scene"),
                proposal_scene=result.get("proposal_scene"),
                physics_identity=detail.get("physics_identity"),
                facts=result.get("diagnostics", {}),
                scope="Fitting native actor phases; not complete reconstruction",
            )
            construction = result.get("measurement_identity", {}).get("constructed_by")
            if construction:
                graph["edges"].append(
                    {
                        "from": node["id"],
                        "to": "construction:" + construction["run"],
                        "relation": "measured_exact_constructed_input",
                    }
                )
        elif kind == "method_constructed":
            node.update(
                id="construction:" + detail["run"],
                type="method_construction",
                status=detail.get("state"),
                method=detail.get("version"),
                scene=detail.get("scene"),
                scene_sha256=detail.get("scene_sha256"),
                program_run=detail["run"],
                native_runs=detail.get("native_runs", []),
                scope="Program/tool composition completed; measured quality is separate",
            )
        elif kind == "capability_reuse_feedback":
            node.update(
                type="subsequent_capability_measurement",
                status="observed",
                capability=detail.get("capability"),
                method=detail.get("version"),
                candidate=detail.get("candidate"),
                metrics=detail.get("metrics"),
                comparison=detail.get("comparison"),
                causal_benefit=detail.get("causal_benefit"),
            )
            graph["edges"].append(
                {
                    "from": node["id"],
                    "to": "candidate:" + detail["candidate"],
                    "relation": "measured_after_capability_use",
                }
            )
        elif kind in {"capability_admitted", "capability_inherited"}:
            node.update(
                type="capability_binding",
                status="published" if kind == "capability_admitted" else "inherited",
                capability=detail.get("capability"),
                method=detail.get("method"),
                development=detail.get("development"),
                measured_benefit=detail.get("downstream_benefit"),
                scope="Exact version available; execution and downstream benefit are separate",
            )
        else:
            if detail.get("state") != "completed":
                continue
            node.update(
                type="method_application",
                status="executed",
                method=detail.get("version"),
                runs=detail.get("native_runs", [detail.get("run")]),
                retrieved=detail.get("experience_retrieved"),
                applied=detail.get("experience_applied"),
                measured_benefit=detail.get("measured_experience_benefit"),
            )
            if detail.get("candidate"):
                graph["edges"].append(
                    {
                        "from": node["id"],
                        "to": "candidate:" + detail["candidate"],
                        "relation": "executed_on",
                    }
                )
        selected.append(node)
    unique = {}
    for node in selected:
        unique.setdefault(node["id"], node)
    graph["nodes"] = list(reversed(list(unique.values())))
    # Referenced older candidates remain references, never invented measurements.
    identities = {n["id"] for n in graph["nodes"]}
    for edge in graph["edges"]:
        for endpoint in (edge["from"], edge["to"]):
            if endpoint not in identities:
                graph["nodes"].append({"id": endpoint, "type": "earlier_record_reference"})
                identities.add(endpoint)
    return graph


def write_graph(path: Path, graph: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".new.json")
    temporary.write_text(json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def shared_fitting_graph(ledger: Path, experiments: tuple[str, ...], output: Path):
    """Only method developers receive this cross-case view, never another scene's layout."""
    graph = {
        "version": "study-fitting-memory-1",
        "scope": "Development fitting only. Transfer procedures, not case/layout answers.",
        "cases": [case_graph(ledger, name, limit=8) for name in experiments],
    }
    identity = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()[:16]
    snapshot = output.with_name(f"{output.stem}-{identity}{output.suffix}")
    if not snapshot.exists():
        write_graph(snapshot, graph)
    return snapshot
