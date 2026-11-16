"""On-demand versioned capability repair through the existing development loop."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import yaml

from arise.rsi.agent import CodexSession, recoverable_transport
from arise.rsi.memory import case_graph, owned_fitting_work, write_graph
from arise.rsi.methods import DevelopmentLoop, InheritedMethod, MethodPin, load_develop_config
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def comparison_protocol_versions():
    """A repaired comparison host may resume without relabeling its scientific proposal."""
    parent = Path(__file__).parent
    return {
        str(path): digest(path)
        for path in (
            parent / "development.py",
            parent / "methods/controller.py",
            parent / "methods/pipeline.py",
            parent / "methods/native_geometry.py",
            parent.parent / "runtime/jobs.py",
        )
    }


class CapabilityRepair:
    """Keep one scene owner; delegate only the admitted reusable procedure."""

    def __init__(self, loop, experiment, factory=None):
        self.loop, self.experiment, self.factory = loop, experiment, factory
        self.paths = getattr(getattr(loop.assess, "config", None), "capability_development", {})
        self.bindings = {}
        self.names = tuple(dict.fromkeys((*self.paths, *(("scene.procedure",) if factory else ()))))
        with Store(loop.root / "ledger.sqlite") as store:
            rows = store.db.execute(
                "SELECT detail FROM events WHERE entity=? "
                "AND kind IN ('capability_admitted','capability_inherited') "
                "ORDER BY id",
                (experiment,),
            ).fetchall()
        for row in rows:
            value = json.loads(row[0])
            self.bindings[value["capability"]] = value
            loop.tools.capabilities[value["capability"]] = InheritedMethod(
                loop.root, MethodPin.model_validate(value["method"]), loop.runner
            )
        # Pin once at owner entry. A resumed owner never follows a mutable latest alias.
        with Store(loop.root / "ledger.sqlite") as store:
            shared = store.db.execute(
                "SELECT entity,detail FROM events WHERE kind='capability_admitted' ORDER BY id"
            ).fetchall()
        latest = {}
        for row in shared:
            value = json.loads(row["detail"])
            name = value["capability"]
            compatible = (
                name == "scene.procedure"
                and factory is not None
                or name in self.paths
                and value.get("source_config_sha256") == digest(self.paths[name])
            )
            if compatible and name not in self.bindings:
                latest[name] = {**value, "inherited_from": row["entity"]}
        for name, value in latest.items():
            self.bindings[name] = value
            loop.tools.capabilities[name] = InheritedMethod(
                loop.root, MethodPin.model_validate(value["method"]), loop.runner
            )
            with Store(loop.root / "ledger.sqlite") as store:
                store.event(experiment, "capability_inherited", value)

    def __call__(self, capability, problem, workspace, output, *, reproduction=None):
        started = time.time()
        try:
            return self._repair(capability, problem, workspace, output, reproduction=reproduction)
        finally:
            self.loop._managed_wait(
                self.experiment,
                "development:" + capability + ":" + str(started),
                started,
                "capability preparation/development/comparison",
            )

    def _repair(self, capability, problem, workspace, output, *, reproduction=None):
        loop = self.loop
        if not loop.policy.learn_experience or loop.policy.final_test:
            raise ValueError("capability development is closed after method freeze")
        path = self.paths.get(capability)
        if path is None and self.factory is not None:
            path = self.factory(capability, problem)
        if path is None:
            raise ValueError("capability has no admitted development suite")
        config = load_develop_config(Path(path))
        from arise.domain.contracts import read_contract
        from arise.rsi.methods.config import MethodSuite

        base_suite = read_contract(config.suite, MethodSuite)
        validator = base_suite.pipeline_validator
        host_key = hashlib.sha256(
            json.dumps(
                {
                    "capability": capability,
                    "config": digest(Path(path)),
                    "suite": digest(config.suite),
                    "comparison_protocols": comparison_protocol_versions(),
                    "validator_code": {
                        str((config.suite.parent / p).resolve()): digest(config.suite.parent / p)
                        for p in validator.code_inputs
                    }
                    if validator
                    else {},
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:24]
        with Store(loop.root / "ledger.sqlite") as store:
            blocked = store.db.execute(
                "SELECT detail FROM events WHERE kind='capability_host_block' "
                "AND json_extract(detail,'$.host_key')=? ORDER BY id DESC LIMIT 1",
                (host_key,),
            ).fetchone()
        if blocked:
            return {
                **json.loads(blocked[0]),
                "cached": True,
                "next_action": "This unchanged comparison needs host recovery. Keep the "
                "archived proposal; use another available front. No developer was started.",
            }
        if reproduction is None and config.suite.is_file():
            latest = getattr(loop.tools, "latest_proposal", None)
            if latest and validator is not None:
                reproduction = {
                    "scene": latest["scene"],
                    "initial_state": latest["initial_state"],
                    "fitting": {"native_feedback": latest["native_feedback"]},
                }
        if reproduction is not None:
            from arise.rsi.methods.reproduction import bind_reproduction

            path = bind_reproduction(loop, config, Path(path), workspace, reproduction)
            config = load_develop_config(path)
        source_sha = digest(Path(path))
        if capability not in self.bindings:
            with Store(loop.root / "ledger.sqlite") as store:
                rows = store.db.execute(
                    "SELECT detail FROM events WHERE kind='capability_admitted' ORDER BY id DESC"
                ).fetchall()
            shared = next(
                (
                    v
                    for row in rows
                    if (v := json.loads(row[0])).get("capability") == capability
                    and v.get("source_config_sha256") == source_sha
                ),
                None,
            )
            if shared:
                self.bindings[capability] = shared
                loop.tools.capabilities[capability] = InheritedMethod(
                    loop.root, MethodPin.model_validate(shared["method"]), loop.runner
                )
                return {
                    "state": "completed",
                    **shared,
                    "cached": True,
                    "next_action": "Consume the published capability before requesting repair.",
                }
        if capability in self.bindings:
            config = config.model_copy(
                update={
                    "baseline": None,
                    "baseline_release": MethodPin.model_validate(
                        self.bindings[capability]["method"]
                    ),
                }
            )
        parent = self.bindings.get(capability, {}).get("method") or (
            config.baseline_release.model_dump() if config.baseline_release else None
        )
        key = hashlib.sha256(
            json.dumps([capability, problem, source_sha, parent], sort_keys=True).encode()
        ).hexdigest()[:12]
        continuation = getattr(loop, "finalization_continuation", None) or {}
        with Store(loop.root / "ledger.sqlite") as store:
            owners = [self.experiment]
            parent_owner = continuation.get("experiment")
            while parent_owner:
                if parent_owner in owners:
                    raise ValueError("capability continuation ancestry contains a cycle")
                owners.append(parent_owner)
                previous = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='research_continuation' "
                    "ORDER BY id DESC LIMIT 1",
                    (parent_owner,),
                ).fetchone()
                parent_owner = json.loads(previous[0])["parent_experiment"] if previous else None
            placeholders = ",".join("?" for _ in owners)
            requests = [
                {**json.loads(r["detail"]), "request_owner": r["entity"]}
                for r in store.db.execute(
                    f"SELECT entity,detail FROM events WHERE entity IN ({placeholders}) "
                    "AND kind='capability_repair_requested' "
                    "ORDER BY id DESC",
                    tuple(owners),
                )
            ]
            results = {
                (row["entity"], v["key"]): v
                for row in store.db.execute(
                    f"SELECT entity,detail FROM events WHERE entity IN ({placeholders}) "
                    "AND kind='capability_repair_result' "
                    "ORDER BY id",
                    tuple(owners),
                )
                if (v := json.loads(row["detail"]))
            }
            unresolved = next(
                (
                    v
                    for v in requests
                    if v["capability"] == capability
                    and v["source_config_sha256"] == source_sha
                    and v.get("parent_method") == parent
                    and results.get((v["request_owner"], v["key"]), {}).get("state")
                    in {None, "interrupted", "agent_failed"}
                ),
                None,
            )
            if unresolved:
                key = unresolved["key"]
                store.event(
                    self.experiment,
                    "capability_repair_followup",
                    {
                        "key": key,
                        "continued_from": unresolved["request_owner"],
                        "problem": problem,
                        "scope": "Continue the unresolved request and its original "
                        "definition/clock",
                    },
                )
            else:
                store.event(
                    self.experiment,
                    "capability_repair_requested",
                    {
                        "key": key,
                        "capability": capability,
                        "source_config_sha256": source_sha,
                        "parent_method": parent,
                    },
                )
        request_owner = unresolved["request_owner"] if unresolved else self.experiment
        support = loop.root / "repairs" / request_owner / key
        support.mkdir(parents=True, exist_ok=True)
        saved_config = support / "development.yaml"
        request = support / "problem.json"
        if not request.exists():
            from arise.rsi.replay_progress import replay_objective

            request.write_text(
                json.dumps(
                    {
                        "capability": capability,
                        "problem": problem,
                        "replay_objective": replay_objective(
                            getattr(getattr(loop, "search", None), "state", {})
                        ),
                        "source_scene": str(loop.assess.config.scene),
                        "scope": "Fitting-only repair; raw actions, scorer and splits "
                        "remain fixed.",
                    },
                    indent=2,
                )
            )
        from arise.rsi.expert import snapshot_review_inputs

        if saved_config.exists():
            config = load_develop_config(saved_config)
            updates = support / "updates"
            updates.mkdir(exist_ok=True)
            revision = updates / f"{len(list(updates.iterdir())) + 1:03d}"
            revision.mkdir()
            graph = revision / "fitting-memory.json"
            write_graph(graph, case_graph(loop.root / "ledger.sqlite", self.experiment))
            problem_path = revision / "problem.json"
            from arise.rsi.replay_progress import replay_objective

            problem_path.write_text(
                json.dumps(
                    {
                        "problem": problem,
                        "capability": capability,
                        "replay_objective": replay_objective(
                            getattr(getattr(loop, "search", None), "state", {})
                        ),
                        "previous_problem": str(request),
                        "scope": "Versioned new fitting evidence; "
                        "original request/clock remain unchanged",
                    },
                    indent=2,
                )
            )
            packet = {
                "experiment": self.experiment,
                "files": {
                    str(p): digest(p)
                    for p in (
                        graph,
                        problem_path,
                        *owned_fitting_work(workspace),
                        *sorted(workspace.glob("feedback-*.json"))[-3:],
                    )
                },
            }
            if hasattr(getattr(loop.assess, "frozen", None), "evaluate"):
                from arise.rsi.expert import fitting_resources

                resources = revision / "fitting-resources.json"
                latest = getattr(loop.tools, "latest_proposal", {}) or {}
                source = Path(latest.get("scene") or loop.assess.config.scene)
                fitting_resources(
                    loop.root, self.experiment, loop.assess, source, resources, method=loop.method
                )
                packet["resource_manifest"] = {"path": str(resources), "sha256": digest(resources)}
            work = snapshot_review_inputs(loop.root, packet)
            followup = revision / "packet.json"
            followup.write_text(json.dumps(work, indent=2))
        else:
            followup = None
            graph = support / "fitting-memory.json"
            write_graph(graph, case_graph(loop.root / "ledger.sqlite", self.experiment))
            resources = None
            if hasattr(getattr(loop.assess, "frozen", None), "evaluate"):
                from arise.rsi.expert import fitting_resources

                resources = support / "fitting-resources.json"
                source = Path(
                    getattr(loop.assess, "last", {}).get("scene") or loop.assess.config.scene
                )
                fitting_resources(
                    loop.root, self.experiment, loop.assess, source, resources, method=loop.method
                )
            packet = {
                "experiment": self.experiment,
                "files": {
                    str(p): digest(p)
                    for p in (
                        graph,
                        *owned_fitting_work(workspace),
                        *sorted(workspace.glob("feedback-*.json"))[-3:],
                    )
                },
            }
            if resources:
                packet["resource_manifest"] = {"path": str(resources), "sha256": digest(resources)}
            work = snapshot_review_inputs(loop.root, packet)
            config = config.model_copy(
                update={
                    "fitting_inputs": tuple(
                        dict.fromkeys(
                            (*config.fitting_inputs, request, *(Path(p) for p in work["files"]))
                        )
                    ),
                    "fitting_manifests": tuple(
                        dict.fromkeys(
                            (
                                *config.fitting_manifests,
                                *((Path(work["resource_manifest"]["path"]),) if resources else ()),
                            )
                        )
                    ),
                }
            )
            config = config.model_copy(
                update={
                    "deadline_unix_s": min(
                        config.deadline_unix_s or float("inf"),
                        loop.decision_deadline_unix_s or float("inf"),
                    )
                }
            )
            if config.deadline_unix_s == float("inf"):
                config = config.model_copy(update={"deadline_unix_s": None})
            saved_config.write_text(yaml.safe_dump(config.model_dump(mode="json")))
        name = request_owner + "-develop-" + key
        session = CodexSession(
            loop.root,
            loop.session.config.model_copy(update={"workspace": None}),
            **({"resume_from": config.resume_from} if config.resume_from else {}),
        )
        development = DevelopmentLoop(loop.root, session, config)
        if followup is not None:
            from arise.rsi.methods.controller import append_fitting_evidence

            append_fitting_evidence(loop.root, name, followup)
        result = development.run(name)
        if result.get("state") in {"agent_failed", "interrupted"} and recoverable_transport(
            result.get("error") or result.get("reason")
        ):
            with Store(loop.root / "ledger.sqlite") as store:
                store.event(
                    self.experiment,
                    "capability_transport_recovery",
                    {
                        "development": name,
                        "previous": result,
                        "scope": "One same-definition retry; original deadline and costs retained",
                    },
                )
            result = development.run(name)
        with Store(loop.root / "ledger.sqlite") as store:
            store.event(self.experiment, "capability_repair_result", {"key": key, **result})
        loop._guard()
        if result.get("state") != "published":
            infrastructure = result.get("failure_kind") == "infrastructure" or (
                result.get("state") == "interrupted"
                and result.get("reason") == "comparison infrastructure/evidence unknown"
            )
            public = {
                k: result.get(k)
                for k in (
                    "state",
                    "error",
                    "reason",
                    "phase",
                    "method_attempts",
                    "evaluated_candidates",
                    "published_versions",
                    "method_generations",
                    "candidate",
                    "technical_failure",
                )
                if k in result
            }
            feedback = {
                "state": "host_failed"
                if infrastructure
                else "deferred"
                if recoverable_transport(result.get("error") or result.get("reason"))
                else "unavailable",
                "failure_kind": "infrastructure"
                if infrastructure
                else "transport"
                if recoverable_transport(result.get("error") or result.get("reason"))
                else "evaluated_or_unavailable",
                "development": {"name": name, **public},
                "scope": "Parent retained; no capability improvement claimed",
            }
            if infrastructure:
                feedback.update(
                    host_key=host_key,
                    capability=capability,
                    next_action="Recover the failed host comparison from its receipt and "
                    "existing archive; another developer cannot repair frozen host code. "
                    "Other tools and independent capability definitions remain available.",
                )
                with Store(loop.root / "ledger.sqlite") as store:
                    store.event(self.experiment, "capability_host_block", feedback)
            return feedback
        pin = MethodPin.model_validate(result["method"])
        method = InheritedMethod(loop.root, pin, loop.runner)
        loop.tools.capabilities[capability] = method
        value = {
            "capability": capability,
            "method": pin.model_dump(),
            "archive_sha256": method.definition["archive_sha"],
            "development": name,
            "suite": str(config.suite),
            "suite_sha256": digest(config.suite),
            "source_config_sha256": source_sha,
            "scope": method.definition.get("scope"),
            "downstream_benefit": None,
        }
        self.bindings[capability] = value
        with Store(loop.root / "ledger.sqlite") as store:
            store.event(self.experiment, "capability_admitted", value)
        return {
            "state": "completed",
            **value,
            "next_action": "Invoke this exact capability and consume its output in this CLI. "
            "Publication alone does not establish reconstruction benefit.",
        }
