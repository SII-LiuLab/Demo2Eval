"""Shared scene-session entry point for the CLI and resumable campaign scheduler."""

import json
import sqlite3
import time
from pathlib import Path

import yaml

from arise.domain.contracts import SceneSpec, read_contract
from arise.runtime.capabilities import Registry
from arise.runtime.config import resolve_document, resolved_snapshot, write_snapshot
from arise.runtime.layout import guidance_files
from arise.runtime.provenance import digest


def preparation_cost(config, workbench: Path) -> float:
    """Charge recorded upstream work once, including failures and CLI reasoning."""
    runs = set(getattr(config, "preparation_runs", ()))
    if config.initialization_run:
        runs.add(config.initialization_run)
    agents = set(getattr(config, "preparation_agents", ()))
    event = getattr(config, "source_preparation_event", None)
    if not runs and not agents and event is None:
        return 0.0
    elapsed = 0.0
    with sqlite3.connect(f"file:{(workbench / 'ledger.sqlite').resolve()}?mode=ro", uri=True) as db:
        for identity in runs:
            row = db.execute("SELECT state,result FROM runs WHERE id=?", (identity,)).fetchone()
            if row is None or row[0] not in {"completed", "failed", "cancelled"}:
                raise ValueError("preparation must identify a finished host run")
            result = json.loads(row[1])
            if result.get("cache_hit"):
                raise ValueError("charge original preparation runs, not cache-hit lookups")
            if identity == config.initialization_run and row[0] != "completed":
                raise ValueError("initialization must identify a completed host run")
            elapsed += result["elapsed_s"]
        for name in agents:
            turns = db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='agent_turn'", (name,)
            ).fetchall()
            if not turns:
                raise ValueError("missing preparation CLI evidence")
            for row in turns:
                result = json.loads(row[0])
                if result["state"] in {"starting", "running"}:
                    raise ValueError("preparation CLI session is still active")
                elapsed += result["elapsed_s"]
        if event is not None:
            row = db.execute("SELECT kind,detail FROM events WHERE id=?", (event,)).fetchone()
            if row is None or row[0] != "source_preparation_completed":
                raise ValueError("missing host source-preparation event")
            elapsed += json.loads(row[1])["groups"][config.group]["elapsed_s"]
    return elapsed


def run_scene(
    *,
    workbench: Path,
    harness: Path,
    group: str,
    experiment: str,
    agent_config: Path,
    policy_path: Path,
    prompt_path: Path | None = None,
    images: tuple[Path, ...] = (),
    turn_slice: int | None = None,
    method=None,
    final_test: bool | None = None,
    learn_experience: bool | None = None,
    evaluation_suite: str | None = None,
    deadline_unix_s: float | None = None,
    finalize_from: str | None = None,
    resume_search_from: str | None = None,
    identity: dict | None = None,
    dialogue_from: str | None = None,
    development_factory=None,
    capability_pins=None,
) -> dict:
    started_unix_s = time.time()
    execution_start_unix_s = started_unix_s
    from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
    from arise.rsi.benchmark import NativeBenchmark
    from arise.rsi.config import ResearchPolicy, load_loop_config
    from arise.rsi.loop import ResearchLoop

    if not experiment or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in experiment
    ):
        raise ValueError("experiment must use letters, digits, '-' and '_'")
    repository = Path(__file__).resolve().parents[2]
    config = load_loop_config(harness, group)
    dialogue = None
    if dialogue_from is not None:
        if final_test is True or not identity or identity.get("phase") != "warmup":
            raise ValueError("dialogue inheritance is limited to the same warmup fitting source")
        dialogue = fitting_dialogue_context(workbench, dialogue_from, config)
    if identity is not None:
        from arise.runtime.store import Store

        value = {
            **identity,
            "entity": experiment,
            "task": group,
            "episode": read_contract(config.scene, SceneSpec).case,
            "method": method.model_dump() if method else None,
        }
        with Store(workbench / "ledger.sqlite") as store:
            prior = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='scene_identity' LIMIT 1",
                (experiment,),
            ).fetchone()
            if prior is None:
                store.event(experiment, "scene_identity", value)
            elif json.loads(prior[0]) != value:
                raise ValueError("scene identity changed across a continuation")
    preparation_s = preparation_cost(config, workbench)
    started_unix_s -= preparation_s
    policy = read_contract(policy_path, ResearchPolicy)
    policy = policy.model_copy(update={"reward": (repository / policy.reward).resolve()})
    source_context = None
    if getattr(config, "source_owner", None) is not None and not (
        resume_search_from or dialogue_from or finalize_from
    ):
        source_context = source_owner_context(workbench, config)
        started_unix_s = source_context["started_unix_s"]
        deadline_unix_s = min(deadline_unix_s or float("inf"), started_unix_s + policy.wall_seconds)
    if policy.review_images:
        scene = read_contract(config.scene, SceneSpec)
        if set(s.name for s in scene.sensors) != set(policy.review_cameras):
            raise ValueError("scene cameras differ from the permitted image review scope")
    saved_configuration = workbench.resolve() / "experiments" / experiment / "resolved.yaml"
    if saved_configuration.is_file():
        previous = yaml.safe_load(saved_configuration.read_text())
        execution_start_unix_s = previous["preparation"]["execution_start_unix_s"]
        started_unix_s = execution_start_unix_s - preparation_s
    continuation = None
    if finalize_from is not None and resume_search_from is not None:
        raise ValueError("choose finalization or explicit search continuation")
    if resume_search_from is not None:
        if final_test is True:
            raise ValueError("held-out evaluation cannot resume fitting search")
        continuation = search_continuation(workbench, resume_search_from, policy, config, method)
    elif finalize_from is not None:
        continuation = finalization_continuation(workbench, finalize_from, policy)
    if continuation is not None:
        if saved_configuration.is_file():
            continuation = pinned_continuation(previous, continuation)
        started_unix_s = continuation["started_unix_s"]
        prior = continuation["preparation"]
        execution_start_unix_s = prior["execution_start_unix_s"]
        preparation_s = prior["charged_wall_s"]
        deadline_unix_s = min(
            deadline_unix_s or continuation["deadline_unix_s"], continuation["deadline_unix_s"]
        )
    documents = resolved_snapshot(
        {
            "tools": config.tools,
            "agent": agent_config,
            "research": policy_path,
            "scoring": config.scoring,
            "selection": config.policy,
            "reward": policy.reward,
        }
    )
    if method is not None:
        policy = policy.model_copy(update={"method": method})
    if capability_pins is not None:
        policy = policy.model_copy(update={"capability_pins": capability_pins})
    if final_test is not None:
        policy = policy.model_copy(update={"final_test": final_test})
    if learn_experience is not None:
        policy = policy.model_copy(update={"learn_experience": learn_experience})
    prompt_path = prompt_path or (repository / "arise/rsi/prompts" / f"{policy.role}.txt")
    guidance = {str(p): digest(p) for p in (*guidance_files(repository), prompt_path.resolve())}
    documents["documents"]["research"] = policy.model_dump(mode="json")
    documents["guidance_sha256"] = guidance
    documents["case"] = config.model_dump(mode="json")
    documents["preparation"] = {
        "run": config.initialization_run,
        "upstream_runs": list(getattr(config, "preparation_runs", ())),
        "upstream_agents": list(getattr(config, "preparation_agents", ())),
        "source_preparation_event": getattr(config, "source_preparation_event", None),
        "charged_wall_s": preparation_s,
        "execution_start_unix_s": execution_start_unix_s,
        "budget_clock": "execution start minus recorded upstream wall time",
    }
    if continuation:
        documents["finalization_continuation"] = continuation
    write_snapshot(saved_configuration, documents)
    if config.workflow:
        from arise.rsi.workflow import StagedBenchmark

        benchmark = StagedBenchmark(config, workbench)
    else:
        benchmark = NativeBenchmark(config, workbench)
    benchmark.continuous = policy.continuous
    benchmark.final_test_enabled = policy.final_test
    benchmark.review_cameras = policy.review_cameras if policy.review_images else ()
    if policy.final_capture_reserve_s:
        from arise.rsi.reward import RewardPolicy

        benchmark.study_started_unix_s = started_unix_s
        benchmark.study_reward_policy = read_contract(policy.reward, RewardPolicy)
        benchmark.study_experiment = experiment
    from arise.rsi.progress import PROTOCOL

    protected = (
        (PROTOCOL,)
        + tuple(Path(p) for p in {**benchmark.frozen.frozen, **benchmark.frozen.code})
        + (
            repository / "AGENTS.md",
            agent_config.resolve(),
            policy_path.resolve(),
            policy.reward,
            saved_configuration,
            *(Path(p) for p in guidance),
            *(Path(p) for p in documents["inputs_sha256"]),
        )
    )
    if continuation:
        protected += (
            Path(continuation["resolved"]),
            Path(continuation["checkpoint"]["feedback_path"]),
        )
        if continuation.get("repair_note"):
            protected += (Path(continuation["repair_note"]),)
    cli_config = CodexConfig.model_validate(resolve_document(agent_config)[0])
    if resume_search_from and continuation.get("parent_coding_configuration"):
        parent_cli = CodexConfig.model_validate(continuation["parent_coding_configuration"])
        if cli_config.model_dump(mode="json", exclude={"transport"}) != parent_cli.model_dump(
            mode="json", exclude={"transport"}
        ):
            raise ValueError("search continuation cannot change the original coding allowance")
        if cli_config.transport != parent_cli.transport:
            with Store(workbench / "ledger.sqlite") as store:
                store.event(
                    experiment,
                    "coding_transport_changed",
                    {
                        "parent": resume_search_from,
                        "before": parent_cli.transport,
                        "after": cli_config.transport,
                        "scope": "Transport only; original model, allowance and deadline preserved",
                    },
                )
    proposal_directory = workbench.resolve() / "agents" / experiment
    if cli_config.workspace is not None and cli_config.workspace != proposal_directory:
        raise ValueError("runtime reconstruction cannot broaden the proposal workspace")
    if policy.session_mode == "persistent":
        from arise.rsi.session import SceneSession

        session = SceneSession(
            workbench,
            cli_config,
            **(
                {"resume_from": resume_search_from or dialogue_from or config.source_owner}
                if resume_search_from or dialogue_from or source_context
                else {}
            ),
        )
    else:
        session = CodexSession(
            workbench,
            cli_config,
            **({"resume_from": resume_search_from} if resume_search_from else {}),
        )
    evaluated_method = None
    if evaluation_suite is not None:
        from arise.rsi.methods import InheritedMethod
        from arise.runtime.jobs import Runner

        if policy.method is None:
            raise ValueError("a host method comparison requires an exact method pin")
        evaluated_method = InheritedMethod.for_evaluation(
            workbench.resolve(), policy.method, Runner(workbench), evaluation_suite
        )
    directory = workbench.resolve() / "agents" / experiment
    images = stage_review_images(tuple(images), directory)
    controller = ResearchLoop(
        workbench,
        session,
        Registry.load(benchmark.config.tools),
        benchmark,
        protected,
        images=images,
        turn_slice=turn_slice,
        policy=policy,
        development_factory=development_factory,
        started_unix_s=started_unix_s,
        method_instance=evaluated_method,
        deadline_unix_s=deadline_unix_s,
        **({"finalization_continuation": continuation} if continuation else {}),
    )
    prompt = (
        f"Use the read-only ARISE repository {repository}. Keep code and scenes in your "
        "provided proposal workspace. The host owns tools, evaluation, splits and final tests. "
        "Use this turn's ledger snapshot for recovery. Read only permitted fit evidence; "
        "held-out initial states and final-test evaluation remain host-owned.\n\n"
        + prompt_path.read_text()
    )
    if dialogue is not None:
        prompt += (
            "\nThis is a new declared warmup method window for the SAME raw demo. "
            "Resume its fitting knowledge and best runnable parent; do not rediscover "
            "known geometry or failed routes. Execute the CURRENT exact method pin. "
            "Old measurements do not certify this version. Copy useful owned parent "
            "assets into the current workspace before proposing them. No other layout "
            "or held-out context is permitted. Prior fitting context: " + json.dumps(dialogue)
        )
    if source_context is not None:
        prompt += (
            "\nContinue YOUR source preparation conversation on the same demo and original "
            "clock. The seed is provisional; copy its scene/reset/assets into this new owned "
            "workspace and obtain a complete R immediately. Refine supported estimates here. "
            "Read your source notes, avoid reconstructing infrastructure, and preserve native "
            "failures/working prefixes. Source handoff: " + json.dumps(source_context)
        )
    result = None
    try:
        result = controller.run(experiment, prompt)
    finally:
        if hasattr(session, "close"):
            session.close(result)
    return result


def source_owner_context(workbench, config):
    """Only this seed's original CLI may continue into its fitting reconstruction."""
    from arise.runtime.store import Store

    root = workbench.resolve()
    parent = root / "agents" / config.source_owner
    scene = read_contract(config.scene, SceneSpec)
    with Store(root / "ledger.sqlite") as store:
        row = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='scene_identity' LIMIT 1",
            (config.source_owner,),
        ).fetchone()
    identity = json.loads(row[0]) if row else {}
    if identity.get("phase") != "source" or identity.get("episode") != scene.case:
        raise ValueError("source owner must be bound to this exact fitting episode")
    info = json.loads((parent / "input.json").read_text())
    if info.get("episode") != scene.case or info.get("role") not in {"development", "formal"}:
        raise ValueError("source handoff identity or source scope changed")
    if config.source_owner not in config.preparation_agents:
        raise ValueError("source owner must remain in the original preparation cost lineage")
    clock = json.loads((parent / "bootstrap-clock.json").read_text())
    paths = [
        parent / name
        for name in (
            "input.json",
            "draft.yaml",
            "source-evidence.json",
            "candidate.yaml",
            "initial-state.yaml",
        )
    ]
    return {
        "parent": config.source_owner,
        "episode": scene.case,
        "started_unix_s": clock["started"],
        "canonical_seed": {
            "scene": str(config.scene),
            "initial_state": str(config.initial_states[scene.case]),
            "note": "Use this host-admitted pair. Bootstrap outputs may have superseded "
            "reference/provenance metadata after source admission.",
        },
        "files": {str(p): digest(p) for p in paths if p.is_file()},
        "scope": "Same raw-source preparation SID; no other layout or held-out observations",
    }


def fitting_dialogue_context(workbench, parent, config):
    """Expose only the same source's fitting memory; method comparisons stay independent."""
    if not parent or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in parent
    ):
        raise ValueError("invalid parent dialogue identity")
    root = workbench.resolve()
    previous = yaml.safe_load((root / "experiments" / parent / "resolved.yaml").read_text())
    scene = read_contract(config.scene, SceneSpec)
    old = read_contract(Path(previous["case"]["scene"]), SceneSpec)
    if old.case != scene.case:
        raise ValueError("another source cannot enter this dialogue")
    if old.task.model_dump() != scene.task.model_dump():
        raise ValueError("another task protocol cannot enter this dialogue")
    from arise.runtime.store import Store

    with Store(root / "ledger.sqlite") as store:
        row = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='scene_identity' LIMIT 1", (parent,)
        ).fetchone()
    if row is None or json.loads(row[0]).get("phase") != "warmup":
        raise ValueError("only a declared warmup conversation may be inherited")
    if previous.get("documents", {}).get("research", {}).get("final_test"):
        batch = previous["case"].get("batch")
        groups = yaml.safe_load(Path(batch).read_text()).get("groups", {}) if batch else {}
        group = groups.get(previous["case"].get("group"))
        if group is None or group.get("test"):
            raise ValueError("held-out observations cannot enter a warmup dialogue")
    paths = [
        root / "agents" / parent / "memory.json",
        root / "agents" / parent / "memory-graph.json",
        root / "experiments" / parent / "best.json",
    ]
    return {
        "parent": parent,
        "episode": scene.case,
        "files": {str(p): digest(p) for p in paths if p.is_file()},
        "scope": "Same-demo fitting facts only; reuse is not measured method benefit",
    }


def pinned_continuation(previous, current):
    """Keep the admitted input stable when only the observed waiting interval grows."""
    saved = previous.get("finalization_continuation")
    if saved is None or any(
        saved.get(key) != current.get(key)
        for key in (
            "experiment",
            "resolved_sha256",
            "checkpoint_event",
            "source_identity",
            "started_unix_s",
            "deadline_unix_s",
            "parent_coding_configuration",
        )
    ):
        raise ValueError("continuation parent or evidence changed on resume")
    # The current owner's later progress comes from its own persisted checkpoint.
    return saved


def finalization_continuation(
    workbench: Path, experiment: str, policy, *, allow_incomplete: bool = False
) -> dict:
    """Admit export/capture only across an explicit implementation/input boundary.

    Search, model turns and reviews stay closed. Old evaluator state and measurements
    are never re-signed against the new implementation.
    """
    if not experiment or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in experiment
    ):
        raise ValueError("invalid parent experiment identity")
    path = workbench.resolve() / "experiments" / experiment / "resolved.yaml"
    previous = yaml.safe_load(path.read_text())
    with sqlite3.connect(f"file:{workbench / 'ledger.sqlite'}?mode=ro", uri=True) as db:

        def event(kind):
            row = db.execute(
                "SELECT id,detail FROM events WHERE entity=? AND kind=? ORDER BY id DESC LIMIT 1",
                (experiment, kind),
            ).fetchone()
            if row is None:
                raise ValueError(f"missing parent {kind}")
            return row[0], json.loads(row[1])

        clock_id, clock = event("research_budget")
        checkpoint_id, checkpoint = event("research_checkpoint")
        result_id, result = event("research_result")
        eligible = {"interrupted", "agent_failed", "needs_input", "host_failed"}
        if (
            allow_incomplete
            and policy.continuous
            and not policy.final_test
            and result.get("complete") is False
        ):
            eligible.update({"evaluated_incomplete", "milestone_reached"})
        if result["state"] not in eligible:
            raise ValueError("only an unresolved checkpoint can enter finalization continuation")
        if clock["wall_seconds"] != policy.wall_seconds:
            raise ValueError("finalization continuation cannot change the original scene allowance")
        deadline = clock["started_unix_s"] + clock["wall_seconds"]
        row = db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='campaign_deadline' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
        if row:
            deadline = min(deadline, json.loads(row[0])["deadline_unix_s"])
    if digest(Path(checkpoint["feedback_path"])) != checkpoint["feedback_sha256"]:
        raise ValueError("parent feedback evidence changed")
    return {
        "experiment": experiment,
        "clock_event": clock_id,
        "checkpoint_event": checkpoint_id,
        "result_event": result_id,
        "prior_failure": result,
        "started_unix_s": clock["started_unix_s"],
        "deadline_unix_s": deadline,
        "preparation": previous["preparation"],
        "resolved": str(path),
        "resolved_sha256": digest(path),
        "checkpoint": checkpoint,
        "scope": "same scene clock and closed search; corrected input is re-evaluated, "
        "no old verdict inherited",
    }


def search_continuation(workbench, experiment, policy, config, method):
    """Bind one unresolved fitting context without renewing its clock or review quota."""
    if policy.final_test or not policy.continuous or not policy.learn_experience:
        raise ValueError("search continuation requires an open continuous fitting scope")
    value = finalization_continuation(workbench, experiment, policy, allow_incomplete=True)
    previous = yaml.safe_load(Path(value["resolved"]).read_text())["case"]
    old_scene = read_contract(Path(previous["scene"]), SceneSpec)
    scene = read_contract(config.scene, SceneSpec)
    if old_scene.case != scene.case or old_scene.task != scene.task:
        raise ValueError("search continuation cannot change source identity or task")
    if (
        Path(previous["recordings"][scene.case]).resolve()
        != config.recordings[scene.case].resolve()
    ):
        raise ValueError("search continuation cannot substitute another recording")
    with sqlite3.connect(f"file:{workbench / 'ledger.sqlite'}?mode=ro", uri=True) as db:
        definition = db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='research_definition' "
            "ORDER BY id DESC LIMIT 1",
            (experiment,),
        ).fetchone()
        if definition is None:
            raise ValueError("search continuation needs its frozen parent definition")
        parent_definition = json.loads(definition[0])
        parent = parent_definition["research_policy"]
        pin = method.model_dump(mode="json") if method is not None else None
        if parent.get("method") != pin or parent.get("final_test"):
            raise ValueError(
                "search continuation cannot change method or learn final-test feedback"
            )
        review_rows, review_ancestors = [], []
        from arise.rsi.liveness import SearchWatchdog

        search = SearchWatchdog(policy.search_limits, value["checkpoint"].get("search"))
        ancestor, wait_end, visited = experiment, time.time(), set()
        while ancestor:
            if ancestor in visited:
                raise ValueError("continuation wait ancestry must not contain a cycle")
            visited.add(ancestor)
            review_ancestors.append(ancestor)
            review_rows[:0] = [
                (kind, json.loads(detail))
                for kind, detail in db.execute(
                    "SELECT kind,detail FROM events WHERE entity=? AND "
                    "kind IN ('review_requested','review_result') ORDER BY id",
                    (ancestor,),
                )
            ]
            row = db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='agent_turn' "
                "ORDER BY id DESC LIMIT 1",
                (ancestor,),
            ).fetchone()
            if row is None:
                break
            turn = json.loads(row[0])
            wait_start = turn.get("ended_unix_s")
            if wait_start is None:
                result = db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='research_result' "
                    "ORDER BY id DESC LIMIT 1",
                    (ancestor,),
                ).fetchone()
                wait_start = (
                    json.loads(result[0]).get("owner_unavailable_since") if result else None
                )
            if wait_start is not None and wait_end >= wait_start:
                search.credit_wait(
                    f"continuation:{ancestor}:{wait_end}",
                    wait_start,
                    wait_end,
                    reason="Owner unavailable for host continuation; wall/cost unchanged",
                )
            wait_end = turn.get("started_unix_s", wait_end)
            ancestor = turn.get("continued_from_experiment")
        value["checkpoint"]["search"] = search.state
    parent_limit = (parent.get("reviewer") or {}).get("max_calls", 0)
    current_limit = policy.reviewer.max_calls if policy.reviewer else 0
    from arise.rsi.review import review_counts

    counts = review_counts(review_rows)
    value.update(
        resume_search=True,
        coding_parent_experiment=experiment,
        parent_coding_configuration=parent_definition.get("session"),
        repair_note=str(getattr(config, "resources", {}).get("summary_recovery") or ""),
        source_identity=scene.case,
        remaining_review_calls=max(0, current_limit - counts["used"]),
        parent_review_requests=counts["requested"],
        review_ancestors=review_ancestors,
        review_admission={
            "configured_calls": current_limit,
            "parent_remaining_limit": parent_limit,
            "lineage_requests": counts["requested"],
            "lineage_feedback_used": counts["used"],
            "lineage_technical_failures": counts["technical"],
            "scope": "Explicit current policy; all ancestral requests/costs retained",
        },
        scope="Same fitting source, task, archived method and original deadline. Original "
        "CLI context and search history continue; old assessor state/verdicts stay advisory "
        "and the candidate is measured under the new implementation before claims.",
    )
    return value
