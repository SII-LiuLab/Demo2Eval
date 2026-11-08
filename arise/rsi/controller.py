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
    preparation_s = preparation_cost(config, workbench)
    started_unix_s -= preparation_s
    policy = read_contract(policy_path, ResearchPolicy)
    policy = policy.model_copy(update={"reward": (repository / policy.reward).resolve()})
    if policy.review_images:
        scene = read_contract(config.scene, SceneSpec)
        if set(s.name for s in scene.sensors) != set(policy.review_cameras):
            raise ValueError("scene cameras differ from the permitted image review scope")
    saved_configuration = workbench.resolve() / "experiments" / experiment / "resolved.yaml"
    if saved_configuration.is_file():
        previous = yaml.safe_load(saved_configuration.read_text())
        execution_start_unix_s = previous["preparation"]["execution_start_unix_s"]
        started_unix_s = execution_start_unix_s - preparation_s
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
    cli_config = CodexConfig.model_validate(resolve_document(agent_config)[0])
    proposal_directory = workbench.resolve() / "agents" / experiment
    if cli_config.workspace is not None and cli_config.workspace != proposal_directory:
        raise ValueError("runtime reconstruction cannot broaden the proposal workspace")
    session = CodexSession(workbench, cli_config)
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
        started_unix_s=started_unix_s,
        method_instance=evaluated_method,
        deadline_unix_s=deadline_unix_s,
    )
    prompt = (
        f"Use the read-only ARISE repository {repository}. Keep code and scenes in your "
        "provided proposal workspace. The host owns tools, evaluation, splits and final tests. "
        "Use this turn's ledger snapshot for recovery. Read only permitted fit evidence; "
        "held-out initial states and final-test evaluation remain host-owned.\n\n"
        + prompt_path.read_text()
    )
    result = controller.run(experiment, prompt)
    return result
