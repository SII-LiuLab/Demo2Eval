"""Resumable layout/repeat evaluation using the admitted single-episode Dojo bridge."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_serializer, model_validator

from demo2eval.adapters.backends import bundle, robodojo
from demo2eval.domain.contracts import Contract, SceneSpec, read_contract, write_contract
from demo2eval.runtime.capabilities import Registry
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.process import control_lock, spawn_process, terminate_process
from demo2eval.runtime.store import Store
from demo2eval.simulation.policy import LocalPolicyServer, PolicyEndpoint, read_policy


class BatchTask(Contract):
    case: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    alignment: Path
    policy: Path
    scene: Path | None = None
    robot_asset: Path | None = None

    @model_validator(mode="after")
    def candidate_source(self):
        if bool(self.scene) != bool(self.robot_asset):
            raise ValueError("candidate evaluation needs both scene and robot_asset")
        return self


class BatchPlan(Contract):
    version: str = "layout-policy-batch-1"
    bundle: Path | None = None
    robodojo: Path | None = None
    isaac_python: Path
    render_runtime: Path | None = None
    tools: Path
    tasks: tuple[BatchTask, ...] = Field(min_length=1)
    repeat_seeds: tuple[int, ...] = (0, 1, 2)
    # Ordinary repeats preserve the policy configuration, including its RNG seed.
    # repeat_seeds remains an explicit legacy policy-RNG robustness sweep.
    repetitions: int | None = Field(default=None, gt=0)
    layouts_per_task: int = Field(default=10, gt=0)
    attempts: int = Field(default=2, gt=0, le=3)
    timeout_s: float = Field(default=900, gt=0, allow_inf_nan=False)
    startup_timeout_s: float = Field(default=300, gt=0, allow_inf_nan=False)
    stall_timeout_s: float = Field(default=90, gt=0, allow_inf_nan=False)
    consecutive_failures: int = Field(default=3, gt=0)
    record_video: bool = True
    async_config: Path | None = None
    strategies: tuple[Literal["serial", "async", "rtc"], ...] = ()
    evaluation_timeout_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def repetition_contract(self, handler):
        result = handler(self)
        if self.repetitions is None:
            result.pop("repetitions", None)
        else:
            result.pop("repeat_seeds", None)
        return result

    @model_validator(mode="after")
    def unique(self):
        if self.repetitions is not None and "repeat_seeds" in self.model_fields_set:
            raise ValueError("choose repetitions or a repeat_seeds policy sweep, never both")
        if any(task.scene is None for task in self.tasks) and self.bundle is None:
            raise ValueError("bundled tasks need a deployment bundle")
        if any(task.scene is not None for task in self.tasks) and self.robodojo is None:
            raise ValueError("candidate tasks need an explicit RoboDojo source")
        if len({t.case for t in self.tasks}) != len(self.tasks):
            raise ValueError("duplicate task identities")
        if not self.repeat_seeds or len(set(self.repeat_seeds)) != len(self.repeat_seeds):
            raise ValueError("declare distinct repeat seeds")
        if min(self.repeat_seeds) < 0:
            raise ValueError("repeat seeds must be nonnegative")
        if bool(self.async_config) != bool(self.strategies):
            raise ValueError("declare AsyncSim profile and strategies together")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("duplicate strategy identities")
        return self


def read_plan(path: Path) -> BatchPlan:
    return BatchPlan.model_validate(resolve_document(path)[0])


def layout_reference(alignment: dict, row: dict, directory: Path):
    """One reset-check contract for preflight freezing and native execution."""
    from demo2eval.reconstruction.layout import LayoutCheck

    if "native_check" in row:
        return LayoutCheck.model_validate(row["native_check"])
    recipe, identity = alignment["recipe"], str(row["layout"])
    return LayoutCheck(
        camera=recipe["camera"], tolerance_px=alignment["tolerance_px"],
        masks=directory / f"{identity}.npz",
        directions=recipe.get("directions", {}).get(identity, {}),
    )


def trials(plan: BatchPlan) -> tuple[list[dict], dict]:
    """Resolve all reset/policy inputs before loading a model or launching Isaac."""
    rows, snapshot = [], {"plan": plan.model_dump(mode="json"), "tasks": {}}
    if plan.async_config:
        from demo2eval.adapters.backends.asyncsim import read_configuration

        snapshot["async_config"] = read_configuration(plan.async_config).model_dump(mode="json")
    for task in plan.tasks:
        alignment = yaml.safe_load(task.alignment.read_text())
        layouts = alignment["layouts"]
        ids = [str(row["layout"]) for row in layouts]
        if len(layouts) != plan.layouts_per_task or len(set(ids)) != len(ids):
            raise ValueError(f"{task.case}: expected distinct requested layouts")
        if any(not row["accepted"] for row in layouts):
            raise ValueError(f"{task.case}: unresolved CPU layout alignment")
        if any(not identity.replace("_", "").isalnum() for identity in ids):
            raise ValueError("layout IDs must be safe path components")
        endpoint = read_policy(task.policy)
        if endpoint.local_server is None:
            raise ValueError("batch owns its model process; supply a managed policy profile")
        model = resolve_document(endpoint.local_server.configuration)[0]
        resets = {
            identity: yaml.safe_load(Path(row["initialization"]).read_text())
            for identity, row in zip(ids, layouts, strict=True)
        }
        snapshot["tasks"][task.case] = {
            "alignment": alignment,
            "resets": resets,
            "policy": endpoint.model_dump(mode="json"),
            "model": model,
        }
        if task.scene is not None:
            if endpoint.control_hz is None:
                raise ValueError("candidate evaluation needs an explicit policy source frequency")
            snapshot["tasks"][task.case]["candidate"] = {
                "source": str(task.scene.resolve()),
                "scene": read_contract(task.scene, SceneSpec).model_dump(mode="json"),
                "robot_asset": str(task.robot_asset.resolve()),
            }
        repeats = (
            enumerate(plan.repeat_seeds) if plan.repetitions is None else
            ((index, model.get("inference_seed")) for index in range(plan.repetitions))
        )
        for repeat, seed in repeats:
            for identity, layout in zip(ids, layouts, strict=True):
                for strategy in plan.strategies or (None,):
                    rows.append(
                        {
                            "id": "/".join(
                                filter(None, (task.case, strategy, identity, f"repeat-{repeat}"))
                            ),
                            "case": task.case,
                            "layout": identity,
                            "repeat": repeat,
                            "seed": seed,
                            "initialization": layout["initialization"],
                            **({"strategy": strategy} if strategy else {}),
                        }
                    )
    # Group equal seeds/models to keep weights loaded across layouts and both tasks.
    return sorted(rows, key=lambda r: (r["repeat"], r["layout"], r["case"])), snapshot


def classify_report(report: dict | None, returncode: int) -> tuple[str, bool]:
    """A completed task failure is a result; invalid execution is not an evaluation."""
    valid = bool(
        report
        and report.get("complete")
        and report.get("accepted")
        and report.get("interface_accepted")
        and report.get("pose_injections_after_reset") == 0
        and report.get("timing", {}).get("accepted")
        and (report.get("layout_check") or {}).get("accepted")
        and report.get("native_result", {}).get("eval_time") == 1
    )
    # A verified completed report survives a later simulator teardown crash. Record exit too.
    if valid:
        return "completed", report["native_result"]["success_rate"] == 1
    return ("invalid_execution" if report else f"process_exit_{returncode}"), False


def latest_trials(store: Store) -> dict:
    latest = {}
    for row in store.db.execute(
        "SELECT entity,detail FROM events WHERE kind='batch_trial' ORDER BY id"
    ):
        latest[row["entity"]] = json.loads(row["detail"])
    return latest


def batch_status(directory: Path) -> dict:
    frozen = yaml.safe_load((directory / "plan.yaml").read_text())
    with Store(directory / "trials.sqlite") as store:
        latest = latest_trials(store)
    counts = Counter(row["state"] for row in latest.values())
    planned = len(frozen["trials"])
    conditions = {}
    for trial in frozen["trials"]:
        key = f"{trial['case']}/{trial.get('strategy', 'serial')}"
        cell = conditions.setdefault(key, {"planned": 0, "completed": 0, "successes": 0})
        cell["planned"] += 1
        state = latest.get(trial["id"], {})
        if state.get("state") == "completed":
            cell["completed"] += 1
            cell["successes"] += bool(state["success"])
    for cell in conditions.values():
        cell["success_rate"] = cell["successes"] / cell["completed"] if cell["completed"] else None
    return {
        "planned": planned,
        "completed": counts["completed"],
        "successful": sum(row.get("success", False) for row in latest.values()),
        "remaining": planned - counts["completed"],
        "states": dict(counts),
        "conditions": conditions,
        "retry_exhausted": sum(
            row["state"] != "completed"
            and row.get("attempt", 0) >= frozen["inputs"]["plan"]["attempts"]
            for row in latest.values()
        ),
        "trials": latest,
    }


def _start_server(endpoint, model, directory, runtime, tools):
    directory.mkdir(parents=True, exist_ok=True)
    configuration = directory / "configuration.yaml"
    configuration.write_text(yaml.safe_dump(model, sort_keys=False))
    descriptor = Registry.load(tools).capabilities[endpoint.local_server.tool].describe()
    settings = endpoint.local_server.model_copy(update={"configuration": configuration})
    return LocalPolicyServer(
        runtime,
        directory,
        settings,
        environment={
            "DEMO2EVAL_POLICY_PYTHON": str(descriptor.executable),
            "DEMO2EVAL_POLICY_LIBRARIES": ":".join(map(str, descriptor.libraries)),
        },
    )


def _prepare_candidate(plan, source, identity, runtime, workbench, policy_hz):
    """Compile an owned evaluation candidate without certifying a deployment bundle."""
    candidate = source["candidate"]
    scene = bundle.initialize_scene(
        SceneSpec.model_validate(candidate["scene"]),
        bundle.CaseInitialization.model_validate(source["resets"][identity]),
    )
    if plan.evaluation_timeout_s is not None:
        scene = scene.model_copy(
            update={"task": scene.task.model_copy(update={"timeout_s": plan.evaluation_timeout_s})}
        )
    path = runtime / "scene.yaml"
    marker = runtime / "candidate.yaml"
    if marker.is_file():
        if read_contract(path, SceneSpec) != scene:
            raise ValueError("prepared candidate changed; do not mix a resumed batch")
        return path
    if runtime.exists():
        raise ValueError(f"incomplete candidate preparation needs inspection: {runtime}")
    robodojo.snapshot(plan.robodojo, runtime, workbench / "ledger.sqlite")
    write_contract(path, scene)
    robodojo.compile_bundle(
        scene, path, runtime, Path(candidate["robot_asset"]),
        observation_hz=policy_hz, camera_hz=policy_hz, quantized_control=True,
    )
    marker.write_text(yaml.safe_dump({
        "scene": str(path), "robot_asset": candidate["robot_asset"],
        "scope": "unadmitted scene candidate; native evaluation is pending",
    }, sort_keys=False))
    return path


def wait_for_trial(process, output: Path, plan: BatchPlan) -> tuple[int, str | None]:
    """Bound total time and detect live controllers whose simulation has stopped.

    Progress is atomically written by the controller every five seconds. Parent
    monotonic time measures stalls; changing log files cannot disguise a frozen clock.
    The caller owns termination of the entire nested process tree and bounded retry.
    """
    started = last_advance = time.monotonic()
    previous_sim_time = None
    while True:
        now = time.monotonic()
        progress = output / "progress.json"
        if progress.is_file():
            current = json.loads(progress.read_text())["episode"]["sim_ts"]
            if previous_sim_time is None or current > previous_sim_time:
                previous_sim_time, last_advance = current, now
        if now - started >= plan.timeout_s:
            return 124, "trial_timeout"
        if previous_sim_time is None:
            if now - started >= plan.startup_timeout_s:
                return 124, "startup_stalled"
        elif now - last_advance >= plan.stall_timeout_s:
            return 124, "simulation_stalled"
        try:
            return process.wait(timeout=min(2, plan.timeout_s - (now - started))), None
        except subprocess.TimeoutExpired:
            pass


def run_batch(
    plan: BatchPlan, directory: Path, workbench: Path, *, limit: int | None = None
) -> dict:
    """Serial bounded attempts with one warm model, fresh Isaac and transactional evidence."""
    definitions, snapshot = trials(plan)
    frozen = {"inputs": snapshot, "trials": definitions}
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with control_lock(directory, persistent=True), Store(directory / "trials.sqlite") as store:
        path = directory / "plan.yaml"
        if path.exists():
            if yaml.safe_load(path.read_text()) != frozen:
                raise ValueError("batch inputs changed: use a new experiment directory")
        else:
            path.write_text(yaml.safe_dump(frozen, sort_keys=False))
        states = latest_trials(store)
        for identity, state in list(states.items()):
            if state["state"] == "running":
                state = {**state, "state": "interrupted", "ended": time.time()}
                store.event(identity, "batch_trial", state)
                states[identity] = state
        server, model_key, count, failures = None, None, 0, 0
        tasks = {t.case: t for t in plan.tasks}
        try:
            for trial in definitions:
                identity = trial["id"]
                previous = states.get(identity, {})
                if previous.get("state") == "completed":
                    continue
                if previous.get("attempt", 0) >= plan.attempts:
                    continue
                task = tasks[trial["case"]]
                source = snapshot["tasks"][task.case]
                endpoint = PolicyEndpoint.model_validate(source["policy"])
                model = dict(source["model"])
                if plan.repetitions is None:
                    model["inference_seed"] = trial["seed"]
                key = (endpoint.local_server.tool, json.dumps(model, sort_keys=True))
                runtime = directory / "installations" / task.case / trial["layout"]
                candidate_scene = None
                if "candidate" in source:
                    candidate_scene = _prepare_candidate(
                        plan, source, trial["layout"], runtime, workbench, endpoint.control_hz
                    )
                elif not (runtime / "installation.yaml").is_file():
                    if runtime.exists():
                        raise ValueError(f"incomplete installation needs inspection: {runtime}")
                    bundle.install(
                        plan.bundle,
                        task.case,
                        plan.robodojo,
                        runtime,
                        workbench / "ledger.sqlite",
                        render_runtime=plan.render_runtime,
                        initialization=Path(trial["initialization"]),
                        evaluation_timeout_s=plan.evaluation_timeout_s,
                    )
                for attempt in range(previous.get("attempt", 0) + 1, plan.attempts + 1):
                    output = directory / "episodes" / identity / f"attempt-{attempt}"
                    state = {
                        **trial,
                        "attempt": attempt,
                        "state": "running",
                        "started": time.time(),
                        "output": str(output),
                    }
                    store.event(identity, "batch_trial", state)
                    output.mkdir(parents=True, exist_ok=False)
                    if model_key != key or server is None or server.process.poll() is not None:
                        if server:
                            server.close()
                            server = None
                        server_dir = (
                            directory
                            / "models"
                            / f"repeat-{trial['repeat']}"
                            / task.case
                            / f"{trial['layout']}-attempt-{attempt}"
                        )
                        server = _start_server(endpoint, model, server_dir, runtime, plan.tools)
                        model_key = key
                    state["model_metadata"] = str(server.ready.parent / "policy-model.yaml")
                    profile = endpoint.model_dump(mode="json")
                    profile.update(url=server.url, local_server=None)
                    policy_path = output / "policy.yaml"
                    policy_path.write_text(yaml.safe_dump(profile, sort_keys=False))
                    alignment = source["alignment"]
                    layout = next(
                        row for row in alignment["layouts"] if str(row["layout"]) == trial["layout"]
                    )
                    check_path = output / "layout-reference.yaml"
                    write_contract(
                        check_path,
                        layout_reference(alignment, layout, task.alignment.parent),
                    )
                    print(f"Starting {identity}, attempt {attempt}", flush=True)
                    entry = (
                        ["evaluate", "--scene", str(candidate_scene),
                         "--robot-asset", source["candidate"]["robot_asset"],
                         "--robodojo", str(plan.robodojo)]
                        if candidate_scene is not None
                        else ["bundle", "run", str(runtime)]
                    )
                    argv = [
                        sys.executable,
                        "-m",
                        "demo2eval",
                        "--workbench",
                        str(workbench),
                        *entry,
                        "--python",
                        str(plan.isaac_python),
                        "--policy-config",
                        str(policy_path),
                        "--layout-check",
                        str(check_path),
                        "--output",
                        str(output / "evaluation.yaml"),
                    ]
                    if plan.async_config:
                        async_path = output / "async.yaml"
                        async_path.write_text(
                            yaml.safe_dump(
                                {
                                    **snapshot["async_config"],
                                    "algorithm": trial["strategy"],
                                },
                                sort_keys=False,
                            )
                        )
                        argv.extend(["--async-config", str(async_path)])
                    if not plan.record_video:
                        argv.append("--no-video")
                    with (output / "controller.log").open("w") as log:
                        process = spawn_process(argv, stdout=log, stderr=log)
                        interruption = None
                        try:
                            if plan.async_config:
                                code, interruption = wait_for_trial(process, output, plan)
                            else:
                                code = process.wait(timeout=plan.timeout_s)
                        except subprocess.TimeoutExpired:
                            code = 124
                            interruption = "trial_timeout"
                        finally:
                            terminate_process(process)
                    report_path = output / "evaluation.yaml"
                    report = (
                        yaml.safe_load(report_path.read_text()) if report_path.is_file() else None
                    )
                    category, success = classify_report(report, code)
                    layout_result = output / "layout-check.yaml"
                    if (
                        layout_result.is_file()
                        and not yaml.safe_load(layout_result.read_text())["accepted"]
                    ):
                        category, success = "layout_rejected", False
                    state.update(
                        state=category,
                        success=success,
                        ended=time.time(),
                        returncode=code,
                        interruption=interruption,
                    )
                    store.event(identity, "batch_trial", state)
                    states[identity] = state
                    print(f"{identity}: {category}, success={success}, exit={code}", flush=True)
                    if category == "completed":
                        failures = 0
                        break
                    if category == "layout_rejected":
                        raise RuntimeError(
                            "native layout rejected; repair alignment before resuming"
                        )
                    failures += 1
                    # A timed-out RPC can still own the model lock: never reuse that server.
                    server.close()
                    server = None
                    if failures >= plan.consecutive_failures:
                        raise RuntimeError(
                            "consecutive infrastructure/validation failures; batch paused"
                        )
                count += 1
                if limit is not None and count >= limit:
                    break
        except BaseException as error:
            for identity, state in latest_trials(store).items():
                if state["state"] == "running":
                    store.event(
                        identity,
                        "batch_trial",
                        {
                            **state,
                            "state": "interrupted",
                            "ended": time.time(),
                            "error": f"{type(error).__name__}: {error}",
                        },
                    )
            store.event(
                "controller",
                "batch_control",
                {
                    "state": "stopped",
                    "error": f"{type(error).__name__}: {error}",
                    "at": time.time(),
                },
            )
            raise
        finally:
            if server:
                server.close()
            status = batch_status(directory)
            (directory / "summary.yaml").write_text(yaml.safe_dump(status, sort_keys=False))
    status = batch_status(directory)
    (directory / "summary.yaml").write_text(yaml.safe_dump(status, sort_keys=False))
    return status


def launch_batch(plan_path: Path, directory: Path, workbench: Path, *, limit=None) -> dict:
    """Use the existing source-freezing Runner; child native jobs own the GPU lock."""
    from demo2eval.adapters.backends.robodojo import source_inputs
    from demo2eval.runtime.capabilities import dependency_inputs
    from demo2eval.runtime.jobs import JobSpec, Runner

    plan = read_plan(plan_path)
    rows, _ = trials(plan)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    launch = directory / "launch.yaml"
    resolved = plan.model_dump(mode="json")
    if launch.exists() and yaml.safe_load(launch.read_text()) != resolved:
        raise ValueError("launch configuration changed; use a new experiment directory")
    if not launch.exists():
        launch.write_text(yaml.safe_dump(resolved, sort_keys=False))
    inputs = [launch, plan_path.resolve(), plan.tools]
    if plan.render_runtime is not None:
        inputs.append(plan.render_runtime)
    if plan.async_config:
        from demo2eval.adapters.backends.asyncsim import read_configuration
        from demo2eval.adapters.backends.asyncsim import source_inputs as async_inputs

        settings = read_configuration(plan.async_config)
        inputs.extend((plan.async_config, *resolve_document(plan.async_config)[1]))
        inputs.extend(async_inputs(settings))
    if plan.robodojo:
        inputs.extend(source_inputs(plan.robodojo))
    registry = Registry.load(plan.tools)
    for task in plan.tasks:
        inputs.extend((task.alignment, task.policy))
        if task.scene is not None:
            inputs.append(task.scene)
            inputs.extend(
                robodojo.scene_inputs(read_contract(task.scene, SceneSpec), task.robot_asset)
            )
        endpoint = read_policy(task.policy)
        inputs.append(endpoint.local_server.configuration)
        inputs.extend(
            dependency_inputs(registry.capabilities[endpoint.local_server.tool].describe())
        )
        inputs.extend(Path(row["initialization"]) for row in rows if row["case"] == task.case)
        alignment = yaml.safe_load(task.alignment.read_text())
        for layout in alignment["layouts"]:
            check = layout_reference(alignment, layout, task.alignment.parent)
            inputs.extend(view.masks.resolve() for view in check.views)
    argv = [
        sys.executable,
        "-m",
        "demo2eval.simulation.batch",
        "--plan",
        str(launch),
        "--output",
        str(directory),
        "--workbench",
        str(workbench.resolve()),
    ]
    if limit is not None:
        argv.extend(("--limit", str(limit)))
    result = Runner(workbench).run(
        JobSpec(
            capability="policy-batch",
            version=plan.version,
            gpu=False,
            argv=tuple(argv),
            inputs=tuple(dict.fromkeys(inputs)),
            outputs=(directory / "summary.yaml",),
            memory_gib=28,
            timeout_s=min(limit or len(rows), len(rows)) * plan.attempts * (plan.timeout_s + 180),
        )
    )
    if result["state"] != "completed":
        raise RuntimeError(f"batch controller {result['id']}: {result['state']}; {result['log']}")
    return batch_status(directory)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workbench", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    status = run_batch(
        read_plan(arguments.plan), arguments.output, arguments.workbench, limit=arguments.limit
    )
    raise SystemExit(0 if arguments.limit or not status["remaining"] else 2)
