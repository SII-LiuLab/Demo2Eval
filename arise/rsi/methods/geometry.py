"""Execute a published geometric procedure through the existing host tool boundary."""

import json
import shutil
import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from arise.domain.contracts import Contract, SceneSpec, read_contract, write_contract
from arise.domain.control_alignment import ControlFitArguments
from arise.runtime.artifacts import referenced_files
from arise.runtime.process import PauseRequested
from arise.runtime.provenance import digest
from arise.runtime.store import Store

INPUT_CONTRACT = "arise-geometric-plan-1"
PREPARED_CONTRACT = "arise-prepared-geometry-1"


def prepared_scene(value, artifact_root):
    proposal = PreparedScene.model_validate(value)
    for path in (proposal.scene, proposal.initial_state):
        if not path.is_absolute() or not path.resolve().is_relative_to(artifact_root.resolve()):
            raise ValueError("prepared geometry must belong to its method artifact directory")
    from arise.domain.protocol import EpisodeState

    scene = read_contract(proposal.scene, SceneSpec)
    state = read_contract(proposal.initial_state, EpisodeState)
    if state.episode != scene.case or state.version != "episode-state-2":
        raise ValueError("prepared scene requires a bound initial state for the same episode")
    return {
        "valid": True,
        "candidate_scene": str(proposal.scene),
        "initial_state": str(proposal.initial_state),
        "diagnostics": proposal.diagnostics,
        **(
            {
                "operations": [
                    step.model_dump(mode="json", exclude_none=True) for step in proposal.operations
                ]
            }
            if proposal.operations
            else {}
        ),
        "scope": "archived geometric proposal; independent native assessment remains required",
    }


class GeometryStep(Contract):
    operation: Literal["calibrate", "initialize", "control_fit"]
    camera: str | None = None
    response: dict | None = None

    @model_validator(mode="after")
    def camera_role(self):
        if (self.operation == "calibrate") != (self.camera is not None):
            raise ValueError("only camera calibration steps name a camera")
        if self.operation == "control_fit":
            if self.response is None or "source" in self.response:
                raise ValueError("response steps need arguments with a host-bound source")
            ControlFitArguments.model_validate({**self.response, "source": "/host/bound-scene"})
        elif self.response is not None:
            raise ValueError("only control fitting steps accept response arguments")
        return self


class PreparedScene(Contract):
    scene: Path
    initial_state: Path
    diagnostics: dict = Field(default_factory=dict)
    operations: tuple[GeometryStep, ...] = Field(default=(), max_length=8)


class GeometryPlan(Contract):
    version: Literal["arise-geometric-plan-1"] = INPUT_CONTRACT
    steps: tuple[GeometryStep, ...] = Field(max_length=8)


def available(host):
    config = getattr(host.benchmark, "config", None)
    return bool(
        host.method
        and host.method.definition.get("input_contract") in {INPUT_CONTRACT, PREPARED_CONTRACT}
        and getattr(config, "resources", {}).get("input_geometry_method")
        and (
            host.method.definition.get("output_contract") != PREPARED_CONTRACT
            or getattr(config, "method_inputs", ())
        )
    )


def _world_files(result):
    from arise.domain.protocol import EpisodeState

    source = Path(result["candidate_scene"])
    scene = read_contract(source, SceneSpec)
    paths = [source, *referenced_files(scene)]
    if result.get("initial_state"):
        state_path = Path(result["initial_state"])
        state = read_contract(state_path, EpisodeState)
        if (state.episode, state.world_frame) != (scene.case, scene.world_frame):
            raise ValueError("composed scene/reset identity differs")
        paths.append(state_path)
    return paths


def _versions(paths):
    return {str(Path(path).resolve()): digest(Path(path)) for path in paths}


def _worker_files(request, report):
    return [
        path
        for path in (request, report, *(report.parent / "artifacts").rglob("*"))
        if path.is_file()
    ]


class _ComposedRecovery:
    """One host-owned checkpoint for this bounded geometry macro, not physical repeats."""

    def __init__(self, output, binding, runner):
        self.path, self.runner = output / "composition.yaml", runner
        if self.path.exists():
            self.record = yaml.safe_load(self.path.read_text())
            if self.record["binding"] != binding:
                raise ValueError("composed inputs/archive changed")
            original = self.record["deadline_unix_s"]
            if original is not None:
                current = runner.deadline_unix_s
                runner.deadline_unix_s = min(current if current is not None else original, original)
        else:
            self.record = dict(
                binding=binding,
                deadline_unix_s=runner.deadline_unix_s,
                attempts={},
                completed={},
                plan=None,
            )
            self.save()
        self.guard()

    def save(self):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(yaml.safe_dump(self.record, sort_keys=False))
        temporary.replace(self.path)

    def guard(self):
        deadline = self.runner.deadline_unix_s
        if deadline is not None and time.time() >= deadline:
            raise RuntimeError("experiment wall-clock budget exhausted during composed geometry")
        versions = [
            self.record["binding"]["inputs"],
            *(completed["files"] for completed in self.record["completed"].values()),
        ]
        if any(
            not Path(path).is_file() or digest(Path(path)) != version
            for group in versions
            for path, version in group.items()
        ):
            raise ValueError("composed input or completed scene/state/artifact changed")

    def attempt(self, key, base):
        self.guard()
        attempts = self.record["attempts"].setdefault(key, [])
        if key in self.record["completed"]:
            return Path(attempts[-1]["directory"]), self.record["completed"][key]["result"]
        if attempts:
            # Ownership/process recovery stays in Runner; do not duplicate a live job.
            with Store(self.runner.root / "ledger.sqlite") as store:
                rows = store.db.execute(
                    "SELECT definition FROM runs WHERE state IN ('queued','running')"
                ).fetchall()
            if any(
                Path(path).resolve().is_relative_to(self.path.parent.resolve())
                for row in rows
                for path in json.loads(row[0])["outputs"]
            ):
                raise RuntimeError(
                    "composed invocation still pending; recover it through Runner first"
                )
        if sum(self.executed(a) is not False for a in attempts) >= 2:
            raise RuntimeError("composed attempt limit exhausted; retain prior evidence")
        suffix = f"-attempt-{len(attempts) + 1:02d}"
        directory = (
            base
            if not attempts
            else (
                base / (key + suffix)
                if key in {"planner", "refiner"}
                else base.with_name(base.name + suffix)
            )
        )
        occupied = any(
            (directory / name).exists()
            for name in ("method-input.yaml", "method-report.yaml", "artifacts")
        )
        if occupied or (key.startswith("step-") and directory.exists()):
            raise ValueError(
                "untracked composed output; retain it and use a fresh output directory"
            )
        attempts.append({"directory": str(directory)})
        self.save()  # Claim before execution so an interrupted/failed retry gets fresh paths.
        return directory, None

    def executed(self, attempt):
        """Unstarted/pause records stay paid history, not an evaluated native attempt."""
        if attempt.get("result", {}).get("execution_started") is False:
            return False
        folder = Path(attempt["directory"])
        with Store(self.runner.root / "ledger.sqlite") as store:
            rows = store.db.execute(
                "SELECT definition,started,state FROM runs WHERE instr(definition,?)>0",
                (str(folder),),
            ).fetchall()
        matching = [
            r
            for r in rows
            if any(Path(p).is_relative_to(folder) for p in json.loads(r["definition"])["outputs"])
        ]
        if matching:
            return any(
                r["started"] is not None or r["state"] in {"queued", "running"} for r in matching
            )
        return None

    def finish(self, key, result, paths, *, completed=True):
        receipt = dict(result=result, files=_versions(paths))
        if key in self.record["attempts"]:
            self.record["attempts"][key][-1].update(receipt)
        if completed:
            self.record["completed"][key] = receipt
        self.save()


def execute_plan(execute, plan, source, initial_state, workspace, output, *, recovery=None):
    """Keep proposal generation, registered execution and independent assessment separate."""
    state = initial_state
    current = source
    rows = []
    if recovery:
        recovery.guard()
        if "parent" in recovery.record["completed"]:
            return recovery.record["completed"]["parent"]["result"]
    for index, step in enumerate(plan.steps):
        arguments = {"source": str(current)}
        name = "initialization.fit"
        if step.operation == "calibrate":
            name = "calibration.fit"
            arguments.update(camera=step.camera, initial_state=str(state) if state else None)
        elif step.operation == "control_fit":
            name = "control.fit"
            arguments.update(step.response)
        directory = output / f"step-{index:02d}"
        result = None
        if recovery:
            directory, result = recovery.attempt(f"step-{index:02d}", directory)
        if result is None:
            try:
                result = execute(name, arguments, workspace, directory)
            except PauseRequested:
                if recovery:
                    known = recovery.executed(recovery.record["attempts"][f"step-{index:02d}"][-1])
                    recovery.finish(
                        f"step-{index:02d}",
                        {
                            "state": "paused",
                            "execution_started": False if known is not True else True,
                        },
                        [],
                        completed=False,
                    )
                raise
            if step.operation == "control_fit":
                supported = result.get("report", {}).get("recommendation") == "candidate"
                result = {
                    **result,
                    "valid": result.get("state") == "completed"
                    and bool(result.get("candidate_scene")),
                    "initial_state": str(state) if state else None,
                    "candidate_scene": result.get("candidate_scene") if supported else str(current),
                    "response_adopted": supported,
                }
            if recovery:
                paths = list(directory.rglob("*")) if directory.exists() else []
                paths = [path for path in paths if path.is_file()]
                if result.get("valid") is True:
                    paths += _world_files(result)
                recovery.finish(
                    f"step-{index:02d}", result, paths, completed=result.get("valid") is True
                )
        row = {
            "operation": step.model_dump(mode="json"),
            "valid": result.get("valid"),
            "run": result.get("run"),
            "error": result.get("error"),
        }
        if step.operation == "control_fit":
            row["response_adopted"] = result.get("response_adopted")
        if step.operation == "calibrate":
            row["camera_views"] = result.get("report", {}).get("views", {})
        else:
            row["initial_fits"] = result.get("report", {}).get("fits", [])
        rows.append(row)
        if result.get("valid") is not True:
            return {
                "valid": False,
                "steps": rows,
                "failed_step": index,
                "scope": "method execution failed; no candidate acceptance",
            }
        current = Path(result["candidate_scene"])
        state = Path(result["initial_state"])
    # Even an empty plan returns owned proposal paths; identical worlds are not new trials.
    if recovery:
        recovery.guard()
        candidate, bound = current, state  # Preserve returned bytes; no flattening overwrite.
    else:
        candidate = output / "scene.yaml"
        write_contract(candidate, read_contract(current, SceneSpec))
        bound = output / "initial-state.yaml"
        if state is not None:
            shutil.copyfile(state, bound)
    result = {
        "valid": True,
        "candidate_scene": str(candidate),
        "initial_state": str(bound) if state else None,
        "steps": rows,
        "scope": "published geometric proposal; native assessment and task gates remain host-owned",
    }
    if recovery:
        recovery.finish("parent", result, _world_files(result))
    return result


def execute_prepared(host, value, artifact_root, workspace, output):
    """Use the same admitted tool composition for native comparison and later use."""
    result = prepared_scene(value, artifact_root)
    source, state = Path(result["candidate_scene"]), Path(result["initial_state"])
    host.benchmark.prepare(source, initial_state=state)
    if not result.get("operations"):
        return result
    output.mkdir(parents=True, exist_ok=True)
    plan = GeometryPlan(steps=result["operations"])
    recovery = _ComposedRecovery(
        output,
        {
            "operations": plan.model_dump(mode="json"),
            "inputs": _versions([*_world_files(result), Path(__file__)]),
            "benchmark": getattr(host.benchmark.frozen, "identity", None),
        },
        host.runner,
    )
    result = execute_plan(
        host.operation,
        plan,
        source,
        state,
        workspace,
        output,
        recovery=recovery,
    )
    if result["valid"]:
        host.benchmark.prepare(
            Path(result["candidate_scene"]), initial_state=Path(result["initial_state"])
        )
    return result


def execute_published(host, args, workspace, output):
    if not available(host):
        raise ValueError(
            "geometry.apply_method requires a pinned geometric method and frozen input"
        )
    path = host.benchmark.config.resources["input_geometry_method"]
    host.benchmark.frozen.assert_frozen()
    prepared = host.method.definition.get("output_contract") == PREPARED_CONTRACT
    # Metadata-reading plans need the same explicit source closure as prepared geometry.
    data = yaml.safe_load(path.read_text())
    context_inputs = ()
    context = getattr(args, "evidence", None)
    if context is not None:
        context = context.resolve()
        if (
            not context.is_relative_to(workspace.resolve())
            or not context.is_file()
            or context.stat().st_size > 65536
        ):
            raise ValueError("runtime method evidence needs a bounded owned fitting document")
        extra = yaml.safe_load(context.read_text())
        if not isinstance(extra, dict) or {"scene", "initial_state"} & extra.keys():
            raise ValueError("runtime fitting context cannot replace the explicit scene/reset")
        from arise.rsi.input_admission import fitting_read_access

        roots, admitted = fitting_read_access(
            getattr(getattr(host, "runner", None), "root", None), workspace, host.benchmark.config
        )
        admitted.add(path.resolve())
        selected = {context}

        def pin(value):
            if isinstance(value, dict):
                for item in value.values():
                    pin(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    pin(item)
            elif isinstance(value, str) and Path(value).is_absolute():
                item = Path(value).resolve()
                if not item.is_file() or not (
                    any(item.is_relative_to(root) for root in roots) or item in admitted
                ):
                    raise ValueError("runtime fitting files must be owned or already admitted")
                selected.add(item)

        pin(extra)
        if len(selected) > 128:
            raise ValueError("select at most 128 runtime fitting files")
        data = {**data, **extra}
        context_inputs = tuple(sorted(selected))
    composing = bool(host.method.definition.get("plan_entrypoint"))

    def request_inputs(request, source, state):
        payload = {**data, "scene": str(source)}
        if state is not None:
            payload["initial_state"] = str(state)
        elif composing:
            payload.pop("initial_state", None)
        text = yaml.safe_dump(payload, sort_keys=False)
        if composing and request.exists():
            if request.read_text() != text:
                raise ValueError("consumed composed request changed")
        else:
            request.write_text(text)
        return (
            *getattr(host.benchmark.config, "method_inputs", ()),
            *context_inputs,
            source,
            *((state,) if state is not None else ()),
            *referenced_files(read_contract(source, SceneSpec)),
        )

    source, state = args.source, args.initial_state
    composition = {}
    recovery = None
    if composing:
        if host.method.definition.get("input_contract") != INPUT_CONTRACT or not prepared:
            raise ValueError(
                "plan_entrypoint requires geometric input and prepared-geometry output"
            )
        state = state or host.benchmark.config.initial_states.get(
            read_contract(source, SceneSpec).case
        )
        inputs = (
            path,
            *context_inputs,
            *getattr(host.benchmark.config, "method_inputs", ()),
            source,
            *((state,) if state is not None else ()),
            *referenced_files(read_contract(source, SceneSpec)),
            Path(host.method.definition["archive"]),
            Path(__file__),
            Path(__file__).with_name("evolution.py"),
            Path(__file__).with_name("config.py"),
        )
        binding = dict(
            method=host.method.pin.model_dump(mode="json"),
            source=str(source),
            initial_state=str(state) if state else None,
            entrypoint=host.method.definition["entrypoint"],
            plan_entrypoint=host.method.definition["plan_entrypoint"],
            inputs=_versions(inputs),
        )
        recovery = _ComposedRecovery(output, binding, host.method.runner)
        # This is the needed parent preparation, not an additional assessment/recheck.
        parent_output = output / "parent"
        planner_output, saved = recovery.attempt("planner", parent_output)
        planner_output.mkdir(parents=True, exist_ok=True)
        plan_request, plan_report = (
            planner_output / "method-input.yaml",
            planner_output / "method-report.yaml",
        )
        inputs = request_inputs(plan_request, source, state)
        run = host.method.invoke_plan(
            plan_request, plan_report, workspace.name, extra_inputs=inputs, cacheable=True
        )
        if saved and run["id"] != saved["id"]:
            raise ValueError("completed planner lost its Runner provenance")
        if not saved:
            recovery.finish(
                "planner",
                run,
                _worker_files(plan_request, plan_report),
                completed=run["state"] == "completed",
            )
        if run["state"] != "completed":
            return {
                "valid": False,
                "plan_run": run,
                "error": run.get("error"),
                "scope": "method planning failed",
            }
        composition["plan_run"] = run["id"]
        try:
            plan = GeometryPlan.model_validate(yaml.safe_load(plan_report.read_text())["output"])
        except ValueError as error:
            return {
                "valid": False,
                **composition,
                "error": str(error),
                "scope": "invalid method plan",
            }
        declared = plan.model_dump(mode="json")
        if recovery.record["plan"] is not None and recovery.record["plan"] != declared:
            raise ValueError("declared composed plan changed")
        recovery.record["plan"] = declared
        recovery.save()
        parent = execute_plan(
            host.operation, plan, source, state, workspace, parent_output, recovery=recovery
        )
        composition["parent"] = parent
        if not parent["valid"]:
            return {**parent, **composition}
        source = Path(parent["candidate_scene"])
        state = Path(parent["initial_state"]) if parent["initial_state"] else None

    refine_output, saved = recovery.attempt("refiner", output) if recovery else (output, None)
    refine_output.mkdir(parents=True, exist_ok=True)
    request = refine_output / "method-input.yaml"
    inputs = request_inputs(request, source, state)
    report = refine_output / "method-report.yaml"
    run = host.method.invoke(
        request,
        report,
        workspace.name,
        extra_inputs=inputs,
        **({"cacheable": True} if recovery else {}),
    )
    if saved and run["id"] != saved["id"]:
        raise ValueError("completed refiner lost its Runner provenance")
    if run["state"] != "completed":
        if recovery:
            recovery.finish("refiner", run, _worker_files(request, report), completed=False)
        return {"valid": False, "method_run": run, **composition, "scope": "method proposal failed"}
    value = yaml.safe_load(report.read_text())["output"]
    if prepared:
        result = execute_prepared(
            host, value, refine_output / "artifacts", workspace, refine_output / "operations"
        )
        if getattr(host, "runner", None) is not None:
            selected = Path(result["candidate_scene"]) if result.get("candidate_scene") else None
            with Store(host.runner.root / "ledger.sqlite") as store:
                store.event(
                    workspace.name,
                    "method_constructed",
                    {
                        **host.method.pin.model_dump(),
                        "run": run["id"],
                        "state": "completed" if result["valid"] else "failed",
                        "scene": str(selected) if selected else None,
                        "scene_sha256": digest(selected) if selected else None,
                        "native_runs": [r["run"] for r in result.get("steps", []) if r.get("run")],
                        "scope": "Controlled construction; native quality unmeasured",
                    },
                )
        if not result["valid"]:
            if recovery:
                recovery.finish("refiner", run, _worker_files(request, report), completed=False)
            return {
                **result,
                **composition,
                "method_run": run["id"],
                "method": host.method.pin.model_dump(mode="json"),
            }
        if recovery and not saved:
            recovery.finish(
                "refiner", run, [*_worker_files(request, report), *_world_files(result)]
            )
        return {
            **result,
            **composition,
            "method_run": run["id"],
            "method": host.method.pin.model_dump(mode="json"),
        }
    plan = GeometryPlan.model_validate(value)
    state = args.initial_state or host.benchmark.config.initial_states.get(
        read_contract(args.source, SceneSpec).case
    )
    result = execute_plan(host.operation, plan, args.source, state, workspace, output)
    return {**result, "method_run": run["id"], "method": host.method.pin.model_dump(mode="json")}
