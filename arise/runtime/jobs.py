"""Bounded subprocess jobs with cancellation, dependency-aware caches and provenance."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import time
import uuid
import zipfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from arise.domain.contracts import Contract
from arise.runtime.layout import package_root, source_files
from arise.runtime.process import (
    PauseRequested,
    control_lock,
    isolated_environment,
    process_identity,
    process_memory_gib,
    resolve_process,
    spawn_process,
    stop_owned_process,
    terminate_process,
)
from arise.runtime.provenance import digest
from arise.runtime.store import Store

HOST_RAM_RESERVE_GIB = 5.0


def available_ram_gib() -> float | None:
    """Linux's reclaim-aware available RAM, without counting swap as headroom."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return None


def _finite_json_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _invalid_json_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


def validate_json_output(path: Path):
    """A successful process must still deliver standard, finite diagnostic JSON."""
    with path.open() as source:
        json.load(source, parse_float=_finite_json_number, parse_constant=_invalid_json_constant)


class JobSpec(Contract):
    capability: str
    version: str
    argv: tuple[str, ...] = Field(min_length=1)
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()
    parameters: dict = Field(default_factory=dict)
    gpu: bool = False
    defer_if_busy: bool = False
    timeout_s: float = Field(default=1800, gt=0)
    queue_timeout_s: float = Field(default=60, gt=0)
    memory_gib: float = Field(default=24, gt=0)
    gpu_memory_gib: float = Field(
        default=28,
        gt=0,
        description="Aggregate host GPU-use ceiling; not a per-job allocation or reservation.",
    )
    gpu_reservation_gib: float | None = Field(default=None, gt=0)
    cacheable: bool = False
    parent: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    progress_file: Path | None = None
    progress_key: str = Field(default="step", pattern=r"^[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*$")
    startup_timeout_s: float | None = Field(default=None, gt=0)
    stall_timeout_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def explicit_environment(self):
        if any(not key.startswith("ARISE_") for key in self.environment):
            raise ValueError("job overrides are restricted to explicit ARISE options")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("job outputs must be unique")
        if (self.startup_timeout_s or self.stall_timeout_s) and self.progress_file is None:
            raise ValueError("progress timeouts require an explicit numeric progress file")
        if self.progress_file is not None and not self.progress_file.is_absolute():
            raise ValueError("progress file must be absolute")
        return self


class RunBudget(Contract):
    version: Literal["runner-budget-1"] = "runner-budget-1"
    gpu_hours: float = Field(default=0, ge=0, allow_inf_nan=False)
    gpu_accounting_only: bool = False
    artifacts_gb: float = Field(default=100, gt=0, allow_inf_nan=False)
    basis: str = "CPU only; GPU work requires an explicit resource allowance"
    exclusive_gpu: bool = False
    wait_for_services: tuple[str, ...] = ()
    max_codex_input_tokens: int | None = Field(default=None, ge=0, strict=True)
    max_codex_output_tokens: int | None = Field(default=None, ge=0, strict=True)
    max_host_gpu_gib: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    default_gpu_reservation_gib: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    gpu_queue_timeout_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def cache_key(spec: JobSpec, package: Path | None = None) -> str:
    return _cache_key_with_inputs(spec, package)[0]


def _cache_key_with_inputs(
    spec: JobSpec,
    package: Path | None = None,
    *,
    input_snapshot: list[tuple[str, str]] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Reuse startup input digests only; always hash the selected source and policies."""
    package = package or package_root()
    source_hash = {str(p.relative_to(package)): digest(p) for p in source_files(package)}
    policies = {
        str(path.relative_to(package.parent)): digest(path)
        for path in sorted((package.parent / "configs/protocols").glob("*.yaml"))
    }
    if input_snapshot is None:
        input_snapshot = [(str(p.resolve()), digest(p)) for p in spec.inputs]
    definition = {
        "capability": spec.capability,
        "version": spec.version,
        "argv": spec.argv,
        "parameters": spec.parameters,
        "environment": spec.environment,
        "inputs": input_snapshot,
        "outputs": [str(p.resolve()) for p in spec.outputs],
        "implementation": source_hash,
        "frozen_policies": policies,
    }
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    return key, input_snapshot


def gpu_memory_gib() -> float:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if r.returncode != 0:
        raise RuntimeError("GPU is inaccessible; run the job on the authorized host")
    return sum(float(x) for x in r.stdout.splitlines()) / 1024


class Runner:
    def __init__(
        self,
        workbench: Path,
        gpu_hours: float | None = None,
        artifacts_gb: float | None = None,
        *,
        budget_path: Path | None = None,
        defer_if_busy: bool = False,
    ):
        self.root = workbench.resolve()
        self.defer_if_busy = defer_if_busy
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget_path = (
            budget_path.resolve(strict=True)
            if budget_path is not None
            else self.root / "budget.yaml"
            if (self.root / "budget.yaml").is_file()
            else self.root.parent / "configs/budget.yaml"
        )
        from arise.domain.contracts import read_contract

        budget = (
            read_contract(self.budget_path, RunBudget)
            if self.budget_path.is_file()
            else RunBudget()
        )
        budget = RunBudget.model_validate(
            budget.model_copy(
                update={
                    **({"gpu_hours": gpu_hours} if gpu_hours is not None else {}),
                    **({"artifacts_gb": artifacts_gb} if artifacts_gb is not None else {}),
                }
            ).model_dump()
        )
        self.gpu_budget_s = budget.gpu_hours * 3600
        self.artifact_limit = budget.artifacts_gb * 10**9
        self.budget = budget.model_dump()
        self.budget["source"] = str(self.budget_path) if self.budget_path.is_file() else None
        self.budget["sha256"] = digest(self.budget_path) if self.budget_path.is_file() else None
        self.deadline_unix_s: float | None = None

    @staticmethod
    def earlier_gpu_job(store: Store, identity: str) -> str | None:
        queued = store.db.execute(
            "SELECT r.id, e.detail FROM runs r JOIN events e "
            "ON e.entity=r.id AND e.kind='job_owner' "
            "WHERE r.gpu=1 AND r.state='queued' "
            "AND r.rowid < (SELECT rowid FROM runs WHERE id=?) ORDER BY r.rowid",
            (identity,),
        )
        for job, detail in queued:
            owner = json.loads(detail)
            if owner is not None and resolve_process(owner) is not None:
                return job
        return None

    def resource_wait_reason(self, spec: JobSpec | None = None) -> str | None:
        """Observe other owners; never stop, recover or alter their jobs."""

        available = available_ram_gib()
        if available is not None and available < HOST_RAM_RESERVE_GIB + 1:
            return f"waiting for host RAM headroom ({available:.1f} GiB available)"

        def query(argv):
            try:
                return subprocess.run(argv, capture_output=True, text=True, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                return None

        for unit in self.budget.get("wait_for_services", ()):
            result = query(
                ["systemctl", "--user", "show", unit, "--property=ActiveState", "--value"]
            )
            if result is None or result.returncode:
                return f"cannot establish service ownership: {unit}"
            if result.stdout.strip() in {"active", "activating", "reloading", "deactivating"}:
                return f"waiting for independent service: {unit}"
        if spec is not None and spec.gpu_reservation_gib is not None:
            result = query(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
            )
            if result is None or result.returncode:
                return "cannot establish GPU ownership: NVIDIA device query unavailable"
            try:
                free = [float(v) / 1024 for v in result.stdout.splitlines()]
            except ValueError:
                free = []
            if not free or min(free) < spec.gpu_reservation_gib:
                return "waiting for the declared GPU-memory reservation"
            if gpu_memory_gib() + spec.gpu_reservation_gib > spec.gpu_memory_gib:
                return "GPU reservation would cross the aggregate host-use ceiling"
        if self.budget.get("exclusive_gpu"):
            result = query(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
            )
            if result is None or result.returncode:
                return "cannot establish GPU ownership: NVIDIA device query unavailable"
            if result.stdout.strip():
                return "waiting for independent GPU processes"
        return None

    def artifact_bytes(self) -> int:
        def removed_directory(error):
            if not isinstance(error, FileNotFoundError):
                raise error

        total = 0
        seen = set()
        # Another completed job can archive its private source tree during this scan.
        for directory, _, files in os.walk(self.root, onerror=removed_directory):
            for name in files:
                try:
                    info = (Path(directory) / name).lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    identity = info.st_dev, info.st_ino
                    if identity not in seen:
                        seen.add(identity)
                        total += info.st_size
        return total

    def run(self, spec: JobSpec) -> dict:
        if self.defer_if_busy and spec.gpu:
            spec = spec.model_copy(update={"defer_if_busy": True})
        if (self.root / "PAUSE").exists():
            raise PauseRequested("experiment is deliberately paused; no new tool starts")
        if spec.gpu:
            ceiling = self.budget.get("max_host_gpu_gib")
            spec = spec.model_copy(
                update={
                    "gpu_memory_gib": min(spec.gpu_memory_gib, ceiling)
                    if ceiling
                    else spec.gpu_memory_gib,
                    "gpu_reservation_gib": spec.gpu_reservation_gib
                    or self.budget.get("default_gpu_reservation_gib"),
                    "queue_timeout_s": self.budget.get("gpu_queue_timeout_s")
                    or spec.queue_timeout_s,
                }
            )
        if self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s:
            raise RuntimeError("experiment wall-clock budget exhausted before tool launch")
        if self.artifact_bytes() > self.artifact_limit:
            raise RuntimeError("artifact budget exhausted")
        key, input_snapshot = _cache_key_with_inputs(spec)
        input_versions = dict(input_snapshot)
        with Store(self.root / "ledger.sqlite") as store:
            if spec.cacheable:
                rows = store.db.execute(
                    "SELECT result FROM runs WHERE cache_key=? AND state='completed' "
                    "ORDER BY ended DESC",
                    (key,),
                ).fetchall()
                for row in rows:
                    result = json.loads(row["result"])
                    if result["outputs"] and all(
                        Path(p).is_file() and digest(Path(p)) == h
                        for p, h in result["outputs"].items()
                    ):
                        return {**result, "cache_hit": True}
            remaining = (
                spec.timeout_s
                if self.budget["gpu_accounting_only"]
                else self.gpu_budget_s - store.gpu_seconds()
            )
            if spec.gpu and remaining <= 0:
                raise RuntimeError("GPU budget exhausted; retain the current evidence")
            identity = uuid.uuid4().hex[:12]
            run_dir = self.root / "runs" / identity
            run_dir.mkdir(parents=True)
            try:
                with control_lock(run_dir):
                    store.event(identity, "job_owner", process_identity(os.getpid()))
                    store.event(identity, "resource_budget", self.budget)
                    store.event(identity, "job_inputs", input_versions)
                    with store.db:
                        store.db.execute(
                            "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (
                                identity,
                                spec.parent,
                                spec.capability,
                                "queued",
                                None,
                                None,
                                int(spec.gpu),
                                key,
                                spec.model_dump_json(),
                                None,
                            ),
                        )
                    try:
                        argv = self._freeze(spec, run_dir)
                        # Queueing must not let a later source edit change the executed tool.
                        frozen_key, _ = _cache_key_with_inputs(
                            spec, run_dir / "project/arise", input_snapshot=input_snapshot
                        )
                        if frozen_key != key:
                            raise RuntimeError(
                                "tool source changed while freezing the job; submit it again"
                            )
                    except Exception as error:
                        return self._unstarted(store, identity, run_dir, "failed", str(error))
                    lock_path = self.root / "gpu.lock"
                    with lock_path.open("a") as lock:
                        if spec.gpu:
                            queued_at = time.monotonic()
                            previous_wait = None
                            wait_changed_at = queued_at
                            while True:
                                if (
                                    self.deadline_unix_s is not None
                                    and time.time() >= self.deadline_unix_s
                                ):
                                    return self._unstarted(
                                        store,
                                        identity,
                                        run_dir,
                                        "timed_out",
                                        "experiment wall-clock budget exhausted in GPU queue",
                                    )
                                if (run_dir / "cancel").exists():
                                    return self._unstarted(
                                        store, identity, run_dir, "cancelled", None
                                    )
                                if time.monotonic() - queued_at >= spec.queue_timeout_s:
                                    return self._unstarted(
                                        store,
                                        identity,
                                        run_dir,
                                        "timed_out",
                                        "GPU queue wait exceeded budget",
                                    )
                                try:
                                    older = self.earlier_gpu_job(store, identity)
                                    reason = (
                                        f"waiting for earlier GPU job {older}"
                                        if older
                                        else self.resource_wait_reason(spec)
                                    )
                                    if reason:
                                        if spec.defer_if_busy:
                                            return self._unstarted(
                                                store, identity, run_dir, "deferred", reason
                                            )
                                        if reason != previous_wait:
                                            store.event(
                                                identity, "resource_wait", {"reason": reason}
                                            )
                                            previous_wait = reason
                                            wait_changed_at = time.monotonic()
                                            print(f"ARISE job {identity}: {reason}", flush=True)
                                        elif reason.startswith("cannot establish GPU ") and (
                                            time.monotonic() - wait_changed_at >= 10
                                        ):
                                            return self._unstarted(
                                                store, identity, run_dir, "failed", reason
                                            )
                                        time.sleep(1)
                                        continue
                                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                    break
                                except BlockingIOError:
                                    if spec.defer_if_busy:
                                        return self._unstarted(
                                            store,
                                            identity,
                                            run_dir,
                                            "deferred",
                                            "GPU lease busy; optional diagnostic not executed",
                                        )
                                    if previous_wait != "waiting for local GPU lease":
                                        previous_wait = "waiting for local GPU lease"
                                        store.event(
                                            identity, "resource_wait", {"reason": previous_wait}
                                        )
                                        print(f"ARISE job {identity}: {previous_wait}", flush=True)
                                    time.sleep(0.2)
                            remaining = (
                                spec.timeout_s
                                if self.budget["gpu_accounting_only"]
                                else self.gpu_budget_s - store.gpu_seconds()
                            )
                            if remaining <= 0:
                                return self._unstarted(
                                    store,
                                    identity,
                                    run_dir,
                                    "resource_exhausted",
                                    "GPU budget exhausted",
                                )
                        if any(
                            not Path(p).is_file() or digest(Path(p)) != version
                            for p, version in input_versions.items()
                        ):
                            return self._unstarted(
                                store,
                                identity,
                                run_dir,
                                "failed",
                                "input resources changed while queued",
                            )
                        if self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s:
                            return self._unstarted(
                                store,
                                identity,
                                run_dir,
                                "timed_out",
                                "experiment wall-clock budget exhausted during preparation",
                            )
                        return self._execute(
                            store, spec, identity, run_dir, remaining, input_versions, argv
                        )
            except InterruptedError as error:
                return self._unstarted(store, identity, run_dir, "failed", str(error))

    def _unstarted(self, store, identity, directory, state, error):
        started = store.db.execute("SELECT started FROM runs WHERE id=?", (identity,)).fetchone()[0]
        submitted = store.db.execute(
            "SELECT MIN(created) FROM events WHERE entity=?", (identity,)
        ).fetchone()[0]
        result = {
            "id": identity,
            "state": state,
            "error": error,
            "elapsed_s": time.time()
            - (started if started is not None else submitted or time.time()),
            "execution_started": started is not None,
            "outputs": {},
            "cache_hit": False,
            "source_archive_sha256": self._archive(directory),
        }
        (directory / "cancel").unlink(missing_ok=True)
        with store.db:
            store.db.execute(
                "UPDATE runs SET state=?,ended=?,result=? WHERE id=?",
                (state, time.time(), json.dumps(result), identity),
            )
        return result

    def _freeze(self, spec: JobSpec, directory: Path) -> list[str]:
        project = directory / "project"
        package = package_root()
        shutil.copytree(package, project / "arise", ignore=shutil.ignore_patterns("__pycache__"))
        policy_dir = package.parent / "configs/protocols"
        if policy_dir.is_dir():
            shutil.copytree(policy_dir, project / "configs/protocols")
        argv = list(spec.argv)
        frozen_inputs = {}
        for index, source in enumerate(spec.inputs):
            if source.stat().st_size <= 1024 * 1024 and source.suffix in {
                ".yaml",
                ".yml",
                ".py",
                ".json",
                ".toml",
            }:
                target = directory / "inputs" / f"{index}_{source.name}"
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                frozen_inputs[str(source.resolve())] = str(target)
        return [
            frozen_inputs.get(str(Path(a).resolve()), a) if not a.startswith("-") else a
            for a in argv
        ]

    def _execute(
        self,
        store: Store,
        spec: JobSpec,
        identity: str,
        directory: Path,
        remaining: float,
        input_versions: dict[str, str],
        argv: list[str],
    ) -> dict:
        initial_ram = available_ram_gib()
        if initial_ram is not None and initial_ram < HOST_RAM_RESERVE_GIB + 1:
            return self._unstarted(
                store,
                identity,
                directory,
                "resource_exhausted",
                f"only {initial_ram:.1f} GiB of host RAM available before launch",
            )
        ram_limit = spec.memory_gib
        if initial_ram is not None:
            ram_limit = min(ram_limit, initial_ram - HOST_RAM_RESERVE_GIB)
        lowest_available_ram = initial_ram
        started = time.time()
        started_monotonic = time.monotonic()
        timeout = min(spec.timeout_s, remaining) if spec.gpu else spec.timeout_s
        project = directory / "project"
        with store.db:
            store.db.execute(
                "UPDATE runs SET state='running',started=? WHERE id=?", (started, identity)
            )
        env = {
            **isolated_environment(
                {k: v for k, v in os.environ.items() if not k.startswith("ARISE_")}
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ARISE_RUN_ID": identity,
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    (
                        str(project),
                        spec.environment.get("ARISE_TOOL_LIBRARIES"),
                        os.environ.get("PYTHONPATH"),
                    ),
                )
            ),
        }
        env.update(spec.environment)
        if libraries := spec.environment.get("ARISE_NATIVE_LIBRARIES"):
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (libraries, os.environ.get("LD_LIBRARY_PATH")))
            )
        env["ARISE_FAILURE_PATH"] = str(directory / "failure")
        state = "failed"
        peak_ram = peak_gpu = 0.0
        error = None
        outputs = {}
        proc = None
        progress = None
        progress_phase = None
        last_advance = time.monotonic()
        progress_started = last_advance

        def output_stamp(path):
            try:
                stamp = path.stat()
                return (
                    stamp.st_dev,
                    stamp.st_ino,
                    stamp.st_size,
                    stamp.st_mtime_ns,
                    stamp.st_ctime_ns,
                )
            except FileNotFoundError:
                return None

        old_outputs = {p: output_stamp(p) for p in spec.outputs}

        def progress_stamp():
            try:
                stamp = spec.progress_file.stat() if spec.progress_file else None
                return (stamp.st_ino, stamp.st_mtime_ns, stamp.st_ctime_ns) if stamp else None
            except FileNotFoundError:
                return None

        old_progress = progress_stamp()
        with (directory / "run.log").open("w") as log:
            try:
                proc = spawn_process(
                    argv, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                store.event(identity, "job_process", process_identity(proc.pid))
                disk_checked = heartbeat = started_monotonic
                while proc.poll() is None:
                    if self.deadline_unix_s is not None and time.time() >= self.deadline_unix_s:
                        state, error = "timed_out", "experiment wall-clock budget exhausted"
                        break
                    if (directory / "failure").is_file():
                        # Native SDK teardown can hang after a reported fatal error.
                        # Stop this owned worker instead of occupying the GPU until timeout.
                        state = "failed"
                        break
                    if spec.progress_file is not None:
                        now = time.monotonic()
                        if spec.progress_file.is_file() and progress_stamp() != old_progress:
                            try:
                                packet = json.loads(spec.progress_file.read_text())
                                value = packet
                                for key in spec.progress_key.split("."):
                                    value = value[key]
                                if (
                                    type(value) not in {int, float}
                                    or not math.isfinite(value)
                                    or value < 0
                                ):
                                    raise ValueError("progress must be a finite numeric counter")
                                if progress is None or value > progress:
                                    progress, last_advance = value, now
                                    progress_phase = packet.get("phase")
                            except (ValueError, KeyError, TypeError) as invalid:
                                state, error = "failed", f"invalid progress evidence: {invalid}"
                                break
                        if progress is None and spec.startup_timeout_s is not None:
                            if now - progress_started >= spec.startup_timeout_s:
                                state = "timed_out"
                                error = (
                                    f"startup_stalled after {spec.startup_timeout_s:g}s; "
                                    "check host GPU access and the simulator startup log"
                                )
                                break
                        elif spec.stall_timeout_s is not None:
                            if now - last_advance >= spec.stall_timeout_s:
                                state = "timed_out"
                                error = (
                                    f"progress_stalled at {progress_phase or 'worker'} step "
                                    f"{progress} for {spec.stall_timeout_s:g}s"
                                )
                                break
                    peak_ram = max(peak_ram, process_memory_gib(proc.pid))
                    available = available_ram_gib()
                    if available is not None:
                        lowest_available_ram = (
                            available
                            if lowest_available_ram is None
                            else min(available, lowest_available_ram)
                        )
                        if available < HOST_RAM_RESERVE_GIB:
                            state, error = (
                                "resource_exhausted",
                                f"host RAM reserve reached: {available:.2f} GiB available",
                            )
                            break
                    if spec.gpu:
                        peak_gpu = max(peak_gpu, gpu_memory_gib())
                    if time.monotonic() - started_monotonic >= timeout:
                        state, error = "timed_out", f"replay/job exceeded {timeout:g}s total limit"
                        break
                    if peak_ram > ram_limit:
                        state, error = (
                            "resource_exhausted",
                            f"worker RAM {peak_ram:.2f} GiB crossed its {ram_limit:.2f} GiB cap",
                        )
                        break
                    if peak_gpu > spec.gpu_memory_gib:
                        state, error = (
                            "resource_exhausted",
                            f"GPU use {peak_gpu:.2f} GiB crossed its "
                            f"{spec.gpu_memory_gib:.2f} GiB cap",
                        )
                        break
                    if time.monotonic() - disk_checked >= 5:
                        disk_checked = time.monotonic()
                        if self.artifact_bytes() > self.artifact_limit:
                            state = "resource_exhausted"
                            error = "artifact budget exceeded"
                            break
                    if (directory / "cancel").exists():
                        state = "cancelled"
                        break
                    if time.monotonic() - heartbeat >= 30:
                        heartbeat = time.monotonic()
                        print(
                            f"ARISE job {identity}: running {heartbeat - started_monotonic:.0f}s, "
                            f"peak RAM {peak_ram:.2f} GiB",
                            flush=True,
                        )
                    time.sleep(0.2)
                if proc is not None and proc.poll() is None:
                    terminate_process(proc, grace_s=10)
                elif proc.returncode == 0:
                    state = "completed"
                else:
                    error = f"process exited with code {proc.returncode}"
                outputs = {
                    str(p): digest(p)
                    for p in spec.outputs
                    # File identity changes survive clock correction and copy2's old mtime.
                    if p.is_file() and output_stamp(p) != old_outputs[p]
                }
                if state == "completed" and len(outputs) != len(spec.outputs):
                    state, error = "failed", "declared output missing"
                if state == "completed":
                    for path in spec.outputs:
                        if path.suffix.lower() == ".json":
                            try:
                                validate_json_output(path)
                            except (ValueError, UnicodeError) as invalid:
                                state = "failed"
                                error = f"invalid declared JSON output {path}: {invalid}"
                                break
            except BaseException as exc:
                if proc is not None and proc.poll() is None:
                    terminate_process(proc)
                error = str(exc)
                outputs = {}
                state = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
            finally:
                (directory / "pid").unlink(missing_ok=True)
                (directory / "cancel").unlink(missing_ok=True)
        result = {
            "id": identity,
            "state": state,
            "returncode": proc.returncode if proc is not None else None,
            "elapsed_s": time.monotonic() - started_monotonic,
            "wall_elapsed_s": time.time() - started,
            "peak_ram_gib": peak_ram,
            "ram_limit_gib": ram_limit,
            "min_available_host_ram_gib": lowest_available_ram,
            "peak_gpu_gib": peak_gpu,
            "outputs": outputs,
            "error": error,
            "log": str(directory / "run.log"),
            "cache_hit": False,
            "execution_argv": argv,
        }
        failure = directory / "failure"
        if failure.is_file():
            result["state"] = "failed"
            result["error"] = failure.read_text()[:2000]
            failure.unlink()
        result["inputs"] = input_versions
        if any(not Path(p).is_file() or digest(Path(p)) != h for p, h in input_versions.items()):
            result["state"], result["error"] = "failed", "input resources changed during the job"
        result["source_archive_sha256"] = self._archive(directory)
        with store.db:
            store.db.execute(
                "UPDATE runs SET state=?,ended=?,result=? WHERE id=?",
                (result["state"], time.time(), json.dumps(result), identity),
            )
        with store.db:
            store.db.execute("DELETE FROM events WHERE entity=? AND kind='job_inputs'", (identity,))
        return result

    def recover(
        self, *, host_process_view: bool = False, identities: tuple[str, ...] | None = None
    ) -> list[dict]:
        """Reap abandoned jobs only after process identity and ownership checks."""
        reports = []
        with Store(self.root / "ledger.sqlite") as store:
            rows = store.db.execute(
                "SELECT * FROM runs WHERE state IN ('running','queued')"
            ).fetchall()
            for row in rows:
                if identities is not None and row["id"] not in identities:
                    continue
                directory = self.root / "runs" / row["id"]
                lockfile = directory / "control.lock"
                if not lockfile.exists():
                    reports.append({"id": row["id"], "state": "legacy process audit required"})
                    continue
                with lockfile.open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    event = store.db.execute(
                        "SELECT detail FROM events WHERE entity=? AND kind='job_process' "
                        "ORDER BY id DESC LIMIT 1",
                        (row["id"],),
                    ).fetchone()
                    identity = json.loads(event[0]) if event else None
                    try:
                        stop_owned_process(identity, host_process_view=host_process_view)
                    except RuntimeError as error:
                        reports.append({"id": row["id"], "state": str(error)})
                        continue
                    ended = time.time()
                    input_row = store.db.execute(
                        "SELECT detail FROM events WHERE entity=? AND kind='job_inputs' "
                        "ORDER BY id DESC LIMIT 1",
                        (row["id"],),
                    ).fetchone()
                    spec = JobSpec.model_validate_json(row["definition"])
                    result = {
                        "id": row["id"],
                        "state": "failed",
                        "error": "job controller disappeared; abandoned worker reconciled",
                        "elapsed_s": ended - row["started"] if row["started"] else 0.0,
                        "inputs": json.loads(input_row[0]) if input_row else {},
                        "outputs": {str(p): digest(p) for p in spec.outputs if p.is_file()},
                        "source_archive_sha256": self._archive(directory),
                        "log": str(directory / "run.log"),
                        "cost_uncertainty": "recovery time bounds the unknown reservation duration",
                    }
                    for name in ("pid", "cancel"):
                        (directory / name).unlink(missing_ok=True)
                    with store.db:
                        store.db.execute(
                            "UPDATE runs SET state='failed',ended=?,result=? WHERE id=?",
                            (ended, json.dumps(result), row["id"]),
                        )
                        store.db.execute(
                            "DELETE FROM events WHERE entity=? AND kind='job_inputs'", (row["id"],)
                        )
                    reports.append(result)
                lockfile.unlink(missing_ok=True)
        return reports

    @staticmethod
    def _archive(directory: Path) -> str:
        project = directory / "project"
        with zipfile.ZipFile(directory / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for folder in [project, directory / "inputs"]:
                if folder.exists():
                    for source in folder.rglob("*"):
                        if source.is_file():
                            archive.write(source, source.relative_to(directory))
        shutil.rmtree(project, ignore_errors=True)
        shutil.rmtree(directory / "inputs", ignore_errors=True)
        return digest(directory / "source.zip")

    def cancel(self, identity: str):
        with Store(self.root / "ledger.sqlite") as store:
            row = store.db.execute("SELECT state FROM runs WHERE id=?", (identity,)).fetchone()
            if row is None:
                raise ValueError("unknown run")
            if row["state"] not in {"running", "queued"}:
                raise ValueError("only a queued or running job can be cancelled")
        (self.root / "runs" / identity / "cancel").touch()
