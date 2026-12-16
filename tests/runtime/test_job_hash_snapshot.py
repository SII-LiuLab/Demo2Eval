"""Startup digest reuse must preserve key bytes and both independent content guards."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.layout import source_files
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store


def _expected_key(spec, package):
    # Deliberately independent of the implementation's serialization helper.
    definition = {
        "capability": spec.capability,
        "version": spec.version,
        "argv": spec.argv,
        "parameters": spec.parameters,
        "environment": spec.environment,
        "inputs": [(str(p.resolve()), digest(p)) for p in spec.inputs],
        "outputs": [str(p.resolve()) for p in spec.outputs],
        "implementation": {str(p.relative_to(package)): digest(p) for p in source_files(package)},
    }
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    import demo2eval.runtime.jobs as jobs

    package = tmp_path / "project/demo2eval"
    package.mkdir(parents=True)
    (package / "fixture.py").write_text("VALUE = 1\n")
    simulation = package / "simulation"
    simulation.mkdir()
    (simulation / "scoring.yaml").write_text("version: 1\n")
    asset, dependency = tmp_path / "asset.bin", tmp_path / "dependency.yaml"
    asset.write_bytes(b"original")
    dependency.write_text("version: 1\n")
    monkeypatch.setattr(jobs, "package_root", lambda: package)
    return jobs, package, asset, dependency


def test_runner_uses_one_startup_snapshot_and_fresh_guards(tmp_path, monkeypatch, inputs):
    jobs, package, asset, dependency = inputs
    output = tmp_path / "output"
    spec = JobSpec(
        capability="fixture",
        version="1",
        inputs=(asset, dependency, asset),
        outputs=(output,),
        cacheable=True,
        argv=(sys.executable, "-c", f"open({str(output)!r}, 'w').write('ok')"),
    )
    expected_key = _expected_key(spec, package)
    expected_inputs = {str(p.resolve()): digest(p) for p in spec.inputs}
    reads = []

    def counted(path):
        if path in spec.inputs:
            reads.append(path)
        return digest(path)

    class ObservedRunner(Runner):
        def _freeze(self, spec, directory):
            assert reads == list(spec.inputs)
            return super()._freeze(spec, directory)

        def _execute(self, store, spec, identity, *args):
            assert reads == [*spec.inputs, asset, dependency]
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='job_inputs'", (identity,)
            ).fetchone()
            assert json.loads(row[0]) == expected_inputs
            return super()._execute(store, spec, identity, *args)

    monkeypatch.setattr(jobs, "digest", counted)
    runner = ObservedRunner(tmp_path / "workbench")
    result = runner.run(spec)
    assert result["state"] == "completed" and result["inputs"] == expected_inputs
    directory = runner.root / "runs" / result["id"]
    assert runner._archive(directory) == result["source_archive_sha256"]
    assert reads == [*spec.inputs, asset, dependency, asset, dependency]
    with Store(runner.root / "ledger.sqlite") as store:
        assert store.db.execute("SELECT cache_key FROM runs").fetchone()[0] == expected_key
    reads.clear()
    assert runner.run(spec)["cache_hit"]
    assert reads == list(spec.inputs)


def test_same_size_input_mutation_after_gpu_queue_is_rejected(tmp_path, monkeypatch, inputs):
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    jobs, _, asset, dependency = inputs
    allowance = tmp_path / "budget.yaml"
    allowance.write_text("gpu_hours: 0.01\n")
    runner = Runner(tmp_path / "workbench", budget_path=allowance)
    waiting = Event()
    real_flock = fcntl.flock

    def observed_flock(file, flags):
        try:
            return real_flock(file, flags)
        except BlockingIOError:
            if Path(file.name) == runner.root / "gpu.lock":
                waiting.set()
            raise

    def unexpected_launch(*args, **kwargs):
        pytest.fail("queued mutation must be rejected before launch or GPU access")

    monkeypatch.setattr(jobs.fcntl, "flock", observed_flock)
    monkeypatch.setattr(jobs, "gpu_memory_gib", unexpected_launch)
    monkeypatch.setattr(jobs, "spawn_process", unexpected_launch)
    spec = JobSpec(
        capability="fixture",
        version="1",
        inputs=(asset, dependency),
        gpu=True,
        argv=(sys.executable, "-c", "pass"),
        queue_timeout_s=5,
    )
    with (runner.root / "gpu.lock").open("a") as lock:
        real_flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(runner.run, spec)
            try:
                assert waiting.wait(3), "runner never reached the GPU queue"
                before = dependency.stat()
                dependency.write_text("version: 2\n")
                os.utime(dependency, ns=(before.st_atime_ns, before.st_mtime_ns))
            finally:
                real_flock(lock, fcntl.LOCK_UN)
            result = future.result(timeout=5)
    assert result["state"] == "failed"
    assert result["error"] == "input resources changed while queued"
    assert result["source_archive_sha256"]


def test_same_size_input_mutation_during_execution_is_rejected(tmp_path, inputs):
    _, _, asset, dependency = inputs
    original = digest(asset)
    spec = JobSpec(
        capability="fixture",
        version="1",
        inputs=(asset, dependency),
        timeout_s=5,
        argv=(
            sys.executable,
            "-c",
            "import os;from pathlib import Path;"
            f"p=Path({str(asset)!r});s=p.stat();p.write_bytes(b'modified');"
            "os.utime(p,ns=(s.st_atime_ns,s.st_mtime_ns))",
        ),
    )
    result = Runner(tmp_path / "workbench").run(spec)
    assert result["returncode"] == 0 and result["state"] == "failed"
    assert result["error"] == "input resources changed during the job"
    assert result["inputs"][str(asset.resolve())] == original != digest(asset)
    assert result["source_archive_sha256"]
