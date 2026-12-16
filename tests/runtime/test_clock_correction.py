"""A UTC correction must not reject real outputs or accept old ones."""

import os
import sys
import time

from demo2eval.runtime import jobs
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.process import process_identity
from demo2eval.runtime.store import Store


def test_wall_clock_rollback_keeps_completed_output_and_positive_usage(tmp_path, monkeypatch):
    clock, spawn = time.time, jobs.spawn_process
    offset = {"s": 1000}
    monkeypatch.setattr(jobs.time, "time", lambda: clock() + offset["s"])

    def launch(*args, **kwargs):
        offset["s"] = 0
        return spawn(*args, **kwargs)

    monkeypatch.setattr(jobs, "spawn_process", launch)
    output = tmp_path / "fresh.json"
    result = Runner(tmp_path / "host").run(
        JobSpec(
            capability="cpu-clock-check",
            version="1",
            timeout_s=10,
            argv=(
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('{}')",
                str(output),
            ),
            outputs=(output,),
        )
    )
    assert result["state"] == "completed" and str(output) in result["outputs"]
    assert 0 < result["elapsed_s"] < 10
    assert result["wall_elapsed_s"] < -900


def test_future_dated_unchanged_output_does_not_satisfy_a_new_job(tmp_path):
    output = tmp_path / "stale.json"
    output.write_text("{}")
    future = time.time() + 1000
    os.utime(output, (future, future))
    result = Runner(tmp_path / "host").run(
        JobSpec(
            capability="cpu-stale-check",
            version="1",
            timeout_s=10,
            argv=(sys.executable, "-c", "pass"),
            outputs=(output,),
        )
    )
    assert result["state"] == "failed"
    assert result["error"] == "declared output missing"


def test_stalled_worker_reports_the_last_actual_step_and_releases_its_job(tmp_path):
    progress = tmp_path / "progress.json"
    result = Runner(tmp_path / "host").run(
        JobSpec(
            capability="cpu-stall-check",
            version="1",
            argv=(
                sys.executable,
                "-c",
                "import sys,time; from pathlib import Path; "
                'Path(sys.argv[1]).write_text(\'{"step": 42, "phase": "scene_reset"}\'); '
                "time.sleep(8)",
                str(progress),
            ),
            timeout_s=7,
            startup_timeout_s=2,
            stall_timeout_s=0.5,
            progress_file=progress,
        )
    )
    assert result["state"] == "timed_out"
    assert "scene_reset step 42" in result["error"]
    assert result["elapsed_s"] < 5


def test_live_gpu_queue_uses_submission_order(tmp_path):
    owner = process_identity(os.getpid())
    with Store(tmp_path / "ledger.sqlite") as store:
        for job in ("first", "second", "third"):
            store.event(job, "job_owner", owner)
            with store.db:
                store.db.execute(
                    "INSERT INTO runs(id,capability,state,gpu,definition) VALUES (?, ?, ?, ?, ?)",
                    (job, "isaac", "queued", 1, "{}"),
                )
        assert Runner.earlier_gpu_job(store, "third") == "first"
        assert Runner.earlier_gpu_job(store, "first") is None
        with store.db:
            store.db.execute("UPDATE runs SET state='completed' WHERE id='first'")
        assert Runner.earlier_gpu_job(store, "third") == "second"


def test_host_ram_reserve_stops_only_the_owned_worker(tmp_path, monkeypatch):
    readings = iter([14.0, 4.5])
    monkeypatch.setattr(jobs, "available_ram_gib", lambda: next(readings, 4.5))
    result = Runner(tmp_path / "host").run(
        JobSpec(
            capability="cpu-ram-guard",
            version="1",
            argv=(sys.executable, "-c", "import time; time.sleep(8)"),
            timeout_s=7,
        )
    )
    assert result["state"] == "resource_exhausted"
    assert result["ram_limit_gib"] == 9.0
    assert result["min_available_host_ram_gib"] == 4.5
    assert "host RAM reserve reached" in result["error"]
    assert result["elapsed_s"] < 5
