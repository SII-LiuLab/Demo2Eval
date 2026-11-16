"""Detached lifecycle for a source-only campaign; scientific work belongs to Study."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from arise.runtime.config import resolve_document
from arise.runtime.layout import atomic_json as atomic
from arise.runtime.layout import snapshot_runtime
from arise.runtime.process import PauseRequested, control_lock, process_identity
from arise.runtime.provenance import digest


def initialize(root: Path, manifest: Path, robot: Path | None = None, port: int = 8792):
    """Freeze executable code/configuration and raw split identities before any CLI."""
    root, manifest = root.resolve(), manifest.resolve()
    if root.exists():
        raise ValueError("use a fresh campaign directory; resume never renames an experiment")
    repository = Path(__file__).resolve().parents[2]
    declared = yaml.safe_load(manifest.read_text())
    if declared.get("version") == "source-case-plan-1":
        from arise.rsi.source_campaign import initialize_sources

        return initialize_sources(root, manifest, port=port)
    paths = resolve_document(repository / "configs/local.yaml")[0]["paths"]
    selected_robot = robot or paths.get("campaign_robot_bundle") or paths.get("yam_models")
    if selected_robot is None:
        raise ValueError("declare --robot-bundle or paths.campaign_robot_bundle")
    robot = Path(selected_robot).resolve()
    if robot.is_file():
        robot = robot.parent
    required = [
        robot / n for n in ("yam.usd", "yam.urdf", "left-embodiment.yaml", "right-embodiment.yaml")
    ]
    if not all(p.is_file() for p in required):
        raise ValueError(
            "robot bundle needs matching yam USD/URDF and both embodiment descriptions"
        )
    if declared.get("version") != "five-task-source-only-preparation-1":
        raise ValueError("unsupported source-manifest contract")
    splits = {}
    for task in declared["tasks"]:
        episodes = task["episodes"]
        fit = [e for e in episodes if e["role"] == "reconstruction"]
        checks = [e for e in episodes if e["role"] == "validation"]
        tests = [e for e in episodes if e["role"] == "test"]
        if len(fit) != 1 or len(checks) != 4 or len(tests) != 5 or checks[-1].get("prior_exposure"):
            raise ValueError("expected 1+4+5 source plan with an unused final development source")
        splits[task["task"]] = {
            "development_reconstruction": fit[0]["episode_id"],
            "development_checks": [e["episode_id"] for e in checks[:3]],
            "formal_reconstruction": checks[-1]["episode_id"],
            "final_tests": [e["episode_id"] for e in tests],
            "prior_exposure": {
                e["episode_id"]: e["prior_exposure"] for e in episodes if e.get("prior_exposure")
            },
        }
    identities = [
        n
        for s in splits.values()
        for key, v in s.items()
        if key != "prior_exposure"
        for n in (v if isinstance(v, list) else [v])
    ]
    if len(splits) != 5 or len(identities) != 50 or len(set(identities)) != 50:
        raise ValueError("five tasks need fifty distinct source identities")
    for directory in ("M0", "runtime", "config", "resources", "priors", "report", "host-owner"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest, root / "M0/source-manifest.json")
    snapshot_runtime(root, repository, paths)
    shutil.copytree(robot, root / "priors/robot")
    # Bind supplied installation CAD, not fitted scene/world coordinates or old layouts.
    assembly = yaml.safe_load((repository / "configs/robots/yam_d405.yaml").read_text())
    assembly["human_assembly"] = str(robot.parent / "sources/assembly-m.stl")
    assembly["robot_urdf"] = str(root / "priors/robot/yam.urdf")
    assembly["robot_usd"] = str(root / "priors/robot/yam.usd")
    assembly.pop("optical_residual_rotvec_deg", None)
    assembly["provenance"] = {
        "kind": "estimated",
        "source": str(repository / "configs/robots/yam_d405.yaml"),
        "scope": "Supplied solid CAD installation applies to both wrists. Optical-center "
        "transform remains an estimate; fit multiple source times and validate finger "
        "silhouettes independently. No previous source-image residuals or world calibration.",
    }
    (root / "priors/camera-assembly.yaml").write_text(yaml.safe_dump(assembly))
    runtime = root / "runtime"
    agent = yaml.safe_load((runtime / "configs/agent.yaml").read_text())
    agent["executable"] = paths["codex"]
    (root / "config/agent.yaml").write_text(yaml.safe_dump(agent))
    policy = yaml.safe_load((runtime / "configs/rsi.yaml").read_text())
    policy.update(
        review_images=True,
        review_cameras=["top", "left", "right"],
        final_capture_reserve_s=1800,
        final_test=False,
        learn_experience=True,
    )
    (root / "config/research.yaml").write_text(yaml.safe_dump(policy))
    (root / "budget.yaml").write_text(
        yaml.safe_dump(
            {
                "version": "runner-budget-1",
                "gpu_hours": 0,
                "gpu_accounting_only": True,
                "gpu_queue_timeout_s": 7200,
                "artifacts_gb": 800,
                "max_host_gpu_gib": 29.5,
                "basis": "User authorized normal GPU/token use; account only. "
                "Retain per-operation timeouts, owned cleanup, source splits and original clocks.",
            }
        )
    )
    atomic(root / "splits.json", splits)
    proposal = Path(paths["tool_root"]) / "flashworld/headless-reviewed.json"
    atomic(
        root / "resources/flashworld-environment.json",
        {
            "proposal": str(proposal),
            "loader": str(Path(paths["tool_root"]) / "flashworld/loader.py"),
            "cuda_toolkit": str(Path(paths["tool_root"]) / "gsplat"),
            "renderer_cache": str(root / "cache/flashworld"),
        },
    )
    config = {
        "version": "source-campaign-1",
        "id": root.name,
        "root": str(root),
        "repository": str(runtime),
        "python": sys.executable,
        "port": port,
        "report": f"http://127.0.0.1:{port}/",
        "unit": "arise-" + root.name,
        "warmup_rounds": 2,
        "flow": "streamed-scene-1",
        "case_adapter": "yam-five-task",
        "formal_scenes": 5,
        "final_replays": 25,
        "policy_plan": str(root / "config/policy-plan.yaml"),
        "source_manifest_sha256": digest(manifest),
    }
    atomic(root / "campaign.json", config)
    atomic(
        root / "state.json",
        {
            "state": "prepared",
            "phase": "原始源证据准备",
            "started": time.time(),
            "updated": time.time(),
            "tasks": {},
            "completed": {},
            "automatic_resume_allowed": True,
        },
    )
    control = root / "control.sh"
    control.write_text(
        "#!/bin/sh\nset -eu\n"
        + "export PYTHONPATH="
        + shlex.quote(str(runtime))
        + "\n"
        + "exec "
        + shlex.quote(sys.executable)
        + ' -m arise.rsi.campaign "${1:-status}" --root '
        + shlex.quote(str(root))
        + "\n"
    )
    control.chmod(0o700)
    return config


def control(root: Path, operation: str):
    root = root.resolve()
    config = json.loads((root / "campaign.json").read_text())
    unit = config["unit"] + ".service"
    if operation == "pause":
        atomic(root / "PAUSE", {"kind": "user_requested_pause", "at": time.time()})
        subprocess.run(["systemctl", "--user", "stop", unit], check=False)
        state = json.loads((root / "state.json").read_text())
        state.update(state="paused", automatic_resume_allowed=False, updated=time.time())
        atomic(root / "state.json", state)
    elif operation == "resume":
        (root / "PAUSE").unlink(missing_ok=True)
        active = (
            subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0
        )
        if active:
            state = json.loads((root / "state.json").read_text())
            if state.get("state") == "needs_attention":
                subprocess.run(["systemctl", "--user", "restart", unit], check=True)
            return {"campaign": config, "state": state}
        loaded = (
            subprocess.run(
                ["systemctl", "--user", "show", unit, "-p", "LoadState", "--value"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            == "loaded"
        )
        if (
            loaded
            and subprocess.run(
                ["systemctl", "--user", "start", unit], capture_output=True
            ).returncode
            == 0
        ):
            return config
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
        command = [
            "systemd-run",
            "--user",
            "--unit=" + config["unit"],
            "--description=ARISE autonomous source campaign",
            "--property=Restart=on-failure",
            "--property=RestartSec=30",
            "--property=StartLimitBurst=3",
            "--property=TimeoutStopSec=45",
            "--property=KillMode=control-group",
            "--property=MemoryMax=28G",
            "--property=WorkingDirectory=" + config["repository"],
            "--setenv=PYTHONPATH=" + config["repository"],
            "--setenv=HF_HUB_OFFLINE=1",
            "--setenv=TRANSFORMERS_OFFLINE=1",
            "--setenv=HF_DATASETS_OFFLINE=1",
            "--setenv=WANDB_MODE=disabled",
            "--setenv=OMP_NUM_THREADS=2",
            "--setenv=OPENBLAS_NUM_THREADS=2",
            config["python"],
            "-u",
            "-m",
            "arise.rsi.campaign",
            "run",
            "--root",
            str(root),
        ]
        subprocess.run(command, check=True)
    service = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            unit,
            "-p",
            "MainPID",
            "-p",
            "ActiveState",
            "-p",
            "SubState",
            "-p",
            "NRestarts",
        ],
        capture_output=True,
        text=True,
    )
    return {
        "campaign": config,
        "state": json.loads((root / "state.json").read_text()),
        "service": service.stdout.strip(),
    }


def run(root: Path):
    from arise.rsi.agent import CodexSession
    from arise.rsi.report import ReportServer
    from arise.rsi.yam_campaign import YamCampaign
    from arise.runtime.capabilities import Registry

    config = json.loads((root / "campaign.json").read_text())
    if config.get("case_adapter") == "source-cases":
        from arise.rsi.source_campaign import run_sources

        return run_sources(root)
    adapter = YamCampaign(root, Path(config["repository"]))
    with control_lock(root / "host-owner", persistent=True):
        if (root / "PAUSE").exists():
            return
        report = ReportServer(root, config["port"])
        report.start()
        adapter.save(
            state="running",
            owner=process_identity(os.getpid()),
            automatic_resume_allowed=True,
            phase="源数据校验与冷启动",
        )
        adapter.event(
            "campaign_host_started",
            {
                "owner": adapter.state["owner"],
                "model": adapter.agent.model,
                "effort": adapter.agent.effort,
            },
        )
        try:
            attention = root / "attention.json"
            if attention.exists():
                adapter.event("campaign_recovery_attempt", json.loads(attention.read_text()))
                attention.unlink()
            probe = CodexSession(root, adapter.agent).probe()
            if not probe["chatgpt_login"]:
                raise RuntimeError("real Codex coding-plan login unavailable")
            registry = Registry.load(Path(config["repository"]) / "configs/tools.yaml")
            inventory = {name: tool.probe() for name, tool in registry.capabilities.items()}
            atomic(root / "resource-inventory.json", inventory)
            if not inventory.get("isaac", {}).get("available"):
                raise RuntimeError(
                    "the admitted native runtime is unavailable; no scene CLI started"
                )
            adapter.stage_sources()

            if config.get("canary_task"):
                adapter.tasks = (config["canary_task"],)
                result = adapter.run_streamed("development", canary=True)
                adapter.save(
                    state="finished",
                    phase="单场景工程验证已结项",
                    result=result,
                    message="仅验证指定原始demo的场景闭环；不是五任务完成或方法收益证明",
                )
                while not (root / "PAUSE").exists():
                    time.sleep(2)
                return

            if config.get("flow") == "streamed-scene-1":
                warmup = adapter.run_streamed("development")
                frozen = adapter.freeze_method(warmup)
                result = adapter.run_streamed("formal", frozen=frozen)
            else:

                def bootstrap(task, phase):
                    return task, adapter.bootstrap(task, phase)

                with ThreadPoolExecutor(max_workers=3) as pool:
                    bases = dict(pool.map(lambda t: bootstrap(t, "development"), adapter.tasks))
                with ThreadPoolExecutor(max_workers=3) as pool:
                    annotations = dict(
                        pool.map(
                            lambda t: (
                                t,
                                adapter.annotate_initials(
                                    t,
                                    "development",
                                    bases[t],
                                    adapter.splits[t]["development_checks"],
                                ),
                            ),
                            adapter.tasks,
                        )
                    )
                harness = adapter.harness_for("development", bases, annotations)
                development = adapter.development_config(harness, bases)
                warmup = adapter.run_study("development", harness, bases, development=development)
                frozen = adapter.freeze_method(warmup)
                adapter.save(phase="冻结方法后的正式源重建")
                with ThreadPoolExecutor(max_workers=3) as pool:
                    formal_bases = dict(pool.map(lambda t: bootstrap(t, "formal"), adapter.tasks))
                with ThreadPoolExecutor(max_workers=3) as pool:
                    initial_tests = dict(
                        pool.map(
                            lambda t: (
                                t,
                                adapter.annotate_initials(
                                    t, "formal", formal_bases[t], adapter.splits[t]["final_tests"]
                                ),
                            ),
                            adapter.tasks,
                        )
                    )
                formal_harness = adapter.harness_for("formal", formal_bases, initial_tests)
                result = adapter.run_study("formal", formal_harness, formal_bases, frozen=frozen)
            policy_plan = Path(config["policy_plan"])
            if policy_plan.is_file():
                from arise.domain.contracts import SceneSpec, read_contract
                from arise.simulation.batch import launch_batch, read_plan

                plan = read_plan(policy_plan)
                for task in plan.tasks:
                    if (
                        task.scene
                        and read_contract(task.scene, SceneSpec).execution_profile == "replay"
                    ):
                        raise ValueError("policy evaluation cannot use a derived firm-replay scene")
                adapter.save(phase="冻结环境的稀疏策略评测")
                policy_result = launch_batch(policy_plan, root / "policy-batch", root)
                atomic(root / "policy-result.json", policy_result)
            else:
                adapter.event(
                    "policy_scope_unavailable",
                    {
                        "reason": "No complete pinned policy/layout/strategy plan admitted; "
                        "do not invent checkpoint, deployment timing or real SR evidence"
                    },
                )
            adapter.save(
                state="finished",
                phase="本轮实验已收尾",
                result=result,
                message="本轮已收尾；原生重放实际完成数、失败和未评估项分别见记录。策略评测仅在完整部署范围入场后运行。",
            )
            adapter.event("campaign_execution_finished", {"method": frozen["method"]})
        except (PauseRequested, KeyboardInterrupt):
            adapter.save(
                state="paused",
                automatic_resume_allowed=False,
                message="用户暂停，保留原始时钟和断点",
            )
            return
        except BaseException as error:
            import traceback

            adapter.save(state="needs_attention", message=str(error))
            atomic(
                root / "attention.json",
                {"error": str(error), "traceback": traceback.format_exc(), "at": time.time()},
            )
            adapter.event("campaign_attention_required", {"reason": str(error)})
        finally:
            report.refresh()
            if (root / "PAUSE").exists():
                report.close()
        # The visible endpoint stays available after completion or a genuine input request.
        while not (root / "PAUSE").exists():
            time.sleep(2)
        report.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["init", "run", "status", "pause", "resume"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--robot-bundle", type=Path)
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()
    if args.operation == "init":
        if args.manifest is None:
            parser.error("init requires --manifest")
        result = initialize(args.root, args.manifest, args.robot_bundle, args.port)
    elif args.operation == "run":
        return run(args.root.resolve())
    else:
        result = control(args.root, args.operation)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
