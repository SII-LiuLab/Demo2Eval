"""Explicit source cases over the existing preparation, Study and scene-owner runtime."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image, ImageDraw
from pydantic import Field, model_validator

from arise.domain.contracts import Contract, SceneSpec, TaskSpec, read_contract
from arise.domain.protocol import EpisodeState
from arise.runtime.config import resolve_document
from arise.runtime.provenance import digest


class SourceCase(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    episode: str
    recording: Path
    bindings: Path | None = None
    task: TaskSpec
    preparation: Literal["source-draft", "prepared"]
    scene: Path | None = None
    initial_state: Path | None = None
    source_evidence: Path | None = None

    @model_validator(mode="after")
    def prepared_inputs(self):
        if self.preparation == "prepared" and (self.scene is None or self.initial_state is None):
            raise ValueError("prepared cases need explicit scene and legal reset")
        return self


class SourcePlan(Contract):
    version: Literal["source-case-plan-1"]
    robot_asset: Path
    models: Path
    robot_priors: dict[str, dict] = Field(min_length=1)
    camera_roles: dict[str, str] = Field(min_length=1)
    camera_priors: dict[str, dict] = Field(min_length=1)
    physics_prior: dict
    execution_profiles: Path
    replay_source: Literal["wire", "state", "state-trajectory", "action"]
    gripper_source: Literal["wire", "state", "action"] | None
    tools: Path
    robodojo: Path
    cases: tuple[SourceCase, ...] = Field(min_length=1)
    agent: Path | None = None
    research: Path | None = None
    parallelism: int = Field(default=1, ge=1, le=3)

    @model_validator(mode="after")
    def identities(self):
        if len({c.id for c in self.cases}) != len(self.cases) or (
            len({c.episode for c in self.cases}) != len(self.cases)
        ):
            raise ValueError("source case and episode identities must be distinct")
        if set(self.camera_roles) != set(self.camera_priors):
            raise ValueError("every camera needs a declared role and sensor prior")
        required = {"model", "description", "actuators"}
        if any(not required <= set(p) for p in self.robot_priors.values()):
            raise ValueError("robot priors need model, description and explicit drive groups")
        return self


def load_plan(path):
    value = resolve_document(path)[0]
    for name in (
        "robot_asset",
        "models",
        "execution_profiles",
        "tools",
        "robodojo",
        "agent",
        "research",
    ):
        if value.get(name):
            value[name] = str((path.parent / value[name]).resolve())
    for prior in value["robot_priors"].values():
        prior["description"] = str((path.parent / prior["description"]).resolve())
    for case in value["cases"]:
        for name in ("recording", "bindings", "scene", "initial_state", "source_evidence"):
            if case.get(name):
                case[name] = str((path.parent / case[name]).resolve())
    return SourcePlan.model_validate(value)


def initialize_sources(root, manifest, *, port=8792):
    from arise.runtime.layout import atomic_json as atomic
    from arise.runtime.layout import snapshot_runtime

    plan = load_plan(manifest)
    repository = Path(__file__).resolve().parents[2]
    local = repository / "configs/local.yaml"
    paths = resolve_document(local)[0]["paths"] if local.is_file() else {}
    for name in ("M0", "runtime", "config", "resources", "report", "host-owner"):
        (root / name).mkdir(parents=True, exist_ok=True)
    snapshot_runtime(root, repository, paths)
    shutil.copy2(manifest, root / "M0/source-manifest.yaml")
    tools = root / "config/tools.yaml"
    tools.write_text(yaml.safe_dump(resolve_document(plan.tools)[0]))
    execution = root / "config/execution.yaml"
    shutil.copy2(plan.execution_profiles, execution)
    plan = plan.model_copy(update={"tools": tools, "execution_profiles": execution})
    (root / "config/sources.yaml").write_text(yaml.safe_dump(plan.model_dump(mode="json")))
    for name, source in (
        ("agent", plan.agent or repository / "configs/agent.yaml"),
        ("research", plan.research or repository / "configs/rsi.yaml"),
    ):
        value = resolve_document(source)[0]
        if name == "research":
            value.update(
                review_images=True, review_cameras=list(plan.camera_roles), final_test=False
            )
        (root / f"config/{name}.yaml").write_text(yaml.safe_dump(value))
    atomic(
        root / "splits.json",
        {
            c.id: {
                "development_reconstruction": c.episode,
                "development_checks": [],
                "formal_reconstruction": None,
                "final_tests": [],
            }
            for c in plan.cases
        },
    )
    (root / "budget.yaml").write_text(
        yaml.safe_dump(
            {
                "version": "runner-budget-1",
                "gpu_hours": 0,
                "gpu_accounting_only": True,
                "gpu_queue_timeout_s": 7200,
                "artifacts_gb": 800,
                "max_host_gpu_gib": 29.5,
                "basis": "Authorized engineering use, accounting only; "
                "per-job timeouts and ownership apply",
            }
        )
    )
    config = {
        "version": "source-campaign-1",
        "id": root.name,
        "case_adapter": "source-cases",
        "root": str(root),
        "repository": str(root / "runtime"),
        "python": sys.executable,
        "port": port,
        "report": f"http://127.0.0.1:{port}/",
        "unit": "arise-" + root.name,
        "source_manifest_sha256": digest(manifest),
        "scope": "Explicit fitting cases. No formal/held-out batch is implied or scheduled.",
    }
    atomic(root / "campaign.json", config)
    atomic(
        root / "state.json",
        {
            "state": "prepared",
            "started": time.time(),
            "tasks": {},
            "completed": {},
            "automatic_resume_allowed": False,
        },
    )
    control = root / "control.sh"
    control.write_text(
        "#!/bin/sh\nset -eu\nexport PYTHONPATH="
        + shlex.quote(config["repository"])
        + "\nexec "
        + shlex.quote(sys.executable)
        + ' -m arise.rsi.campaign "${1:-status}" --root '
        + shlex.quote(str(root))
        + "\n"
    )
    control.chmod(0o700)
    return config


class SourceCases:
    def __init__(self, root):
        self.root = root
        self.plan = load_plan(root / "config/sources.yaml")

    def prepare_case(self, group):
        from arise.adapters.datasets import frame, read_episode
        from arise.reconstruction.evidence import temporal_samples
        from arise.reconstruction.state import apply_episode_state
        from arise.rsi.agent import CodexConfig, CodexSession
        from arise.runtime.layout import atomic_json as atomic
        from arise.runtime.store import Store

        case = next(c for c in self.plan.cases if c.id == group)
        directory = self.root / "agents" / ("source-" + group)
        directory.mkdir(parents=True, exist_ok=True)
        harness = self.root / "config" / ("harness-" + group + ".yaml")
        if harness.is_file():
            return {
                "harness": str(harness),
                "images": json.loads((directory / "images.json").read_text()),
            }
        bundle = read_episode(case.recording, bindings=case.bindings, check_video=False)
        if bundle.episode != case.episode or set(bundle.joints_per_arm) != set(
            self.plan.robot_priors
        ):
            raise ValueError("source identity/robot channels differ from explicit case declaration")
        images = []
        for name in self.plan.camera_roles:
            indices, stamps, _ = temporal_samples(bundle, name, 6)
            rgb = frame(bundle, name, 0)
            first = directory / (name + "-frame0.png")
            Image.fromarray(rgb).save(first)
            images.append(str(first))
            h, w = rgb.shape[:2]
            sheet = Image.new("RGB", (2 * w, 3 * (h + 24)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (index, stamp) in enumerate(zip(indices, stamps, strict=True)):
                x, y = i % 2 * w, i // 2 * (h + 24)
                sheet.paste(Image.fromarray(frame(bundle, name, int(index))), (x, y + 24))
                draw.text((x + 3, y + 3), f"{name} frame={index} t={stamp:.6f}s", fill="black")
            image = directory / (name + "-temporal.jpg")
            sheet.save(image)
            images.append(str(image))
        atomic(directory / "images.json", images)
        info = {
            "task": case.task.name,
            "episode": case.episode,
            "role": "development",
            "recording": str(case.recording),
            "recording_bindings": str(case.bindings) if case.bindings else None,
            "robot_priors": self.plan.robot_priors,
            "camera_priors": self.plan.camera_priors,
            "camera_roles": self.plan.camera_roles,
            "physics_prior": self.plan.physics_prior,
            "required_kind": case.task.kind,
            "required_predicate": case.task.predicate_version,
            "required_task": case.task.model_dump(mode="json"),
            "draft_guide": str(Path(__file__).parent / "prompts/source-generic.txt"),
            "seed_builder": shlex.join(
                [
                    sys.executable,
                    "-m",
                    "arise.reconstruction.source_seed",
                    "--input",
                    str(directory / "input.json"),
                    "--draft",
                    str(directory / "draft.yaml"),
                    "--output",
                    str(directory),
                ]
            ),
        }
        atomic(directory / "input.json", info)
        clock = directory / "bootstrap-clock.json"
        if not clock.exists():
            atomic(clock, {"started": time.time()})
        if case.preparation == "source-draft":
            config = CodexConfig.model_validate(
                resolve_document(self.root / "config/agent.yaml")[0]
            )
            session = CodexSession(self.root, config)
            with Store(self.root / "ledger.sqlite") as store:
                if not store.db.execute(
                    "SELECT id FROM events WHERE entity=? AND kind='scene_identity'",
                    (directory.name,),
                ).fetchone():
                    store.event(
                        directory.name,
                        "scene_identity",
                        {"phase": "source", "episode": case.episode},
                    )
            error = ""
            deadline = json.loads(clock.read_text())["started"] + config.timeout_s
            for _ in range(2):
                result = session.run(
                    directory.name,
                    directory,
                    "Prepare this source-only seed, then continue the same SID "
                    "into physical repair. "
                    "Read input.json and its draft_guide. Preserve the explicit robot/camera/task "
                    "declarations; run seed_builder. No historical scenes, downloads "
                    "or direct GPU. " + error,
                    (directory / "input.json",),
                    images=tuple(map(Path, images))[:10],
                    deadline_unix_s=deadline,
                )
                if not result.get("completed"):
                    raise RuntimeError(str(result.get("error")))
                try:
                    scene = read_contract(directory / "candidate.yaml", SceneSpec)
                    state = read_contract(directory / "initial-state.yaml", EpisodeState)
                    self._validate(case, scene, state)
                    break
                except (ValueError, OSError) as problem:
                    error = "Correct this source contract error in the same conversation: " + str(
                        problem
                    )
            else:
                raise ValueError(error)
        else:
            scene = read_contract(case.scene, SceneSpec)
            state = read_contract(case.initial_state, EpisodeState)
            self._validate(case, scene, state)
        scene_path = (
            directory / "candidate.yaml" if case.preparation == "source-draft" else case.scene
        )
        state_path = (
            directory / "initial-state.yaml"
            if case.preparation == "source-draft"
            else case.initial_state
        )
        apply_episode_state(scene, state)
        batch = self.root / "config" / (group + "-batch.yaml")
        batch.write_text(
            yaml.safe_dump(
                {"groups": {group: {"fit": [case.episode], "validation": [], "test": []}}}
            )
        )
        value = {
            "scene": str(scene_path),
            "batch": str(batch),
            "initial_states": {case.episode: str(state_path)},
            "recordings": {case.episode: str(case.recording)},
            "recording_bindings": {case.episode: str(case.bindings)} if case.bindings else {},
            "tools": str(self.plan.tools),
            "robodojo": str(self.plan.robodojo),
            "robot_asset": str(self.plan.robot_asset),
            "models": str(self.plan.models),
            "policy": str(Path(__file__).parents[2] / "configs/protocols/selection.yaml"),
            "scoring": str(Path(__file__).parents[2] / "configs/protocols/scoring.yaml"),
            "replay_source": self.plan.replay_source,
            "gripper_source": self.plan.gripper_source,
            "execution_profiles": str(self.plan.execution_profiles),
            "selection_mode": "fitting-only",
            "preparation_agents": [directory.name] if case.preparation == "source-draft" else [],
            "source_owner": directory.name if case.preparation == "source-draft" else None,
            "resources": {
                "summary_source": str(case.source_evidence or directory / "source-evidence.json")
            }
            if case.source_evidence or case.preparation == "source-draft"
            else {},
        }
        harness.write_text(
            yaml.safe_dump(
                {
                    "project_root": str(self.root / "runtime"),
                    "runtime": {},
                    "groups": {group: value},
                }
            )
        )
        return {"harness": str(harness), "images": images}

    def _validate(self, case, scene, state):
        if scene.case != case.episode or scene.task != case.task:
            raise ValueError("source preparation changed the frozen task or episode")
        if set(r.name for r in scene.robots) != set(self.plan.robot_priors) or (
            set(s.name for s in scene.sensors) != set(self.plan.camera_roles)
        ):
            raise ValueError("source preparation changed the declared robot/camera inventory")
        if state.episode != scene.case:
            raise ValueError("source reset belongs to another episode")


def run_sources(root):
    from arise.rsi.report import ReportServer
    from arise.rsi.study import Study
    from arise.runtime.layout import atomic_json as atomic
    from arise.runtime.process import control_lock, process_identity

    config = json.loads((root / "campaign.json").read_text())
    adapter = SourceCases(root)
    with control_lock(root / "host-owner", persistent=True):
        if (root / "PAUSE").exists():
            return
        state = json.loads((root / "state.json").read_text())
        state.update(state="running", owner=process_identity(os.getpid()), updated=time.time())
        atomic(root / "state.json", state)
        report = ReportServer(root, config["port"])
        report.start()
        manifest = root / "config/study.yaml"
        if not manifest.exists():
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "version": "two-level-study-1",
                        "harness": str(root / "config/empty-harness.yaml"),
                        "case_harnesses": {
                            c.id: str(root / f"config/harness-{c.id}.yaml")
                            for c in adapter.plan.cases
                        },
                        "agent": str(root / "config/agent.yaml"),
                        "scene_policy": str(root / "config/research.yaml"),
                        "groups": [c.id for c in adapter.plan.cases],
                        "cameras": list(adapter.plan.camera_roles),
                        "phase": "warmup",
                        "method_updates": 0,
                        "scope": "development",
                        "starting_point": "source-evidence",
                        "scene_parallelism": adapter.plan.parallelism,
                        "scene_failure": "continue",
                        "independent_evaluation": False,
                        "independent_test": False,
                    }
                )
            )
            (root / "config/empty-harness.yaml").write_text("runtime: {}\ngroups: {}\n")
        try:
            result = Study(root, manifest, preparation=adapter).run(root.name)
            state.update(state="finished", result=result, updated=time.time())
            atomic(root / "state.json", state)
        finally:
            report.refresh()
            report.close()
