"""YAM source-case assembly; Study remains the sole scientific scheduler."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from arise.adapters.datasets import frame, read_episode
from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
from arise.domain.contracts import Claim, SceneSpec, read_contract, write_contract
from arise.domain.protocol import EpisodeState
from arise.reconstruction.evidence import sample_recording
from arise.reconstruction.state import (
    episode_instances,
    observed_robot_initial_state,
    station_signature,
)
from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
from arise.rsi.config import load_loop_config
from arise.rsi.evaluation import NativeEvaluator
from arise.rsi.methods import Case, DevelopConfig, MethodSuite, PipelineValidator
from arise.rsi.methods.native_geometry import ComponentCheck
from arise.rsi.study import Study, check_study, load_study
from arise.runtime.artifacts import referenced_files
from arise.runtime.capabilities import Registry
from arise.runtime.jobs import JobSpec, Runner
from arise.runtime.layout import source_files
from arise.runtime.process import PauseRequested
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def select_warmup_method(result, tasks):
    """A published successor still has to survive its five-task downstream reuse."""
    from arise.rsi.progress import compare_progress

    steps = {row["step"]: row for row in result.get("steps", [])}
    first = [steps.get(f"v0-{task}", {}) for task in tasks]
    parents = [row.get("method") for row in first]
    selected = result.get("method")
    parent = next((pin for pin in parents if pin), selected)
    evidence = {"proposed": selected, "parent": parent, "cases": []}
    if selected == parent:
        return selected, {**evidence, "reason": "No distinct released successor; retain parent"}
    if not parent or any(pin != parent for pin in parents):
        raise ValueError("warmup parent identity is missing or inconsistent")
    for task, previous in zip(tasks, first, strict=True):
        current = steps.get(f"v1-{task}", {})
        old = previous.get("result", {}).get("assessment", {})
        new = current.get("result", {}).get("assessment", {})
        if current.get("method") != selected or not all(
            row.get("metrics") and row.get("hard_constraints") for row in (old, new)
        ):
            evidence["cases"].append(
                {"task": task, "allowed": False, "improved": False, "reason": "Unmeasured pair"}
            )
            continue
        decision = compare_progress(old, new)
        old_checks = previous.get("independent", {}).get("validation", {}).get("reports", {})
        new_checks = current.get("independent", {}).get("validation", {}).get("reports", {})
        lost = [
            identity
            for identity, report in old_checks.items()
            if report.get("task_success") is True
            and new_checks.get(identity, {}).get("task_success") is not True
        ]
        gained = any(
            report.get("task_success") is True
            and old_checks.get(identity, {}).get("task_success") is False
            for identity, report in new_checks.items()
        )
        evidence["cases"].append(
            {
                "task": task,
                **decision,
                "lost_check_successes": lost,
                "allowed": decision["allowed"] and not lost,
                "improved": decision["improved"] or gained,
            }
        )
    retain = all(row["allowed"] for row in evidence["cases"]) and any(
        row["improved"] for row in evidence["cases"]
    )
    chosen = selected if retain else parent
    return chosen, {
        **evidence,
        "selected": chosen,
        "reason": "Successor retained after measured five-task reuse"
        if retain
        else "Retain parent after missing, regressed or neutral downstream evidence",
        "scope": "Development fitting plus three-check outcomes only; no final-test selection",
    }


class YamCampaign:
    def __init__(self, root: Path, repository: Path):
        self.root, self.repository = root.resolve(), repository.resolve()
        self.campaign = json.loads((self.root / "campaign.json").read_text())
        campaign_path = self.root / "campaign.json"
        settings = json.loads(campaign_path.read_text()) if campaign_path.is_file() else {}
        self.config_root = Path(settings.get("execution_config_root", self.root / "config"))
        self.resources_root = Path(
            settings.get("execution_resources_root", self.root / "resources")
        )
        self.paths = yaml.safe_load((repository / "configs/local.yaml").read_text())["paths"]
        self.splits = json.loads((root / "splits.json").read_text())
        self.tasks = tuple(self.splits)
        manifest = json.loads((root / "M0/source-manifest.json").read_text())
        self.source_modes = {
            (t["task"], e["episode_id"]): "wire"
            if e["command_sources"]["sent_wire_commands"]
            else "action"
            for t in manifest["tasks"]
            for e in t["episodes"]
        }
        self.cameras = ("top", "left", "right")
        self.agent = CodexConfig.model_validate(
            yaml.safe_load((self.config_root / "agent.yaml").read_text())
        )
        self.state = json.loads((root / "state.json").read_text())
        self.lock = threading.RLock()
        self.kinds = {
            "pick_the_moving_cube": ("pickup", "moving-pickup-2"),
            "press_rotating_clock": ("press", "rotating-press-2"),
            "put_bottles_into_the_bin": ("contain", "open-bucket-3"),
            "put_the_coin_into_the_bin": ("contain", "geometry-float32-2"),
            "stack_blocks_medium": ("stack", "released-stack-1"),
        }

    def atomic(self, path, value):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))
        temporary.replace(path)

    def save(self, **changes):
        with self.lock:
            self.state.update(changes)
            self.state["updated"] = time.time()
            self.atomic(self.root / "state.json", self.state)

    def event(self, kind, detail, entity=None):
        with Store(self.root / "ledger.sqlite") as store:
            identity = store.event(entity or self.root.name, kind, detail)
        with self.lock:
            with (self.root / "timeline.jsonl").open("a") as output:
                output.write(
                    json.dumps(
                        {"time": time.time(), "kind": kind, "entity": entity, "detail": detail},
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )
        return identity

    def done(self, key, value):
        with self.lock:
            self.state["completed"][key] = value
            self.save()
        self.event("campaign_checkpoint", {"step": key, "value": value})
        return value

    def task_status(self, task, phase, state):
        with self.lock:
            self.state["tasks"][task] = {"phase": phase, "state": state, "updated": time.time()}
            self.save()

    def stage_sources(self):
        if "stage_sources" in self.state["completed"]:
            return
        declared = json.loads((self.root / "M0/source-manifest.json").read_text())
        raw = Path(declared["dataset_root"])
        if digest(raw / "manifest.json") != declared["dataset_manifest_sha256"]:
            raise ValueError("Raw dataset manifest identity changed")
        if digest(raw / "SHA256SUMS") != declared["dataset_checksums_sha256"]:
            raise ValueError("Raw checksum inventory changed")
        count = 0
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            if not line.strip():
                continue
            expected, relative = line.split(maxsplit=1)
            source = (raw / relative.lstrip("*")).resolve()
            if not source.is_relative_to(raw) or not source.is_file() or digest(source) != expected:
                raise ValueError("Raw input checksum mismatch: " + relative)
            count += 1
        adapter = NpyMp4Adapter()
        for task in declared["tasks"]:
            for episode in task["episodes"]:
                target = self.root / "recordings" / task["task"] / episode["episode_id"]
                if not target.is_dir():
                    adapter.stage_views(Path(episode["raw_episode"]), target, self.cameras)
        self.done(
            "stage_sources",
            {
                "files_verified": count,
                "episodes": 50,
                "holdout_pixels_decoded": 0,
                "prior_results_inherited": 0,
            },
        )

    def source_images(self, task, identity, directory, temporal):
        if temporal and identity not in {
            self.splits[task]["development_reconstruction"],
            self.splits[task]["formal_reconstruction"],
        }:
            raise ValueError(
                "Only the selected reconstruction source admits temporal fitting images"
            )
        folder = directory / "source"
        receipt = folder / "inventory.json"
        if receipt.is_file():
            inventory = json.loads(receipt.read_text())
            return (tuple(Path(p) for p in inventory["images"]), inventory)
        folder.mkdir(parents=True, exist_ok=True)
        recording = self.root / "recordings" / task / identity
        if not recording.is_dir():
            self.stage_episode(task, identity)
        bundle = read_episode(recording, check_video=False)
        images, rows = ([], [])
        if temporal:
            packets = sample_recording(recording, folder / "packets", task, self.cameras, 8)
            arrays = {}
            for packet in packets:
                with np.load(packet, allow_pickle=False) as data:
                    for rgb, name, timestamp in zip(
                        data["images"], data["names"], data["time_s"], strict=True
                    ):
                        camera, index = str(name).split("/")[-2:]
                        arrays.setdefault(camera, []).append(
                            (int(index), float(timestamp), rgb.copy())
                        )
        for camera in self.cameras:
            rgb = frame(bundle, camera, 0)
            path = folder / f"{identity}-{camera}-frame0.png"
            Image.fromarray(rgb).save(path)
            images.append(path)
            rows.append(
                {
                    "episode": identity,
                    "camera": camera,
                    "frame": 0,
                    "role": "initial",
                    "path": str(path),
                    "source_sha256": digest(recording / f"{camera}-images-rgb.mp4"),
                }
            )
            if temporal:
                samples = sorted(arrays[camera], key=lambda row: row[0])
                h, w = rgb.shape[:2]
                sheet = Image.new("RGB", (2 * w, (len(samples) + 1) // 2 * (h + 24)), "white")
                draw = ImageDraw.Draw(sheet)
                for i, (index, stamp_s, pixels) in enumerate(samples):
                    x, y = (i % 2 * w, i // 2 * (h + 24))
                    sheet.paste(Image.fromarray(pixels), (x, y + 24))
                    draw.text(
                        (x + 4, y + 4), f"{camera} frame={index} t={stamp_s:.6f}s", fill="black"
                    )
                path = folder / f"{identity}-{camera}-temporal.jpg"
                sheet.save(path, quality=92)
                images.append(path)
                rows.append(
                    {
                        "episode": identity,
                        "camera": camera,
                        "role": "temporal fitting",
                        "frames": [r[0] for r in samples],
                        "path": str(path),
                    }
                )
        inventory = {
            "images": [str(p) for p in images],
            "rows": rows,
            "role": "full designated fitting demo" if temporal else "initial-only layout evidence",
        }
        self.atomic(receipt, inventory)
        return (tuple(images), inventory)

    def stage_episode(self, task, identity):
        """Prepare only the requested declared source; no batch resume or downloads."""
        manifest = json.loads((self.root / "M0/source-manifest.json").read_text())
        entry = next(
            e
            for t in manifest["tasks"]
            if t["task"] == task
            for e in t["episodes"]
            if e["episode_id"] == identity
        )
        raw = Path(manifest["dataset_root"])
        if digest(raw / "manifest.json") != manifest["dataset_manifest_sha256"] or (
            digest(raw / "SHA256SUMS") != manifest["dataset_checksums_sha256"]
        ):
            raise ValueError("raw source inventory changed before lazy preparation")
        source = Path(entry["raw_episode"]).resolve()
        if not source.is_relative_to(raw.resolve()):
            raise ValueError("requested source lies outside its declared dataset")
        prefix = source.relative_to(raw.resolve()).as_posix() + "/"
        checked = 0
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            if not line.strip():
                continue
            expected, relative = line.split(maxsplit=1)
            relative = relative.lstrip("*")
            if relative.startswith(prefix):
                if digest(raw / relative) != expected:
                    raise ValueError("raw source bytes changed: " + relative)
                checked += 1
        if not checked:
            raise ValueError("requested source has no declared checksums")
        destination = self.root / "recordings" / task / identity
        NpyMp4Adapter().stage_views(source, destination, self.cameras)
        self.event(
            "source_staged_on_demand",
            {
                "task": task,
                "episode": identity,
                "role": entry["role"],
                "files_verified": checked,
                "scope": "Local declared source only; "
                "no historical scene/layout or formal batch resumed",
            },
        )

    def bootstrap(self, task, phase):
        key = f"bootstrap-{phase}-{task}"
        if key in self.state["completed"]:
            return self.state["completed"][key]
        identity = self.splits[task][
            "development_reconstruction" if phase == "development" else "formal_reconstruction"
        ]
        name = f"bootstrap-{phase}-{task}"
        directory = self.root / "agents" / name
        directory.mkdir(parents=True, exist_ok=True)
        self.task_status(
            task,
            "开发源证据准备" if phase == "development" else "正式源证据准备",
            "真实 CLI 构建中",
        )
        images, inventory = self.source_images(task, identity, directory, True)
        staged = stage_review_images(images, directory)
        recording = self.root / "recordings" / task / identity
        kind, predicate = self.kinds[task]
        with Store(self.root / "ledger.sqlite") as store:
            prior = store.db.execute(
                "SELECT id FROM events WHERE entity=? AND kind='scene_identity' LIMIT 1", (name,)
            ).fetchone()
            if prior is None:
                store.event(
                    name,
                    "scene_identity",
                    {
                        "entity": name,
                        "task": task,
                        "episode": identity,
                        "phase": "source",
                        "round": None,
                        "implementation_epoch": self.state.get("implementation_epoch", 0),
                        "method": None,
                    },
                )
        task_parameters = (
            {
                "stable_s": 0.5,
                "press_travel_m": 0.002,
                "contact_force_min_n": 0.1,
                "target_radius_m": 0.025,
                "minimum_rotation_rad": 0.05,
            }
            if kind == "press"
            else {}
        )
        if task == "put_the_coin_into_the_bin":
            task_parameters["timeout_s"] = 30.0
        brief = {
            "task": task,
            "episode": identity,
            "recording": str(recording),
            "role": phase,
            "images": inventory,
            "robot_asset": str(self.root / "priors/robot/yam.usd"),
            "robot_descriptions": {
                arm: str(self.root / f"priors/robot/{arm}-embodiment.yaml")
                for arm in ("left", "right")
            },
            "required_kind": kind,
            "required_predicate": predicate,
            "required_task_parameters": task_parameters,
            "hardware_drive_prior": str(self.repository / "configs/robots/yam_replay.yaml"),
            "camera_assembly_prior": str(self.root / "priors/camera-assembly.yaml"),
            "contracts": str(self.repository / "arise/domain/contracts.py"),
            "python": sys.executable,
            "governance": str(self.repository / "AGENTS.md"),
            "operating_skill": str(self.repository / "skills/arise-rsi/SKILL.md"),
            "draft_guide": str(self.repository / "arise/rsi/prompts/source-draft.txt"),
            "seed_builder": (
                f"{sys.executable} -m arise.reconstruction.source_seed "
                f"--input {directory / 'input.json'} "
                f"--draft {directory / 'draft.yaml'} --output {directory}"
            ),
        }
        self.atomic(directory / "input.json", brief)
        clock = directory / "bootstrap-clock.json"
        if not clock.exists():
            self.atomic(clock, {"started": time.time(), "deadline": time.time() + 14400})
        deadline = json.loads(clock.read_text())["deadline"]
        task_rule = (
            read_contract(
                Path(self.state["completed"][f"bootstrap-development-{task}"]["scene"]), SceneSpec
            ).task.model_dump(mode="json")
            if phase == "formal"
            else None
        )
        prompt = (
            (self.repository / "arise/rsi/prompts/source-bootstrap.txt").read_text()
            + "\nInput JSON: "
            + str(directory / "input.json")
            + "\nFrozen formal task: "
            + json.dumps(task_rule)
        )
        session = CodexSession(
            self.root, self.agent.model_copy(update={"timeout_s": 14400, "max_turns": 12})
        )
        failure = ""
        for attempt in range(4):
            if (self.root / "PAUSE").exists():
                raise PauseRequested("User paused this campaign; retain the source checkpoint")
            if time.time() >= deadline:
                raise RuntimeError(
                    "Source bootstrap original deadline exhausted: " + task + ": " + failure
                )
            answer = session.run(
                name,
                directory,
                prompt + "\nPrevious host validation feedback: " + failure,
                (directory / "input.json", self.repository / "AGENTS.md"),
                images=staged,
                deadline_unix_s=deadline,
            )
            self.event(
                "source_bootstrap_turn",
                {k: answer.get(k) for k in ("session", "state", "usage", "elapsed_s", "error")},
                name,
            )
            try:
                scene = read_contract(directory / "candidate.yaml", SceneSpec)
                source_evidence = json.loads((directory / "source-evidence.json").read_text())
                if scene.case != identity or {s.name for s in scene.sensors} != set(self.cameras):
                    raise ValueError("Case/camera inventory differs from the permitted source")
                if scene.task.kind != kind or scene.task.predicate_version != predicate:
                    raise ValueError("The frozen task contract has the wrong semantics")
                if any(
                    getattr(scene.task, field) != value for field, value in task_parameters.items()
                ):
                    raise ValueError("Source preparation changed host-declared task thresholds")
                if task_rule and scene.task.model_dump(mode="json") != task_rule:
                    raise ValueError("Formal reconstruction changed the frozen task contract")
                if {r.name for r in scene.robots} != {"left", "right"}:
                    raise ValueError("Both measured robot channels are required")
                if scene.render is None or scene.render.neural_background is not None:
                    raise ValueError(
                        "Cold source scene requires explicit renderer and no inherited GS"
                    )
                required = episode_instances(scene)
                if not required <= source_evidence["objects"].keys():
                    raise ValueError(
                        "Source inventory must include all independently placed/dynamic bodies: "
                        + str(required)
                    )
                for instance in required:
                    views = source_evidence["objects"][instance]["observations"]
                    if not any(v.get("bbox_xyxy") for v in views.values()):
                        self.event(
                            "source_reset_unverified",
                            {
                                "instance": instance,
                                "reason": (
                                    "No visible initial support; preserve estimated prior and "
                                    "uncertainty; not a verified initialization"
                                ),
                            },
                            name,
                        )
                bundle = read_episode(recording, check_video=False)
                robots = []
                for robot in scene.robots:
                    measured = observed_robot_initial_state(robot, bundle)
                    robots.append(
                        robot.model_copy(
                            update={
                                "initial_joint_rad": tuple(
                                    measured.joints_rad[n] for n in robot.joints
                                ),
                                "initial_gripper": tuple(
                                    measured.gripper[n] for n in robot.gripper_channels
                                ),
                            }
                        )
                    )
                scene = SceneSpec.model_validate(
                    scene.model_copy(update={"robots": tuple(robots)}).model_dump()
                )
                from arise.rsi.input_admission import normalize_declarations

                scene, metadata_changes = normalize_declarations(scene)
                if metadata_changes:
                    self.atomic(
                        directory / "metadata-admission.json",
                        {
                            "version": "source-metadata-admission-1",
                            "changes": metadata_changes,
                            "scope": "declarations only; original candidate is retained; "
                            "no pose, action or task change",
                        },
                    )
                target = self.root / "cases" / phase / task
                target.mkdir(parents=True, exist_ok=True)
                source = target / "scene.yaml"
                immutable = directory / "validated-source-scene.yaml"
                write_contract(immutable, scene)
                spec = JobSpec(
                    capability="source-bootstrap",
                    version="campaign-source-only-1",
                    argv=(str(self.agent.executable.parent.parent / "bin/python"),),
                    timeout_s=60,
                )
                python = sys.executable
                code = "import shutil,sys;shutil.copyfile(sys.argv[1],sys.argv[2])"
                result = Runner(self.root).run(
                    spec.model_copy(
                        update={
                            "argv": (python, "-c", code, str(immutable), str(source)),
                            "inputs": (
                                immutable,
                                directory / "source-evidence.json",
                                *(recording / f"{c}-images-rgb.mp4" for c in self.cameras),
                            ),
                            "outputs": (source,),
                            "parameters": {
                                "phase": "initialization",
                                "case": identity,
                                "cameras": list(self.cameras),
                                "source_agent": name,
                                "scope": (
                                    "Archive of source-agent estimated initialization; no "
                                    "calibration/physics acceptance"
                                ),
                            },
                        }
                    )
                )
                if result["state"] != "completed":
                    raise RuntimeError("Archived source initialization failed: " + str(result))
                initial = target / "initial-state.yaml"
                state = EpisodeState(
                    version="episode-state-2",
                    episode=identity,
                    world_frame=scene.world_frame,
                    robots={r.name: observed_robot_initial_state(r, bundle) for r in scene.robots},
                    object_poses={i.name: i.pose for i in scene.instances if i.name in required},
                    provenance=Claim(
                        kind="estimated",
                        source=str(directory / "source-evidence.json"),
                        note=(
                            "Source-only frame-zero metric hypotheses; no old layout or future "
                            "grasp fit"
                        ),
                    ),
                    station_sha256=station_signature(scene),
                    reference_sha256=digest(directory / "source-evidence.json"),
                )
                write_contract(initial, state)
                payload = target / "method-input.yaml"
                fits = {
                    c: str(next(p for p in images if p.name.endswith(f"{c}-frame0.png")))
                    for c in self.cameras
                }
                payload.write_text(
                    yaml.safe_dump(
                        {
                            "scene": str(source),
                            "initial_state": str(initial),
                            "fit_images": fits,
                            "source_evidence": str(directory / "source-evidence.json"),
                            "scope": "Current source facts only; no other-layout future evidence",
                        }
                    )
                )
                info = {
                    "scene": str(source),
                    "initial_state": str(initial),
                    "payload": str(payload),
                    "source_agent": name,
                    "initialization_run": result["id"],
                    "images": fits,
                    "source_evidence": str(directory / "source-evidence.json"),
                    "episode": identity,
                    "scene_images": [str(p) for p in images],
                    "directory": str(target),
                }
                self.task_status(task, phase, "源证据已归档；等待研究调度")
                return self.done(key, info)
            except Exception as error:
                failure = type(error).__name__ + ": " + str(error)
                self.event(
                    "source_bootstrap_validation_failure",
                    {"attempt": attempt + 1, "reason": failure},
                    name,
                )
        raise RuntimeError("Source bootstrap requires repair: " + task + ": " + failure)

    def annotate_initials(self, task, phase, base, identities):
        key = f"initial-observations-{phase}-{task}"
        result = dict(self.state["completed"].get(key, {}))
        if set(identities) <= result.keys():
            return result
        identities = [identity for identity in identities if identity not in result]
        name = f"initial-only-{phase}-{task}"
        directory = self.root / "agents" / name
        directory.mkdir(parents=True, exist_ok=True)
        for offset in range(0, len(identities), 3):
            batch = identities[offset : offset + 3]
            batch_id = hashlib.sha256(json.dumps(batch).encode()).hexdigest()[:12]
            folder = directory / ("batch-" + batch_id)
            legacy = directory / f"batch-{offset // 3}"
            if (legacy / "input.json").is_file():
                inventory = json.loads((legacy / "input.json").read_text()).get("inventory", [])
                if {r["episode"] for r in inventory} == set(batch):
                    folder, batch_id = legacy, str(offset // 3)
            folder.mkdir(exist_ok=True)
            record = folder / "annotations.json"
            images, inventory = ([], [])
            for identity in batch:
                pics, item = self.source_images(task, identity, folder / identity, False)
                images.extend(pics)
                inventory.extend(item["rows"])
            staged = stage_review_images(tuple(images), folder)
            scene = read_contract(Path(base["scene"]), SceneSpec)
            objects = sorted(episode_instances(scene))
            self.atomic(
                folder / "input.json",
                {
                    "objects": objects,
                    "inventory": inventory,
                    "directory": str(folder),
                    "output": str(record),
                    "scope": "Own source initial images only; no prior-layout coordinates",
                },
            )
            prompt = (self.repository / "arise/rsi/prompts/initial-observation.txt").read_text()
            prompt += "\nInput spec: " + str(folder / "input.json")
            session = CodexSession(
                self.root, self.agent.model_copy(update={"timeout_s": 3600, "max_turns": 12})
            )
            clock = folder / "clock.json"
            if not clock.exists():
                self.atomic(clock, {"deadline": time.time() + 7200})
            deadline = json.loads(clock.read_text())["deadline"]
            failure = ""
            for attempt in range(4):
                if (self.root / "PAUSE").exists():
                    raise PauseRequested("User paused this campaign; retain initial observations")
                if record.is_file():
                    try:
                        value = json.loads(record.read_text())["episodes"]
                        if set(value) != set(batch):
                            raise ValueError("Wrong episode inventory")
                        for identity in batch:
                            if not set(objects) <= value[identity].keys():
                                raise ValueError("Missing independently placed object")
                            for obj in objects:
                                views = value[identity][obj]["observations"]
                                if not any(
                                    v.get("bbox_xyxy") and v.get("visibility") != "occluded"
                                    for v in views.values()
                                ):
                                    self.event(
                                        "initial_observation_unavailable",
                                        {
                                            "episode": identity,
                                            "object": obj,
                                            "reason": "No supported initial pixels; retain unknown",
                                        },
                                        name,
                                    )
                        result.update(value)
                        break
                    except Exception as error:
                        failure = str(error)
                if time.time() >= deadline or attempt == 3:
                    raise RuntimeError(
                        "Initial-only observation clock exhausted or invalid: " + failure
                    )
                receipt = session.run(
                    name + "-b" + batch_id,
                    folder,
                    prompt + "\nHost feedback: " + failure,
                    (
                        Path(base["scene"]),
                        folder / "input.json",
                        self.repository / "arise/rsi/prompts/initial-observation.txt",
                    ),
                    images=staged,
                    deadline_unix_s=deadline,
                )
                self.event(
                    "initial_only_observation_turn",
                    {k: receipt.get(k) for k in ("session", "state", "usage", "error")},
                    name,
                )
            else:
                raise RuntimeError("Initial-only annotations did not validate: " + failure)
        return self.done(key, result)

    def make_recipe(self, task, identity, observations, scene):
        from arise.domain.protocol import InitialObservation, LocalizationReference
        from arise.reconstruction.initialization import AssemblyPlan, RigidAssembly

        folder = self.root / "initial-observations" / task / identity
        recipe = folder / "recipe.yaml"
        if recipe.is_file():
            return recipe
        folder.mkdir(parents=True, exist_ok=True)
        masks, rows, assemblies = ({}, [], [])
        for obj in sorted(episode_instances(scene)):
            candidates = []
            for camera, value in observations[obj]["observations"].items():
                if (
                    camera not in self.cameras
                    or not value.get("bbox_xyxy")
                    or value.get("visibility") == "occluded"
                ):
                    continue
                polygon = value.get("polygon_xy", [])
                x0, y0, x1, y1 = map(float, value["bbox_xyxy"])
                if not 0 <= x0 < x1 <= 640 or not 0 <= y0 < y1 <= 480:
                    raise ValueError("Initial source annotation exceeds native image dimensions")
                image = Image.new("1", (640, 480), 0)
                if len(polygon) >= 3:
                    ImageDraw.Draw(image).polygon([tuple(map(float, p)) for p in polygon], fill=1)
                else:
                    dx, dy = ((x1 - x0) * 0.25, (y1 - y0) * 0.25)
                    ImageDraw.Draw(image).rectangle((x0 + dx, y0 + dy, x1 - dx, y1 - dy), fill=1)
                key = f"{obj}_{camera}"
                masks[key] = np.asarray(image, dtype=bool)
                if not masks[key].any():
                    continue
                rows.append(
                    InitialObservation(
                        sensor=camera,
                        instance=obj,
                        mask=key,
                        visibility="positive",
                        uncertainty_px=4,
                    )
                )
                candidates.append((camera == "top", int(masks[key].sum()), camera))
            if not candidates:
                raise ValueError("No supported initial anchor for " + identity + "/" + obj)
            anchor = max(candidates)[2]
            assemblies.append(
                RigidAssembly(
                    anchor=obj,
                    members=(obj,),
                    anchor_sensor=anchor,
                    xy_radius_m=0.1,
                    yaw_radius_rad=float(np.pi),
                )
            )
        packet = folder / "masks.npz"
        np.savez_compressed(packet, **masks)
        reference = LocalizationReference(
            version="localization-reference-2",
            episode=identity,
            masks=packet,
            masks_sha256=digest(packet),
            source_sha256={
                c: digest(self.root / "recordings" / task / identity / f"{c}-images-rgb.mp4")
                for c in self.cameras
            },
            observations=tuple(rows),
        )
        write_contract(folder / "reference.yaml", reference)
        write_contract(
            folder / "plan.yaml",
            AssemblyPlan(
                assemblies=tuple(assemblies),
                anchor_sensor="top",
                search_iterations=24,
                allow_partial_anchors=True,
            ),
        )
        recipe.write_text(
            yaml.safe_dump(
                {
                    "version": "source-initialization-1",
                    "reference": "reference.yaml",
                    "plan": "plan.yaml",
                }
            )
        )
        return recipe

    def background_resources(self, task, base):
        """Prepare an explicitly estimated cold static fitting inventory, never an old field."""
        from arise.adapters.robots.description import geometry_models
        from arise.domain.protocol import ImageFitPlan
        from arise.reconstruction.calibration import RecordedRig
        from arise.rendering.gaussian.reference import (
            UPSTREAM_COMMIT,
            FittingObservation,
            MetricPoints,
            export_reference,
        )

        folder = Path(base["directory"]) / "background"
        recipe = folder / "fit.yaml"
        result = {"recipe_flashworld": str(self.resources_root / "flashworld-environment.json")}
        if recipe.is_file():
            result["recipe_3dgut_fit"] = str(recipe)
            return result
        scene = read_contract(Path(base["scene"]), SceneSpec)
        evidence = json.loads(Path(base["source_evidence"]).read_text())
        support = evidence.get("static_polygons", {})
        recording = self.root / "recordings" / task / base["episode"]
        bundle = read_episode(recording, check_video=False)
        models = geometry_models(
            scene,
            self.root / "priors/robot/yam.usd",
            self.root / "priors/robot",
            Path(base["directory"]) / "background-model-cache",
        )
        rig = RecordedRig(scene, bundle, models)
        observations = []
        for camera in self.cameras:
            from arise.rsi.background import static_support_mask

            mask = static_support_mask(support.get(camera, []), 640, 480)
            if not mask.any():
                raise ValueError("No observed static pixel support for " + camera)
            pose = rig.camera(camera, 0)
            from scipy.spatial.transform import Rotation

            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
            matrix[:3, 3] = pose.position_m
            sensor = next(s for s in scene.sensors if s.name == camera)
            fx, fy, cx, cy = sensor.intrinsics
            k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
            observations.append(
                FittingObservation(
                    observation_id=f"{base['episode']}/{camera}/0",
                    hardware_id=camera,
                    rgb=np.asarray(Image.open(base["images"][camera]).convert("RGB")),
                    fitting_support=mask,
                    width=640,
                    height=480,
                    intrinsics=k,
                    world_to_camera=np.linalg.inv(matrix),
                    calibration_status="estimated",
                    calibration_provenance=(
                        "Current demo source-only nominal rig; subject to runtime calibration"
                    ),
                    source_sha256={camera: digest(recording / f"{camera}-images-rgb.mp4")},
                )
            )
        definitions = {a.name: a for a in scene.assets}
        xyz, rgb = ([], [])
        for instance in scene.instances:
            asset = definitions[instance.asset]
            if asset.dynamic or asset.shape != "box":
                continue
            from scipy.spatial.transform import Rotation

            grid = np.array(
                [
                    [x, y, asset.dimensions_m[2] / 2]
                    for x in np.linspace(-asset.dimensions_m[0] / 2, asset.dimensions_m[0] / 2, 20)
                    for y in np.linspace(-asset.dimensions_m[1] / 2, asset.dimensions_m[1] / 2, 20)
                ]
            )
            xyz.extend(
                Rotation.from_quat(instance.pose.quaternion_xyzw).apply(grid)
                + instance.pose.position_m
            )
            rgb.extend([np.asarray(asset.color_rgb) * 255] * len(grid))
        if not xyz:
            raise ValueError(
                "No source-estimated static support points; do not invent an old field"
            )
        folder.mkdir(exist_ok=True)
        ids = tuple(o.observation_id for o in observations)
        held = tuple(
            f"{base['episode']}/{stream.name}/{stream.samples - 1}"
            for stream in bundle.streams
            if stream.kind == "rgb" and stream.samples > 1
        )
        dataset = folder / "reference"
        export_reference(
            dataset,
            allowed_root=self.root,
            plan=ImageFitPlan(fitting=ids, held=held),
            declared_ids=ids + held,
            observations=tuple(observations),
            world_frame=scene.world_frame,
            gauge_provenance=(
                "Source-agent robot CAD scale and one-world pose hypotheses; not metrology"
            ),
            static_support_provenance=(
                "Human-authorized CLI estimates of observed static frame-zero pixels; no task "
                "or robot pixels intended; segmentation refinement available"
            ),
            points=MetricPoints(
                xyz_m=np.asarray(xyz),
                rgb_uint8=np.asarray(rgb, dtype=np.uint8),
                world_frame=scene.world_frame,
                provenance="Cold source-estimated static box surface samples",
                source_sha256={"scene": digest(Path(base["scene"]))},
            ),
            n_iterations=1500,
        )
        source = Path(str(Path(self.paths["data_project"]) / "references/3dgrut"))
        toolkit = Path(str(Path(self.paths["tool_root"]) / "3dgrut"))
        recipe.write_text(
            yaml.safe_dump(
                {
                    "version": "official-3dgut-fit-1",
                    "case": base["episode"],
                    "upstream_commit": UPSTREAM_COMMIT,
                    "source": str(source),
                    "toolkit": str(toolkit),
                    "environment_adapter": str(toolkit / "bootstrap.py"),
                    "environment_inputs": [str(toolkit / "overlay.lock")],
                    "reference_dataset": str(dataset),
                    "iterations": 1500,
                    "timeout_s": 1800,
                    "memory_gib": 24,
                    "gpu_memory_gib": 29,
                }
            )
        )
        result["recipe_3dgut_fit"] = str(recipe)
        return result

    def harness_for(self, phase, bases, annotations, *, task=None, fit_only=False):
        tag = phase if task is None else f"{phase}-{task}-{'fitting' if fit_only else 'evaluation'}"
        path = self.config_root / f"harness-{tag}.yaml"
        if path.is_file():
            return path
        batch, groups = ({"raw_root": str(self.root / "recordings"), "groups": {}}, {})
        selected_tasks = (task,) if task is not None else self.tasks
        for task in selected_tasks:
            base = bases[task]
            split = self.splits[task]
            fit = base["episode"]
            checks = split["development_checks"] if phase == "development" and not fit_only else []
            tests = split["final_tests"] if phase != "development" and not fit_only else []
            batch["groups"][task] = {"fit": [fit], "validation": checks, "test": tests}
            scene = read_contract(Path(base["scene"]), SceneSpec)
            recipes, unavailable = {}, {}
            for identity in checks + tests:
                try:
                    recipes[identity] = str(
                        self.make_recipe(task, identity, annotations[task][identity], scene)
                    )
                except ValueError as error:
                    unavailable[identity] = str(error)
            try:
                resources = self.background_resources(task, base)
            except Exception as error:
                resources = {
                    "recipe_flashworld": str(self.resources_root / "flashworld-environment.json")
                }
                self.event(
                    "optional_background_preparation_unavailable",
                    {
                        "task": task,
                        "reason": str(error),
                        "next": (
                            "Continue installed routes; use method development for reusable "
                            "admission defect"
                        ),
                    },
                )
            resources["input_geometry_method"] = base["payload"]
            resources["summary_source"] = base["source_evidence"]
            methods = [
                base["scene"],
                base["initial_state"],
                base["source_evidence"],
                *base["images"].values(),
                *map(str, referenced_files(scene)),
            ]
            from arise.domain.contracts import ExecutionProfiles, bind_replay_profile

            profiles = read_contract(
                self.repository / "configs/robots/yam_execution.yaml", ExecutionProfiles
            )
            mode = self.source_modes[(task, fit)]
            profiles = profiles.model_copy(
                update={
                    "profiles": tuple(
                        bind_replay_profile(
                            scene, p.model_copy(update={"replay_source": p.replay_source or mode})
                        )
                        if p.name == "replay"
                        else p
                        for p in profiles.profiles
                    )
                }
            )
            execution = self.config_root / f"execution-{phase}-{task}.yaml"
            write_contract(execution, profiles)
            groups[task] = {
                "scene": base["scene"],
                "batch": str(self.config_root / f"batch-{tag}.yaml"),
                "policy": str(self.repository / "configs/protocols/selection.yaml"),
                "scoring": str(self.repository / "configs/protocols/scoring.yaml"),
                "tools": str(self.repository / "configs/tools.yaml"),
                "robodojo": str(self.paths["robodojo"]),
                "robot_asset": str(self.root / "priors/robot/yam.usd"),
                "models": str(self.root / "priors/robot"),
                "resources": resources,
                "method_inputs": list(dict.fromkeys(methods)),
                "initial_states": {fit: base["initial_state"]},
                "initialization_recipes": recipes,
                "unavailable_initializations": unavailable,
                "recordings": {
                    n: str(self.root / "recordings" / task / n) for n in [fit] + checks + tests
                },
                "selection_mode": "fitting-only",
                "replay_source": mode,
                "gripper_source": "wire" if mode == "wire" else None,
                "execution_profiles": str(execution),
                "initial_joint_tolerance_rad": 0.01,
                "actuator_search": [
                    {
                        "robot": robot.name,
                        "actuator": actuator.name,
                        "stiffness": [actuator.stiffness / 4, actuator.stiffness * 4],
                        "damping": [actuator.damping / 4, actuator.damping * 4],
                        "basis": "Bounded plant-response prior; validate recorded telemetry "
                        "using native.response. Firm replay gains are a separate profile.",
                    }
                    for robot in scene.robots
                    for actuator in robot.actuators
                    if actuator.stiffness > 0 and actuator.damping > 0
                ],
                "contact_subjects": [
                    i.name
                    for i in scene.instances
                    if next(a.dynamic for a in scene.assets if a.name == i.asset)
                ],
                "visual_metrics": True,
                "initialization_run": base["initialization_run"],
                "preparation_agents": [base["source_agent"]],
                "source_owner": base["source_agent"],
                "background_admission": {
                    "backend": "isolated-official",
                    "additional_backends": ["native", "isolated-gsplat"],
                    "background_classes": ["background"],
                    "superseded_static_instances": [],
                },
            }
        (self.config_root / f"batch-{tag}.yaml").write_text(yaml.safe_dump(batch))
        path.write_text(yaml.safe_dump({"runtime": {}, "groups": groups}))
        return path

    def development_config(self, harness, bases):
        path = self.config_root / "development.yaml"
        if path.is_file():
            return path
        cases, resources, fitting = ([], [], [])
        folder = self.config_root / "method-comparison-inputs"
        folder.mkdir(exist_ok=True)
        for task in self.tasks:
            base = bases[task]
            config = load_loop_config(harness, task)
            for role in ("regression", "validation"):
                if role == "regression":
                    current = base
                    bound = config.model_dump(mode="json", exclude={"group"})
                else:
                    eligible = [
                        n
                        for n in self.splits[task]["development_checks"]
                        if n in config.initialization_recipes
                    ]
                    if not eligible:
                        self.event(
                            "method_check_source_unavailable",
                            {
                                "task": task,
                                "reason": (
                                    "No observable independent initial state; retain missingness"
                                ),
                            },
                        )
                        continue
                    identity = eligible[0]
                    checkdir = folder / task / identity
                    checkdir.mkdir(parents=True, exist_ok=True)
                    recipe = Path(config.initialization_recipes[identity])
                    settings = yaml.safe_load(recipe.read_text())
                    initialized = NativeEvaluator(config, Runner(self.root)).initialize(
                        read_contract(Path(base["scene"]), SceneSpec).model_copy(
                            update={"case": identity}
                        ),
                        config.recordings[identity],
                        checkdir,
                        recipe.parent / settings["reference"],
                        recipe.parent / settings["plan"],
                    )
                    if not initialized["valid"]:
                        raise RuntimeError(
                            "Source-only independent reset failed: " + str(initialized)
                        )
                    source = Path(initialized["candidate_scene"])
                    initial = Path(initialized["initial_state"])
                    images, _ = self.source_images(
                        task, identity, self.root / "agents" / f"method-check-{task}", False
                    )
                    pics = {
                        c: str(next(p for p in images if p.name.endswith(f"{c}-frame0.png")))
                        for c in self.cameras
                    }
                    payload = checkdir / "method-input.yaml"
                    payload.write_text(
                        yaml.safe_dump(
                            {
                                "scene": str(source),
                                "initial_state": str(initial),
                                "fit_images": pics,
                                "scope": (
                                    "Independent initial evidence only; future/source outcome "
                                    "withheld from method"
                                ),
                            }
                        )
                    )
                    current = {
                        "scene": str(source),
                        "initial_state": str(initial),
                        "payload": str(payload),
                        "images": pics,
                        "episode": identity,
                    }
                    bound = {
                        **config.model_dump(mode="json", exclude={"group"}),
                        "scene": str(source),
                        "initial_states": {identity: str(initial)},
                        "initialization_recipes": {},
                        "recordings": {identity: str(config.recordings[identity])},
                        "resources": {"input_geometry_method": str(payload)},
                        "method_inputs": [str(source), str(initial), *pics.values()],
                        "initialization_run": initialized["run"],
                        "preparation_agents": [],
                    }
                check_name = f"{task}-{role}"
                batch_path = folder / f"{check_name}-batch.yaml"
                batch_path.write_text(
                    yaml.safe_dump(
                        {
                            "raw_root": str(self.root / "recordings"),
                            "groups": {
                                task: {"fit": [current["episode"]], "validation": [], "test": []}
                            },
                        }
                    )
                )
                bound["batch"] = str(batch_path)
                check_harness = folder / f"{check_name}-harness.yaml"
                check_harness.write_text(yaml.safe_dump({"runtime": {}, "groups": {task: bound}}))
                reference = folder / f"{check_name}-reference.yaml"
                check = ComponentCheck(
                    harness=check_harness,
                    group=task,
                    workbench=self.root,
                    images={c: Path(p) for c, p in current["images"].items()},
                    physics=True,
                )
                reference.write_text(yaml.safe_dump(check.model_dump(mode="json")))
                inputs = [
                    Path(current["scene"]),
                    Path(current["initial_state"]),
                    *referenced_files(read_contract(Path(current["scene"]), SceneSpec)),
                    *map(Path, current["images"].values()),
                ]
                cases.append(
                    Case(
                        name=check_name,
                        split=role,
                        source_identity=current["episode"],
                        evidence=Path(current["payload"]),
                        reference=reference,
                        source_files=tuple(dict.fromkeys(inputs)),
                    )
                )
                resources += [
                    reference,
                    check_harness,
                    batch_path,
                    config.tools,
                    config.policy,
                    config.scoring,
                    *inputs,
                    *Registry.load(config.tools).inputs,
                ]
                if role == "regression":
                    fitting += [Path(current["payload"]), *inputs]
        python = Path(sys.executable)
        validator = PipelineValidator(
            version="campaign-native-source-phases-and-full-replay-3",
            argv=(
                str(python),
                "-m",
                "arise.rsi.methods.native_geometry",
                "{method_report}",
                "{reference}",
                "{evidence}",
                "{output}",
            ),
            code_inputs=(python, *source_files(self.repository / "arise")),
            resource_inputs=tuple(dict.fromkeys(resources)),
            timeout_s=3600,
            memory_gib=12,
            gpu=False,
            gpu_memory_gib=1,
        )
        suite = MethodSuite(
            benchmark="native-pipeline-v1",
            objective="reconstruction",
            target_stage="research-progress",
            comparison_scope="component",
            minimum_gain=5e-05,
            case_parallelism=3,
            timeout_s=180,
            memory_gib=4,
            guardrails={
                "temporal.ssim_worst": {"direction": "higher", "tolerance": 0.005},
                "visual.ssim_worst": {
                    "direction": "higher",
                    "tolerance": 0.005,
                    "when_parent_known": True,
                },
                "task_success": {"direction": "higher", "tolerance": 0, "when_parent_known": True},
                "physics.joint_rmse_max_rad": {
                    "direction": "lower",
                    "tolerance": 0.001,
                    "when_parent_known": True,
                },
                "penetration_max_m": {
                    "direction": "lower",
                    "tolerance": 0.0005,
                    "when_parent_known": True,
                },
            },
            cases=tuple(cases),
            pipeline_validator=validator,
        )
        if self.campaign.get("flow") == "streamed-scene-1":
            selected = {self.tasks[0], self.tasks[-1]}
            suite = suite.model_copy(
                update={
                    "cases": tuple(c for c in suite.cases if c.name.rsplit("-", 1)[0] in selected),
                    "case_parallelism": 2,
                }
            )
            suite_path = self.config_root / "method-suite.yaml"
            write_contract(suite_path, suite)
            pin = json.loads((self.root / "method-m0.json").read_text())
            develop = DevelopConfig(
                suite=suite_path,
                baseline_release=pin,
                prompt=self.repository / "arise/rsi/prompts/method-development.txt",
                fitting_inputs=tuple(dict.fromkeys(fitting)),
                review_images=tuple(
                    Path(p) for t in self.tasks for p in bases[t]["images"].values()
                ),
                max_attempts=4,
                wall_seconds=43200,
                rejected_route_behavior="change-hypothesis",
            )
            write_contract(path, develop)
            return path
        # Admit only executable M0 contracts; whole-agent fitness is measured later.
        from arise.rsi.methods import MethodDevelopment, load_package
        from arise.rsi.methods.scene import SceneCheck

        admission_path = self.config_root / "m0-callability-suite.yaml"
        write_contract(admission_path, suite)
        dev = MethodDevelopment(self.root, admission_path)
        identity = dev.propose(
            load_package(self.repository / "configs/methods/source-m0/package.yaml")
        )
        pin = dev.admit_baseline(identity)
        with Store(self.root / "ledger.sqlite") as store:
            definition = json.loads(
                store.db.execute(
                    "SELECT definition FROM candidates WHERE id=?", (pin["version"],)
                ).fetchone()[0]
            )
        self.atomic(
            self.root / "method-m0.json", {**pin, "archive_sha256": definition["archive_sha"]}
        )
        # Two predeclared task families keep a matched whole-agent comparison affordable.
        # All five tasks still run in both warmup rounds and in the frozen formal batch.
        eligible_tasks = [
            t
            for t in self.tasks
            if {c.split for c in cases if c.name.rsplit("-", 1)[0] == t}
            == {"regression", "validation"}
        ]
        if not eligible_tasks:
            raise RuntimeError(
                "No independent initial evidence is available for a method comparison"
            )
        selected = {eligible_tasks[0], eligible_tasks[-1]}
        agent_cases = []
        agent_resources = []
        for case in cases:
            task = case.name.rsplit("-", 1)[0]
            if task not in selected:
                continue
            component = read_contract(case.reference, ComponentCheck)
            case_config = load_loop_config(component.harness, task)
            if case.split == "regression":
                selected_harness = harness
                pictures = tuple(Path(p) for p in bases[task]["scene_images"])
                prefix = self.root.name + "-warmup"
            else:
                selected_harness = component.harness
                pictures, _ = self.source_images(
                    task,
                    case.source_identity,
                    self.root / "agents" / f"comparison-input-{task}",
                    True,
                )
                prefix = self.root.name + "-comparison"
            reference = folder / (case.name + "-scene-reference.yaml")
            check = SceneCheck(
                harness=selected_harness,
                group=task,
                workbench=self.root,
                agent=self.config_root / "agent.yaml",
                policy=self.config_root / "research.yaml",
                experiment_prefix=prefix,
                baseline=pin,
                baseline_archive_sha=definition["archive_sha"],
                target_stage="research-progress",
                images=pictures,
                baseline_from_study=case.split == "regression",
            )
            write_contract(reference, check)
            agent_cases.append(case.model_copy(update={"reference": reference}))
            agent_resources += [
                reference,
                selected_harness,
                *pictures,
                *(Path(p) for p in case_config.initialization_recipes.values()),
            ]
        from arise.rsi.methods.scene import host_bootstrap

        scene_validator = validator.model_copy(
            update={
                "version": "whole-scene-owner-comparison-1",
                "argv": (
                    sys.executable,
                    "-c",
                    host_bootstrap(self.repository),
                    "--preparation",
                    "{method_report}",
                    "--reference",
                    "{reference}",
                    "--evidence",
                    "{evidence}",
                    "--output",
                    "{output}",
                ),
                "resource_inputs": tuple(dict.fromkeys((*resources, *agent_resources))),
                "timeout_s": 43200,
                "memory_gib": 28,
            }
        )
        suite = suite.model_copy(
            update={
                "cases": tuple(agent_cases),
                "comparison_scope": "stage",
                "pipeline_validator": scene_validator,
                "case_parallelism": 2,
                "guardrails": {
                    **suite.guardrails,
                    "physics.penetration_max_m": suite.guardrails["penetration_max_m"],
                },
            }
        )
        suite_path = self.config_root / "method-suite.yaml"
        write_contract(suite_path, suite)
        develop = DevelopConfig(
            suite=suite_path,
            baseline_release=pin,
            prompt=self.repository / "arise/rsi/prompts/method-development.txt",
            fitting_inputs=tuple(dict.fromkeys(fitting)),
            review_images=tuple(
                Path(p) for task in self.tasks for p in bases[task]["images"].values()
            ),
            max_attempts=8,
            # The parent/candidate envelope must contain multiple equal 12h scene leases.
            wall_seconds=259200,
            rejected_route_behavior="change-hypothesis",
        )
        write_contract(path, develop)
        return path

    def run_study(self, phase, harness, bases, development=None, frozen=None):
        key = "study-" + phase
        if key in self.state["completed"]:
            return self.state["completed"][key]
        path = self.config_root / f"study-{phase}.yaml"
        name = self.root.name + ("-warmup" if phase == "development" else "-formal")
        if not path.is_file():
            config = {
                "version": "two-level-study-1",
                "harness": str(harness),
                "agent": str(self.config_root / "agent.yaml"),
                "scene_policy": str(self.config_root / "research.yaml"),
                "groups": list(self.tasks),
                "cameras": list(self.cameras),
                "phase": "warmup" if phase == "development" else "frozen-batch",
                "method_updates": 1 if phase == "development" else 0,
                "method_update_mode": "scheduled",
                "schedule": "batch",
                "scene_parallelism": 3,
                "scope": "development",
                "starting_point": "source-evidence",
                "scene_failure": "continue",
                "method_rejection": "continue-parent",
                "independent_evaluation": True,
                "independent_test": phase != "development",
                "scene_images": {task: bases[task]["scene_images"] for task in self.tasks},
                "episode_selection_groups": list(self.tasks) if phase == "development" else [],
                "prior_exposure": (
                    "All current engineering is archived M0. Four known exposed development-"
                    "check episodes stay in development. Fresh cases are reconstructed from "
                    "their own original permitted three-view demo; no old scenes/assets/layout "
                    "answers. Observable replay study; independent metric geometry and real "
                    "policy SR remain unknown."
                ),
            }
            if development:
                config["development"] = str(development)
            if frozen:
                config.update(
                    frozen_method=frozen["method"],
                    warmup_episodes=frozen["warmup_episodes"],
                    warmup_fingerprints=frozen["warmup_fingerprints"],
                )
            path.write_text(yaml.safe_dump(config))
        self.save(implementation_epoch=load_study(path).implementation_epoch)
        readiness = check_study(load_study(path), self.root)
        self.atomic(self.root / f"readiness-{phase}.json", readiness)
        if not readiness["ready"]:
            raise RuntimeError(
                "Study admission failed: "
                + json.dumps(
                    [r for r in readiness["checks"] if r["required"] and (not r["passed"])]
                )
            )
        self.save(
            phase="两轮五任务预热与方法比较"
            if phase == "development"
            else "冻结方法正式重建与留出重放",
            active_study=name,
            message="Study 已实际接管；研究、review、工具和方法版本由 harness 自行调度。",
        )
        for task in self.tasks:
            self.task_status(
                task, "两轮预热" if phase == "development" else "冻结正式阶段", "Study 已接管"
            )
        self.event(
            "campaign_study_started",
            {"name": name, "phase": phase, "config": str(path), "ready": True},
        )
        result = Study(self.root, path).run(name, recover_attempts=3)
        for attempt in range(3):
            if not result.get("retryable_steps") and (
                not (result.get("state") == "interrupted" and Study._transient(result))
            ):
                break
            self.event(
                "campaign_study_recovery",
                {"attempt": attempt + 1, "same_study": name, "reason": result},
            )
            if (self.root / "PAUSE").exists():
                raise PauseRequested("User paused this campaign")
            time.sleep(min(30 * 2**attempt, 120))
            result = Study(self.root, path).run(name, recover_attempts=3)
        self.atomic(self.root / f"result-{phase}.json", result)
        if result.get("pending_steps") or result.get("state") in {
            "needs_input",
            "interrupted",
            "host_failed",
        }:
            raise RuntimeError(
                "Study retained an unresolved infrastructure checkpoint: "
                + json.dumps(result)[:8000]
            )
        return self.done(key, result)

    def freeze_method(self, result):
        path = self.root / "frozen-method.json"
        if path.is_file():
            return json.loads(path.read_text())
        pin, selection = select_warmup_method(result, self.tasks)
        if not pin:
            raise RuntimeError(
                "Cannot freeze an unadmitted method; retain baseline/comparison evidence"
            )
        from arise.rsi.access import episode_fingerprint

        with Store(self.root / "ledger.sqlite") as store:
            row = store.db.execute(
                "SELECT definition FROM candidates WHERE id=?", (pin["version"],)
            ).fetchone()
            definition = json.loads(row[0])
            capabilities = {}
            used = {
                json.loads(r[0]).get("version")
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE kind='method_used' "
                    "AND json_extract(detail,'$.state')='completed'"
                )
            }
            for r in store.db.execute(
                "SELECT detail FROM events WHERE kind='capability_admitted' ORDER BY id"
            ):
                value = json.loads(r[0])
                if value["method"]["version"] in used:
                    capabilities[value["capability"]] = value["method"]
        identities = [
            n
            for task in self.tasks
            for n in [
                self.splits[task]["development_reconstruction"],
                *self.splits[task]["development_checks"],
            ]
        ]
        fingerprints = [
            episode_fingerprint(
                read_episode(self.root / "recordings" / task / identity, check_video=False)
            )
            for task in self.tasks
            for identity in [
                self.splits[task]["development_reconstruction"],
                *self.splits[task]["development_checks"],
            ]
        ]
        value = {
            "method": pin,
            "capabilities": capabilities,
            "archive_sha256": definition["archive_sha"],
            "experience_snapshot": definition.get("experience_snapshot"),
            "frozen_at": time.time(),
            "warmup_episodes": identities,
            "warmup_fingerprints": fingerprints,
            "method_updates_after_freeze": 0,
            "warmup_selection": selection,
            "scope": (
                "Best admitted parent retained after matched comparison; no rejected-method "
                "gain claimed"
            ),
        }
        self.atomic(path, value)
        self.save(method=pin)
        self.event("campaign_method_frozen", value)
        return value

    def prepare_case(self, task):
        """One case enters native work as soon as its own source seed is ready."""
        phase = self.stream_phase
        base = self.bootstrap(task, phase)
        path = self.harness_for(phase, {task: base}, {}, task=task, fit_only=True)
        return {"harness": str(path), "images": base["scene_images"]}

    def prepare_evaluation(self, task):
        """Independent initial-only observation never delays the first fitting replay."""
        phase = self.stream_phase
        base = self.bootstrap(task, phase)
        identities = self.splits[task][
            "development_checks" if phase == "development" else "final_tests"
        ]
        annotations = self.annotate_initials(task, phase, base, identities)
        return self.harness_for(phase, {task: base}, {task: annotations}, task=task)

    def prepare_development(self):
        bases = {t: self.bootstrap(t, "development") for t in self.tasks}
        annotations = {}
        for task in self.tasks:
            self.prepare_evaluation(task)
            annotations[task] = self.state["completed"][f"initial-observations-development-{task}"]
        harness = self.harness_for("development", bases, annotations)
        return self.development_config(harness, bases)

    def prepare_repair_development(self, task, capability, problem):
        """Admit one task-family repair without waiting for the five-scene barrier."""
        import copy
        import shutil

        if self.stream_phase != "development" or capability != "scene.procedure":
            raise ValueError("only warmup scene.procedure development is admitted")
        adapter = copy.copy(self)
        adapter.tasks = (task,)
        adapter.splits = copy.deepcopy(self.splits)
        # One independent development check is enough for a local repair comparison.
        # The campaign's three checks and all formal sources remain unchanged.
        adapter.splits[task]["development_checks"] = self.splits[task]["development_checks"][:1]
        adapter.config_root = self.config_root / "repairs" / task
        adapter.config_root.mkdir(parents=True, exist_ok=True)
        for name in ("agent.yaml", "research.yaml"):
            if not (adapter.config_root / name).exists():
                shutil.copyfile(self.config_root / name, adapter.config_root / name)
        self.event(
            "capability_development_requested",
            {
                "task": task,
                "capability": capability,
                "problem": problem,
                "scope": "One development family; original source split and costs retained",
            },
        )
        return adapter.prepare_development()

    def run_streamed(self, phase, frozen=None, *, canary=False):
        """Existing Study schedules both source preparation and long scene ownership."""
        from arise.rsi.methods import load_package
        from arise.rsi.methods.foundation import admit_foundation

        key = "study-canary" if canary else "study-" + phase
        if canary and self.campaign.get("implementation_epoch"):
            key += "-e" + str(self.campaign["implementation_epoch"])
        if key in self.state["completed"]:
            return self.state["completed"][key]
        self.stream_phase = phase
        baseline = admit_foundation(
            self.root, load_package(self.repository / "configs/methods/source-m0/package.yaml")
        )
        self.atomic(self.root / "method-m0.json", baseline.model_dump())
        manifest = self.config_root / f"streamed-{phase}.yaml"
        if not manifest.exists():
            manifest.write_text(yaml.safe_dump({"runtime": {}, "groups": {}}))
        path = self.config_root / f"study-{'canary' if canary else phase}.yaml"
        if not path.exists():
            config = {
                "version": "two-level-study-1",
                "harness": str(manifest),
                "case_harnesses": {
                    t: str(self.config_root / f"harness-{phase}-{t}-fitting.yaml")
                    for t in self.tasks
                },
                "agent": str(self.config_root / "agent.yaml"),
                "scene_policy": str(self.config_root / "research.yaml"),
                "groups": list(self.tasks),
                "cameras": list(self.cameras),
                "phase": "warmup" if phase == "development" else "frozen-batch",
                "method_updates": 1 if phase == "development" and not canary else 0,
                "method_update_mode": "scheduled",
                "schedule": "batch",
                "scene_parallelism": 3,
                "scope": "development" if phase == "development" else "formal",
                "starting_point": "source-evidence",
                "scene_failure": "continue",
                "method_rejection": "continue-parent",
                "independent_evaluation": not canary,
                "independent_test": phase != "development",
                "episode_selection_groups": list(self.tasks) if phase == "development" else [],
                "prior_exposure": "Raw source only; engineering procedures are manual M0. "
                "No inherited assets, world coordinates or layout answers. Scene-local source "
                "admission and independent evaluation remain distinct.",
            }
            if phase == "development":
                config.update(
                    baseline_method=baseline.model_dump(),
                    development=str(self.config_root / "development.yaml"),
                )
            else:
                config.update(
                    frozen_method=frozen["method"],
                    frozen_capabilities=frozen.get("capabilities", {}),
                    warmup_episodes=frozen["warmup_episodes"],
                    warmup_fingerprints=frozen["warmup_fingerprints"],
                )
            if canary:
                config["development"] = None
            path.write_text(yaml.safe_dump(config))
        name = self.root.name + (
            "-canary" if canary else "-warmup" if phase == "development" else "-formal"
        )
        self.save(
            phase="单场景闭环试运行"
            if canary
            else "逐场景冷启动与两轮预热"
            if phase == "development"
            else "冻结方法正式重建",
            active_study=name,
        )
        self.event(
            "campaign_study_started",
            {
                "name": name,
                "phase": phase,
                "config": str(path),
                "source_admission": "per-case, before scene CLI",
            },
        )
        result = Study(self.root, path, preparation=self).run(name, recover_attempts=3)
        self.atomic(self.root / f"result-{phase}.json", result)
        if result.get("pending_steps") or result.get("state") in {
            "needs_input",
            "interrupted",
            "host_failed",
        }:
            raise RuntimeError(
                "Study checkpoint needs bounded recovery: " + json.dumps(result)[:4000]
            )
        return self.done(key, result)
