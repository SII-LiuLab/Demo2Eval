"""Resumable scene work with bounded, evidence-driven method revisions."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from arise.domain.contracts import Contract, SceneSpec, read_contract
from arise.rsi.access import audit_episode_access, episode_fingerprint
from arise.rsi.config import ResearchPolicy, load_loop_config
from arise.rsi.methods import DevelopConfig, DevelopmentLoop, MethodPin, load_develop_config
from arise.rsi.records import RecursionLedger, candidate_fingerprint
from arise.rsi.scheduling import ordered_map
from arise.rsi.workflow import WorkflowPolicy
from arise.runtime.capabilities import Registry
from arise.runtime.config import resolve_document, write_snapshot
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store


class StudyConfig(Contract):
    version: Literal["two-level-study-1"] = "two-level-study-1"
    harness: Path
    case_harnesses: dict[str, Path] = Field(default_factory=dict)
    baseline_method: MethodPin | None = None
    agent: Path
    scene_policy: Path
    development: Path | None = None
    groups: tuple[str, ...] = Field(min_length=1)
    cameras: tuple[str, ...] = Field(min_length=1)
    scene_images: dict[str, Annotated[tuple[Path, ...], Field(max_length=10)]] = Field(
        default_factory=dict
    )
    warmup_dialogues: dict[str, str] = Field(default_factory=dict)
    method_updates: int = Field(default=0, ge=0, le=4)
    phase: Literal["warmup", "frozen-batch"] = "warmup"
    frozen_method: MethodPin | None = None
    frozen_capabilities: dict[str, MethodPin] = Field(default_factory=dict)
    warmup_episodes: tuple[str, ...] = ()
    warmup_fingerprints: tuple[str, ...] = ()
    scope: Literal["development", "formal"] = "development"
    starting_point: Literal["source-evidence", "existing-reconstruction"]
    prior_exposure: str = Field(min_length=8)
    development_groups: tuple[str, ...] | None = None
    episode_selection_groups: tuple[str, ...] | None = None
    independent_evaluation: bool = False
    independent_test: bool = True
    scene_parallelism: int = Field(default=1, ge=1, le=3)
    implementation_epoch: int = Field(default=0, ge=0)
    epoch_reason: str | None = Field(default=None, min_length=8)
    continue_from_epoch: int | None = Field(default=None, ge=0)
    scene_continuations: dict[str, Path] = Field(default_factory=dict)
    search_continuations: dict[str, str] = Field(default_factory=dict)
    method_rejection: Literal["continue-parent", "stop"] = "continue-parent"
    scene_failure: Literal["continue", "stop"] = "continue"
    method_update_mode: Literal["on-demand", "scheduled"] = "on-demand"
    schedule: Literal["batch", "incremental"] = "batch"
    microbatch_size: int = Field(default=1, ge=1)
    wall_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def distinct_identity(self):
        if self.warmup_dialogues and (
            self.phase != "warmup"
            or self.starting_point != "existing-reconstruction"
            or not set(self.warmup_dialogues) <= set(self.groups)
        ):
            raise ValueError("prior dialogues require a declared existing warmup reconstruction")
        if self.phase == "frozen-batch":
            if self.method_updates or self.development is not None or self.frozen_method is None:
                raise ValueError("frozen batch requires an exact method pin and no development")
            if (
                not self.warmup_episodes
                or not self.warmup_fingerprints
                or self.starting_point != "source-evidence"
            ):
                raise ValueError("frozen batch must exclude warmup sources and start from evidence")
        elif self.frozen_method is not None or (self.method_updates and self.development is None):
            raise ValueError(
                "warmup revisions require a development contract; "
                "frozen pins belong to frozen-batch"
            )
        if self.implementation_epoch and not self.epoch_reason:
            raise ValueError("a new implementation epoch requires an explicit reason")
        if self.continue_from_epoch is not None and (
            self.continue_from_epoch >= self.implementation_epoch or self.phase != "warmup"
        ):
            raise ValueError("continuation must name an earlier warmup epoch")
        if self.scene_continuations and self.continue_from_epoch is None:
            raise ValueError("scene continuation inputs require an explicit parent epoch")
        valid_steps = {f"v{v}-{g}" for v in range(self.method_updates + 1) for g in self.groups}
        if not set(self.scene_continuations) <= valid_steps:
            raise ValueError("continuation inputs must name declared scene steps")
        if self.search_continuations and (
            self.phase != "warmup"
            or self.scope != "development"
            or self.continue_from_epoch is None
            or not set(self.search_continuations) <= valid_steps
        ):
            raise ValueError("explicit search continuation requires declared warmup parent steps")
        if len(set(self.groups)) != len(self.groups) or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("study case and camera identities must be distinct")
        if not set(self.scene_images) <= set(self.groups):
            raise ValueError("scene image bindings must name selected study groups")
        if any(len(set(paths)) != len(paths) for paths in self.scene_images.values()):
            raise ValueError("scene image bindings must be distinct within each group")
        if self.scope == "formal" and self.starting_point != "source-evidence":
            raise ValueError("formal reconstruction comparisons cannot start from solved scenes")
        for selected in (self.development_groups, self.episode_selection_groups):
            if selected is not None and (
                len(set(selected)) != len(selected) or not set(selected) <= set(self.groups)
            ):
                raise ValueError("study role groups must be distinct selected cases")
        return self


def load_study(path: Path) -> StudyConfig:
    data, _ = resolve_document(path)
    for key in ("harness", "agent", "scene_policy", "development"):
        if data.get(key) is not None:
            data[key] = (path.resolve().parent / data[key]).resolve()
    data["scene_images"] = {
        group: [(path.resolve().parent / image).resolve() for image in images]
        for group, images in data.get("scene_images", {}).items()
    }
    data["scene_continuations"] = {
        step: (path.resolve().parent / value).resolve()
        for step, value in data.get("scene_continuations", {}).items()
    }
    data["case_harnesses"] = {
        group: (path.resolve().parent / value).resolve()
        for group, value in data.get("case_harnesses", {}).items()
    }
    return StudyConfig.model_validate(data)


def check_study(config: StudyConfig, workbench: Path | None = None) -> dict:
    """Read-only admission; never launch agents against missing experimental evidence."""
    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter

    checks = []

    def check(case, name, passed, reason):
        advisory = config.scope == "development" and name in {
            "initial_state",
            "workflow",
            "multi_time_reference",
            "visual_metrics",
            "region_roles",
            "object_catalog",
            "fitting_object_catalog",
        }
        advisory = advisory or (
            config.scope == "development"
            and config.phase == "warmup"
            and config.scene_failure == "continue"
            and (name.startswith("method_") or name == "development_prompt")
        )
        checks.append(
            {
                "case": case,
                "check": name,
                "passed": bool(passed),
                "required": not advisory,
                "reason": reason,
            }
        )

    for group, images in config.scene_images.items():
        for image in images:
            check(group, "scene_review_image", image.is_file(), str(image))
    for path in (config.agent, config.scene_policy):
        check("study", "configuration", path.is_file(), str(path))
    if config.scope == "formal" and config.scene_policy.is_file():
        policy = read_contract(config.scene_policy, ResearchPolicy)
        check(
            "study",
            "image_review_scope",
            policy.review_images and set(policy.review_cameras) == set(config.cameras),
            "the agent must receive fitting RGB from exactly the declared cameras",
        )
    check(
        "study",
        "method_development",
        (
            not config.method_updates
            or config.development is not None
            and config.development.is_file()
        )
        if config.phase == "warmup"
        else config.frozen_method is not None,
        "an independently reviewed method suite must be admitted",
    )
    if config.development and config.development.is_file():
        try:
            development = load_develop_config(config.development)
            check("study", "method_suite", development.suite.is_file(), str(development.suite))
            if config.scope == "formal" and development.suite.is_file():
                suite, _ = resolve_document(development.suite)
                check(
                    "study",
                    "method_objective",
                    suite.get("objective") == "reconstruction",
                    "formal method comparison must measure reconstruction, not a diagnostic",
                )
            check(
                "study", "development_prompt", development.prompt.is_file(), str(development.prompt)
            )
            parent_ready = development.baseline_release is not None or (
                development.baseline is not None and development.baseline.is_file()
            )
            check(
                "study", "method_parent", parent_ready, "explicit baseline package or release pin"
            )
        except (ValueError, OSError) as error:
            check("study", "method_configuration", False, str(error))
    for group in config.groups:
        try:
            case = load_loop_config(config.case_harnesses.get(group, config.harness), group)
            scene = read_contract(case.scene, SceneSpec)
            check(
                group,
                "scene_views",
                set(s.name for s in scene.sensors) == set(config.cameras),
                "scene cameras must match the declared permitted identities",
            )
            try:
                audit_episode_access(case.batch, group, case.development_access)
                check(group, "independence", True, "source access registry accepted")
            except ValueError as error:
                check(group, "independence", False, str(error))
            batch, _ = resolve_document(case.batch)
            split = batch["groups"][group]
            if config.scope == "formal":
                check(
                    group,
                    "holdouts",
                    bool(split.get("test"))
                    and (
                        bool(split.get("validation"))
                        or (
                            case.selection_mode == "fitting-only"
                            and config.episode_selection_groups is not None
                            and group not in config.episode_selection_groups
                        )
                    ),
                    "independent final episode; selection sources are declared before search",
                )
                check(
                    group,
                    "cold_background",
                    not (scene.render and scene.render.neural_background),
                    "a solved Gaussian field cannot initialize a source-only comparison",
                )
                proof = False
                if (
                    workbench
                    and case.initialization_run
                    and (workbench / "ledger.sqlite").is_file()
                ):
                    with sqlite3.connect(
                        f"file:{(workbench / 'ledger.sqlite').resolve()}?mode=ro", uri=True
                    ) as connection:
                        row = connection.execute(
                            "SELECT state,definition,result FROM runs WHERE id=?",
                            (case.initialization_run,),
                        ).fetchone()
                    if row and row[0] == "completed":
                        definition, result = json.loads(row[1]), json.loads(row[2])
                        archive = workbench / "runs" / case.initialization_run / "source.zip"
                        proof = (
                            definition["parameters"].get("phase") == "initialization"
                            and result["outputs"].get(str(case.scene)) == digest(case.scene)
                            and not result.get("cache_hit")
                            and archive.is_file()
                            and digest(archive) == result.get("source_archive_sha256")
                        )
                        from arise.adapters.datasets import read_episode

                        source = case.recordings.get(scene.case)
                        if source is None:
                            source = NpyMp4Adapter().select_episode(
                                Path(batch["raw_root"]), scene.case
                            )
                        evidence = read_episode(
                            source,
                            bindings=case.recording_bindings.get(scene.case),
                            check_video=False,
                        )
                        rgb = {
                            str(s.resource.resolve()): digest(s.resource)
                            for s in evidence.streams
                            if s.kind == "rgb"
                        }
                        actual = result.get("inputs", {})
                        proof = proof and all(actual.get(p) == sha for p, sha in rgb.items())
                        proof = proof and not any(
                            Path(p).suffix == ".mp4" and p not in rgb for p in actual
                        )
                        parameters = definition["parameters"]
                        proof = (
                            proof
                            and parameters.get("case") == scene.case
                            and set(parameters.get("cameras", [])) == set(config.cameras)
                        )
                check(
                    group,
                    "initialization_trace",
                    proof,
                    "source-only starting scene needs an archived, measured initialization run",
                )
            for role in ("fit", "validation", "test"):
                for identity in split.get(role, []):
                    check(
                        group,
                        "new_source",
                        identity not in config.warmup_episodes,
                        f"{identity}: warmup episodes cannot reenter the frozen batch",
                    )
                    episode = case.recordings.get(identity)
                    if episode is None:
                        episode = NpyMp4Adapter().select_episode(Path(batch["raw_root"]), identity)
                    metadata = episode / "metadata.json"
                    if config.phase == "frozen-batch":
                        from arise.adapters.datasets import read_episode

                        admitted = read_episode(
                            episode,
                            bindings=case.recording_bindings.get(identity),
                            check_video=False,
                        )
                        check(
                            group,
                            "new_source_content",
                            episode_fingerprint(admitted) not in config.warmup_fingerprints,
                            "renaming an exposed episode does not create a new source",
                        )
                    if metadata.is_file():
                        cameras = json.loads(metadata.read_text())["cameras"]
                        check(
                            group,
                            "source_views",
                            {c["name"] for c in cameras} == set(config.cameras),
                            f"{identity}: source cameras must match the declared projection",
                        )
                    else:
                        from arise.adapters.datasets import read_episode

                        source = read_episode(
                            episode, bindings=case.recording_bindings.get(identity)
                        )
                        check(
                            group,
                            "source_views",
                            {s.name for s in source.sensors} == set(config.cameras),
                            identity,
                        )
                    state = case.initial_states.get(identity)
                    recipe = case.initialization_recipes.get(identity)
                    check(
                        group,
                        "initial_state",
                        (state is not None and state.is_file())
                        or (recipe is not None and recipe.is_file()),
                        f"{identity}: explicit initialization, independent of other layouts",
                    )
            check(
                group,
                "workflow",
                case.workflow is not None and case.workflow.is_file(),
                "explicit staged reconstruction workflow",
            )
            if case.workflow and case.workflow.is_file():
                workflow = read_contract(case.workflow, WorkflowPolicy)
                ref = (
                    (case.workflow.parent / workflow.camera_reference).resolve()
                    if workflow.camera_reference
                    else None
                )
                check(
                    group,
                    "multi_time_reference",
                    ref is not None and ref.is_file(),
                    "multi-time fitting/check correspondences for every declared camera",
                )
                if config.scope == "formal":
                    check(
                        group,
                        "benchmark_workflow",
                        workflow.scope == "benchmark",
                        "stage development must connect to independent selection/final testing",
                    )
            check(
                group,
                "visual_metrics",
                case.visual_metrics and "visual-metrics" in Registry.load(case.tools).capabilities,
                "registered local LPIPS and shared regional/temporal scorer",
            )
            check(
                group,
                "region_roles",
                set(case.region_roles) == set(case.regions)
                and set(case.region_roles.values()) == {"foreground", "background"},
                "explicit foreground/background roles prevent background-only quality claims",
            )
            if case.masks and case.masks.is_file():
                import numpy as np

                with np.load(case.masks, allow_pickle=False) as packet:
                    prompts = set(map(str, packet["prompts"]))
                check(
                    group,
                    "region_binding",
                    set(case.regions) <= prompts,
                    "every regional scorer key must name an admitted source-mask prompt",
                )
            for name, path in case.catalogs.items():
                check(group, "object_catalog", path.is_file(), name)
            catalog = case.catalogs.get(scene.case)
            check(
                group,
                "fitting_object_catalog",
                catalog is not None and catalog.is_file(),
                "source-verified task-object identities are required before localization",
            )
        except (ValueError, KeyError, OSError) as error:
            check(group, "case_configuration", False, str(error))
    common_ready = all(c["passed"] for c in checks if c["case"] == "study" and c["required"])
    ready_groups = [
        group
        for group in config.groups
        if common_ready and all(c["passed"] for c in checks if c["case"] == group and c["required"])
    ]
    return {
        "ready": all(c["passed"] for c in checks if c["required"]),
        "evidence_complete": all(c["passed"] for c in checks),
        "ready_groups": ready_groups,
        "deferred_groups": [g for g in config.groups if g not in ready_groups],
        "scope": config.scope,
        "cameras": list(config.cameras),
        "checks": checks,
        "prior_exposure": config.prior_exposure,
        "claim": "readiness only; not reconstruction, physical or policy acceptance",
    }


class Study:
    """Continue source-bound scenes and reuse archives after optional method revisions."""

    def __init__(self, workbench: Path, config_path: Path, *, preparation=None):
        self.root = workbench.resolve()
        self.path = config_path.resolve()
        self.config = load_study(self.path)
        self.deadline_unix_s = None
        self.preparation = preparation

    def case_harness(self, group):
        return self.config.case_harnesses.get(group, self.config.harness)

    def run(self, name: str, *, recover_attempts: int = 0) -> dict:
        if not 0 <= recover_attempts <= 3:
            raise ValueError("recovery attempts must be between zero and three")
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in name):
            raise ValueError("study names use lowercase letters, digits, hyphens and underscores")
        directory = self.root / "experiments" / name
        directory.mkdir(parents=True, exist_ok=True)
        seen = set()
        for attempt in range(recover_attempts + 1):
            with control_lock(directory, persistent=True):
                self._admit_epoch(name)
                result = self._run(name, directory)
            if result.get("state") != "interrupted" and not result.get("retryable_steps"):
                return result
            detail = json.dumps(result, sort_keys=True).lower()
            transient = bool(result.get("retryable_steps")) or self._transient(result)
            if not transient or detail in seen or attempt == recover_attempts:
                return {
                    **result,
                    "recovery": {
                        "retryable": transient,
                        "attempts": attempt,
                        "next": "inspect the preserved checkpoint; "
                        "development required for protocol/code errors",
                    },
                }
            seen.add(detail)
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    name,
                    "study_transport_retry",
                    {
                        "attempt": attempt + 1,
                        "same_experiment": True,
                        "scope": "resume original sessions, checkpoints and clocks",
                        "result": result,
                    },
                )
        return result

    def _namespace(self, name):
        epoch = self.config.implementation_epoch
        return f"{name}-e{epoch}" if epoch else name

    def _continuation_records(self, name):
        """Reference committed parent results without inventing another trial or lease."""
        epoch = self.config.continue_from_epoch
        if epoch is None:
            return {}, {}
        namespace = f"{name}-e{epoch}" if epoch else name
        committed, interrupted = {}, {}
        with Store(self.root / "ledger.sqlite") as store:
            for row in store.db.execute(
                "SELECT id,kind,detail FROM events WHERE entity=? AND kind IN "
                "('study_step','study_interrupted') ORDER BY id",
                (name,),
            ):
                value = json.loads(row["detail"])
                if value.get("implementation_epoch", 0) != epoch:
                    continue
                step = value["step"]
                origin = {"epoch": epoch, "event": row["id"], "entity": f"{namespace}-{step}"}
                if row["kind"] == "study_step":
                    committed[step] = {
                        **value,
                        "implementation_epoch": self.config.implementation_epoch,
                        "inherited_from": origin,
                        "evidence_entity": value.get("evidence_entity", origin["entity"]),
                    }
                    interrupted.pop(step, None)
                elif step not in committed:
                    interrupted[step] = origin
        return committed, interrupted

    def _admit_epoch(self, name):
        with Store(self.root / "ledger.sqlite") as store:
            previous = store.db.execute(
                "SELECT detail FROM events WHERE entity=? "
                "AND kind='study_epoch_started' ORDER BY id DESC LIMIT 1",
                (name,),
            ).fetchone()
            epoch = self.config.implementation_epoch
            last_epoch = json.loads(previous[0])["epoch"] if previous else 0
            if epoch < last_epoch:
                raise ValueError("cannot resume an earlier implementation epoch with current code")
            if previous is None or epoch > last_epoch:
                earliest = store.db.execute(
                    "SELECT MIN(created) FROM events WHERE entity=?", (name,)
                ).fetchone()[0]
                root_started = (
                    json.loads(previous[0])["root_started_unix_s"]
                    if previous
                    else earliest or time.time()
                )
                store.event(
                    name,
                    "study_epoch_started",
                    {
                        "epoch": epoch,
                        "reason": self.config.epoch_reason,
                        "root_started_unix_s": root_started,
                        "namespace": self._namespace(name),
                        "scope": "explicit implementation boundary; prior sessions, clocks, "
                        "measurements and cumulative Runner usage remain unchanged",
                    },
                )

    def initial_method(self) -> MethodPin | None:
        from arise.rsi.methods import InheritedMethod, MethodDevelopment, load_package
        from arise.runtime.jobs import Runner

        if self.config.phase == "frozen-batch":
            InheritedMethod(self.root, self.config.frozen_method, Runner(self.root))
            return self.config.frozen_method
        if self.config.baseline_method is not None:
            InheritedMethod(self.root, self.config.baseline_method, Runner(self.root))
            return self.config.baseline_method
        if self.config.development is None:
            return None
        config = load_develop_config(self.config.development)
        if config.baseline_release:
            InheritedMethod(self.root, config.baseline_release, Runner(self.root))
            return config.baseline_release
        developer = MethodDevelopment(self.root, config.suite)
        developer.runner.deadline_unix_s = getattr(self, "deadline_unix_s", None)
        developer.runner.deadline_unix_s = self.deadline_unix_s
        candidate = developer.propose(load_package(config.baseline))
        return MethodPin.model_validate(developer.admit_baseline(candidate))

    def _run(self, name, directory):
        from arise.rsi.agent import CodexConfig, CodexSession
        from arise.rsi.controller import run_scene

        config = self.config
        namespace = self._namespace(name)
        if config.implementation_epoch:
            directory = directory / "epochs" / f"e{config.implementation_epoch}"
            directory.mkdir(parents=True, exist_ok=True)
        from arise.rsi.experiments import implementation_version
        from arise.runtime.layout import guidance_files, project_root

        starting_scenes, source_versions = {}, {}
        config_paths = [
            self.path,
            config.harness,
            config.agent,
            config.scene_policy,
            *config.scene_continuations.values(),
        ]
        if config.development and not config.case_harnesses:
            config_paths.append(config.development)
        input_versions = {}
        for path in config_paths:
            input_versions[str(path)] = digest(path) if path.is_file() else None
            if path.is_file():
                _, inputs = resolve_document(path)
                input_versions.update({str(p): digest(p) for p in inputs})
        image_versions = {
            group: {str(path): digest(path) if path.is_file() else None for path in images}
            for group, images in config.scene_images.items()
        }
        for images in config.scene_images.values():
            for path in images:
                metadata = path.with_suffix(".json")
                input_versions[str(metadata)] = digest(metadata) if metadata.is_file() else None
        for group in config.groups:
            if config.case_harnesses:
                # Each scene freezes its inputs on admission, as they become available.
                starting_scenes[group] = {"admission": "per-scene resolved snapshot"}
                continue
            try:
                case = load_loop_config(config.harness, group)
                starting_scenes[group] = candidate_fingerprint(case.scene)
                inputs = [case.scene, *getattr(case, "method_inputs", ())]
                inputs += list(getattr(case, "resources", {}).values())
                inputs += list(getattr(case, "initial_states", {}).values())
                inputs += [
                    getattr(case, key)
                    for key in ("batch", "policy", "scoring", "tools", "workflow", "view_protocol")
                    if getattr(case, key, None)
                ]
                input_versions.update(
                    {str(path): digest(path) if path.is_file() else None for path in inputs}
                )
                from arise.adapters.datasets import read_episode

                source_versions[group] = {
                    episode: episode_fingerprint(
                        read_episode(
                            recording,
                            bindings=getattr(case, "recording_bindings", {}).get(episode),
                            check_video=False,
                        )
                    )
                    for episode, recording in getattr(case, "recordings", {}).items()
                }
            except (ValueError, KeyError, OSError) as error:
                starting_scenes[group] = {"unavailable": str(error)}
        snapshot = {
            "configuration": config.model_dump(mode="json"),
            "implementation": implementation_version(),
            "guidance": {
                str(p.relative_to(project_root())): digest(p)
                for p in guidance_files(project_root())
            },
            "starting_scenes": starting_scenes,
            "inputs_sha256": input_versions,
            "source_fingerprints": source_versions,
            "scene_images_sha256": image_versions,
        }
        try:
            write_snapshot(directory / "resolved.yaml", snapshot)
        except ValueError as error:
            raise ValueError(
                "study source, guidance or implementation changed; declare a new "
                "implementation_epoch and epoch_reason before reusing this study name"
            ) from error
        readiness = (
            {
                "ready": True,
                "ready_groups": list(config.groups),
                "checks": [],
                "claim": "Source admission deferred to each scene before its CLI; "
                "no native acceptance",
            }
            if self.preparation is not None
            else check_study(config, self.root)
        )
        with Store(self.root / "ledger.sqlite") as store:
            store.event(name, "study_preflight", readiness)
            records = [
                value
                for r in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? AND kind='study_step' ORDER BY id",
                    (name,),
                )
                if (value := json.loads(r[0])).get("implementation_epoch", 0)
                == config.implementation_epoch
            ]
        with Store(self.root / "ledger.sqlite") as store:
            epoch = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='study_epoch_started' "
                "ORDER BY id DESC LIMIT 1",
                (name,),
            ).fetchone()
        deadline = (
            json.loads(epoch[0])["root_started_unix_s"] + config.wall_seconds
            if config.wall_seconds is not None and epoch
            else None
        )
        self.deadline_unix_s = deadline
        if deadline is not None and time.time() >= deadline:
            return {"state": "budget_exhausted", "complete": False, "steps": records}
        # Latest updates replace only their own step, never create alias trials.
        records = list({r["step"]: r for r in records}.values())
        inherited, continuations = self._continuation_records(name)
        records = list({**inherited, **{r["step"]: r for r in records}}.values())
        groups = tuple(readiness.get("ready_groups", config.groups if readiness["ready"] else ()))
        if not groups or config.scene_failure == "stop" and not readiness["ready"]:
            result = {"state": "needs_input", "complete": False, "readiness": readiness}
            (directory / "result.json").write_text(json.dumps(result, indent=2))
            return result
        initial = self._initial_binding(name, records)
        try:
            if initial is None:
                pin = self.initial_method()
            else:
                pin = MethodPin.model_validate(initial["method"]) if initial["method"] else None
        except (ValueError, OSError, RuntimeError) as error:
            if (
                config.phase == "frozen-batch"
                or config.scope == "formal"
                or config.scene_failure == "stop"
            ):
                return {
                    "state": "needs_input",
                    "complete": False,
                    "phase": "initial_method_admission",
                    "reason": str(error),
                }
            pin = None
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    name,
                    "method_unavailable",
                    {
                        "reason": str(error),
                        "scope": "continue base scene work; no method adoption claimed",
                    },
                )
        if initial is None:
            with Store(self.root / "ledger.sqlite") as store:
                store.event(
                    name,
                    "study_method_initialized",
                    {
                        "implementation_epoch": config.implementation_epoch,
                        "method": pin.model_dump() if pin else None,
                    },
                )
        ready_groups = set(groups)
        all_groups = config.groups
        windows = (
            [
                all_groups[i : i + config.microbatch_size]
                for i in range(0, len(all_groups), config.microbatch_size)
            ]
            if config.schedule == "incremental"
            else [all_groups] * (config.method_updates + 1)
        )
        method_attempts = 0
        for version, groups in enumerate(windows):
            groups = tuple(group for group in groups if group in ready_groups)

            def scene_step(group, version=version, records=tuple(records), pin=pin):
                step = f"v{version}-{group}"
                saved = next((r for r in records if r["step"] == step), None)
                if saved is not None:
                    return saved
                if deadline is not None and time.time() >= deadline:
                    return {
                        "step": step,
                        "kind": "scene",
                        "method": None,
                        "result": {"state": "budget_exhausted", "complete": False},
                    }
                if step in config.search_continuations:
                    with Store(self.root / "ledger.sqlite") as store:
                        row = store.db.execute(
                            "SELECT detail FROM events WHERE entity=? "
                            "AND kind='research_definition' ORDER BY id DESC LIMIT 1",
                            (config.search_continuations[step],),
                        ).fetchone()
                    if row is None:
                        raise ValueError("search parent has no frozen method definition")
                    parent_pin = json.loads(row[0])["research_policy"].get("method")
                    pin = MethodPin.model_validate(parent_pin) if parent_pin else None
                pin = self._scene_pin(name, step, pin)
                try:
                    images = config.scene_images.get(group, ())
                    if self.preparation is not None:
                        prepared = self.preparation.prepare_case(group)
                        images = tuple(Path(p) for p in prepared["images"])
                        scoped = config.model_copy(
                            update={
                                "harness": self.case_harness(group),
                                "groups": (group,),
                                "case_harnesses": {},
                                "scene_images": {group: images},
                                "development_groups": None,
                                "episode_selection_groups": None,
                                "method_updates": 0,
                                "development": None,
                            }
                        )
                        admission = check_study(scoped, self.root)
                        if not admission["ready"]:
                            raise ValueError(
                                "case source admission failed: " + json.dumps(admission)
                            )
                    result = run_scene(
                        workbench=self.root,
                        harness=config.scene_continuations.get(step, self.case_harness(group)),
                        group=group,
                        experiment=f"{namespace}-{step}",
                        agent_config=config.agent,
                        policy_path=config.scene_policy,
                        images=images,
                        method=pin,
                        **(
                            {"capability_pins": config.frozen_capabilities}
                            if config.phase == "frozen-batch"
                            else {}
                        ),
                        identity={
                            "study": name,
                            "phase": config.phase,
                            "round": version + 1,
                            "implementation_epoch": config.implementation_epoch,
                        },
                        **(
                            {
                                "development_factory": lambda capability, problem: (
                                    self.preparation.prepare_repair_development(
                                        group, capability, problem
                                    )
                                )
                            }
                            if self.preparation is not None
                            and config.phase == "warmup"
                            and hasattr(self.preparation, "prepare_repair_development")
                            else {}
                        ),
                        **(
                            {
                                "dialogue_from": next(
                                    (
                                        r.get("evidence_entity", f"{namespace}-{r['step']}")
                                        for r in records
                                        if r["step"] == f"v{version - 1}-{group}"
                                    ),
                                    config.warmup_dialogues.get(group),
                                )
                            }
                            if config.phase == "warmup"
                            and (
                                group in config.warmup_dialogues
                                or version > 0
                                and config.case_harnesses
                            )
                            else {}
                        ),
                        **(
                            {"resume_search_from": config.search_continuations[step]}
                            if step in config.search_continuations
                            else {"finalize_from": continuations[step]["entity"]}
                            if step in continuations
                            else {}
                        ),
                        learn_experience=config.phase != "frozen-batch",
                        final_test=(
                            config.phase == "frozen-batch"
                            or config.schedule == "batch"
                            and version == config.method_updates
                        )
                        and not config.independent_evaluation
                        and config.independent_test,
                        **({"deadline_unix_s": deadline} if deadline is not None else {}),
                    )
                except (ValueError, RuntimeError, OSError) as error:
                    result = {"state": "interrupted", "complete": False, "reason": str(error)}
                saved = {
                    "step": step,
                    "kind": "scene",
                    "method": pin.model_dump() if pin else None,
                    "result": result,
                }
                if step in continuations:
                    saved.update(
                        continued_from=continuations[step],
                        evidence_entity=continuations[step]["entity"],
                    )
                if result["state"] not in {
                    "yielded",
                    "agent_failed",
                    "interrupted",
                    "needs_input",
                    "protocol_failed",
                    "host_failed",
                }:
                    self._record(name, saved)
                else:
                    self._record_interruption(name, step, result)
                return saved

            batch = ordered_map(scene_step, groups, config.scene_parallelism)
            # All fitting sessions finish before independent evaluation begins.
            for group, saved in zip(groups, batch, strict=True):
                step = saved["step"]
                if saved["result"]["state"] in {
                    "yielded",
                    "agent_failed",
                    "interrupted",
                    "needs_input",
                    "protocol_failed",
                    "host_failed",
                }:
                    if config.scene_failure == "continue" and saved["result"]["state"] != "yielded":
                        records = list({**{r["step"]: r for r in records}, step: saved}.values())
                        continue
                    return {
                        "state": "yielded"
                        if saved["result"]["state"] == "yielded"
                        else "interrupted",
                        "complete": False,
                        "step": step,
                        "result": saved["result"],
                    }
                if config.independent_evaluation and not saved.get("inherited_from"):
                    saved = self._independent(name, directory, version, group, saved)
                records = list({**{r["step"]: r for r in records}, step: saved}.values())
                scene_pin = (
                    MethodPin.model_validate(saved["method"]) if saved.get("method") else None
                )
                if scene_pin is not None:
                    with Store(self.root / "ledger.sqlite") as store:
                        uses = [
                            json.loads(r[0])
                            for r in store.db.execute(
                                "SELECT detail FROM events WHERE entity=? "
                                "AND kind IN ('method_used','method_guidance_used')",
                                (saved.get("evidence_entity", f"{namespace}-{step}"),),
                            )
                        ]
                    evaluated = saved["result"].get("complete") or saved["result"]["state"] in {
                        "evaluated_incomplete",
                        "milestone_reached",
                        "final_test_failed",
                    }
                    if evaluated and not any(
                        u.get("version") == scene_pin.version and u.get("state") == "completed"
                        for u in uses
                    ):
                        if config.scene_failure == "continue":
                            saved["result"] = {
                                **saved["result"],
                                "state": "method_not_used",
                                "complete": False,
                                "reason": "publication/context loading do not prove execution",
                            }
                            self._record(name, saved)
                            continue
                        return {
                            "state": "method_not_used",
                            "complete": False,
                            "step": step,
                            "reason": "publication/context loading do not prove execution",
                        }
            final_version = version
            unresolved = [
                r
                for r in records
                if r.get("kind") == "scene"
                if r["result"]["state"]
                in {"agent_failed", "interrupted", "needs_input", "protocol_failed", "host_failed"}
            ]
            if unresolved:
                if config.schedule == "incremental":
                    # Retain the pending case but run independent later windows first.
                    continue
                return {
                    "state": "interrupted",
                    "complete": False,
                    "steps": records,
                    "pending_steps": [r["step"] for r in unresolved],
                    "retryable_steps": [
                        r["step"] for r in unresolved if self._transient(r["result"])
                    ],
                    "result": unresolved[0]["result"],
                    "scope": "Healthy scenes retained; infrastructure is not method fitness",
                }
            if version == len(windows) - 1:
                continue
            # Replay committed transitions before checking already-consumed opportunities.
            step = f"method-{version + 1}"
            saved = next((r for r in records if r["step"] == step), None)
            pending = saved
            interrupted = {"interrupted", "agent_failed", "needs_input", "yielded", "host_failed"}
            if saved is not None:
                method_attempts += 1
                if saved["result"]["state"] == "published":
                    pin = MethodPin.model_validate(saved["result"]["method"])
                    continue
                if saved["result"]["state"] not in interrupted:
                    if config.method_rejection == "stop":
                        return {
                            "state": "method_not_published",
                            "complete": False,
                            "step": step,
                            "result": saved["result"],
                        }
                    continue
                saved = None  # Resume the original development step and its existing budget.
            elif method_attempts >= config.method_updates:
                continue
            from arise.rsi.opportunities import collect_opportunities

            opportunities = collect_opportunities(
                self.root / "ledger.sqlite",
                tuple(
                    f"{namespace}-{row['step']}"
                    for row in records
                    if row.get("kind") == "scene"
                    and any(
                        row["step"].endswith("-" + g)
                        for g in (config.development_groups or all_groups)
                    )
                ),
            )
            consumed = {
                (identity, row.get("opportunity_revisions", {}).get(identity))
                for row in records
                if row.get("kind") == "method" and row["result"].get("state") not in interrupted
                for identity in row.get("opportunities", ())
            }
            opportunities = [
                row
                for row in opportunities
                if not any(
                    (identity, None) in consumed
                    for identity in (row["id"], *row.get("legacy_ids", ()))
                )
                and (row["id"], row.get("revision")) not in consumed
            ]
            if (
                config.method_update_mode == "on-demand"
                and pending is None
                and not opportunities
                and not any(
                    row["result"].get("state") in {"stalled", "needs_attention"}
                    or row["result"].get("handoff")
                    for row in batch
                )
            ):
                if config.schedule == "incremental":
                    continue
                break
            if deadline is not None and time.time() >= deadline:
                break
            if pending is None:
                method_attempts += 1
            if saved is None:
                pending_record = {
                    "step": step,
                    "kind": "method",
                    "opportunities": pending["opportunities"]
                    if pending is not None
                    else [row["id"] for row in opportunities],
                    "opportunity_revisions": pending.get("opportunity_revisions", {})
                    if pending is not None
                    else {row["id"]: row["revision"] for row in opportunities if "revision" in row},
                    "parent": pending.get("parent")
                    if pending is not None
                    else pin.model_dump()
                    if pin
                    else None,
                    "result": {"state": "interrupted", "reason": "development attempt started"},
                }
                self._record(name, pending_record)
                try:
                    if self.preparation is not None:
                        self.preparation.prepare_development()
                    development = load_develop_config(config.development)
                    feedback = {
                        group: {
                            "trials": [
                                {
                                    k: row[k]
                                    for k in (
                                        "scene",
                                        "initial_state",
                                        "stage",
                                        "intent",
                                        "metrics",
                                        "decision",
                                        "reason",
                                        "research_progress",
                                    )
                                    if k in row
                                }
                                for row in RecursionLedger(
                                    self.root / "ledger.sqlite", f"{namespace}-v{version}-{group}"
                                ).rows()[-3:]
                            ],
                            "owned_tools": str(
                                self.root / "agents" / f"{namespace}-v{version}-{group}" / "tools"
                            ),
                            "source_reproduction": {
                                "scene": str(
                                    load_loop_config(self.case_harness(group), group).scene
                                ),
                                "method_inputs": [
                                    str(p)
                                    for p in getattr(
                                        load_loop_config(self.case_harness(group), group),
                                        "method_inputs",
                                        (),
                                    )
                                ],
                                "input_geometry_method": str(
                                    getattr(
                                        load_loop_config(self.case_harness(group), group),
                                        "resources",
                                        {},
                                    ).get("input_geometry_method", "")
                                ),
                            },
                            "handoff": {
                                key: next(r for r in records if r["step"] == f"v{version}-{group}")[
                                    "result"
                                ].get(key)
                                for key in ("state", "reason", "handoff")
                            },
                        }
                        for group in (config.development_groups or groups)
                        if group in groups
                    }
                    feedback_path = directory / f"method-{version + 1}-fit-feedback.yaml"
                    if pending is None or not feedback_path.is_file():
                        write_snapshot(
                            feedback_path,
                            {
                                "scope": "fitting scene trials only",
                                "cases": feedback,
                                "opportunities": opportunities,
                            },
                        )
                    review_files = self._fitting_review_files(namespace, version, groups)
                    review_images = {
                        digest(path): path
                        for path in (*review_files, *development.review_images)
                        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                    }
                    development = development.model_copy(
                        update={
                            "deadline_unix_s": deadline,
                            "fitting_inputs": (
                                *development.fitting_inputs,
                                *self._fitting_handoff_files(namespace, version, groups),
                                feedback_path,
                                *(path for path in review_files if path.suffix.lower() == ".json"),
                            ),
                            "review_images": tuple(review_images.values())[:24],
                        }
                    )
                    if pin is not None:
                        development = DevelopConfig.model_validate(
                            {**development.model_dump(), "baseline": None, "baseline_release": pin}
                        )
                    session = CodexSession(
                        self.root, CodexConfig.model_validate(resolve_document(config.agent)[0])
                    )
                    try:
                        result = DevelopmentLoop(self.root, session, development).run(
                            f"{namespace}-{step}"
                        )
                    except (ValueError, RuntimeError, OSError) as error:
                        result = {"state": "interrupted", "complete": False, "reason": str(error)}
                except (ValueError, OSError, RuntimeError) as error:
                    result = {"state": "interrupted", "complete": False, "reason": str(error)}
                saved = {**pending_record, "result": result}
                self._record(name, saved)
                records = list({**{r["step"]: r for r in records}, step: saved}.values())
                if result["state"] == "yielded":
                    return {"state": "yielded", "complete": False, "step": step}
                if result["state"] in {"agent_failed", "interrupted", "needs_input", "host_failed"}:
                    self._record_interruption(name, step, result)
                    return {
                        "state": "interrupted",
                        "complete": False,
                        "step": step,
                        "result": result,
                    }
            if saved["result"]["state"] != "published":
                if config.method_rejection == "stop":
                    return {
                        "state": "method_not_published",
                        "complete": False,
                        "step": step,
                        "result": saved["result"],
                    }
                with Store(self.root / "ledger.sqlite") as store:
                    store.event(
                        name,
                        "method_parent_retained",
                        {
                            "step": step,
                            "parent": pin.model_dump() if pin else None,
                            "reason": saved["result"]["state"],
                        },
                    )
            else:
                pin = MethodPin.model_validate(saved["result"]["method"])
        order = [
            step
            for v in range(len(windows))
            for step in (*[f"v{v}-{g}" for g in config.groups], f"method-{v + 1}")
        ]
        records.sort(key=lambda r: order.index(r["step"]))
        final_cases = [
            r
            for r in records
            if r.get("kind") == "scene"
            and (config.schedule == "incremental" or r["step"].startswith(f"v{final_version}-"))
        ]
        independent_known = not config.independent_evaluation or (
            len(final_cases) == len(config.groups)
            and all(
                r.get("independent", {}).get(split, {}).get("known") is True
                or (
                    split == "validation"
                    and r.get("independent", {}).get(split, {}).get("status") == "not_applicable"
                )
                for r in final_cases
                for split in ("validation", "test")
            )
        )
        independent_complete = not config.independent_evaluation or (
            independent_known
            and all(
                r["independent"][split].get("complete") is True
                or (
                    split == "validation"
                    and r["independent"][split].get("status") == "not_applicable"
                )
                for r in final_cases
                for split in ("validation", "test")
            )
        )
        complete = (
            len(final_cases) == len(config.groups)
            and all(r["result"].get("complete") is True for r in final_cases)
            and independent_complete
        )
        result = {
            "state": "complete" if complete else "evaluated_incomplete",
            "complete": complete,
            "research_complete": len(final_cases) == len(config.groups)
            and independent_known
            and all(
                r["result"].get("research_complete") is True
                or r["result"].get("workflow_complete") is True
                or r["result"].get("complete") is True
                for r in final_cases
            ),
            "independent_complete": independent_complete,
            "observable_reconstruction_complete": (
                len(final_cases) == len(config.groups)
                and independent_complete
                and all(
                    r["result"].get("observable_reconstruction_complete") is True
                    for r in final_cases
                )
            ),
            "geometry_verified": (
                False
                if any(r["result"].get("geometry_verified") is False for r in final_cases)
                else True
                if final_cases
                and all(r["result"].get("geometry_verified") is True for r in final_cases)
                else None
            ),
            "policy_ready": None,
            "steps": records,
            "deferred_groups": readiness.get("deferred_groups", []),
            "method": pin.model_dump() if pin else None,
            "scope": config.scope,
            "prior_exposure": config.prior_exposure,
            "implementation_epoch": config.implementation_epoch,
        }
        pending = [
            row
            for row in records
            if row["result"].get("state")
            in {"interrupted", "agent_failed", "needs_input", "host_failed", "protocol_failed"}
        ]
        if pending:
            result["pending_steps"] = [row["step"] for row in pending]
            result["retryable_steps"] = [
                row["step"] for row in pending if self._transient(row["result"])
            ]
        (directory / "result.json").write_text(json.dumps(result, indent=2))
        return result

    @staticmethod
    def _transient(result):
        failure = result.get("result", result)
        if failure.get("state") not in {"interrupted", "agent_failed", "needs_input"}:
            return False
        # Budget/retained-candidate metadata describe the original experiment;
        # only the failure text decides whether the interruption is transient.
        detail = " ".join(
            str(failure.get(key) or "") for key in ("error", "reason", "message")
        ).lower()
        if any(word in detail for word in ("budget", "usage is unknown", "permission")):
            return False
        return any(
            word in detail
            for word in (
                "connection reset",
                "stream disconnected before completion",
                "tls handshake eof",
                "temporarily unavailable",
                "timed out",
                "timed_out",
                "workspace routing discovery failed",
                "rate limit",
                "connection failed: error sending request",
                "waiting for network",
                "transport_stalled",
                "host controller disappeared",
            )
        )

    def _independent(self, name, directory, version, group, saved):
        from arise.rsi.benchmark import NativeBenchmark

        source = saved["result"].get("assessment", {}).get("scene")
        final = self.config.phase == "frozen-batch" or (
            self.config.schedule == "batch" and version == self.config.method_updates
        )
        splits = (
            ("validation", "test") if final and self.config.independent_test else ("validation",)
        )
        independent = saved.setdefault("independent", {})
        path = (
            self.preparation.prepare_evaluation(group)
            if self.preparation is not None
            else self.case_harness(group)
        )
        case = load_loop_config(path, group)
        fitting_only = getattr(case, "selection_mode", "independent-episodes") == "fitting-only"
        batch = resolve_document(case.batch)[0] if fitting_only else None
        for split in splits:
            not_applicable = (
                split == "validation"
                and fitting_only
                and not batch["groups"][group].get(split)
                and self.config.episode_selection_groups is not None
                and group not in self.config.episode_selection_groups
            )
            if not_applicable:
                independent[split] = {
                    "status": "not_applicable",
                    "known": None,
                    "complete": None,
                    "reason": "Frozen plan declares fitting-only selection; no unused independent "
                    "validation episode. Independent final test remains required.",
                }
                self._record(name, saved)
                continue
            if independent.get(split, {}).get("known") is True:
                continue
            try:
                if not source:
                    raise ValueError("selected scene unavailable for independent evaluation")
                benchmark = NativeBenchmark(case, self.root)
                independent[split] = benchmark.evaluate_sources(
                    Path(source),
                    split,
                    directory / "independent" / saved["step"] / split,
                )
            except (ValueError, RuntimeError, OSError) as error:
                independent[split] = {
                    "known": False,
                    "complete": False,
                    "split": split,
                    "reason": str(error),
                }
            # Persist each completed source split before another can be interrupted.
            self._record(name, saved)
        return saved

    def _fitting_handoff_files(self, name, version, groups=None):
        """Freeze only selected fitting artifacts and explicit host source-only payloads."""
        from arise.rsi.memory import owned_fitting_work, shared_fitting_graph

        paths, experiments = [], []
        for group in self.config.development_groups or groups or self.config.groups:
            if groups is not None and group not in groups:
                continue
            case = load_loop_config(self.case_harness(group), group)
            paths.append(case.scene)
            paths.extend(getattr(case, "method_inputs", ()))
            payload = getattr(case, "resources", {}).get("input_geometry_method")
            if payload:
                paths.append(payload)
            for row in RecursionLedger(
                self.root / "ledger.sqlite", f"{name}-v{version}-{group}"
            ).rows()[-3:]:
                paths.extend(Path(row[key]) for key in ("scene", "initial_state") if row.get(key))
            owned = self.root / "agents" / f"{name}-v{version}-{group}"
            experiments.append(owned.name)
            paths.extend(owned_fitting_work(owned))
            paths.extend(sorted(owned.glob("feedback-*.json"))[-3:])
            paths.append(owned / "expert-review.json")
            with Store(self.root / "ledger.sqlite") as store:
                reviews = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? "
                    "AND kind='review_result' ORDER BY id DESC LIMIT 3",
                    (owned.name,),
                ).fetchall()
            for row in reviews:
                review = json.loads(row[0])
                if review.get("state") != "completed":
                    continue
                for artifact_name, sha in review.get("artifacts", {}).items():
                    artifact = Path(artifact_name).resolve()
                    if (
                        artifact.is_relative_to(self.root / "agents")
                        and artifact.is_file()
                        and artifact.suffix in {".py", ".json", ".csv", ".npz"}
                        and digest(artifact) == sha
                    ):
                        paths.append(artifact)
        if experiments:
            paths.append(
                shared_fitting_graph(
                    self.root / "ledger.sqlite",
                    tuple(experiments),
                    self.root / "agents" / name / f"method-memory-v{version}.json",
                )
            )
        return tuple(
            dict.fromkeys(
                p
                for p in paths
                if p.is_file() and p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            )
        )

    def _fitting_review_files(self, name, version, groups=None):
        """Reuse only images already admitted to the selected development scene agents."""
        paths = []
        for group in self.config.development_groups or groups or self.config.groups:
            if groups is not None and group not in groups:
                continue
            scene = self.root / "agents" / f"{name}-v{version}-{group}"
            review = scene / "review"
            if review.is_dir():
                paths.extend(
                    sorted(
                        (p for p in review.iterdir() if p.suffix in {".png", ".jpg", ".webp"}),
                        key=lambda p: p.stat().st_mtime,
                    )[-3:]
                )
            with Store(self.root / "ledger.sqlite") as store:
                rows = store.db.execute(
                    "SELECT detail FROM events WHERE entity=? "
                    "AND kind='review_result' ORDER BY id DESC LIMIT 1",
                    (scene.name,),
                ).fetchall()
            for row in rows:
                value = json.loads(row[0])
                figures = []
                for file, sha in value.get("artifacts", {}).items():
                    path = Path(file)
                    if (
                        path.is_relative_to(self.root / "agents")
                        and path.is_file()
                        and path.suffix in {".png", ".jpg", ".webp"}
                        and digest(path) == sha
                    ):
                        figures.append(path)
                paths.extend(figures[:1])
        metadata = [p.with_suffix(".json") for p in paths if p.with_suffix(".json").is_file()]
        return tuple((*metadata, *paths))

    def _record(self, name, result):
        if self.config.implementation_epoch:
            result.setdefault("implementation_epoch", self.config.implementation_epoch)
        with Store(self.root / "ledger.sqlite") as store:
            store.event(name, "study_step", result)

    def _scene_pin(self, name, step, pin):
        """A started scene keeps its exact method and archived experience on resume."""
        epoch = self.config.implementation_epoch
        with Store(self.root / "ledger.sqlite") as store:
            for row in store.db.execute(
                "SELECT detail FROM events WHERE entity=? "
                "AND kind='study_scene_binding' ORDER BY id DESC",
                (name,),
            ):
                binding = json.loads(row[0])
                if binding.get("implementation_epoch", 0) == epoch and binding["step"] == step:
                    return (
                        MethodPin.model_validate(binding["method"]) if binding["method"] else None
                    )
            definition = None
            if pin is not None:
                row = store.db.execute(
                    "SELECT definition FROM candidates WHERE id=?", (pin.version,)
                ).fetchone()
                definition = json.loads(row[0]) if row else None
            store.event(
                name,
                "study_scene_binding",
                {
                    "implementation_epoch": epoch,
                    "step": step,
                    "method": pin.model_dump() if pin else None,
                    "experience_snapshot": (definition or {}).get("experience_snapshot"),
                    "scope": "immutable method definition; no hot adoption during a scene",
                },
            )
        return pin

    def _initial_binding(self, name, records):
        """Recover initialization without readmitting M0 before replaying accepted children."""
        epoch = self.config.implementation_epoch
        with Store(self.root / "ledger.sqlite") as store:
            bindings = []
            for row in store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind IN "
                "('study_method_initialized','study_scene_binding') ORDER BY id",
                (name,),
            ):
                value = json.loads(row[0])
                if value.get("implementation_epoch", 0) == epoch:
                    bindings.append(value)
        if bindings:
            return bindings[0]
        # Older checkpoints predate explicit initialization and scene bindings.
        for row in records:
            if row.get("kind") == "scene":
                return {"method": row.get("method")}
            if row.get("kind") == "method":
                return {"method": row.get("parent")}
        return None

    def _record_interruption(self, name, step, result):
        with Store(self.root / "ledger.sqlite") as store:
            store.event(
                name,
                "study_interrupted",
                {
                    "implementation_epoch": self.config.implementation_epoch,
                    "step": step,
                    "result": result,
                    "resume": "same step/session and original clock; not a completed study step",
                },
            )
