"""Two-level research scheduling with frozen cases and explicit readiness gates."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from arise.domain.contracts import Contract, SceneSpec, read_contract
from arise.rsi.access import audit_episode_access, episode_fingerprint
from arise.rsi.config import ResearchPolicy, load_loop_config
from arise.rsi.methods import DevelopConfig, DevelopmentLoop, MethodPin, load_develop_config
from arise.rsi.records import RecursionLedger, candidate_fingerprint
from arise.rsi.scheduling import ordered_map
from arise.rsi.workflow import WorkflowPolicy
from arise.runtime.config import resolve_document, write_snapshot
from arise.runtime.process import control_lock
from arise.runtime.provenance import digest
from arise.runtime.store import Store


class StudyConfig(Contract):
    version: Literal["two-level-study-1"] = "two-level-study-1"
    harness: Path
    agent: Path
    scene_policy: Path
    development: Path | None = None
    groups: tuple[str, ...] = Field(min_length=1)
    cameras: tuple[str, ...] = Field(min_length=1)
    method_updates: int = Field(default=1, ge=0, le=4)
    phase: Literal["warmup", "frozen-batch"] = "warmup"
    frozen_method: MethodPin | None = None
    warmup_episodes: tuple[str, ...] = ()
    warmup_fingerprints: tuple[str, ...] = ()
    scope: Literal["development", "formal"] = "development"
    starting_point: Literal["source-evidence", "existing-reconstruction"]
    prior_exposure: str = Field(min_length=8)
    development_groups: tuple[str, ...] | None = None
    episode_selection_groups: tuple[str, ...] | None = None
    independent_evaluation: bool = False
    scene_parallelism: int = Field(default=1, ge=1, le=3)
    implementation_epoch: int = Field(default=0, ge=0)
    epoch_reason: str | None = Field(default=None, min_length=8)
    method_rejection: Literal["continue-parent", "stop"] = "continue-parent"

    @model_validator(mode="after")
    def distinct_identity(self):
        if self.phase == "frozen-batch":
            if self.method_updates or self.development is not None or self.frozen_method is None:
                raise ValueError("frozen batch requires an exact method pin and no development")
            if (
                not self.warmup_episodes
                or not self.warmup_fingerprints
                or self.starting_point != "source-evidence"
            ):
                raise ValueError("frozen batch must exclude warmup sources and start from evidence")
        elif not self.method_updates or self.frozen_method is not None:
            raise ValueError(
                "warmup uses independently admitted development, not a frozen batch pin"
            )
        if self.implementation_epoch and not self.epoch_reason:
            raise ValueError("a new implementation epoch requires an explicit reason")
        if len(set(self.groups)) != len(self.groups) or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("study case and camera identities must be distinct")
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
    return StudyConfig.model_validate(data)


def check_study(config: StudyConfig, workbench: Path | None = None) -> dict:
    """Read-only admission; never launch agents against missing experimental evidence."""
    from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter

    checks = []

    def check(case, name, passed, reason):
        checks.append({"case": case, "check": name, "passed": bool(passed), "reason": reason})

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
        (config.development is not None and config.development.is_file())
        if config.phase == "warmup"
        else config.frozen_method is not None,
        "an independently reviewed method suite must be admitted",
    )
    if config.development and config.development.is_file():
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
        check("study", "development_prompt", development.prompt.is_file(), str(development.prompt))
        parent_ready = development.baseline_release is not None or (
            development.baseline is not None and development.baseline.is_file()
        )
        check("study", "method_parent", parent_ready, "explicit baseline package or release pin")
    for group in config.groups:
        try:
            case = load_loop_config(config.harness, group)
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
                case.visual_metrics
                and "visual-metrics"
                in {t["name"] for t in resolve_document(case.tools)[0]["capabilities"]},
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
    return {
        "ready": all(c["passed"] for c in checks),
        "scope": config.scope,
        "cameras": list(config.cameras),
        "checks": checks,
        "prior_exposure": config.prior_exposure,
        "claim": "readiness only; not reconstruction, physical or policy acceptance",
    }


class Study:
    """Run scenes, publish one improvement, then reuse its exact archive in fresh scenes."""

    def __init__(self, workbench: Path, config_path: Path):
        self.root = workbench.resolve()
        self.path = config_path.resolve()
        self.config = load_study(self.path)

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
            if result.get("state") != "interrupted":
                return result
            detail = json.dumps(result, sort_keys=True).lower()
            transient = any(
                s in detail
                for s in (
                    "connection reset",
                    "temporarily unavailable",
                    "timed out",
                    "timed_out",
                    "workspace routing discovery failed",
                    "rate limit",
                )
            )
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

    def initial_method(self) -> MethodPin:
        from arise.rsi.methods import InheritedMethod, MethodDevelopment, load_package
        from arise.runtime.jobs import Runner

        if self.config.phase == "frozen-batch":
            InheritedMethod(self.root, self.config.frozen_method, Runner(self.root))
            return self.config.frozen_method
        config = load_develop_config(self.config.development)
        if config.baseline_release:
            InheritedMethod(self.root, config.baseline_release, Runner(self.root))
            return config.baseline_release
        developer = MethodDevelopment(self.root, config.suite)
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

        write_snapshot(
            directory / "resolved.yaml",
            {
                "configuration": config.model_dump(mode="json"),
                "implementation": implementation_version(),
                "guidance": {
                    str(p.relative_to(project_root())): digest(p)
                    for p in guidance_files(project_root())
                },
                "starting_scenes": {
                    g: candidate_fingerprint(load_loop_config(config.harness, g).scene)
                    for g in config.groups
                },
            },
        )
        readiness = check_study(config, self.root)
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
        # Latest updates replace only their own step, never create alias trials.
        records = list({r["step"]: r for r in records}.values())
        if not readiness["ready"]:
            result = {"state": "needs_input", "complete": False, "readiness": readiness}
            (directory / "result.json").write_text(json.dumps(result, indent=2))
            return result
        try:
            pin = self.initial_method()
        except (ValueError, OSError, RuntimeError) as error:
            return {
                "state": "needs_input",
                "complete": False,
                "phase": "initial_method_admission",
                "reason": str(error),
            }
        for version in range(config.method_updates + 1):

            def scene_step(group, version=version, records=tuple(records), pin=pin):
                step = f"v{version}-{group}"
                saved = next((r for r in records if r["step"] == step), None)
                if saved is not None:
                    return saved
                try:
                    result = run_scene(
                        workbench=self.root,
                        harness=config.harness,
                        group=group,
                        experiment=f"{namespace}-{step}",
                        agent_config=config.agent,
                        policy_path=config.scene_policy,
                        method=pin,
                        final_test=version == config.method_updates
                        and not config.independent_evaluation,
                    )
                except (ValueError, RuntimeError, OSError) as error:
                    result = {"state": "interrupted", "complete": False, "reason": str(error)}
                saved = {
                    "step": step,
                    "kind": "scene",
                    "method": pin.model_dump(),
                    "result": result,
                }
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

            batch = ordered_map(scene_step, config.groups, config.scene_parallelism)
            # All fitting sessions finish before independent evaluation begins.
            for group, saved in zip(config.groups, batch, strict=True):
                step = saved["step"]
                if saved["result"]["state"] in {
                    "yielded",
                    "agent_failed",
                    "interrupted",
                    "needs_input",
                    "protocol_failed",
                    "host_failed",
                }:
                    return {
                        "state": "yielded"
                        if saved["result"]["state"] == "yielded"
                        else "interrupted",
                        "complete": False,
                        "step": step,
                        "result": saved["result"],
                    }
                if config.independent_evaluation:
                    saved = self._independent(name, directory, version, group, saved)
                records = list({**{r["step"]: r for r in records}, step: saved}.values())
                if pin is not None:
                    with Store(self.root / "ledger.sqlite") as store:
                        uses = [
                            json.loads(r[0])
                            for r in store.db.execute(
                                "SELECT detail FROM events WHERE entity=? "
                                "AND kind IN ('method_used','method_guidance_used')",
                                (f"{namespace}-{step}",),
                            )
                        ]
                    evaluated = saved["result"].get("complete") or saved["result"]["state"] in {
                        "evaluated_incomplete",
                        "milestone_reached",
                        "final_test_failed",
                    }
                    if evaluated and not any(
                        u.get("version") == pin.version and u.get("state") == "completed"
                        for u in uses
                    ):
                        return {
                            "state": "method_not_used",
                            "complete": False,
                            "step": step,
                            "reason": "publication/context loading do not prove execution",
                        }
            if version == config.method_updates:
                break
            step = f"method-{version + 1}"
            saved = next((r for r in records if r["step"] == step), None)
            if saved is None:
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
                            "scene": str(load_loop_config(config.harness, group).scene),
                            "method_inputs": [
                                str(p)
                                for p in getattr(
                                    load_loop_config(config.harness, group), "method_inputs", ()
                                )
                            ],
                            "input_geometry_method": str(
                                getattr(
                                    load_loop_config(config.harness, group), "resources", {}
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
                    for group in (config.development_groups or config.groups)
                }
                feedback_path = directory / f"method-{version + 1}-fit-feedback.yaml"
                write_snapshot(
                    feedback_path, {"scope": "fitting scene trials only", "cases": feedback}
                )
                development = development.model_copy(
                    update={
                        "fitting_inputs": (
                            *development.fitting_inputs,
                            *self._fitting_handoff_files(namespace, version),
                            feedback_path,
                            *self._fitting_review_files(namespace, version),
                        )
                    }
                )
                if pin is not None:
                    development = DevelopConfig.model_validate(
                        {**development.model_dump(), "baseline": None, "baseline_release": pin}
                    )
                session = CodexSession(
                    self.root, CodexConfig.model_validate(resolve_document(config.agent)[0])
                )
                result = DevelopmentLoop(self.root, session, development).run(f"{namespace}-{step}")
                if result["state"] == "yielded":
                    return {"state": "yielded", "complete": False, "step": step}
                if result["state"] in {"agent_failed", "interrupted", "needs_input"}:
                    self._record_interruption(name, step, result)
                    return {
                        "state": "interrupted",
                        "complete": False,
                        "step": step,
                        "result": result,
                    }
                saved = {
                    "step": step,
                    "kind": "method",
                    "parent": pin.model_dump() if pin else None,
                    "result": result,
                }
                self._record(name, saved)
                records.append(saved)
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
                            "parent": pin.model_dump(),
                            "reason": saved["result"]["state"],
                        },
                    )
            else:
                pin = MethodPin.model_validate(saved["result"]["method"])
        order = [
            step
            for v in range(config.method_updates + 1)
            for step in (*[f"v{v}-{g}" for g in config.groups], f"method-{v + 1}")
        ]
        records.sort(key=lambda r: order.index(r["step"]))
        final_cases = [r for r in records if r["step"].startswith(f"v{config.method_updates}-")]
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
            "research_complete": len(final_cases) == len(config.groups) and independent_known,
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
            "scope": config.scope,
            "prior_exposure": config.prior_exposure,
            "implementation_epoch": config.implementation_epoch,
        }
        (directory / "result.json").write_text(json.dumps(result, indent=2))
        return result

    def _independent(self, name, directory, version, group, saved):
        from arise.rsi.benchmark import NativeBenchmark

        source = saved["result"].get("assessment", {}).get("scene")
        splits = (
            ("validation", "test") if version == self.config.method_updates else ("validation",)
        )
        independent = saved.setdefault("independent", {})
        case = load_loop_config(self.config.harness, group)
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

    def _fitting_handoff_files(self, name, version):
        """Freeze only selected fitting artifacts and explicit host source-only payloads."""
        paths = []
        for group in self.config.development_groups or self.config.groups:
            case = load_loop_config(self.config.harness, group)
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
            paths.extend(sorted(owned.glob("feedback-*.json"))[-3:])
        return tuple(dict.fromkeys(p for p in paths if p.is_file()))

    def _fitting_review_files(self, name, version):
        """Reuse only images already admitted to the selected development scene agents."""
        paths = []
        for group in self.config.development_groups or self.config.groups:
            scene = self.root / "agents" / f"{name}-v{version}-{group}"
            review = scene / "review"
            if review.is_dir():
                paths.extend(
                    sorted(
                        (p for p in review.iterdir() if p.suffix in {".png", ".jpg", ".webp"}),
                        key=lambda p: p.stat().st_mtime,
                    )[-6:]
                )
        metadata = [p.with_suffix(".json") for p in paths if p.with_suffix(".json").is_file()]
        return tuple((*metadata, *paths))

    def _record(self, name, result):
        if self.config.implementation_epoch:
            result.setdefault("implementation_epoch", self.config.implementation_epoch)
        with Store(self.root / "ledger.sqlite") as store:
            store.event(name, "study_step", result)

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
