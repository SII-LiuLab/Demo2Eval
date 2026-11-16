"""Coding-agent decisions with host-owned tools, evidence and completion checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from arise.adapters.datasets import read_episode
from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
from arise.domain.contracts import SceneSpec, read_contract
from arise.domain.protocol import EpisodeState
from arise.reconstruction.state import apply_episode_state
from arise.rsi.comparison import compare_cases
from arise.rsi.config import LoopConfig
from arise.rsi.evaluation import Evaluator
from arise.rsi.frozen import FrozenCase
from arise.rsi.protocol import BenchmarkNeedsInput
from arise.rsi.records import candidate_fingerprint
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def visual_failures(visual: dict, policy: dict, limits: dict | None = None) -> list[str]:
    """Apply the unchanged frozen visual thresholds independently of task success."""
    failures = []
    if not visual.get("all_views") or not visual.get("selection_complete"):
        failures.append("incomplete source timeline or declared views")
    targets = policy["completion"]
    views = visual.get("views", {})
    if not views:
        failures.append("no evaluated views")
    for name, view in views.items():
        if limits is not None:
            clock = view.get("clock_error_max_s")
            if clock is None or not np.isfinite(clock) or clock > limits["command_time_error_s"]:
                failures.append(f"{name}/capture clock outside frozen limit")
        for metric in ("ssim", "psnr_db"):
            value = view.get(metric, {}).get("mean")
            if value is None or not np.isfinite(value) or value < targets[metric]:
                failures.append(f"{name}/{metric} below target or unknown")
        for metric in ("lpips", "temporal_error"):
            if metric in targets:
                value = (view.get(metric) or {}).get("mean")
                if value is None or not np.isfinite(value) or value > targets[metric]:
                    failures.append(f"{name}/{metric} above target or unknown")
        regions = view.get("regions", {})
        if not regions:
            failures.append(f"{name}/semantic references missing")
        for region, values in regions.items():
            for metric in ("psnr_db", "lpips"):
                if metric not in targets:
                    continue
                value = (values.get(metric) or {}).get("mean")
                failed = value is None or not np.isfinite(value)
                if not failed:
                    failed = (
                        value < targets[metric] if metric == "psnr_db" else value > targets[metric]
                    )
                if failed:
                    failures.append(f"{name}/{region}/{metric} outside target or unknown")
            if values.get("role") == "background":
                continue  # Gaussian visual support has no native foreground silhouette truth.
            value = (values.get("iou") or {}).get("mean")
            if value is None or not np.isfinite(value) or value < targets["iou"]:
                failures.append(f"{name}/{region}/iou below target or unknown")
            if "boundary_mean_px" in targets:
                boundary = (values.get("boundary_mean_px") or {}).get("mean")
                if boundary is None or boundary > targets["boundary_mean_px"]:
                    failures.append(f"{name}/{region}/boundary error above target or unknown")
    return failures


def completion_failures(report: dict, policy: dict, limits: dict | None = None) -> list[str]:
    """Unknown references and partial timelines cannot satisfy frozen completion targets."""
    failures = []
    if not report.get("valid") or not report.get("complete_task_success"):
        failures.append("invalid rollout or incomplete task inventory/outcome")
    visual, physical = report.get("visual", {}), report.get("physical", {})
    from arise.rsi.evidence import physical_constraints

    facts = physical_constraints(physical)
    for name in ("legal_control", "no_hidden_binding", "full_replay"):
        if facts[name] is not True:
            failures.append(f"{name}: native evidence missing or failed")
    if physical.get("pose_injections_after_reset") != 0:
        failures.append("runtime state audit missing or failed")
    if not physical.get("contact_measurement_active"):
        failures.append("native contact measurement missing")
    if not physical.get("solver_settings", {}).get("valid"):
        failures.append("native solver protocol unverified")
    if not physical.get("rigid_body_ccd", {}).get("valid"):
        failures.append("native actor CCD protocol unverified")
    if physical.get("capture_mode") != "complete" or not physical.get("all_views_recorded"):
        failures.append("native capture is diagnostic or incomplete")
    drives = physical.get("actuator_drive_types", {})
    if not drives or any(not value.get("valid") for value in drives.values()):
        failures.append("loaded drive protocol unverified")
    failures.extend(visual_failures(visual, policy, limits))
    if limits is not None:
        penetration = physical.get("contact_penetration_max_m")
        if (
            penetration is None
            or not np.isfinite(penetration)
            or penetration > limits["persistent_penetration_m"]
        ):
            failures.append("contact penetration exceeds frozen physical limit or is unknown")
    return failures


class NativeBenchmark:
    """The learner cannot choose episodes, task predicates, control source or scorer."""

    final_test_enabled = True
    continuous = False
    focus = "calibration"

    @property
    def stage(self):
        return self.focus

    @property
    def assessment_stages(self):
        return (self.stage,)

    def select_focus(self, stage):
        if not self.continuous:
            raise ValueError("feedback focus requires continuous reconstruction")
        self.focus = stage

    def measure_baseline(self, directory):
        if self.continuous:
            from arise.runtime.artifacts import referenced_files

            referenced_files(self.template)
            return self.config.scene, {
                "reconstruction_valid": False,
                "runnable": True,
                "fit_feedback": {"scope": "CPU contract/resource baseline; native quality unknown"},
            }
        return self.config.scene, self(self.config.scene, directory)

    def __init__(self, config: LoopConfig, root: Path, evaluator: Evaluator | None = None):
        self.config = config
        self.template = read_contract(config.scene, SceneSpec)
        self._actuator_permissions()  # Reject invalid admission before spending evaluator work.
        self.frozen = FrozenCase(config, root, evaluator=evaluator)
        self.episodes = config.recordings or {
            p.name: p for p in NpyMp4Adapter().discover(Path(self.frozen.batch["raw_root"]))
        }
        if config.recordings:
            group = self.frozen.batch["groups"][config.group]
            required = {n for split in ("fit", "validation", "test") for n in group.get(split, [])}
            if not required <= self.episodes.keys():
                raise ValueError("explicit recordings omit an episode in the frozen split")
            if not config.recording_bindings.keys() <= self.episodes.keys():
                raise ValueError("adapter bindings refer to an undeclared recording")
            for name in required:
                path = config.recording_bindings.get(name)
                bundle = read_episode(self.episodes[name], bindings=path)
                if bundle.episode != name:
                    raise ValueError("explicit recording and adapter episode identities disagree")
        self.previous: dict[str, dict] = {}
        self.last: dict = {}
        self.limits = yaml.safe_load(config.scoring.read_text())["limits"]["reconstruction"]
        group = self.frozen.batch["groups"][config.group]
        if self.template.case not in group.get("fit", []):
            raise ValueError("scene template must belong to the frozen fitting split")

    def snapshot(self) -> dict:
        return {
            "identity": self.frozen.identity,
            "previous": self.previous,
            "last": self.last,
            "focus": self.focus,
        }

    def agent_brief(self) -> dict:
        """Selected fitting task, rather than an unscoped repository browsing exercise."""
        from arise.rsi.evaluation import execution_references

        return {
            "group": self.config.group,
            "baseline_scene": str(self.config.scene),
            "baseline_candidate": candidate_fingerprint(self.config.scene),
            "baseline_scene_sha256": digest(self.config.scene),
            "initial_state": str(self.config.initial_states[self.template.case])
            if self.template.case in self.config.initial_states
            else None,
            "local_tool_recipes": {
                key: str(value)
                for key, value in self.config.resources.items()
                if key.startswith("recipe_") or key.startswith("summary_")
            },
            "task": self.template.task.model_dump(mode="json"),
            "world_frame": self.template.world_frame,
            "fitting_episodes": [
                {"identity": name, "directory": str(self.episodes[name])}
                for name in self.frozen.batch["groups"][self.config.group]["fit"]
            ],
            "fitting_catalogs": {
                key: str(value)
                for key, value in self.config.catalogs.items()
                if key in self.frozen.batch["groups"][self.config.group]["fit"]
            },
            "robot_asset": str(self.config.robot_asset),
            "execution_references": execution_references(self.config),
            "gripper_source": self.config.gripper_source,
            "feedback_focus": self.stage,
            "quality_policy": "targets are feedback; choose assessment target_stage "
            "by information and cost"
            if self.continuous
            else "legacy benchmark",
            "actuator_search": [s.model_dump(mode="json") for s in self.config.actuator_search],
            "numerical_search": self.config.numerical_search.model_dump(mode="json")
            if self.config.numerical_search
            else None,
            "fitting_recording_bindings": {
                name: str(path)
                for name, path in self.config.recording_bindings.items()
                if name in self.frozen.batch["groups"][self.config.group]["fit"]
            },
            "blind_checks": (
                "Validation/test observations, assessor state and numeric scores stay host-owned."
            ),
        }

    def restore(self, state: dict):
        if state["identity"] != self.frozen.identity:
            raise ValueError("resumed benchmark implementation or frozen evidence changed")
        self.previous, self.last = state["previous"], state["last"]
        self.focus = state.get("focus", "calibration")

    def physical_limits(self, scene: SceneSpec) -> dict:
        """Apply the frozen solid-thickness rule to task bodies and container walls."""
        relevant = {*scene.task.objects, scene.task.container}
        by_name = {a.name: a for a in scene.assets}
        thicknesses = []
        for instance in scene.instances:
            if instance.name not in relevant:
                continue
            asset = by_name[instance.asset]
            if instance.name in scene.task.objects:
                thicknesses.append(min(asset.dimensions_m))
            if "wall_m" in asset.parameters:
                thicknesses.append(asset.parameters["wall_m"])
        result = dict(self.limits)
        if thicknesses:
            result["persistent_penetration_m"] = min(
                result["persistent_penetration_m"], min(thicknesses) * 0.1
            )
        return result

    def _actuator_permissions(self):
        search = getattr(getattr(self, "config", None), "actuator_search", ())
        permissions = {}
        for specification in search:
            key = (specification.robot, specification.actuator)
            if key in permissions:
                raise ValueError("duplicate actuator search identity")
            robots = [r for r in self.template.robots if r.name == specification.robot]
            if len(robots) != 1:
                raise ValueError(
                    "unknown or ambiguous actuator search robot: " + specification.robot
                )
            actuators = [a for a in robots[0].actuators if a.name == specification.actuator]
            if len(actuators) != 1:
                raise ValueError(
                    "unknown or ambiguous actuator search actuator: " + specification.actuator
                )
            for gain in ("stiffness", "damping"):
                interval = getattr(specification, gain)
                if (
                    interval is not None
                    and not interval[0] <= getattr(actuators[0], gain) <= interval[1]
                ):
                    raise ValueError(f"baseline {key}/{gain} outside host actuator search range")
            permissions[key] = specification
        return permissions

    def guard(self, candidate: SceneSpec):
        baseline = self.template
        if candidate.replay_response is not None:
            from arise.domain.contracts import (
                ExecutionProfiles,
                apply_execution_profile,
                bind_replay_profile,
            )

            response = candidate.replay_response
            if not response.basis.source.strip() or len(response.basis.note) < 8:
                raise ValueError("an R revision needs an explicit source-response basis")
            reference = baseline
            if getattr(self.config, "execution_profiles", None):
                profile = next(
                    p
                    for p in read_contract(
                        self.config.execution_profiles, ExecutionProfiles
                    ).profiles
                    if p.name == "replay"
                )
                reference = apply_execution_profile(
                    baseline, bind_replay_profile(baseline, profile)
                )
            groups = {(r.name, g.name): g for r in reference.robots for g in r.actuators}
            permissions = self._actuator_permissions()
            for robot, proposed in response.drives.items():
                for name, drive in proposed.items():
                    if (robot, name) not in groups:
                        raise ValueError("R revision cannot change the robot or actuator inventory")
                    original = groups[(robot, name)]
                    if drive.command_delay_s != original.command_delay_s:
                        raise ValueError("R revision cannot alter the admitted command delay")
                    for field in ("stiffness", "damping"):
                        bounds = getattr(permissions.get((robot, name)), field, None)
                        value = getattr(drive, field)
                        if (
                            bounds is None
                            and value != getattr(original, field)
                            or (bounds is not None and not bounds[0] <= value <= bounds[1])
                        ):
                            raise ValueError("R revision exceeds source-response admission bounds")
        if candidate.execution_profile != baseline.execution_profile:
            raise ValueError("scene candidates preserve the declared plant execution role")
        if candidate.case != baseline.case or candidate.task != baseline.task:
            raise ValueError("coding candidates cannot change the fitting case or task protocol")
        precision = getattr(self.config, "numerical_search", None)
        if candidate.world_frame != baseline.world_frame or (
            precision is None
            and (
                candidate.physics_dt_s != baseline.physics_dt_s
                or candidate.solver != baseline.solver
            )
        ):
            raise ValueError("new coordinate or renderer protocols need an independent experiment")
        if precision is not None:
            if (
                precision.minimum_dt_s > baseline.physics_dt_s
                or precision.maximum_position_iterations < baseline.solver.position_iterations
                or precision.maximum_velocity_iterations < baseline.solver.velocity_iterations
            ):
                raise ValueError("numerical admission must include the complete starting profile")
            if not precision.minimum_dt_s <= candidate.physics_dt_s <= baseline.physics_dt_s:
                raise ValueError(
                    "physics step outside host precision range; coarsening is forbidden"
                )
            for field in ("position_iterations", "velocity_iterations"):
                if (
                    not getattr(baseline.solver, field)
                    <= getattr(candidate.solver, field)
                    <= getattr(precision, "maximum_" + field)
                ):
                    raise ValueError("solver iterations outside host precision range")
            fixed = {"position_iterations", "velocity_iterations"}
            if candidate.solver.model_dump(exclude=fixed) != baseline.solver.model_dump(
                exclude=fixed
            ):
                raise ValueError(
                    "solver algorithm, force, stabilization and CCD protocols are frozen"
                )
        old_sensors = [
            (s.name, s.kind, s.resolution, s.clipping_range_m, s.motion, s.mount)
            for s in baseline.sensors
        ]
        if [
            (s.name, s.kind, s.resolution, s.clipping_range_m, s.motion, s.mount)
            for s in candidate.sensors
        ] != old_sensors:
            raise ValueError("declared sensor inventory, resolution and capture bounds are frozen")

        admission = self.config.background_admission
        if admission is None:
            if candidate.render != baseline.render:
                raise ValueError("renderer changes need explicit background admission")
        else:
            old_render, new_render = baseline.render, candidate.render
            if (
                old_render is None
                or new_render is None
                or old_render.model_dump(exclude={"neural_background"})
                != new_render.model_dump(exclude={"neural_background"})
            ):
                raise ValueError("renderer settings remain frozen during background asset search")
            background = new_render.neural_background
            if background is not None and (
                background.backend not in (admission.backend, *admission.additional_backends)
                or background.superseded_static_instances != admission.superseded_static_instances
                or background.background_classes != admission.background_classes
                or background.static_task_appearance
            ):
                raise ValueError("candidate background violates the host representation boundary")

        def ccd_actors(scene):
            enabled = {asset.name for asset in scene.assets if asset.enable_ccd}
            return {instance.name for instance in scene.instances if instance.asset in enabled}

        if ccd_actors(candidate) != ccd_actors(baseline):
            raise ValueError("actor CCD protocol is frozen during a coding experiment")

        def dynamic_actors(scene):
            dynamic = {a.name for a in scene.assets if a.dynamic}
            return {i.name for i in scene.instances if i.asset in dynamic}

        if dynamic_actors(candidate) != dynamic_actors(baseline):
            raise ValueError("dynamic actor identities are frozen during a coding experiment")
        if len(candidate.robots) != len(baseline.robots):
            raise ValueError("robot inventory is frozen")
        recipe = getattr(self.config, "resources", {}).get("recipe_control_alignment")
        if recipe:
            from arise.domain.control_alignment import read_alignment
            from arise.reconstruction.control_alignment import validate_control_candidate

            protocol = read_alignment(recipe)
            anchored = read_contract(protocol.scene, SceneSpec)
            if anchored.robots != baseline.robots:
                raise ValueError("control recipe belongs to a different anchored plant")
            if any(
                a.model_dump(exclude={"pose", "provenance"})
                != b.model_dump(exclude={"pose", "provenance"})
                for a, b in zip(candidate.robots, baseline.robots, strict=True)
            ):
                validate_control_candidate(baseline, candidate, protocol)
                return
        permissions = self._actuator_permissions()
        for old, new in zip(baseline.robots, candidate.robots, strict=True):
            old_state = old.model_dump(exclude={"pose", "provenance"})
            new_state = new.model_dump(exclude={"pose", "provenance"})
            if tuple(a.name for a in old.actuators) != tuple(a.name for a in new.actuators):
                raise ValueError("actuator inventory and order are frozen")
            for index, actuator in enumerate(old.actuators):
                allowed = permissions.get((old.name, actuator.name))
                if allowed is None:
                    continue
                for gain in ("stiffness", "damping"):
                    interval = getattr(allowed, gain)
                    if interval is None:
                        continue
                    value = getattr(new.actuators[index], gain)
                    if not np.isfinite(value) or not interval[0] <= value <= interval[1]:
                        raise ValueError(
                            f"{old.name}/{actuator.name}/{gain} outside host search range"
                        )
                    # Compare every other field against the original, never the last candidate.
                    new_state["actuators"][index][gain] = old_state["actuators"][index][gain]
            if old_state != new_state:
                raise ValueError("recorded robot state, topology and drive protocol are frozen")

    def prepare(self, source: Path, *, initial_state: Path | None = None):
        """Validate a method proposal and its source-bound reset without executing physics."""
        self.frozen.assert_frozen()
        candidate = read_contract(source, SceneSpec)
        self.guard(candidate)
        admitted_path = self.config.initial_states.get(candidate.case)
        if admitted_path is None:
            if initial_state is None:
                # Existing scene-only calls have no separate reset proposal to bind.
                return
            raise BenchmarkNeedsInput("prepared geometry needs a host-admitted initial state")
        admitted = read_contract(admitted_path, EpisodeState)
        state = read_contract(initial_state or admitted_path, EpisodeState)
        if state.version != "episode-state-2" or state.episode != candidate.case:
            raise ValueError("prepared geometry needs a station-bound reset for this episode")
        if (
            state.reference_sha256 != admitted.reference_sha256
            or state.context_instances != admitted.context_instances
        ):
            raise ValueError("prepared reset differs from the frozen source reference/context")
        initialized = apply_episode_state(candidate, state)
        if initialized.robots != candidate.robots or initialized.instances != candidate.instances:
            raise ValueError(
                "candidate scene must exactly apply its declared episode initial state"
            )
        self.prepared_initial_state = Path(initial_state or admitted_path)
        self.frozen.assert_frozen()

    def __call__(self, source: Path, directory: Path, *, initial_state: Path | None = None) -> dict:
        self.prepare(source, initial_state=initial_state)
        if self.continuous:
            return self._feedback(source, directory)
        self.frozen.assert_frozen()
        candidate = read_contract(source, SceneSpec)
        self.guard(candidate)
        group = self.frozen.batch["groups"][self.config.group]
        selected = [(n, split) for split in ("fit", "validation") for n in group.get(split, [])]
        if not group.get("validation") and self.config.selection_mode != "fitting-only":
            raise ValueError("coding-loop acceptance requires independent validation episodes")
        missing = [
            name
            for name, _ in selected
            if name != candidate.case
            and name not in self.config.initial_states
            and name not in self.config.initialization_recipes
            and self.config.initializer == "arise.rsi.evaluation:recorded_initial_state"
        ]
        if missing:
            raise BenchmarkNeedsInput(
                "independent EpisodeState evidence required: " + ", ".join(missing)
            )
        prepared = []
        for name, split in selected:
            if name == candidate.case:
                scene = candidate
            elif name in self.config.initialization_recipes:
                scene = self._source_initialization(
                    candidate, name, directory / "initialization" / name
                )
            elif name in self.config.initial_states:
                state = read_contract(self.config.initial_states[name], EpisodeState)
                scene = apply_episode_state(candidate, state)
            else:
                scene = self.frozen.initializer(candidate, self.episodes[name], self.config.models)
            if scene.case != name:
                raise ValueError("initializer returned the fitting case for a different episode")
            prepared.append((name, split, scene))
        reports = {}
        for name, _split, scene in prepared:
            self.frozen.assert_frozen()
            reports[name] = self.frozen.evaluate(scene, self.episodes[name], directory / name)
        failed = {
            name: completion_failures(report, self.frozen.policy, self.physical_limits(candidate))
            for name, report in reports.items()
        }
        comparison_sources = group.get("validation") or group["fit"]
        comparable = bool(self.previous) and all(
            self.previous[name].get("valid") for name in comparison_sources
        )
        baseline = not comparable and all(reports[name].get("valid") for name in comparison_sources)
        improved = (
            comparable
            and compare_cases(self.previous, reports, comparison_sources, self.frozen.policy)[
                "improved"
            ]
        )
        if baseline or improved:
            self.previous = reports
        result = {
            "scene": str(source.resolve()),
            "scene_sha256": digest(source),
            "complete": False,
            "baseline": baseline,
            "selection_mode": self.config.selection_mode,
            "fit_validation_passed": not any(failed.values()),
            "assessed_stage": "acceptance",
            "validation_outcome": (
                "execution_error"
                if any(
                    not r.get("evaluation_completed", r.get("valid") is True)
                    for r in reports.values()
                )
                else "failed"
                if any(failed.values())
                else "passed"
            ),
            "reconstruction_valid": all(r.get("valid") is True for r in reports.values()),
            "improved": improved,
            "failures": failed,
            "reports": reports,
            "fit_feedback": {
                name: {"failures": failed[name], "report": reports[name]} for name in group["fit"]
            },
            "remaining": "independent final-test acceptance is still required",
        }
        self.last = result
        return result

    def _source_initialization(self, candidate, identity, directory):
        from arise.reconstruction.initialization import InitializationRecipe

        path = self.config.initialization_recipes[identity]
        recipe = read_contract(path, InitializationRecipe)
        scene = candidate.model_copy(update={"case": identity})
        result = self.frozen.evaluate.initialize(
            scene,
            self.episodes[identity],
            directory,
            (path.parent / recipe.reference).resolve(),
            (path.parent / recipe.plan).resolve(),
        )
        if not result["valid"]:
            raise BenchmarkNeedsInput("source initialization failed for " + identity)
        return read_contract(Path(result["candidate_scene"]), SceneSpec)

    def finalize_best(self, source: Path, directory: Path, *, initial_state: Path | None = None):
        """Full fitting capture through the shared verifier."""
        from arise.rsi.finalization import finalize_fitting

        return finalize_fitting(
            self,
            source,
            directory,
            initial_state=initial_state,
            candidate_identity=candidate_fingerprint(source),
            completion_check=completion_failures,
            visual_check=visual_failures,
        )

    def finish(self, source: Path, directory: Path, *, initial_state: Path | None = None) -> dict:
        self.prepare(source, initial_state=initial_state)
        self.frozen.assert_frozen()
        if self.continuous:
            candidate = read_contract(source, SceneSpec)
            self.guard(candidate)
            feedback_current = self.last.get("candidate") == candidate_fingerprint(source)
            return {
                "complete": False,
                "workflow_complete": True,
                "research_complete": False,
                "attempt_closed": True,
                "scene": str(source),
                "scene_sha256": digest(source),
                "quality_deficits": "see retained feedback; unmeasured quantities remain unknown",
                "fit_feedback": self.last.get("fit_feedback", {}) if feedback_current else {},
                "stale_feedback_scene_sha256": None
                if feedback_current
                else self.last.get("scene_sha256"),
                "scope": "owner completed bounded reconstruction; not policy/SR certification",
            }
        if self.last.get("scene_sha256") != digest(source) or not self.last.get(
            "fit_validation_passed"
        ):
            return {"complete": False, "reason": "assess this exact scene on fit/validation first"}
        if not self.final_test_enabled:
            return {
                "complete": False,
                "workflow_complete": True,
                "selection_only": True,
                "scene_sha256": digest(source),
                "reason": "fit/validation passed; final test reserved for frozen last version",
            }
        group = self.frozen.batch["groups"][self.config.group]
        if not group.get("test"):
            return {"complete": False, "reason": "independent final-test split is required"}
        return self.evaluate_sources(source, "test", directory)

    def _feedback(self, source: Path, directory: Path) -> dict:
        """Run one chosen diagnostic without quality-dependent stage admission."""
        self.frozen.assert_frozen()
        candidate = read_contract(source, SceneSpec)
        self.guard(candidate)
        identity = candidate_fingerprint(source)
        episode = self.episodes[candidate.case]
        phase = {"calibration": "inspect", "physics": "physics", "appearance": "appearance"}[
            self.focus
        ]
        result = self.frozen.evaluate.phase(
            candidate, episode, directory, phase, frames=None if phase == "physics" else 24
        )
        feedback = {
            "run": result["run"],
            "native": result.get("report", {}),
            "failures": []
            if result["valid"]
            else [result.get("error") or "native execution failed"],
        }
        if result["valid"] and phase != "inspect":
            feedback["physical"] = result["report"]
            runner = getattr(self.frozen, "runner", None)
            assessment_root = runner.root / "assessments" if runner else None
            if assessment_root and directory.is_relative_to(assessment_root) and all(
                (directory / name).is_file() for name in ("scene.yaml", "replay.yaml", "replay.npz")
            ):
                from arise.rsi.native_memory import physics_identity, remember

                key = physics_identity(candidate, self.frozen.evaluate, self.frozen.identity)
                owner = directory.relative_to(assessment_root).parts[0]
                remember(
                    self.frozen.runner.root,
                    owner,
                    key,
                    {
                        "valid": True,
                        "state": "completed",
                        "run": result["run"],
                        "report_path": str(directory / "replay.yaml"),
                        "captured_scene": str(directory / "scene.yaml"),
                        "proposal_scene": str(source),
                        "proposal_initial_state": str(getattr(self, "prepared_initial_state", "")),
                        "directory": str(directory),
                        "diagnostics": {"task_outcome": result["report"].get("task_outcome")},
                    },
                )
            from arise.simulation.diagnostics import execution_io

            try:
                with np.load(directory / "replay.npz", allow_pickle=False) as trace:
                    feedback["execution_io"] = execution_io(candidate, trace)
            except (ValueError, OSError, KeyError) as error:
                # A diagnostic-format problem cannot erase a completed native verdict.
                feedback["execution_io"] = {"available": False, "reason": str(error)}
            from arise.simulation.diagnostics import diagnose

            try:
                feedback["diagnosis"] = diagnose(directory / "scene.yaml", directory)
            except (ValueError, OSError, KeyError) as error:
                feedback["diagnosis"] = {"available": False, "reason": str(error)}
            if phase == "physics" and (directory / "frames.npz").is_file():
                from arise.rendering.metrics import score_rollout

                try:
                    feedback["visual"] = score_rollout(
                        episode,
                        directory,
                        directory / "visual-rgb-sampled.yaml",
                        diagnostic=True,
                        reference_views=tuple(s.name for s in candidate.sensors),
                        bindings=self.config.recording_bindings.get(candidate.case),
                    )
                except (ValueError, OSError, KeyError) as error:
                    feedback["visual_sampling"] = {"available": False, "reason": str(error)}
        components = {}
        frames = directory / "inspect.npz"
        if result["valid"] and phase == "inspect" and frames.is_file():
            from PIL import Image

            from arise.adapters.datasets import frame
            from arise.rendering.metrics import initial_image_metrics

            bundle = read_episode(
                episode, bindings=getattr(self.config, "recording_bindings", {}).get(candidate.case)
            )
            sources = {}
            for sensor in candidate.sensors:
                image = directory / (sensor.name + "-source-frame0.png")
                Image.fromarray(frame(bundle, sensor.name, 0)).save(image)
                sources[sensor.name] = image
            with np.load(frames, allow_pickle=False) as images:
                components = initial_image_metrics(sources, images)
                classes = list(images["classes"].astype(str))
                if "robot" in classes:
                    for name in sources:
                        components[f"visibility.{name}.robot_fraction"] = float(
                            (images["labels_" + name] == classes.index("robot") + 1).mean()
                        )
            feedback["initial_visual"] = {
                "metrics": components,
                "source_frame": 0,
                "scope": "source/native initial RGB only; mounted-camera motion and full "
                "replay remain unverified",
            }
        if result["valid"] and phase == "appearance":
            try:
                feedback["visual"] = self.frozen.evaluate.score(
                    episode,
                    directory,
                    diagnostic=True,
                    views=tuple(s.name for s in candidate.sensors),
                    identity=candidate.case,
                )
            except (ValueError, OSError, RuntimeError) as error:
                feedback["scoring_error"] = str(error)
        measured = {
            "complete": False,
            "measurement_valid": bool(components) or result["valid"] and phase != "inspect",
            "component_metrics": components,
            "reconstruction_valid": result["valid"] and phase != "inspect",
            "assessed_stage": self.focus,
            "validation_outcome": (
                "execution_error"
                if not result["valid"]
                else "pending"
                if phase == "inspect"
                else "failed"
                if result["report"].get("task_outcome", {}).get("success") is False
                else "passed"
            ),
            "improved": False,
            "fit_feedback": feedback,
            "scene": str(source),
            "scene_sha256": digest(source),
            "candidate": identity,
            "scope": "diagnostic feedback; execution completion does not mean quality success",
        }
        if result["valid"] and getattr(self, "review_cameras", ()):
            from arise.rendering.media import paired_review

            try:
                bundle = self.frozen.evaluate.recording(episode, candidate.case)
                visual = paired_review(bundle, directory, self.review_cameras, directory / "review")
                feedback["visual_evidence"] = visual
                measured["review_images"] = visual.get("images", [])
            except (ValueError, OSError, KeyError) as error:
                feedback["visual_evidence"] = {"available": False, "reason": str(error)}
        self.last = measured
        return measured

    def evaluate_sources(self, source: Path, split: str, directory: Path) -> dict:
        """Host-only transfer evaluation of a frozen candidate on each source's own reset."""
        if split not in {"validation", "test"}:
            raise ValueError("independent evaluation requires validation or final-test sources")
        self.frozen.assert_frozen()
        group = self.frozen.batch["groups"][self.config.group]
        identities = group.get(split, [])
        if not identities:
            return {
                "complete": False,
                "split": split,
                "known": False,
                "reason": "no independent episode available",
                "reports": {},
            }
        candidate = read_contract(source, SceneSpec)
        self.guard(candidate)
        reports = {}
        missing = [
            name
            for name in identities
            if name not in self.config.initial_states
            and name not in self.config.initialization_recipes
            and name not in getattr(self.config, "unavailable_initializations", {})
            and self.config.initializer == "arise.rsi.evaluation:recorded_initial_state"
        ]
        if missing:
            raise BenchmarkNeedsInput(
                "final-test initial state evidence required: " + ", ".join(missing)
            )
        binding = {
            "candidate": candidate_fingerprint(source),
            "source_sha256": digest(source),
            "split": split,
            "episodes": list(identities),
            "directory": str(directory.resolve()),
        }
        # Keep each source result in the existing ledger. An unavailable reset must
        # not discard preceding measurements or prevent unrelated sources running.
        with Store(self.frozen.ledger) as store:
            saved = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='independent_source_result' "
                "ORDER BY id",
                (self.frozen.identity,),
            ).fetchall()
        for row in saved:
            item = json.loads(row[0])
            if item["binding"] != binding:
                continue
            if item["report"].get("evaluation_completed") is not True:
                continue
            for path, expected in item["artifacts"].items():
                if not Path(path).is_file() or digest(Path(path)) != expected:
                    raise ValueError("independent source evidence changed or disappeared: " + path)
            reports[item["episode"]] = item["report"]
        for name in identities:
            if name in reports:
                continue
            self.frozen.assert_frozen()
            stage = "initialization"
            try:
                if name in getattr(self.config, "unavailable_initializations", {}):
                    raise BenchmarkNeedsInput(self.config.unavailable_initializations[name])
                if name in self.config.initialization_recipes:
                    scene = self._source_initialization(
                        candidate, name, directory / "initialization" / name
                    )
                elif name in self.config.initial_states:
                    state = read_contract(self.config.initial_states[name], EpisodeState)
                    scene = apply_episode_state(candidate, state)
                else:
                    scene = self.frozen.initializer(
                        candidate, self.episodes[name], self.config.models
                    )
            except (ValueError, RuntimeError, OSError) as error:
                report = dict(
                    valid=False,
                    evaluation_completed=False,
                    task_success=None,
                    error=str(error),
                    error_type=type(error).__name__,
                    stage=stage,
                )
            else:
                if scene.case != name:
                    raise ValueError("final-test initializer returned another episode")
                self.frozen.assert_frozen()
                try:
                    report = self.frozen.evaluate(scene, self.episodes[name], directory / name)
                except (ValueError, RuntimeError, OSError) as error:
                    report = dict(
                        valid=False,
                        evaluation_completed=False,
                        task_success=None,
                        error=str(error),
                        error_type=type(error).__name__,
                        stage="evaluation",
                    )
            # Integrity failures stay fatal even if discovered inside an initializer.
            self.frozen.assert_frozen()
            artifacts = {}
            with Store(self.frozen.ledger) as store:
                for run in (
                    report.get("run"),
                    report.get("projection_run"),
                    report.get("visual", {}).get("run"),
                ):
                    if not run:
                        continue
                    row = store.db.execute(
                        "SELECT state,result FROM runs WHERE id=?", (run,)
                    ).fetchone()
                    if row is not None and row["state"] == "completed":
                        artifacts.update(json.loads(row["result"])["outputs"])
                store.event(
                    self.frozen.identity,
                    "independent_source_result",
                    {
                        "binding": binding,
                        "episode": name,
                        "report": report,
                        "artifacts": artifacts,
                        "directory": str(directory),
                        "scope": "Host checkpoint only; unavailable evaluation is unknown, "
                        "not a task outcome. Original clocks and costs are unchanged.",
                    },
                )
            reports[name] = report
        failed = {
            name: completion_failures(report, self.frozen.policy, self.physical_limits(candidate))
            + ([report["error"]] if report.get("error") else [])
            for name, report in reports.items()
        }
        return {
            "complete": not any(failed.values()),
            "final_test": split == "test",
            "split": split,
            "known": all(r.get("evaluation_completed") is True for r in reports.values()),
            "attempted_sources": len(reports),
            "unmeasured_sources": [
                name for name, r in reports.items() if r.get("evaluation_completed") is not True
            ],
            "scene_sha256": digest(source),
            "failures": failed,
            "reports": reports,
            "scope": "frozen computational acceptance; empirical certification is separate",
        }
