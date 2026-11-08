"""Development RSI: localization, repeatable dynamics, then appearance; never certification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from arise.domain.contracts import Claim, Contract, SceneSpec, read_contract
from arise.domain.protocol import EpisodeState, LocalizationReference
from arise.reconstruction.camera_fit import SupportAnchor
from arise.reconstruction.catalog import audit_catalog
from arise.reconstruction.state import apply_episode_state, station_signature
from arise.rsi.benchmark import NativeBenchmark, completion_failures, visual_failures
from arise.rsi.evaluation import NativeEvaluator
from arise.rsi.records import candidate_fingerprint
from arise.runtime.provenance import digest

Stage = Literal["calibration", "physics", "appearance"]
STAGES = ("calibration", "physics", "appearance")


class CameraSearch(Contract):
    translation_bound_m: float = Field(default=0.03, gt=0, le=0.2)
    rotation_bound_rad: float = Field(default=0.2, gt=0, le=0.5)
    focal_log_bound: float = Field(default=0.05, gt=0, le=0.3)
    iterations: int = Field(default=1, ge=0, le=8)
    max_evaluations: int = Field(default=120, ge=8, le=500)
    basis: str = Field(min_length=8)
    support_anchors: dict[str, tuple[SupportAnchor, ...]] = Field(default_factory=dict)


class WorkflowPolicy(Contract):
    version: Literal["staged-development-1"] = "staged-development-1"
    scope: Literal["development", "benchmark"] = "development"
    progression: Literal["feedback", "legacy-stages"] = "feedback"
    reference: Path
    camera_reference: Path | None = None
    camera_search: CameraSearch | None = None
    multiframe_rmse_max_px: float = Field(default=8, gt=0)
    goal: Literal["physics", "appearance"] = "physics"
    physics_repeats: int = Field(default=2, ge=2, le=4)
    diagnostic_frames: int = Field(default=48, ge=2, le=240)
    # Coarse initialization checks do not replace the frozen visual acceptance targets.
    silhouette_iou_min: float = Field(default=0.4, gt=0, le=1)
    boundary_mean_max_px: float = Field(default=4, gt=0)
    positive_mean_max_px: float = Field(default=8, gt=0)
    joint_rmse_max_rad: float = Field(default=0.03, gt=0)
    max_depth: int = Field(default=2, ge=1, le=2)
    initial_joint_tolerance_rad: float = Field(default=1e-7, gt=0, le=0.01)
    initialization_uncertainty: Claim | None = None
    automatic_stages: bool = False
    diagnostic_physics_rgb: bool = False
    candidate_appearance_frames: int | None = Field(default=None, ge=4, le=240)

    @model_validator(mode="after")
    def sourced_initial_uncertainty(self):
        if self.scope == "benchmark" and (
            self.goal != "appearance" or self.camera_reference is None
        ):
            raise ValueError("benchmark workflow needs multi-time cameras and full appearance")
        if self.initial_joint_tolerance_rad != 1e-7 and self.initialization_uncertainty is None:
            raise ValueError(
                "a non-default initial joint tolerance needs frozen evidence provenance"
            )
        return self


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def physics_failures(report: dict, limits: dict, joint_limit: float) -> list[str]:
    """Physical acceptance is independent of the amount of imagery captured."""
    failures = []
    from arise.rsi.evidence import physical_constraints

    facts = physical_constraints(report)
    for name in ("legal_control", "no_hidden_binding"):
        if facts[name] is not True:
            failures.append(f"{name}: native evidence missing or failed")
    if not report.get("task_outcome", {}).get("success"):
        failures.append("task predicate did not succeed")
    if report.get("pose_injections_after_reset") != 0:
        failures.append("runtime object state audit missing or failed")
    if not report.get("contact_measurement_active"):
        failures.append("native contact measurements missing")
    for name in ("solver_settings", "rigid_body_ccd"):
        if report.get(name, {}).get("valid") is not True:
            failures.append(f"native {name} unverified")
    drives = report.get("actuator_drive_types", {})
    if not drives or any(v.get("valid") is not True for v in drives.values()):
        failures.append("loaded drive protocol unverified")
    duration, source = report.get("duration_s"), report.get("source_duration_s")
    if (
        duration is None
        or source is None
        or not np.isfinite([duration, source]).all()
        or duration < source
        or report.get("diagnostic_until_s") is not None
        or facts["full_replay"] is not True
    ):
        failures.append("physical timeline is incomplete")
    penetration = report.get("contact_penetration_max_m")
    if (
        penetration is None
        or not np.isfinite(penetration)
        or penetration > limits["persistent_penetration_m"]
    ):
        failures.append("contact penetration exceeds frozen solid-thickness limit")
    rmse = np.asarray(report.get("joint_rmse_rad", []), float)
    if not rmse.size or not np.isfinite(rmse).all() or rmse.max() > joint_limit:
        failures.append("measured joint tracking exceeds development protocol")
    return failures


class StagedBenchmark(NativeBenchmark):
    """Host-owned stage gates, dependency invalidation and bounded repair subproblems."""

    def __init__(self, config, root, evaluator=None):
        if config.workflow is None or config.development_access is None:
            raise ValueError("development workflow requires policy and episode-access registry")
        super().__init__(config, root, evaluator)
        self.workflow = read_contract(config.workflow, WorkflowPolicy)
        reference_path = (config.workflow.parent / self.workflow.reference).resolve()
        self.reference_path = reference_path
        self.reference = read_contract(reference_path, LocalizationReference)
        self.mask_path = (reference_path.parent / self.reference.masks).resolve()
        if digest(self.mask_path) != self.reference.masks_sha256:
            raise ValueError("initial reference masks changed")
        group = self.frozen.batch["groups"][config.group]
        if group["fit"] != [self.template.case] or (
            self.workflow.scope == "development" and (group.get("validation") or group.get("test"))
        ):
            raise ValueError("a development pilot has one declared fitting episode and no holdouts")
        if self.workflow.scope == "benchmark" and not (
            group.get("test")
            and (group.get("validation") or config.selection_mode == "fitting-only")
        ):
            raise ValueError("benchmark workflow requires independent validation and final test")
        if self.reference.episode != self.template.case:
            raise ValueError("localization reference belongs to another episode")
        if not isinstance(self.frozen.evaluate, NativeEvaluator) and evaluator is None:
            raise ValueError("staged workflow requires a phase-capable evaluator")
        # These references become part of both the resume identity and outer protected set.
        for path in (reference_path, self.mask_path):
            self.frozen.frozen[str(path)] = digest(path)
        self.camera_reference_path = (
            (config.workflow.parent / self.workflow.camera_reference).resolve()
            if self.workflow.camera_reference
            else None
        )
        if self.camera_reference_path is not None:
            self.frozen.frozen[str(self.camera_reference_path)] = digest(self.camera_reference_path)
            from arise.domain.protocol import CameraMaskReference
            from arise.reconstruction.camera_evidence import read_reference

            camera_plan = read_reference(self.camera_reference_path)
            if isinstance(camera_plan, CameraMaskReference):
                self.frozen.frozen[str(camera_plan.masks)] = digest(camera_plan.masks)
        self.frozen.identity = fingerprint([self.frozen.identity, self.frozen.frozen])[:16]
        self.records: dict[str, dict] = {}
        self.stack: list[dict] = []
        self.serial = 0
        self.last = {}
        self.best_visual = None
        self.candidate_evidence = {}
        self.focus = "calibration"

    @property
    def stage(self) -> str:
        if self.workflow.progression == "feedback":
            return getattr(self, "focus", "calibration")
        return next((s for s in STAGES if not self.records.get(s, {}).get("passed")), "appearance")

    def select_focus(self, stage: Stage):
        if self.workflow.progression != "feedback":
            raise ValueError("explicit feedback focus requires continuous progression")
        self.focus = stage

    @property
    def assessment_stages(self) -> tuple[str, ...]:
        """Stages this assessment may enter after candidate dependency invalidation."""
        return (
            STAGES[STAGES.index(self.stage) :]
            if self.workflow.automatic_stages and self.workflow.progression == "legacy-stages"
            else (self.stage,)
        )

    def prepare(self, source: Path, *, initial_state: Path | None = None):
        """Invalidate dependencies before the controller assigns a stage-specific route budget."""
        self.frozen.assert_frozen()
        self._candidate(source, initial_state)

    def agent_brief(self) -> dict:
        """Only structured fitting feedback is supplied to the coding service by default."""
        return {
            "group": self.config.group,
            "baseline_scene": str(self.config.scene),
            "baseline_candidate": candidate_fingerprint(self.config.scene),
            "baseline_scene_sha256": digest(self.config.scene),
            "initial_state": str(self.config.initial_states[self.template.case]),
            "local_tool_recipes": {
                k: str(v)
                for k, v in self.config.resources.items()
                if k.startswith("recipe_") or k.startswith("summary_")
            },
            "task": self.template.task.model_dump(mode="json"),
            "workflow": self.workflow.model_dump(mode="json", exclude={"reference"}),
            "stage": self.stage,
            "repair_stack": self.stack,
            "replay_source": self.config.replay_source,
            "actuator_search": [s.model_dump(mode="json") for s in self.config.actuator_search],
            "numerical_search": self.config.numerical_search.model_dump(mode="json")
            if self.config.numerical_search
            else None,
            "gripper_source": self.config.gripper_source,
            "evidence_access": (
                "Read repository source, baseline scene, initial-state YAML and owned job outputs. "
                "Only explicitly host-staged fitting RGB may be reviewed when image policy "
                "permits it. Do not read original videos, masks or full control arrays. "
                "Local host tools own those inputs. Derived "
                "fit_feedback is permitted. No central ledger, assessment folders or holdouts."
            ),
            "acceptance": (
                "Quality targets are feedback. Select target_stage on assess to answer the "
                "next useful question; calibration/physics/appearance do not unlock one another. "
                "Full replay and policy batches are sparse, explicitly budgeted choices. "
                "Keep task, evidence, shared world and execution integrity fixed."
                if self.workflow.progression == "feedback"
                else "Legacy staged regression; not the default reconstruction workflow."
            ),
        }

    def snapshot(self) -> dict:
        return {
            "identity": self.frozen.identity,
            "records": self.records,
            "stack": self.stack,
            "serial": self.serial,
            "last": self.last,
            "previous": getattr(self, "previous", {}),
            "best_visual": getattr(self, "best_visual", None),
            "candidate_evidence": getattr(self, "candidate_evidence", {}),
            "focus": getattr(self, "focus", "calibration"),
        }

    def restore(self, state):
        if state["identity"] != self.frozen.identity:
            raise ValueError("resumed workflow implementation or evidence changed")
        self._verify_records(state["records"])
        self.records, self.stack = state["records"], state["stack"]
        self.serial, self.last = state["serial"], state["last"]
        self.previous = state.get("previous", {})
        self.best_visual = state.get("best_visual")
        self.candidate_evidence = state.get("candidate_evidence", {})
        self.focus = state.get("focus", "calibration")

    @staticmethod
    def _verify_records(records):
        for record in records.values():
            for path, sha in record.get("artifacts", {}).items():
                if not Path(path).is_file() or digest(Path(path)) != sha:
                    raise ValueError("checkpoint native evidence changed or disappeared")

    def _candidate(self, source: Path, initial_state: Path | None):
        scene = read_contract(source, SceneSpec)
        self.guard(scene)
        state_path = initial_state or self.config.initial_states[self.template.case]
        state = read_contract(state_path, EpisodeState)
        if state.version != "episode-state-2" or state.episode != scene.case:
            raise ValueError("staged RSI needs a station-bound initial state for this episode")
        if state.reference_sha256 != digest(self.reference_path):
            raise ValueError("initial state was not fitted to the frozen initial observations")
        if state.context_instances != self.reference.context_instances:
            raise ValueError("initial state omits declared support/context identities")
        initialized = apply_episode_state(scene, state)
        if initialized.robots != scene.robots or initialized.instances != scene.instances:
            raise ValueError(
                "candidate scene must exactly apply its declared episode initial state"
            )
        geometry = station_signature(scene, state.context_instances)
        physics = fingerprint(
            {
                "station": geometry,
                "state": digest(state_path),
                "robot_asset": digest(self.config.robot_asset),
                "assets": [
                    a.model_dump(
                        mode="json",
                        include={
                            "name",
                            "physics",
                            "collision",
                            "enable_ccd",
                            "collision_cooking",
                        },
                    )
                    for a in scene.assets
                ],
                "robots": [r.model_dump(mode="json") for r in scene.robots],
                "solver": scene.solver.model_dump(mode="json"),
                "dt": scene.physics_dt_s,
            }
        )
        signatures = {
            "calibration": fingerprint([geometry, digest(state_path), digest(self.reference_path)]),
            "physics": physics,
            "appearance": fingerprint([scene.model_dump(mode="json"), physics]),
        }
        signatures["appearance"] = fingerprint([candidate_fingerprint(source), physics])
        for stage in STAGES:
            if self.records.get(stage, {}).get("signature") != signatures[stage]:
                self.records.pop(stage, None)
        return scene, signatures

    def _localization(self, scene, result):
        import cv2

        reference = self.reference
        images = np.load(Path(result["directory"]) / "inspect.npz", allow_pickle=False)
        masks = np.load(self.mask_path, allow_pickle=False)
        assets = {a.name: a for a in scene.assets}
        instances = {i.name: i for i in scene.instances}
        sensors = {s.name: s for s in scene.sensors}
        observations, failures = [], []
        if {o.sensor for o in reference.observations} != set(sensors):
            raise ValueError("initial localization must constrain every declared camera")
        from arise.domain.protocol import ObjectCatalog
        from arise.reconstruction.state import observed_robot_initial_state

        bundle = self.frozen.evaluate.recording(self.episodes[scene.case], scene.case)
        for stream in bundle.streams:
            if stream.kind == "rgb" and reference.source_sha256.get(stream.name) != digest(
                stream.resource
            ):
                raise ValueError("localization source video hash differs from the frozen reference")
        for robot in scene.robots:
            state = observed_robot_initial_state(robot, bundle)
            q = [
                *(state.joints_rad[n] for n in robot.joints),
                *(state.gripper[n] for n in robot.gripper_channels),
            ]
            if not np.allclose(
                q[: len(robot.joints)],
                robot.initial_joint_rad,
                atol=self.workflow.initial_joint_tolerance_rad,
                rtol=0,
            ) or not np.allclose(q[len(robot.joints) :], robot.initial_gripper, atol=1e-7, rtol=0):
                failures.append(f"{robot.name}: initial channels differ from first measured state")
        catalog = audit_catalog(
            scene, bundle, read_contract(self.config.catalogs[scene.case], ObjectCatalog)
        )
        errors = dict(result["report"].get("initial_state_errors", {}))
        if "reset_gripper_max_si" not in errors and "reset_gripper_max_m" in errors:
            errors["reset_gripper_max_si"] = errors["reset_gripper_max_m"]
        for name, limit in (
            ("reset_joint_max_rad", 1e-5),
            ("reset_gripper_max_si", 1e-5),
            ("camera_position_max_m", 1e-5),
            ("camera_rotation_max_rad", 1e-5),
        ):
            error = errors.get(name)
            if error is None or not np.isfinite(error) or error > limit:
                failures.append(f"native {name}: requested initial state was not delivered")
        for observation in reference.observations:
            sensor, name = observation.sensor, observation.instance
            target = masks[observation.mask]
            w, h = sensors[sensor].resolution
            if target.dtype != bool or target.shape != (h, w) or not target.any():
                raise ValueError("localization masks must be nonempty native-resolution booleans")
            if name in images["instances"]:
                index = list(images["instances"]).index(name) + 1
                rendered = images[f"instances_{sensor}"] == index
            else:
                asset = assets[instances[name].asset]
                label = asset.semantic_class or asset.name
                if sum((a.semantic_class or a.name) == label for a in scene.assets) != 1:
                    raise ValueError("ambiguous static reference needs per-instance native labels")
                index = list(images["classes"]).index(label) + 1
                rendered = images[f"labels_{sensor}"] == index
            distance = cv2.distanceTransform((~rendered).astype("uint8"), cv2.DIST_L2, 5)
            positive = float(distance[target].mean()) if rendered.any() else float(max(w, h))
            item = {"sensor": sensor, "instance": name, "positive_mean_px": positive}
            if observation.visibility == "silhouette":
                inverse = cv2.distanceTransform((~target).astype("uint8"), cv2.DIST_L2, 5)
                boundary = positive + (float(inverse[rendered].mean()) if rendered.any() else w)
                iou = float((target & rendered).sum() / (target | rendered).sum())
                item.update(iou=iou, symmetric_mean_px=boundary)
                supported_iou = iou
                if observation.uncertainty_px:
                    from arise.reconstruction.calibration import silhouette_support_iou

                    supported_iou = silhouette_support_iou(
                        target, rendered, observation.uncertainty_px
                    )
                    item.update(
                        support_iou=supported_iou,
                        source_boundary_uncertainty_px=observation.uncertainty_px,
                        reference_protocol=reference.version,
                    )
                passed = (
                    supported_iou is not None
                    and supported_iou >= self.workflow.silhouette_iou_min
                    and boundary <= self.workflow.boundary_mean_max_px
                )
            else:
                passed = positive <= self.workflow.positive_mean_max_px
            item["passed"] = bool(passed)
            observations.append(item)
            if not passed:
                failures.append(f"{sensor}/{name}: initial {observation.visibility} mismatch")
        return {
            "observations": observations,
            "object_catalog": catalog,
            "failures": failures,
            "initial_state_reference": {
                "joint_tolerance_rad": self.workflow.initial_joint_tolerance_rad,
                "uncertainty": self.workflow.initialization_uncertainty.model_dump(mode="json")
                if self.workflow.initialization_uncertainty
                else None,
            },
            "scope": "coarse initial localization and native optics; rig/shape remain estimated",
        }

    def __call__(self, source: Path, directory: Path, *, initial_state: Path | None = None):
        import copy

        from arise.rsi.progress import research_progress
        from arise.rsi.reward import summarize_metrics

        if self.workflow.progression == "feedback" or not self.workflow.automatic_stages:
            result = self._assess_stage(source, directory, initial_state=initial_state)
            self.candidate_evidence[candidate_fingerprint(source)] = copy.deepcopy(self.records)
            return result
        accumulated, checks, previews = {}, [], []
        for index in range(3 + self.workflow.physics_repeats):
            stage = self.stage
            result = self._assess_stage(
                source, directory / f"{index:02d}-{stage}", initial_state=initial_state
            )
            accumulated.update(result["fit_feedback"])
            previews.extend(result.get("review_images", []))
            result["review_images"] = list(dict.fromkeys(previews))
            checks.append(
                {
                    "stage": stage,
                    "passed": result["stage_passed"],
                    "run": result["fit_feedback"].get("run"),
                }
            )
            result["fit_feedback"] = {**accumulated, "automatic_checks": checks}
            if result.get("validation_outcome") == "execution_error" and accumulated.get(
                "physical"
            ):
                # A later tool failure cannot erase an earlier native verdict in this call.
                result["reconstruction_valid"] = True
            # The returned stage may fail after earlier checks established new facts.
            # Report the accumulated evidence without changing any stage/task verdict.
            metrics, hard = summarize_metrics(result, 0)
            result["research_progress"] = research_progress(metrics, hard)
            failed = bool(result["fit_feedback"].get("failures"))
            if failed or not result["reconstruction_valid"] or stage == "appearance":
                self.candidate_evidence[candidate_fingerprint(source)] = copy.deepcopy(self.records)
                return result
            if stage == "physics" and not result["stage_passed"]:
                continue  # Fixed repeat verification needs no new coding decision.
            if not result["stage_passed"]:
                self.candidate_evidence[candidate_fingerprint(source)] = copy.deepcopy(self.records)
                return result
        raise RuntimeError("automatic fixed checks exceeded the staged protocol")

    def finalize_best(self, source: Path, directory: Path, *, initial_state: Path | None = None):
        """Full fitting capture only; the study owns independent selection/final sources."""
        from arise.rsi.reward import evaluate_reward, summarize_metrics
        from arise.runtime.store import Store

        self._candidate(source, initial_state)
        saved = self.candidate_evidence.get(candidate_fingerprint(source), self.records)
        self._verify_records(saved)
        episode = self.episodes[self.template.case]
        scene = read_contract(source, SceneSpec)
        directory.mkdir(parents=True, exist_ok=True)
        capture = directory / "capture.json"
        identity = {
            "scene": digest(source),
            "initial_state": digest(initial_state) if initial_state else None,
            "frozen": self.frozen.identity,
        }
        if capture.is_file():
            cached = json.loads(capture.read_text())
            if cached["identity"] != identity:
                raise ValueError("reserved capture inputs changed")
            result = cached["result"]
            self._verify_records({"capture": result})
        else:
            result = self.frozen.evaluate.phase(
                scene, episode, directory, "appearance", frames=None, capture_buffers=True
            )
            if result["valid"]:
                capture.write_text(json.dumps({"identity": identity, "result": result}, indent=2))
        if not result["valid"]:
            return {"complete": False, "research_complete": False, "failure": result}
        visual = self.frozen.evaluate.score(
            episode,
            directory,
            diagnostic=False,
            views=tuple(s.name for s in scene.sensors),
            identity=scene.case,
        )
        feedback = {
            "physical": result["report"],
            "visual": visual,
            "fit_feedback": saved.get("calibration", {}).get("source_evidence", {}),
            "repeatability_verified": saved.get("physics", {}).get("passed") is True,
        }
        import time

        elapsed = time.time() - self.study_started_unix_s
        metrics, hard = summarize_metrics(feedback, elapsed)
        full = {
            "valid": True,
            "complete_task_success": hard["task_success"] is True,
            "physical": result["report"],
            "visual": visual,
        }
        failures = completion_failures(full, self.frozen.policy, self.physical_limits(scene))
        hard["all_views"] = visual.get("all_views") is True and set(visual.get("views", {})) == {
            s.name for s in scene.sensors
        }
        hard["visual_pass"] = (
            not visual_failures(visual, self.frozen.policy, self.physical_limits(scene))
            if hard["all_views"]
            else None
        )
        reward = evaluate_reward(metrics, hard, self.study_reward_policy)
        for fact in ("source_supported", "repeatability_verified", "all_views"):
            if hard.get(fact) is not True:
                failures.append(fact + " missing or failed")
        from arise.rsi.progress import observable_reward, research_progress

        observable = observable_reward(metrics, hard, self.study_reward_policy)
        observable_failures = list(failures)
        if not observable["eligible"] or observable["reward"] is None:
            observable_failures.append("observable gated quality missing or failed")
        if hard.get("geometry_verified") is not True:
            failures.append("geometry_verified missing or failed")
        if not reward["eligible"] or reward["reward"] is None:
            failures.append("final gated quality missing or failed")

        evaluation = {
            "complete": not failures,
            "observable_reconstruction_complete": not observable_failures,
            "observable_reward": observable,
            "observable_scope": observable["scope"],
            "observable_failures": observable_failures,
            "geometry_verified": hard.get("geometry_verified"),
            "research_progress": research_progress(metrics, hard),
            "physical_task_success": hard["task_success"],
            "visual_pass": hard["visual_pass"],
            "policy_ready": None,
            "research_complete": True,
            "scene": str(source),
            "initial_state": str(initial_state) if initial_state else None,
            "run": result["run"],
            "metrics": metrics,
            "hard_constraints": hard,
            "reward": reward,
            "target_failures": failures,
            "directory": str(directory),
            "scope": "complete fitting capture; independent sources remain study-owned",
        }
        with Store(self.frozen.root / "ledger.sqlite") as store:
            store.event(self.study_experiment, "scene_final_evaluation", evaluation)
        return evaluation

    def _assess_stage(self, source: Path, directory: Path, *, initial_state: Path | None = None):
        self.frozen.assert_frozen()
        scene, signatures = self._candidate(source, initial_state)
        stage = self.stage
        episode = self.episodes[scene.case]
        evaluate = self.frozen.evaluate.phase
        feedback, artifacts, passed = {}, {}, False
        previews = []
        quality_improved = False
        execution_failed = False
        # Host-owned: a completed optics process alone never compares a reconstruction.
        reconstruction_valid = False
        if stage == "calibration":
            optics = evaluate(scene, episode, directory / "optics", "optics")
            artifacts.update(optics.get("artifacts", {}))
            if optics["valid"] and optics["report"].get("accepted"):
                inspect = evaluate(scene, episode, directory / "initial", "inspect")
                artifacts.update(inspect.get("artifacts", {}))
                if inspect["valid"]:
                    cameras = getattr(self, "review_cameras", ())
                    if cameras:
                        from arise.rendering.media import initial_review

                        preview = Path(inspect["directory"]) / "review.jpg"
                        initial_review(
                            self.frozen.evaluate.recording(episode, scene.case),
                            Path(inspect["directory"]) / "inspect.npz",
                            cameras,
                            preview,
                        )
                        previews.append(str(preview))
                    feedback = self._localization(scene, inspect)
                    feedback["native_projection_verified"] = True
                    feedback["initial_state_verified"] = not feedback["failures"]
                    reconstruction_valid = True
                    passed = not feedback["failures"]
                    feedback["runs"] = [optics["run"], inspect["run"]]
                    if self.camera_reference_path is not None:
                        camera = self.frozen.evaluate.camera_evidence(
                            scene,
                            episode,
                            directory / "camera-evidence",
                            self.camera_reference_path,
                            self.workflow.multiframe_rmse_max_px,
                        )
                        artifacts.update(camera["artifacts"])
                        feedback["runs"].append(camera["run"])
                        feedback["multiframe"] = camera["report"]
                        execution_failed = not camera["valid"]
                        if not camera["valid"] or not camera["report"].get("accepted"):
                            feedback["failures"].append("multi-time camera evidence failed")
                        passed = (
                            passed and camera["valid"] and camera["report"].get("accepted", False)
                        )
                    else:
                        feedback["calibration_scope"] = "coarse localization only"
                else:
                    execution_failed = True
                    feedback = {
                        "failures": ["native initial inspection failed"],
                        "run": inspect["run"],
                        "native_results": [inspect],
                    }
            else:
                execution_failed = not optics["valid"]
                feedback = {
                    "failures": ["native delivered camera projection failed"],
                    "native_projection_verified": optics.get("report", {}).get("accepted")
                    if optics["valid"]
                    else None,
                    "run": optics["run"],
                    "native_results": [optics],
                }
        else:
            capture_physics = (
                stage == "physics"
                and self.workflow.diagnostic_physics_rgb
                and not self.records.get("physics", {}).get("successful_runs")
            )
            frames = self.workflow.candidate_appearance_frames
            retained = self.records.get(stage, {})
            native = retained.get("native_result") if stage == "appearance" else None
            if native is not None:
                # A scoring retry consumes the same signature-bound, verified replay.
                self._verify_records({stage: retained})
                result = native
            else:
                result = evaluate(
                    scene,
                    episode,
                    directory,
                    "appearance" if capture_physics else stage,
                    frames=(self.workflow.diagnostic_frames if capture_physics else frames)
                    if capture_physics or frames is not None
                    else None
                    if self.workflow.goal == "appearance"
                    else self.workflow.diagnostic_frames,
                )
            artifacts.update(result.get("artifacts", {}))
            if result["valid"]:
                physical = result["report"]
                failures = physics_failures(
                    physical, self.physical_limits(scene), self.workflow.joint_rmse_max_rad
                )
                from arise.simulation.diagnostics import diagnose

                feedback = {
                    "run": result["run"],
                    "failures": failures,
                    "physical": {
                        k: physical[k]
                        for k in (
                            "task_outcome",
                            "duration_s",
                            "source_duration_s",
                            "joint_rmse_rad",
                            "contact_penetration_max_m",
                            "pose_injections_after_reset",
                            "capture_mode",
                            "legal_control",
                            "binding_audit",
                            "collision_cooking",
                            "asset_collision_boundaries",
                            "task_collision_instances",
                            "execution_audit",
                            "gripper_rmse_normalized",
                        )
                        if k in physical
                    },
                    "diagnosis": diagnose(
                        Path(result["directory"]) / "scene.yaml", Path(result["directory"])
                    ),
                }
                feedback["physical"]["run"] = result["run"]
                if stage == "physics":
                    old = self.records.get("physics", {})
                    successes = list(old.get("successful_runs", [])) if not failures else []
                    if not failures and result["run"] not in successes:
                        successes.append(result["run"])
                    feedback["successful_runs"] = successes
                    feedback["required_successes"] = self.workflow.physics_repeats
                    artifacts = {**old.get("artifacts", {}), **artifacts}
                    passed = len(successes) >= self.workflow.physics_repeats
                    feedback["repeatability_verified"] = passed
                    # RGB capture is optional diagnosis. Perceptual scoring belongs to
                    # appearance, after the fixed legal-reset physics repeats succeed.
                    if capture_physics:
                        feedback["visual_scope"] = "RGB diagnosis only; perceptual scoring deferred"
                else:
                    feedback["repeatability_verified"] = (
                        self.records.get("physics", {}).get("passed") is True and not failures
                    )
                    if failures and self.workflow.progression == "legacy-stages":
                        # Failed physics takes priority; do not queue appearance scoring.
                        self.records.pop("physics", None)
                    else:
                        capture_directory = Path(result["directory"])
                        try:
                            visual = self.frozen.evaluate.score(
                                episode,
                                capture_directory,
                                diagnostic=frames is not None or self.workflow.goal != "appearance",
                                views=tuple(s.name for s in scene.sensors),
                                identity=scene.case,
                            )
                            artifacts[str((capture_directory / "visual.yaml").resolve())] = digest(
                                capture_directory / "visual.yaml"
                            )
                        except (ValueError, OSError, RuntimeError) as error:
                            execution_failed = True
                            feedback["scoring_error"] = str(error)[:1500]
                            feedback["visual_scope"] = "unavailable; native replay retained"
                        else:
                            feedback["visual"] = visual
                            if not failures:
                                from arise.rsi.comparison import compare

                                measured = {
                                    "valid": True,
                                    "physical": physical,
                                    "visual": visual,
                                    "task_success": physical["task_outcome"]["success"],
                                    "joint_rmse_rad": float(np.max(physical["joint_rmse_rad"])),
                                }
                                previous = getattr(self, "best_visual", None)
                                if previous is not None:
                                    change = compare(previous, measured, self.frozen.policy)
                                    quality_improved = change["improved"]
                                    feedback["quality_comparison"] = change
                                if previous is None or quality_improved:
                                    self.best_visual = measured
                            feedback["visual_scope"] = (
                                "diagnostic; frozen final fidelity targets unchanged"
                            )
                            # Keyframes provide sampled diagnosis, not dense all_views
                            # coverage or visual certification.
                            views = visual.get("views", {})
                            clocks_valid = set(views) == {s.name for s in scene.sensors} and all(
                                v.get("clock_error_max_s", float("inf"))
                                <= self.physical_limits(scene)["command_time_error_s"]
                                for v in views.values()
                            )
                            passed = (
                                not failures
                                and visual.get("all_declared_views_sampled", False)
                                and clocks_valid
                            )
                            if self.workflow.goal == "appearance" and frames is None:
                                full = {
                                    "valid": True,
                                    "complete_task_success": True,
                                    "physical": physical,
                                    "visual": visual,
                                }
                                feedback["failures"] = completion_failures(
                                    full, self.frozen.policy, self.physical_limits(scene)
                                )
                                passed = not feedback["failures"]
                                feedback["visual_pass"] = passed
                                feedback["visual_scope"] = (
                                    "complete fitting timeline; not independent validation"
                                )
                reconstruction_valid = True
            else:
                execution_failed = True
                feedback = {
                    "failures": ["native job failed"],
                    "run": result["run"],
                    "native_results": [result],
                }
                if stage == "physics":
                    # A missing result cannot revoke an earlier measured legal repeat.
                    old = self.records.get("physics", {})
                    artifacts = {**old.get("artifacts", {}), **artifacts}
                    feedback["successful_runs"] = list(old.get("successful_runs", []))
        if stage != "calibration" and self.records.get("calibration", {}).get("passed"):
            feedback = {**self.records["calibration"].get("source_evidence", {}), **feedback}
        self.serial += 1
        self.records[stage] = {
            "signature": signatures[stage],
            "passed": passed,
            "artifacts": artifacts,
            "successful_runs": feedback.get("successful_runs", []),
            "serial": self.serial,
            "source_evidence": {
                key: feedback[key]
                for key in ("native_projection_verified", "initial_state_verified", "multiframe")
                if key in feedback
            }
            if stage == "calibration"
            else {},
        }
        if stage == "appearance" and execution_failed and reconstruction_valid:
            self.records[stage]["native_result"] = result
        result = {
            "complete": False,
            "review_images": previews,
            "development_only": True,
            "assessed_stage": stage,
            # A completed negative gate is a validation; a missing native result is not.
            # A successful first physical repeat is pending, not a failed hypothesis.
            "validation_outcome": (
                "execution_error"
                if execution_failed
                else "passed"
                if passed
                else "failed"
                if feedback.get("failures") or stage != "physics"
                else "pending"
            ),
            "reconstruction_valid": reconstruction_valid,
            "stage": self.stage,
            "stage_passed": passed,
            "quality_improved": quality_improved,
            "improved": passed or bool(feedback.get("successful_runs")),
            "scene_sha256": digest(source),
            "initial_state_sha256": digest(
                initial_state or self.config.initial_states[self.template.case]
            ),
            "fit_feedback": feedback,
        }
        from arise.rsi.progress import research_progress
        from arise.rsi.reward import summarize_metrics

        metrics, hard = summarize_metrics(result, 0)
        result["research_progress"] = research_progress(metrics, hard)
        self.last = result
        return result

    def repair(self, stage: Stage, rationale: str):
        if len(self.stack) >= self.workflow.max_depth:
            raise ValueError("bounded RSI repair depth exceeded")
        if self.workflow.progression == "legacy-stages" and STAGES.index(stage) > STAGES.index(
            self.stage
        ):
            raise ValueError("repair cannot skip an unmet upstream stage")
        self.stack.append({"stage": stage, "goal": rationale, "entered_serial": self.serial})
        self.focus = stage
        for name in STAGES[STAGES.index(stage) :]:
            self.records.pop(name, None)
        return {
            "complete": False,
            "improved": True,
            "stage": self.stage,
            "repair_stack": self.stack.copy(),
        }

    def return_repair(self, source, *, initial_state=None):
        if not self.stack:
            raise ValueError("no open RSI repair subproblem")
        self._candidate(source, initial_state)
        frame = self.stack[-1]
        record = self.records.get(frame["stage"], {})
        if (
            self.workflow.progression == "legacy-stages" and not record.get("passed")
        ) or record.get("serial", 0) <= frame["entered_serial"]:
            raise ValueError("return requires fresh host verification of the exact repair result")
        self.stack.pop()
        return {
            "complete": False,
            "improved": True,
            "stage": self.stage,
            "repair_returned": frame,
            "repair_stack": self.stack.copy(),
        }

    def backtrack(self, rationale: str):
        """Abandon a failed child without accepting it, so an upstream hypothesis can change."""
        if not self.stack:
            raise ValueError("no open RSI repair subproblem to backtrack")
        frame = self.stack.pop()
        for stage in STAGES[STAGES.index(frame["stage"]) :]:
            self.records.pop(stage, None)
        return {
            "complete": False,
            "improved": False,
            "stage": self.stage,
            "backtracked": {**frame, "reason": rationale},
            "repair_stack": self.stack.copy(),
        }

    def finish(self, source: Path, directory: Path, *, initial_state: Path | None = None):
        self.frozen.assert_frozen()
        self._candidate(source, initial_state)
        self._verify_records(self.records)
        if self.workflow.progression == "feedback":
            return {
                "complete": False,
                "workflow_complete": True,
                "research_complete": True,
                "scene": str(source),
                "initial_state": str(initial_state) if initial_state else None,
                "scene_sha256": digest(source),
                "quality_deficits": [
                    s for s in STAGES if not self.records.get(s, {}).get("passed")
                ],
                "evidence": self.records,
                "scope": "runnable candidate retained; quality targets are separate observations",
            }
        if self.stack:
            raise ValueError("return verified repair subproblems before finishing")
        ready = all(self.records.get(s, {}).get("passed") for s in STAGES)
        if ready and self.workflow.scope == "benchmark":
            selection = super().__call__(source, directory / "selection")
            if not selection["fit_validation_passed"]:
                return selection
            return super().finish(source, directory / "final")
        return {
            "complete": False,
            "workflow_complete": ready,
            "development_only": True,
            "stage": self.stage,
            "scene_sha256": digest(source),
            "reason": "repeatable physics and all-camera appearance diagnosis recorded"
            if ready
            else "required stage evidence missing; full appearance remains uncertified",
        }
