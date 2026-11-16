"""Bounded reconstruction search and separately gated reusable-method publication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import yaml

from arise.adapters.backends.robodojo import (
    compile_bundle,
    runtime_inputs,
    scene_inputs,
    snapshot,
)
from arise.adapters.datasets import read_episode
from arise.domain.contracts import SceneSpec, read_contract, write_contract
from arise.rsi.config import LoopConfig
from arise.runtime.capabilities import Registry
from arise.runtime.jobs import JobSpec, Runner
from arise.runtime.provenance import digest


def execution_references(config):
    """Name the replay reference separately from the commands used to identify the plant."""
    from arise.domain.contracts import ExecutionProfiles

    commands = getattr(config, "replay_source", None)
    replay = commands
    if path := getattr(config, "execution_profiles", None):
        replay = (
            next(
                p.replay_source
                for p in read_contract(path, ExecutionProfiles).profiles
                if p.name == "replay"
            )
            or commands
        )
    return {
        "replay_arm": replay,
        "replay_gripper": getattr(config, "gripper_source", None) or replay,
        "plant_command_source": commands,
        "scope": "Separate R, C and policy references; verify native target_sources",
    }


def requested_scene_fingerprint(scene: SceneSpec) -> str:
    return hashlib.sha256(
        json.dumps(scene.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()


def recorded_initial_state(template: SceneSpec, episode: Path, models: Path) -> SceneSpec:
    """A new episode requires explicit object evidence or a registered initializer."""
    if episode.name != template.case:
        raise ValueError("provide independent initial_states or an evidence-based initializer")
    return template


class Evaluator(Protocol):
    def __call__(self, scene: SceneSpec, episode: Path, directory: Path) -> dict: ...


class NativeEvaluator:
    def __init__(self, config: LoopConfig, runner: Runner):
        self.config, self.runner = config, runner
        self.isaac = Registry.load(config.tools).capabilities["isaac"]

    def recording(self, episode: Path, identity: str):
        path = self.config.recording_bindings.get(identity)
        bundle = read_episode(episode, bindings=path)
        if bundle.episode != identity:
            raise ValueError("recording identity differs from its frozen case binding")
        return bundle

    def _initial_options(self):
        margin = getattr(self.config, "initial_joint_tolerance_rad", 1e-6)
        return {"initial_joint_tolerance_rad": margin} if margin != 1e-6 else {}

    def _replay_configuration(self, scene, profile_name="replay"):
        path = getattr(self.config, "execution_profiles", None)
        if not path:
            return scene, self.config.replay_source
        from arise.domain.contracts import (
            ExecutionProfiles,
            apply_execution_profile,
            bind_replay_profile,
        )

        profiles = read_contract(path, ExecutionProfiles)
        selected = profile_name
        if selected == "plant" and not any(p.name == "plant" for p in profiles.profiles):
            selected = "policy"  # Legacy profiles used the policy entry for plant response.
        profile = next(p for p in profiles.profiles if p.name == selected)
        if selected == "replay":
            baseline_path = getattr(self.config, "scene", None)
            baseline = read_contract(baseline_path, SceneSpec) if baseline_path else scene
            profile = bind_replay_profile(baseline, profile)
        return apply_execution_profile(scene, profile), (
            (profile.replay_source or self.config.replay_source)
            if profile_name == "replay"
            else self.config.replay_source
        )

    def recording_environment(self, episode: Path, identity: str) -> dict[str, str]:
        # Pass the selected recording itself. A parent directory is ambiguous for
        # several HDF episodes with the same filename and can select another task.
        environment = {"ARISE_RAW_ROOT": str(episode.resolve())}
        if path := self.config.recording_bindings.get(identity):
            environment["ARISE_EVIDENCE_BINDINGS"] = str(path)
        return environment

    def contact_environment(self) -> dict[str, str]:
        return (
            {"ARISE_CONTACT_SUBJECTS": json.dumps(self.config.contact_subjects)}
            if self.config.contact_subjects
            else {}
        )

    def control_fit(self, recipe: Path, directory: Path, *, defer_if_busy=False) -> dict:
        from arise.domain.control_alignment import read_alignment
        from arise.reconstruction.control_alignment import (
            parameter_values,
            parameterized_scene,
            prior_unit,
        )

        spec = read_alignment(recipe)
        base = read_contract(spec.scene, SceneSpec)
        directory.mkdir(parents=True, exist_ok=False)
        source, output = directory / "prior-scene.yaml", directory / "result.yaml"
        prior = parameterized_scene(base, spec, parameter_values(spec, prior_unit(spec)))
        write_contract(source, prior)
        protocol = directory / "protocol.yaml"
        write_contract(protocol, spec)
        runtime = directory / "runtime"
        snapshot(self.config.robodojo, runtime, self.runner.root / "ledger.sqlite")
        compile_bundle(prior, source, runtime, self.config.robot_asset, **self._initial_options())
        tool = self.isaac.describe()
        result = self.isaac.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                argv=(
                    str(tool.executable),
                    "-u",
                    "-m",
                    "arise.simulation.worker",
                    "control-fit",
                    "--source",
                    str(source),
                    "--output",
                    str(output),
                ),
                inputs=(
                    source,
                    protocol,
                    spec.scene,
                    recipe,
                    *(
                        (recipe.parent / "source-provenance.json",)
                        if (recipe.parent / "source-provenance.json").is_file()
                        else ()
                    ),
                    *(
                        (recipe.parent / "original-scene.yaml",)
                        if (recipe.parent / "original-scene.yaml").is_file()
                        else ()
                    ),
                    *(e.trajectory for e in spec.episodes),
                    *(e.source_record.path for e in spec.episodes if e.source_record),
                    *scene_inputs(prior, self.config.robot_asset),
                    *runtime_inputs(runtime),
                ),
                outputs=(output, directory / "candidate-scene.yaml"),
                gpu=True,
                defer_if_busy=defer_if_busy,
                timeout_s=spec.timeout_s,
                progress_file=directory / "progress.json",
                startup_timeout_s=min(180, spec.timeout_s),
                stall_timeout_s=min(600, spec.timeout_s),
                environment={
                    "ARISE_RUNTIME_ROOT": str(runtime),
                    "ARISE_CONTROL_ALIGNMENT": str(protocol),
                    "ARISE_CONTROL_PROGRESS": str(directory / "progress.json"),
                    "ARISE_LEDGER": str(self.runner.root / "ledger.sqlite"),
                },
            ),
        )
        return {
            "state": result["state"],
            "run": result["id"],
            "error": result.get("error"),
            "execution_started": result.get("execution_started"),
            "report": yaml.safe_load(output.read_text()) if output.is_file() else None,
            "scope": "source-response identification; complete replay and policy feedback separate",
            "candidate_scene": str(directory / "candidate-scene.yaml")
            if (directory / "candidate-scene.yaml").is_file()
            else None,
            "report_path": str(output),
        }

    def recording_inputs(self, bundle) -> tuple[Path, ...]:
        path = self.config.recording_bindings.get(bundle.episode)
        return (*bundle.input_files, *((path,) if path else ()))

    def camera_evidence(
        self, scene, episode, directory, reference, max_rmse_px, *, fit_camera=None, search=None
    ):
        """Run the same frozen multi-time check for tools and stage acceptance."""
        from arise.adapters.robots.description import geometry_models
        from arise.domain.protocol import CameraMaskReference
        from arise.reconstruction.camera_evidence import fitting_frames, read_reference

        plan = read_reference(reference)
        masked = isinstance(plan, CameraMaskReference)
        if fit_camera:
            if not masked:
                raise ValueError("camera fitting requires the frozen source-mask interface")
            fitting_frames(plan, fit_camera)
        directory.mkdir(parents=True, exist_ok=True)
        source, output = directory / "scene.yaml", directory / "camera.yaml"
        write_contract(source, scene)
        models = geometry_models(
            scene, self.config.robot_asset, self.config.models, directory / "geometry-cache"
        )
        bundle = self.recording(episode, scene.case)
        resolved_reference = directory / "reference.resolved.yaml"
        # Preserve the discriminator even when it equals a model default.
        resolved_reference.write_text(yaml.safe_dump(plan.model_dump(mode="json"), sort_keys=False))
        capability = Registry.load(self.config.tools).capabilities[
            "gpu-silhouette" if masked else "python"
        ]
        tool = capability.describe()
        args = [str(tool.executable), "-m", "arise.reconstruction.camera_evidence"]
        for name, value in (
            ("scene", source),
            ("episode", episode),
            ("reference", resolved_reference),
            ("robot-asset", self.config.robot_asset),
            ("models", self.config.models),
            ("output", output),
            ("max-rmse-px", max_rmse_px),
        ):
            args.extend(("--" + name, str(value)))
        if binding := self.config.recording_bindings.get(scene.case):
            args.extend(("--bindings", str(binding)))
        if fit_camera:
            args.extend(
                (
                    "--fit-camera",
                    fit_camera,
                    "--iterations",
                    str(search.iterations),
                    "--max-evaluations",
                    str(search.max_evaluations),
                    "--translation-bound-m",
                    str(search.translation_bound_m),
                    "--rotation-bound-rad",
                    str(search.rotation_bound_rad),
                    "--focal-log-bound",
                    str(search.focal_log_bound),
                )
            )
        anchor_path = None
        if fit_camera and search.support_anchors.get(fit_camera):
            anchor_path = directory / "support-anchors.yaml"
            anchor_path.write_text(
                yaml.safe_dump(
                    [a.model_dump(mode="json") for a in search.support_anchors[fit_camera]]
                )
            )
            args.extend(("--support-anchors", str(anchor_path)))
        inputs = (
            source,
            reference,
            resolved_reference,
            *self.recording_inputs(bundle),
            *scene_inputs(scene, self.config.robot_asset),
            *(p for model in models.values() for p in model.input_files),
        )
        if masked:
            inputs += (plan.masks,)
        if anchor_path is not None:
            inputs += (anchor_path,)
        outputs = (output, *((directory / "candidate.yaml",) if fit_camera else ()))
        result = capability.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                argv=tuple(args),
                inputs=tuple(dict.fromkeys(inputs)),
                outputs=outputs,
                gpu=masked,
                timeout_s=180,
                environment={"ARISE_GEOMETRY_CACHE": str(self.runner.root / "cache/camera-kernels")}
                if masked
                else {},
            ),
        )
        return {
            "valid": result["state"] == "completed",
            "run": result["id"],
            "report": yaml.safe_load(output.read_text()) if result["state"] == "completed" else {},
            "artifacts": {str(output): digest(output)} if output.is_file() else {},
            "error": result.get("error"),
        }

    def initialize(self, scene, episode, directory, reference, plan):
        """Fit episode resets with the existing frame-zero assembly tool, never grasp paths."""
        from arise.adapters.robots.description import geometry_models
        from arise.domain.protocol import LocalizationReference
        from arise.reconstruction.initialization import AssemblyPlan

        read_contract(plan, AssemblyPlan)
        observations = read_contract(reference, LocalizationReference)
        masks = (reference.parent / observations.masks).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        resolved_reference = directory / "reference.resolved.yaml"
        resolved_reference.write_text(
            yaml.safe_dump(
                observations.model_copy(update={"masks": masks}).model_dump(mode="json"),
                sort_keys=False,
            )
        )
        models = geometry_models(
            scene, self.config.robot_asset, self.config.models, directory / "geometry-cache"
        )
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "input-scene.yaml"
        write_contract(source, scene)
        bundle = self.recording(episode, scene.case)
        capability = Registry.load(self.config.tools).capabilities["python"]
        tool = capability.describe()
        argv = [
            str(tool.executable),
            "-c",
            "from arise.rsi.initialization import initialize_main; initialize_main()",
        ]
        for name, value in (
            ("scene", source),
            ("episode", episode),
            ("robot-asset", self.config.robot_asset),
            ("models", self.config.models),
            ("reference", resolved_reference),
            ("reference-origin", reference),
            ("reference-sha256", digest(reference)),
            ("reference-source", json.dumps(str(reference.resolve()))),
            ("plan", plan),
            ("output", directory),
        ):
            argv.extend(("--" + name, str(value)))
        if binding := self.config.recording_bindings.get(scene.case):
            argv.extend(("--bindings", str(binding)))
        result = capability.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                argv=tuple(argv),
                inputs=tuple(
                    dict.fromkeys(
                        (
                            source,
                            reference,
                            resolved_reference,
                            masks,
                            plan,
                            *self.recording_inputs(bundle),
                            *scene_inputs(scene, self.config.robot_asset),
                            *(p for model in models.values() for p in model.input_files),
                        )
                    )
                ),
                outputs=(
                    directory / "scene.yaml",
                    directory / "initial-state.yaml",
                    directory / "report.json",
                ),
                parameters={
                    "phase": "initialization",
                    "case": scene.case,
                    "source_frame": 0,
                    "reference_sha256": digest(reference),
                    "method": "frame-zero-assembly-fit",
                    "cameras": [s.name for s in scene.sensors],
                },
                timeout_s=180,
            ),
        )
        valid = result["state"] == "completed"
        return {
            "valid": valid,
            "run": result["id"],
            "candidate_scene": str(directory / "scene.yaml") if valid else None,
            "initial_state": str(directory / "initial-state.yaml") if valid else None,
            "report": json.loads((directory / "report.json").read_text()) if valid else {},
            "error": result.get("error"),
            "scope": "source-frame0 initialization proposal; native stage assessment required",
        }

    def score(self, episode, directory, *, diagnostic, views, identity):
        from arise.rendering.metrics import score_rollout

        output = directory / "visual.yaml"
        bindings = self.config.recording_bindings.get(identity)
        if not self.config.visual_metrics:
            return score_rollout(
                episode,
                directory,
                output,
                self.config.masks,
                self.config.regions,
                diagnostic=diagnostic,
                reference_views=views,
                bindings=bindings,
                region_roles=self.config.region_roles,
            )
        capability = Registry.load(self.config.tools).capabilities["visual-metrics"]
        tool = capability.describe()
        if len(tool.resources) != 2:
            raise ValueError("visual scorer requires explicit AlexNet and LPIPS linear weights")
        bundle = self.recording(episode, identity)
        inputs = [*self.recording_inputs(bundle), directory / "replay.npz", *tool.resources]
        inputs += (
            [directory / "frames.npz"] if diagnostic else [directory / f"{n}.mp4" for n in views]
        )
        inputs += [p for p in (self.config.masks, directory / "semantic.npz") if p and p.is_file()]
        argv = [
            str(tool.executable),
            "-m",
            "arise.rendering.metrics",
            "--episode",
            str(episode),
            "--rollout",
            str(directory),
            "--output",
            str(output),
            "--alexnet",
            str(tool.resources[0]),
            "--lpips-linear",
            str(tool.resources[1]),
            "--regions",
            json.dumps(self.config.regions),
            "--region-roles",
            json.dumps(self.config.region_roles),
            "--views",
            *views,
        ]
        if diagnostic:
            argv.append("--diagnostic")
        if self.config.masks:
            argv.extend(("--masks", str(self.config.masks)))
        if bindings:
            argv.extend(("--bindings", str(bindings)))
        result = capability.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                timeout_s=600,
                argv=tuple(argv),
                inputs=tuple(inputs),
                outputs=(output, output.with_suffix(".npz")),
            ),
        )
        if result["state"] != "completed":
            raise RuntimeError(f"visual scoring failed: {result['id']}: {result.get('error')}")
        return {**yaml.safe_load(output.read_text()), "evaluation_job": {"run": result["id"]}}

    def phase(
        self,
        scene: SceneSpec,
        episode: Path,
        directory: Path,
        mode: Literal["optics", "inspect", "physics", "appearance"],
        *,
        frames: int | None = 48,
        capture_buffers: bool = False,
        diagnostic_until_s: float | None = None,
        execution_profile: Literal["replay", "plant", "policy"] = "replay",
        capture_contacts: bool = False,
        defer_if_busy: bool = False,
    ) -> dict:
        """Run a registered native phase from a legal reset, without implicit full RGB capture."""
        requested_fingerprint = requested_scene_fingerprint(scene)
        if capture_buffers and (mode != "appearance" or frames is not None):
            raise ValueError("dense buffers require complete appearance capture")
        if capture_contacts and mode not in {"physics", "appearance"}:
            raise ValueError("contact points require a physical replay")
        if diagnostic_until_s is not None and (
            mode != "physics" or not np.isfinite(diagnostic_until_s) or diagnostic_until_s <= 0
        ):
            raise ValueError("a short phase must be an explicit finite positive physics diagnostic")
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "scene.yaml"
        replay_source = self.config.replay_source
        if mode in {"physics", "appearance"}:
            scene, replay_source = self._replay_configuration(scene, execution_profile)
        write_contract(source, scene)
        runtime = directory / "runtime"
        if not self.config.robot_asset.with_suffix(".urdf").is_file():
            raise ValueError("native robot bundle needs its matching URDF material/channel source")
        snapshot(self.config.robodojo, runtime, self.runner.root / "ledger.sqlite")
        compile_bundle(scene, source, runtime, self.config.robot_asset, **self._initial_options())
        bundle = self.recording(episode, scene.case)
        native_mode = mode if mode in {"optics", "inspect"} else "replay"
        output = directory / f"{native_mode}.yaml"
        inputs = (source,) + scene_inputs(scene, self.config.robot_asset) + runtime_inputs(runtime)
        environment = self.contact_environment()
        outputs = (output, output.with_suffix(".npz"))
        if native_mode == "replay":
            outputs += (
                directory / "interaction-colliders.json",
                directory / "interaction-colliders.npz",
            )
            inputs += self.recording_inputs(bundle)
            environment = {
                **environment,
                **self.recording_environment(episode, scene.case),
                "ARISE_REPLAY_SOURCE": replay_source,
                "ARISE_CAPTURE": "1" if mode in {"physics", "appearance"} else "0",
            }
            if capture_contacts:
                environment["ARISE_CAPTURE_CONTACT_POINTS"] = "1"
                outputs += (directory / "contacts.npz",)
            if self.config.gripper_source:
                environment["ARISE_GRIPPER_SOURCE"] = self.config.gripper_source
            if diagnostic_until_s is not None:
                environment["ARISE_DIAGNOSTIC_UNTIL_S"] = str(diagnostic_until_s)
            if mode in {"physics", "appearance"}:
                if mode == "physics" and frames is None and diagnostic_until_s is not None:
                    frames = 12
                outputs += (directory / "semantic.npz", directory / "event-frames.npz")
                if frames is not None:
                    if isinstance(frames, bool) or frames < 2:
                        raise ValueError(
                            "appearance diagnostics need at least two frames per camera"
                        )
                    environment["ARISE_CAPTURE_FRAMES"] = str(frames)
                    outputs += (directory / "frames.npz",)
                else:
                    outputs += tuple(directory / f"{s.name}.mp4" for s in scene.sensors)
                    outputs += (directory / "frames.npz",)
                    if capture_buffers:
                        environment["ARISE_CAPTURE_BUFFERS"] = "1"
        tool = self.isaac.describe()
        result = self.isaac.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                gpu=True,
                inputs=tuple(dict.fromkeys(inputs)),
                outputs=outputs,
                environment={
                    **environment,
                    "ARISE_NATIVE_PROGRESS": str(directory / "progress.json"),
                },
                progress_file=directory / "progress.json",
                defer_if_busy=defer_if_busy,
                startup_timeout_s=300,
                stall_timeout_s=900,
                timeout_s=7200,
                argv=(
                    str(tool.executable),
                    "-u",
                    "-m",
                    "arise.simulation.worker",
                    native_mode,
                    "--source",
                    str(source),
                    "--output",
                    str(output),
                ),
            ),
        )
        if result["state"] != "completed":
            return {
                "valid": False,
                "state": result["state"],
                "execution_started": result.get("execution_started"),
                "run": result["id"],
                "reason": result["state"],
                "error": str(result.get("error") or result["state"])[:1500],
            }
        report = yaml.safe_load(output.read_text())
        return {
            "valid": True,
            "run": result["id"],
            "report": report,
            "requested_scene_fingerprint": requested_fingerprint,
            "captured_scene_sha256": digest(source),
            "directory": str(directory.resolve()),
            "artifacts": {str(p): digest(p) for p in (*outputs, source)},
        }

    def __call__(self, scene: SceneSpec, episode: Path, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        scene, replay_source = self._replay_configuration(scene)
        source, output = directory / "scene.yaml", directory / "replay.yaml"
        write_contract(source, scene)
        runtime = directory / "runtime"
        snapshot(self.config.robodojo, runtime, self.runner.root / "ledger.sqlite")
        compile_bundle(scene, source, runtime, self.config.robot_asset, **self._initial_options())
        bundle = self.recording(episode, scene.case)
        catalog_path = self.config.catalogs.get(bundle.episode)
        catalog = {"verified": False, "reason": "no curated task-object inventory"}
        if catalog_path:
            from arise.domain.protocol import ObjectCatalog
            from arise.reconstruction.catalog import audit_catalog

            catalog = audit_catalog(scene, bundle, read_contract(catalog_path, ObjectCatalog))
        inputs = (source,) + self.recording_inputs(bundle)
        inputs += scene_inputs(scene, self.config.robot_asset)
        inputs += runtime_inputs(runtime)
        if catalog_path:
            inputs += (catalog_path,)
        if self.config.view_protocol:
            inputs += (self.config.view_protocol,)
        tool = self.isaac.describe()
        optics = directory / "optics.yaml"
        probe = self.isaac.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                gpu=True,
                cacheable=True,
                inputs=(source,)
                + scene_inputs(scene, self.config.robot_asset)
                + runtime_inputs(runtime),
                outputs=(optics, optics.with_suffix(".npz")),
                argv=(
                    str(tool.executable),
                    "-u",
                    "-m",
                    "arise.simulation.worker",
                    "optics",
                    "--source",
                    str(source),
                    "--output",
                    str(optics),
                ),
            ),
        )
        projection = yaml.safe_load(optics.read_text()) if probe["state"] == "completed" else None
        if projection is None or not projection["accepted"]:
            return {
                "valid": False,
                "run": probe["id"],
                "reason": "native projection preflight failed",
                "evaluation_completed": projection is not None,
                "projection": projection,
            }
        result = self.isaac.run(
            self.runner,
            JobSpec(
                capability=tool.name,
                version=tool.version,
                gpu=True,
                inputs=tuple(dict.fromkeys(inputs)),
                outputs=(output, output.with_suffix(".npz"), directory / "semantic.npz")
                + tuple(directory / f"{sensor.name}.mp4" for sensor in scene.sensors),
                environment={
                    **self.contact_environment(),
                    **self.recording_environment(episode, scene.case),
                    "ARISE_REPLAY_SOURCE": replay_source,
                    "ARISE_CAPTURE": "1",
                    "ARISE_NATIVE_PROGRESS": str(directory / "progress.json"),
                    **(
                        {"ARISE_GRIPPER_SOURCE": self.config.gripper_source}
                        if self.config.gripper_source is not None
                        else {}
                    ),
                },
                progress_file=directory / "progress.json",
                startup_timeout_s=300,
                stall_timeout_s=900,
                timeout_s=7200,
                argv=(
                    str(tool.executable),
                    "-u",
                    "-m",
                    "arise.simulation.worker",
                    "replay",
                    "--source",
                    str(source),
                    "--output",
                    str(output),
                ),
            ),
        )
        if result["state"] != "completed":
            return {
                "valid": False,
                "evaluation_completed": False,
                "run": result["id"],
                "reason": result["state"],
            }
        physical = yaml.safe_load(output.read_text())
        from arise.adapters.datasets import admitted_views

        reference_views = admitted_views(
            self.config.batch,
            self.config.group,
            tuple(s.name for s in bundle.streams if s.kind == "rgb"),
            self.config.view_protocol,
        )
        visual = self.score(
            episode,
            directory,
            diagnostic=False,
            views=reference_views,
            identity=bundle.episode,
        )
        return {
            "valid": physical["pose_injections_after_reset"] == 0 and visual["selection_complete"],
            "evaluation_completed": True,
            "run": result["id"],
            "projection": projection,
            "projection_run": probe["id"],
            "visual": visual,
            "physical": physical,
            "joint_rmse_rad": float(np.mean(physical["joint_rmse_rad"])),
            "task_success": bool(physical["task_outcome"]["success"]),
            "object_catalog": catalog,
            "object_catalog_sha256": digest(catalog_path) if catalog_path else None,
            "view_protocol_sha256": digest(self.config.view_protocol)
            if self.config.view_protocol
            else None,
            "complete_task_success": bool(
                physical["task_outcome"]["success"] and catalog["verified"]
            ),
            "fidelity_certified": False,
        }
