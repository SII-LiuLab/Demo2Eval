"""Independent native verifier for geometric method packages."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from arise.domain.contracts import Contract, SceneSpec, read_contract

from .geometry import GeometryPlan, execute_plan, execute_prepared


class GeometryCheck(Contract):
    """Host-only source binding for a calibration-method comparison."""

    harness: Path
    group: str
    camera_reference: Path
    camera_search: dict
    workbench: Path
    max_error_px: float = Field(gt=0)
    proposal_kind: Literal["operations", "scene", "either"] = "operations"
    objective: Literal["rig", "initialization", "physics"] = "rig"
    fixed_station: bool = False
    physics: bool = False
    numerical_only: bool = False


class ComponentCheck(Contract):
    """Frozen initial and source-phase comparison, with complete contact behavior when declared."""

    version: Literal["native-source-component-1"] = "native-source-component-1"
    harness: Path
    group: str
    workbench: Path
    images: dict[str, Path] = Field(min_length=1)
    component: Literal["scene", "calibration"] = "scene"
    physics: bool = False
    temporal_samples: int = Field(default=24, ge=4, le=48)


def read_check(reference: Path) -> GeometryCheck | ComponentCheck:
    """Use the same schema selection in cheap admission and native verification."""
    declaration = yaml.safe_load(reference.read_text())
    if not isinstance(declaration, dict):
        raise ValueError("native method reference must be a mapping")
    component = declaration.get("version") == "native-source-component-1" or (
        declaration.get("version") is None and "images" in declaration
    )
    return (ComponentCheck if component else GeometryCheck).model_validate(declaration)


def reference_preflight(reference: Path):
    """Reject stale baseline reset bindings before spending a developer invocation."""
    from arise.domain.protocol import EpisodeState
    from arise.reconstruction.state import apply_episode_state
    from arise.rsi.config import load_loop_config

    check = read_check(reference)
    config = load_loop_config(check.harness, check.group)
    scene = read_contract(config.scene, SceneSpec)
    path = config.initial_states.get(scene.case)
    if path is not None:
        initialized = apply_episode_state(scene, read_contract(path, EpisodeState))
        if initialized.robots != scene.robots or initialized.instances != scene.instances:
            raise ValueError("host method baseline does not apply its declared initial state")


def image_components(images: dict, rendered) -> dict:
    from arise.rendering.metrics import initial_image_metrics

    return initial_image_metrics(images, rendered)


def verify_component(preparation: Path, reference: Path, evidence: Path, output: Path):
    import json

    import numpy as np

    from arise.domain.protocol import EpisodeState
    from arise.reconstruction.state import apply_episode_state
    from arise.rsi.benchmark import NativeBenchmark
    from arise.rsi.config import load_loop_config
    from arise.rsi.methods.pipeline import PipelineReport
    from arise.rsi.tools import HostTools
    from arise.runtime.capabilities import Registry
    from arise.runtime.store import Store

    check = read_contract(reference, ComponentCheck)
    config = load_loop_config(check.harness, check.group)
    benchmark = NativeBenchmark(config, check.workbench)
    if deadline := os.environ.get("ARISE_CAMPAIGN_DEADLINE_UNIX_S"):
        benchmark.frozen.runner.deadline_unix_s = float(deadline)
    value = yaml.safe_load(preparation.read_text())["output"]
    host = HostTools(Registry.load(config.tools), benchmark.frozen.runner, benchmark)
    prepared = execute_prepared(
        host, value, output.parent / "artifacts", output.parent, output.parent / "operations"
    )
    if not prepared["valid"]:
        output.write_text(
            json.dumps(
                PipelineReport(
                    known=False,
                    accepted=False,
                    score=None,
                    scope="Admitted method operation failed; parent retained, no quality verdict",
                    evidence={"operation_result": prepared},
                ).model_dump(mode="json")
            )
        )
        return
    scene = read_contract(Path(prepared["candidate_scene"]), SceneSpec)
    state = read_contract(Path(prepared["initial_state"]), EpisodeState)
    scene = apply_episode_state(scene, state)
    benchmark.guard(scene)
    if check.component == "calibration":
        fixed = {"sensors", "version"}
        if scene.model_dump(exclude=fixed) != benchmark.template.model_dump(exclude=fixed):
            raise ValueError(
                "calibration comparison must preserve shared scene geometry, plant and reset"
            )
    if set(check.images) != {sensor.name for sensor in scene.sensors}:
        raise ValueError("component comparison must cover every declared source camera")
    directory = output.parent / "component-native"
    run = benchmark.frozen.evaluate.phase(
        scene, benchmark.episodes[scene.case], directory, "inspect"
    )
    benchmark.frozen.assert_frozen()
    metrics, hard = {}, {}
    if run["valid"]:
        with np.load(directory / "inspect.npz", allow_pickle=False) as rendered:
            metrics = image_components(check.images, rendered)
        errors = run["report"].get("initial_state_errors", {})
        reset = all(
            isinstance(errors.get(key), (int, float)) and errors[key] <= 1e-5
            for key in ("reset_joint_max_rad", "camera_position_max_m", "camera_rotation_max_rad")
        )
        hard = {"initial_state_verified": reset, "all_views": True}
        with Store(check.workbench / "ledger.sqlite") as store:
            row = store.db.execute("SELECT result FROM runs WHERE id=?", (run["run"],)).fetchone()
        metrics["charged_wall_s"] = json.loads(row[0])["elapsed_s"] if row else None
    if check.physics and run["valid"]:
        replay = benchmark.frozen.evaluate.phase(
            scene,
            benchmark.episodes[scene.case],
            output.parent / "component-physics",
            "physics",
            capture_contacts=True,
            frames=check.temporal_samples,
        )
        hard["full_replay_measured"] = bool(
            replay["valid"]
            and replay.get("report", {}).get("duration_s", -1)
            >= replay.get("report", {}).get("source_duration_s", float("inf"))
        )
        if replay["valid"]:
            physics = replay["report"]
            from arise.rsi.evidence import physical_constraints

            constraints = physical_constraints(physics)
            hard.update(constraints)
            # A measured task failure is useful comparison evidence. Violated or
            # missing physical integrity must never become a publishable gain.
            run["valid"] = run["valid"] and all(
                constraints.get(k) is True
                for k in (
                    "legal_control",
                    "no_state_injection",
                    "no_hidden_binding",
                    "collision_verified",
                    "full_replay",
                )
            )
            response = np.asarray(physics.get("joint_rmse_rad", []), dtype=float)
            response_known = bool(response.size and np.isfinite(response).all())
            metrics["physics.joint_rmse_mean_rad"] = (
                float(response.mean()) if response_known else None
            )
            metrics["physics.joint_rmse_max_rad"] = (
                float(response.max()) if response_known else None
            )
            success = constraints["task_success"]
            metrics["task_success"] = int(success) if success is not None else None
            metrics["penetration_max_m"] = physics.get("contact_penetration_max_m")
            metrics["physics_runtime_s"] = physics.get("runtime_s")
            from arise.rendering.metrics import score_rollout

            phases = score_rollout(
                benchmark.episodes[scene.case],
                output.parent / "component-physics",
                output.parent / "component-source-phases.yaml",
                diagnostic=True,
                reference_views=tuple(check.images),
                bindings=config.recording_bindings.get(scene.case),
            )
            phase_scores = [
                v.get("ssim", {}).get("mean")
                for view in phases["views"].values()
                for v in view["phases"]
            ]
            metrics["temporal.ssim_worst"] = (
                min(phase_scores)
                if phase_scores and all(v is not None for v in phase_scores)
                else None
            )
            hard["source_phases_measured"] = bool(
                phases["all_declared_views_sampled"]
                and len(phases["views"]) == len(scene.sensors)
                and metrics["temporal.ssim_worst"] is not None
            )
            for camera, view in phases["views"].items():
                for index, values in enumerate(view["phases"]):
                    metrics[f"temporal.{camera}.phase_{index}.ssim"] = values["ssim"]["mean"]
            run["valid"] = run["valid"] and hard["source_phases_measured"]
        run["valid"] = run["valid"] and replay["valid"] and hard["full_replay_measured"]
    known = run["valid"] and bool(metrics) and hard.get("initial_state_verified") is True
    report = PipelineReport(
        known=known,
        accepted=known and hard.get("initial_state_verified") is True,
        score=metrics.get("visual.ssim_worst") if known else None,
        scope=(
            "Native initial-image agreement and complete declared-reference replay; "
            if check.physics
            else "Native initial-image source agreement only; "
        )
        + "source-grounded M0 includes all current engineering; "
        "no policy or independent-geometry certification.",
        metrics=metrics,
        hard_constraints=hard,
        evidence={
            "native_run": run["run"],
            "source_evidence": str(evidence),
            "operation_runs": prepared.get("steps", []),
        },
    )
    output.write_text(json.dumps(report.model_dump(mode="json"), allow_nan=False))


def verify(preparation: Path, reference: Path, evidence: Path, output: Path):
    """Re-execute proposed operations and measure native reset plus untouched source times.

    This verifier certifies a rig stage, including diagnostic rigs without task objects.
    It does not infer independent metric geometry or physical task success.
    """
    import json
    import math
    import os
    from types import SimpleNamespace

    check = read_check(reference)
    if isinstance(check, ComponentCheck):
        return verify_component(preparation, reference, evidence, output)

    from arise.rsi.benchmark import NativeBenchmark
    from arise.rsi.config import load_loop_config
    from arise.rsi.methods.pipeline import PipelineReport
    from arise.rsi.tools import HostTools
    from arise.rsi.workflow import CameraSearch, StagedBenchmark
    from arise.runtime.capabilities import Registry
    from arise.runtime.jobs import Runner

    config = load_loop_config(check.harness, check.group)
    if config.workflow:
        benchmark = StagedBenchmark(config, check.workbench)
        if benchmark.camera_reference_path != check.camera_reference:
            raise ValueError("method verification camera reference differs from its host case")
    else:
        benchmark = NativeBenchmark(config, check.workbench)
        benchmark.camera_reference_path = check.camera_reference
        benchmark.workflow = SimpleNamespace(
            camera_search=CameraSearch.model_validate(check.camera_search),
            multiframe_rmse_max_px=check.max_error_px,
        )
        # A diagnostic rig has no task inventory or scene-stage advancement.
        benchmark.prepare = lambda source, **_: benchmark.guard(read_contract(source, SceneSpec))
    runner = Runner(check.workbench)
    if deadline := os.environ.get("ARISE_CAMPAIGN_DEADLINE_UNIX_S"):
        runner.deadline_unix_s = float(deadline)
        benchmark.frozen.runner.deadline_unix_s = float(deadline)
    host = HostTools(Registry.load(config.tools), runner, benchmark)
    workspace = output.parent / "verification"
    workspace.mkdir()
    value = yaml.safe_load(preparation.read_text())["output"]
    scene_output = check.proposal_kind == "scene" or (
        check.proposal_kind == "either" and isinstance(value, dict) and "scene" in value
    )
    if scene_output:
        result = execute_prepared(
            host, value, output.parent / "artifacts", output.parent, workspace / "operations"
        )
    else:
        plan = GeometryPlan.model_validate(value)
        proposed = workspace / "proposal"
        proposed.mkdir()
        result = execute_plan(
            host.operation,
            plan,
            config.scene,
            config.initial_states.get(benchmark.template.case),
            workspace,
            proposed,
        )
    if not result["valid"]:
        report = PipelineReport(
            known=False, accepted=False, score=None, scope="geometric method execution failed"
        )
    else:
        scene = read_contract(Path(result["candidate_scene"]), SceneSpec)
        if check.numerical_only and scene.model_dump(
            exclude={"version", "physics_dt_s", "solver"}
        ) != benchmark.template.model_dump(exclude={"version", "physics_dt_s", "solver"}):
            raise ValueError("numerical convergence comparison freezes all scene and episode facts")
        if check.fixed_station:
            from arise.reconstruction.state import station_signature

            if station_signature(scene) != station_signature(benchmark.template) or [
                (a.collision, a.physics) for a in scene.assets
            ] != [(a.collision, a.physics) for a in benchmark.template.assets]:
                raise ValueError(
                    "this method comparison freezes rig, shape and physical parameters"
                )
        episode = benchmark.episodes[scene.case]
        evaluator = benchmark.frozen.evaluate
        optics = evaluator.phase(scene, episode, workspace / "optics", "optics")
        initial = evaluator.phase(scene, episode, workspace / "reset", "inspect")
        camera = evaluator.camera_evidence(
            scene, episode, workspace / "source-check", check.camera_reference, check.max_error_px
        )
        benchmark.frozen.assert_frozen()
        rows = camera["report"].get("views", {})
        metrics = {
            f"{name}_check_px": view["check"]["mean_px_worst"] for name, view in rows.items()
        }
        known = all(r["valid"] for r in (optics, initial, camera)) and bool(metrics)
        known = known and all(v is not None for v in metrics.values())
        errors = initial.get("report", {}).get("initial_state_errors", {})
        reset = bool(errors) and all(
            errors.get(key) is not None and errors[key] <= 1e-5
            for key in ("reset_joint_max_rad", "camera_position_max_m", "camera_rotation_max_rad")
        )
        facts = {
            "native_projection_verified": optics.get("report", {}).get("accepted") is True,
            "initial_state_verified": reset,
            "multiframe_verified": camera["report"].get("accepted") is True,
            "all_views": set(rows) == {s.name for s in scene.sensors},
        }
        score = (
            sum(math.exp(-v / check.max_error_px) for v in metrics.values()) / len(metrics)
            if known
            else None
        )
        source_quality = None
        if check.objective in {"initialization", "physics"}:
            if not isinstance(benchmark, StagedBenchmark):
                raise ValueError("initialization comparison needs a native initial reference")
            if initial["valid"]:
                localization = benchmark._localization(scene, initial)
                values = {
                    f"{row['sensor']}_{row['instance']}_iou": row["iou"]
                    for row in localization["observations"]
                    if "iou" in row
                }
                metrics.update(values)
                supported = {}
                for row in localization["observations"]:
                    if "iou" in row:
                        value = row.get("support_iou", row["iou"])
                        supported.setdefault(row["instance"], []).append(value)
                if supported and all(v is not None for rows_ in supported.values() for v in rows_):
                    per_object = {key: sum(v) / len(v) for key, v in supported.items()}
                    source_quality = sum(per_object.values()) / len(per_object)
                    metrics["initial_support_iou_mean"] = source_quality
                    metrics["initial_support_iou_min"] = min(per_object.values())
                known = known and bool(values)
                score = sum(values.values()) / len(values) if known else None
                metrics["absolute_initial_gate"] = int(not localization["failures"])
                (workspace / "initial-localization.yaml").write_text(yaml.safe_dump(localization))
        if check.physics:
            from arise.rsi.evidence import physical_constraints

            if not isinstance(benchmark, StagedBenchmark):
                raise ValueError("physical method verification needs an explicit staged protocol")
            replay = evaluator.phase(scene, episode, workspace / "physics", "physics")
            if replay["valid"]:
                physical = replay["report"]
                constraints = physical_constraints(physical)
                from arise.rsi.workflow import physics_failures

                failed_physics = physics_failures(
                    physical,
                    benchmark.physical_limits(scene),
                    benchmark.workflow.joint_rmse_max_rad,
                )
                facts["physical_protocol_verified"] = not failed_physics
                metrics["task_success"] = (
                    int(constraints["task_success"])
                    if constraints["task_success"] is not None
                    else None
                )
                metrics["penetration_max_m"] = physical.get("contact_penetration_max_m")
                metrics["physics_runtime_s"] = physical.get("runtime_s")
                facts.update({k: v for k, v in constraints.items() if k != "geometry_verified"})
                known = known and all(
                    constraints.get(k) is True
                    for k in (
                        "legal_control",
                        "no_state_injection",
                        "no_hidden_binding",
                        "full_replay",
                        "collision_verified",
                    )
                )
                if check.objective == "physics":
                    score = (source_quality if metrics["task_success"] else 0.0) if known else None
                    known = known and source_quality is not None
            else:
                known, score = False, None
            result["physics_run"] = replay["run"]
        if not known:
            score = None
        report = PipelineReport(
            known=known,
            accepted=bool(
                known
                and all(
                    facts[k]
                    for k in (
                        "native_projection_verified",
                        "initial_state_verified",
                        "multiframe_verified",
                        "all_views",
                    )
                )
                and (
                    check.objective != "physics"
                    or (
                        facts.get("physical_protocol_verified") is True
                        and metrics.get("absolute_initial_gate") == 1
                    )
                )
            ),
            score=score,
            scope=f"conditional source {check.objective} quality; native robot reset; "
            "absolute initial gate and full task result reported separately; "
            "no independent metric geometry claim",
            metrics=metrics,
            hard_constraints=facts,
        )
        (workspace / "execution.yaml").write_text(
            yaml.safe_dump(
                {
                    "source_evidence": str(evidence),
                    "proposal": result,
                    "native_runs": [optics["run"], initial["run"], camera["run"]],
                }
            )
        )
    output.write_text(json.dumps(report.model_dump(mode="json"), allow_nan=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Host-owned geometric method verification")
    for name in ("preparation", "reference", "evidence", "output"):
        parser.add_argument(name, type=Path)
    arguments = parser.parse_args()
    verify(arguments.preparation, arguments.reference, arguments.evidence, arguments.output)
