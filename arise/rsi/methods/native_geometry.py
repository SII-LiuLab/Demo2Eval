"""Independent native verifier for geometric method packages."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from arise.domain.contracts import Contract, SceneSpec, read_contract

from .geometry import GeometryPlan, execute_plan, prepared_scene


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


def verify(preparation: Path, reference: Path, evidence: Path, output: Path):
    """Re-execute proposed operations and measure native reset plus untouched source times.

    This verifier certifies a rig stage, including diagnostic rigs without task objects.
    It does not infer independent metric geometry or physical task success.
    """
    import json
    import math
    from types import SimpleNamespace

    from arise.rsi.benchmark import NativeBenchmark
    from arise.rsi.config import load_loop_config
    from arise.rsi.methods.pipeline import PipelineReport
    from arise.rsi.tools import HostTools
    from arise.rsi.workflow import CameraSearch, StagedBenchmark
    from arise.runtime.capabilities import Registry
    from arise.runtime.jobs import Runner

    check = read_contract(reference, GeometryCheck)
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
    host = HostTools(Registry.load(config.tools), Runner(check.workbench), benchmark)
    workspace = output.parent / "verification"
    workspace.mkdir()
    value = yaml.safe_load(preparation.read_text())["output"]
    scene_output = check.proposal_kind == "scene" or (
        check.proposal_kind == "either" and isinstance(value, dict) and "scene" in value
    )
    if scene_output:
        result = prepared_scene(value, output.parent / "artifacts")
        benchmark.prepare(
            Path(result["candidate_scene"]), initial_state=Path(result["initial_state"])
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
                metrics["task_success"] = int(constraints["task_success"] is True)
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
