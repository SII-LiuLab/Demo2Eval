"""Generic source trajectory and bounded control-identification numerics.

Ported from the original DEMO2EVAL numerical core; no experiment drivers or robot constants.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from demo2eval.domain.contracts import SceneSpec
from demo2eval.domain.control_alignment import ControlAlignment, ControlEpisode


@dataclass(frozen=True)
class ControlTrajectory:
    time: np.ndarray
    measured: np.ndarray
    command_time: np.ndarray
    command: np.ndarray
    names: tuple[str, ...]
    valid: np.ndarray
    phase: np.ndarray
    initial_opening: np.ndarray
    command_opening: np.ndarray | None = None
    opening_names: tuple[str, ...] = ()
    measured_velocity: np.ndarray | None = None
    measured_opening: np.ndarray | None = None

    @classmethod
    def read(cls, path: Path):
        with np.load(path, allow_pickle=False) as z:
            result = cls(
                z["time_s"].copy(),
                z["measured_position_rad"].copy(),
                z["command_time_s"].copy(),
                z["command_position_rad"].copy(),
                tuple(map(str, z["joint_names"])),
                z["valid"].astype(bool),
                z["phase"].copy(),
                z["initial_opening"].copy(),
                z["command_gripper_opening"].copy() if "command_gripper_opening" in z else None,
                tuple(map(str, z["gripper_names"])) if "gripper_names" in z else (),
                z["measured_velocity_rad_s"].copy() if "measured_velocity_rad_s" in z else None,
                z["measured_gripper_opening"].copy() if "measured_gripper_opening" in z else None,
            )
        for t in (result.time, result.command_time):
            if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                raise ValueError("source clocks must be finite and strictly ordered seconds")
        shape = len(result.time), len(result.names)
        if len(set(result.names)) != len(result.names) or any("/" not in n for n in result.names):
            raise ValueError("source channels need unique robot/joint identities")
        if (
            result.measured.shape != shape
            or result.valid.shape != shape
            or result.phase.shape != shape
            or result.command.shape != (len(result.command_time), len(result.names))
        ):
            raise ValueError("source sample/channel shapes disagree")
        if not np.isfinite(result.measured).all() or not np.isfinite(result.command).all():
            raise ValueError("source joint positions must be finite radians")
        if result.measured_velocity is not None and (
            result.measured_velocity.shape != shape
            or not np.isfinite(result.measured_velocity).all()
        ):
            raise ValueError("source initial-velocity reference needs matching finite arm channels")
        if result.command_opening is not None or result.measured_opening is not None:
            if (
                not result.opening_names
                or len(set(result.opening_names)) != len(result.opening_names)
                or result.initial_opening.ndim != 1
                or len(result.opening_names) != len(result.initial_opening)
            ):
                raise ValueError("gripper references need explicit robot identities")
            if result.command_opening is not None and (
                result.command_opening.shape
                != (len(result.command_time), len(result.opening_names))
                or not np.isfinite(result.command_opening).all()
                or np.any((result.command_opening < -1e-6) | (result.command_opening > 1 + 1e-6))
            ):
                raise ValueError("gripper commands need normalized openings on the command clock")
            if result.measured_opening is not None and (
                result.measured_opening.shape != (len(result.time), len(result.opening_names))
                or not np.isfinite(result.measured_opening).all()
            ):
                raise ValueError("gripper feedback needs finite values on the feedback clock")
        elif result.opening_names:
            raise ValueError("gripper command identities have no command values")
        if not np.isin(result.phase, [-1, 0, 1]).all():
            raise ValueError("phase labels are reverse=-1, hold=0, forward=1")
        if (
            result.initial_opening.ndim != 1
            or not np.isfinite(result.initial_opening).all()
            or np.any((result.initial_opening < 0) | (result.initial_opening > 1))
        ):
            raise ValueError("initial gripper opening must be normalized and bounded")
        if result.command_time[0] > result.time[0] or result.command_time[-1] > result.time[-1]:
            raise ValueError("commands must cover initialization without future samples")
        return result

    def held_command(self, timestamp: float):
        index = np.searchsorted(self.command_time, timestamp + 1e-10, side="right") - 1
        if index < 0:
            raise ValueError("no causal command exists at this timestamp")
        return self.command[min(index, len(self.command) - 1)]


def parameter_values(spec: ControlAlignment, unit: np.ndarray) -> np.ndarray:
    unit = np.asarray(unit, dtype=float)
    if unit.shape != (len(spec.parameters),) or not np.isfinite(unit).all():
        raise ValueError("optimizer vector has invalid shape or values")
    if np.any((unit < 0) | (unit > 1)):
        raise ValueError("optimizer vector lies outside normalized bounds")
    return np.array(
        [p.lower + u * (p.upper - p.lower) for p, u in zip(spec.parameters, unit, strict=True)]
    )


def prior_unit(spec: ControlAlignment) -> np.ndarray:
    return np.array([(p.prior - p.lower) / (p.upper - p.lower) for p in spec.parameters])


def local_control_search(objective, initial, evaluations, *, initial_radius=0.1, constraints=()):
    """Bounded local quadratic search in normalized control coordinates.

    The native caller owns the cumulative evaluation ceiling and retained best.
    This function has no validation scores, policy outcomes or robot identities.
    """
    from scipy.optimize import minimize

    initial = np.asarray(initial, dtype=float)
    if (
        initial.ndim != 1
        or not len(initial)
        or not np.isfinite(initial).all()
        or np.any((initial < 0) | (initial > 1))
        or evaluations < 1
        or not np.isfinite(initial_radius)
        or not 0 < initial_radius <= 0.5
    ):
        raise ValueError("local search needs bounded initial coordinates and positive budget")
    return minimize(
        objective,
        initial,
        method="COBYQA",
        bounds=[(0.0, 1.0)] * len(initial),
        constraints=constraints,
        options=dict(
            maxfev=evaluations,
            maxiter=evaluations,
            initial_tr_radius=initial_radius,
            final_tr_radius=1e-3,
        ),
    )


def parameterized_scene(base: SceneSpec, spec: ControlAlignment, values) -> SceneSpec:
    changes = {}
    owners = {}
    for parameter, value in zip(spec.parameters, values, strict=True):
        if not parameter.lower <= value <= parameter.upper or not np.isfinite(value):
            raise ValueError("physical parameter lies outside its frozen bounds")
        for r in parameter.robots:
            robot = next((q for q in base.robots if q.name == r), None)
            if robot is None or not set(parameter.joints) <= set(robot.joints):
                raise ValueError("parameter references unknown arm channels")
            if parameter.field == "gravity_scale" and not robot.gravity_compensation:
                raise ValueError("gravity response parameters require an enabled declared model")
            for joint in parameter.joints:
                changes.setdefault((r, joint), {})[parameter.field] = float(value)
                owners.setdefault((r, joint), {})[parameter.field] = parameter.name
    robots = []
    for robot in base.robots:
        groups = []
        gravity = list(robot.gravity_compensation_scale or (1,) * len(robot.joints))
        for group in robot.actuators:
            signatures = [owners.get((robot.name, j), {}) for j in group.joints]
            split = any(s != signatures[0] for s in signatures)
            proposed = []
            for joint in group.joints:
                fields = changes.get((robot.name, joint), {})
                updates = {"name": f"{group.name}_{joint}", "joints": (joint,)} if split else {}
                for field in ("stiffness", "damping"):
                    if field + "_scale" in fields:
                        updates[field] = getattr(group, field) * fields[field + "_scale"]
                if "armature" in fields:
                    updates["armature"] = fields["armature"]
                if "friction_effort" in fields:
                    updates.update(
                        static_friction_effort=fields["friction_effort"],
                        dynamic_friction_effort=fields["friction_effort"],
                    )
                if "gravity_scale" in fields:
                    gravity[robot.joints.index(joint)] = fields["gravity_scale"]
                proposed.append(group.model_copy(update=updates))
            groups.extend(proposed if split else proposed[:1])
        robots.append(
            robot.model_copy(
                update={
                    "actuators": tuple(groups),
                    "gravity_compensation_scale": tuple(gravity)
                    if any(
                        "gravity_scale" in changes.get((robot.name, j), {}) for j in robot.joints
                    )
                    else robot.gravity_compensation_scale,
                }
            )
        )
    # Revalidate all dependent contracts rather than relying on unchecked model_copy.
    return SceneSpec.model_validate(base.model_copy(update={"robots": tuple(robots)}).model_dump())


def validate_control_candidate(base, candidate, spec):
    """Accept only the frozen parameterization; regrouping grants no new drive freedoms."""
    original = {(r.name, j): g for r in base.robots for g in r.actuators for j in g.joints}
    proposed = {(r.name, j): g for r in candidate.robots for g in r.actuators for j in g.joints}
    values = []
    for p in spec.parameters:
        actual = []
        for name in p.robots:
            robot = next(r for r in candidate.robots if r.name == name)
            for j in p.joints:
                group = proposed[name, j]
                if p.field.endswith("_scale") and p.field != "gravity_scale":
                    field = p.field.removesuffix("_scale")
                    denominator = getattr(original[name, j], field)
                    if denominator <= 0:
                        raise ValueError("gain scaling needs a positive anchored gain")
                    value = getattr(group, field) / denominator
                elif p.field == "gravity_scale":
                    value = (robot.gravity_compensation_scale or (1,) * len(robot.joints))[
                        robot.joints.index(j)
                    ]
                else:
                    value = (
                        group.armature if p.field == "armature" else group.static_friction_effort
                    )
                actual.append(value)
        if any(v is None for v in actual) or not np.allclose(
            actual, actual[0], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("shared control parameter changed inconsistently")
        values.append(float(actual[0]))
    expected = parameterized_scene(base, spec, values)
    for a, b in zip(expected.robots, candidate.robots, strict=True):
        if a.model_dump(exclude={"pose", "provenance"}) != b.model_dump(
            exclude={"pose", "provenance"}
        ):
            raise ValueError("candidate changed controls outside the frozen identification recipe")


def trajectory_loss(
    source: ControlTrajectory,
    episode: ControlEpisode,
    times,
    positions,
    scale: float,
    delta: float,
    *,
    loss_clock="sample_mean",
    objective_joints=(),
) -> dict:
    times, positions = np.asarray(times), np.asarray(positions)
    start, end = episode.window_s
    selected = (source.time >= start + episode.warmup_s) & (source.time <= end + 1e-9)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or not selected.any()
        or positions.shape != (len(times), len(source.names))
    ):
        raise ValueError("native trace channels disagree with reference")
    if (
        not np.isfinite(positions).all()
        or np.any(np.diff(times) <= 0)
        or times[0] > source.time[selected][0] + 1e-8
        or times[-1] < source.time[selected][-1] - 1e-8
    ):
        raise ValueError("native trace does not cover the frozen source window")
    estimate = np.column_stack(
        [np.interp(source.time[selected], times, positions[:, j]) for j in range(len(source.names))]
    )
    residual = estimate - source.measured[selected]
    valid, phases = source.valid[selected], source.phase[selected]
    if loss_clock not in {"sample_mean", "elapsed_time"}:
        raise ValueError("unknown control loss clock")
    # Treat each source label/validity as held until the next measured sample.
    # Clipping physical intervals prevents bursty recording rows from adding weight.
    duration = np.r_[
        np.maximum(
            0.0,
            np.minimum(source.time[1:], end)
            - np.maximum(source.time[:-1], start + episode.warmup_s),
        ),
        0.0,
    ][selected]
    groups, by_joint = [], {}
    scored = set(objective_joints or source.names)
    if not scored <= set(source.names):
        raise ValueError("control objective references absent source channels")
    for j, name in enumerate(source.names):
        parts = []
        for phase in (-1, 0, 1):
            mask = valid[:, j] & (phases[:, j] == phase)
            if mask.sum() < 3:
                continue
            error = residual[mask, j] / scale
            robust = np.where(
                abs(error) <= delta, 0.5 * error**2, delta * (abs(error) - 0.5 * delta)
            )
            weights = duration[mask] if loss_clock == "elapsed_time" else np.ones(mask.sum())
            if weights.sum() <= 0:
                continue
            part = {
                "phase": phase,
                "samples": int(mask.sum()),
                "loss": float(np.average(robust, weights=weights)),
                "rmse_rad": float(np.sqrt(np.average(residual[mask, j] ** 2, weights=weights))),
            }
            if loss_clock == "elapsed_time":
                part["duration_s"] = float(weights.sum())
            parts.append(part)
        if parts:
            if name in scored:
                groups.append(float(np.mean([p["loss"] for p in parts])))
            by_joint[name] = {
                "phases": parts,
                "rmse_rad": float(np.mean([p["rmse_rad"] for p in parts])),
            }
    if not groups:
        raise ValueError("source has no valid phase groups in the frozen window")
    if objective_joints and not set(objective_joints) <= set(by_joint):
        raise ValueError("selected source channels have insufficient phase evidence")
    return {
        "loss": float(np.mean(groups)),
        "joints": by_joint,
        **({"objective_joints": list(objective_joints)} if objective_joints else {}),
    }


def fit_controls(base: SceneSpec, spec: ControlAlignment, evaluate, record=lambda *_: None):
    """One bounded search; the callback supplies native responses, never policy rewards."""
    trajectories = {e.name: ControlTrajectory.read(e.trajectory) for e in spec.episodes}
    fitting = [e for e in spec.episodes if e.split == "fit"]
    checking = [e for e in spec.episodes if e.split == "validation"]
    prior = prior_unit(spec)
    started = time.monotonic()
    history = []
    cache = {}

    def measure(unit, episodes):
        candidate = parameterized_scene(base, spec, parameter_values(spec, unit))
        scores = []
        for episode in episodes:
            response = evaluate(candidate, episode, trajectories[episode.name])
            score = trajectory_loss(
                trajectories[episode.name],
                episode,
                response["time_s"],
                response["position_rad"],
                spec.joint_scale_rad,
                spec.huber_delta,
                loss_clock=spec.loss_clock,
                objective_joints=spec.objective_joints,
            )
            row = {
                "episode": episode.name,
                "split": episode.split,
                **score,
                "readback": response.get("readback"),
                "data_role": episode.data_role,
            }
            scores.append(row)
            record("control_response", row)
        return {"loss": float(np.mean([r["loss"] for r in scores])), "episodes": scores}

    pairs = []
    if spec.paired_robots:
        a, b = spec.paired_robots
        for i, p in enumerate(spec.parameters):
            if p.robots != (a,):
                continue
            pairs.extend(
                (i, j)
                for j, q in enumerate(spec.parameters)
                if q.robots == (b,) and p.field == q.field and set(p.joints) == set(q.joints)
            )

    class BudgetReached(Exception):
        pass

    def objective(unit):
        key = tuple(float(x) for x in unit)
        if key in cache:
            return cache[key]["objective"]
        if len(history) >= spec.evaluations or time.monotonic() - started > spec.timeout_s * 0.8:
            raise BudgetReached
        row = measure(unit, fitting)
        regularization = spec.prior_weight * float(np.mean((np.asarray(unit) - prior) ** 2))
        if pairs:
            regularization += spec.pair_weight * float(
                np.mean([(unit[i] - unit[j]) ** 2 for i, j in pairs])
            )
        row.update(
            unit=list(key),
            objective=row["loss"] + regularization,
            regularization=regularization,
            elapsed_s=time.monotonic() - started,
        )
        history.append(row)
        cache[key] = row
        record("control_objective", {"evaluation": len(history), **row})
        return row["objective"]

    objective(prior)
    try:
        if spec.search_mode == "cobyqa":
            local_control_search(objective, prior, spec.evaluations)
        else:
            from scipy.optimize import differential_evolution

            initial = np.random.default_rng(spec.seed).uniform(size=(5, len(prior)))
            initial[0] = prior
            differential_evolution(
                objective,
                [(0.0, 1.0)] * len(prior),
                init=initial,
                seed=spec.seed,
                maxiter=spec.evaluations,
                polish=False,
                workers=1,
                updating="immediate",
            )
    except BudgetReached:
        pass
    best = min(history, key=lambda r: r["objective"])
    parent_validation = measure(prior, checking)
    validation = (
        parent_validation if best["unit"] == prior.tolist() else measure(best["unit"], checking)
    )
    selected_checks = []
    if spec.require_each_objective_improve:
        if not spec.objective_joints:
            raise ValueError("per-channel source improvement requires explicit objective channels")
        selected_checks = [
            {
                "episode": new["episode"],
                "joint": name,
                "parent_rmse_rad": old["joints"][name]["rmse_rad"],
                "candidate_rmse_rad": new["joints"][name]["rmse_rad"],
            }
            for old, new in zip(parent_validation["episodes"], validation["episodes"], strict=True)
            for name in spec.objective_joints
        ]
    recommendation = (
        "candidate"
        if best["objective"] < history[0]["objective"]
        and validation["loss"] <= parent_validation["loss"]
        and all(r["candidate_rmse_rad"] < r["parent_rmse_rad"] for r in selected_checks)
        else "retain-parent"
    )
    values = parameter_values(spec, np.asarray(best["unit"]))
    result = {
        "evaluations": len(history),
        "best": best,
        "parameters": dict(zip((p.name for p in spec.parameters), values.tolist(), strict=True)),
        "parent_validation": parent_validation,
        "candidate_validation": validation,
        "validation_scope": spec.validation_scope,
        "selected_source_checks": selected_checks,
        "recommendation": recommendation,
        "elapsed_s": time.monotonic() - started,
        "scope": "source-response identification; replay success and strategy/SR agreement "
        "remain unmeasured",
    }
    record("control_fit_completed", result)
    return parameterized_scene(base, spec, values), result
