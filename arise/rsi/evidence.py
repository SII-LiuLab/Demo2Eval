"""Normalize native replay evidence; missing or malformed audits never certify physics."""

from __future__ import annotations

from math import isfinite

TriState = bool | None


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _boolean(value: object) -> TriState:
    return value if type(value) is bool else None


def _all(values: list[TriState]) -> TriState:
    if any(value is False for value in values):
        return False
    return True if values and all(value is True for value in values) else None


def _collision(report: dict) -> TriState:
    cooking = _mapping(report.get("collision_cooking"))
    boundaries = _mapping(report.get("asset_collision_boundaries"))
    checks = [_boolean(cooking.get("valid")), _boolean(boundaries.get("valid"))]
    # New host-derived manifest: task instance name -> loaded USD root path.
    required = report.get("task_collision_instances")
    if not isinstance(required, dict) or not required:
        return _all([*checks, None])
    instances = _mapping(cooking.get("instances"))
    assets = _mapping(boundaries.get("assets"))
    for name, root in required.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(root, str)
            or not root.startswith("/")
        ):
            checks.append(None)
            continue
        native = _mapping(instances.get(name))
        boundary = _mapping(assets.get(root))
        checks.extend([_boolean(native.get("valid")), _boolean(boundary.get("valid"))])
        declared = boundary.get("declared_active_colliders")
        if (
            not isinstance(declared, list)
            or not declared
            or not all(
                isinstance(path, str) and path.startswith(root.rstrip("/") + "/")
                for path in declared
            )
        ):
            checks.append(None)
            continue
        unexpected = boundary.get("unexpected_active_colliders")
        checks.append(not unexpected if isinstance(unexpected, list) else None)
        materials = _mapping(boundary.get("contact_materials"))
        checks.extend(_boolean(_mapping(materials.get(path)).get("valid")) for path in declared)
        parts = native.get("parts")
        if not isinstance(parts, list) or not parts:
            checks.append(None)
            continue
        paths = []
        for part in parts:
            row = _mapping(part)
            checks.append(_boolean(row.get("valid")))
            paths.append(row.get("path"))
        # Cooking an unrelated mesh cannot attest the declared collider boundary.
        checks.append(all(path in paths for path in declared))
        checks.append(all(path in declared for path in paths))
    return _all(checks)


def _full_replay(report: dict) -> TriState:
    outcome = _mapping(report.get("task_outcome"))
    if report.get("diagnostic_until_s") is not None or outcome.get("reason") == "diagnostic_cutoff":
        return False
    duration, source = report.get("duration_s"), report.get("source_duration_s")
    for value in (duration, source):
        if value is None:
            continue
        if type(value) not in (int, float):
            return False
        try:
            if not isfinite(value) or value <= 0:
                return False
        except OverflowError:
            return False
    if duration is None or source is None:
        return None
    execution = _mapping(report.get("execution_audit"))
    if not execution:
        return None
    completed = _boolean(execution.get("completed"))
    actual = execution.get("last_physics_time_s")
    if completed is not True:
        return completed
    if type(actual) not in (int, float) or not isfinite(actual):
        return None
    if actual < source:
        return False
    return duration >= source


def physical_constraints(report: dict) -> dict[str, TriState]:
    """Accept a physical report, not its feedback envelope, without mutating it.

    Only literal booleans attest boolean audits. Invalid/missing audits are unknown;
    explicit audit failures dominate incomplete collision coverage. Invalid durations
    and diagnostic cutoffs fail full replay. These facts do not certify policy use.
    """
    if not isinstance(report, dict):
        raise TypeError("physical report must be a dict")
    writes = report.get("pose_injections_after_reset")
    no_injection = writes == 0 if type(writes) is int and writes >= 0 else None
    return {
        "task_success": _boolean(_mapping(report.get("task_outcome")).get("success")),
        "legal_control": _boolean(report.get("legal_control")),
        "no_state_injection": no_injection,
        "no_hidden_binding": _boolean(_mapping(report.get("binding_audit")).get("valid")),
        "collision_verified": _collision(report),
        "full_replay": _full_replay(report),
    }


def replay_status(report: dict) -> dict:
    """Execution, behavior and admission are independent observations."""
    facts = physical_constraints(report)
    integrity = _all([facts[k] for k in (
        "legal_control", "no_state_injection", "no_hidden_binding", "collision_verified"
    )])
    complete = _boolean(_mapping(report.get("execution_audit")).get("completed"))
    admitted = _all([complete, facts["full_replay"], facts["task_success"], integrity])
    return {
        "execution_complete": complete,
        "full_trajectory": facts["full_replay"],
        "task_success": facts["task_success"],
        "integrity_qualified": integrity,
        "replay_accepted": admitted,
        "execution_profile": report.get("execution_profile"),
        "visual_quality": None,
        "policy_ready": None,
    }
