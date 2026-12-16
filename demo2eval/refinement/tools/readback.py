"""Read verified measurement windows from an existing native capture."""

from __future__ import annotations

from pathlib import Path

from demo2eval.refinement.agent import _packet_text
from demo2eval.refinement.candidate import measured_scene
from demo2eval.refinement.tools import (
    MEASUREMENT_TOOLS,
    POINT_READBACKS,
    WINDOW_MEASUREMENTS,
    case_toolbox,
    contact_readbacks,
    has_capture,
    measurement_directory,
    prepare_tool,
)
from demo2eval.runtime.layout import saved
from demo2eval.runtime.provenance import digest

from .catalog import MEASUREMENT_FILES, OPERATIONS


def _measure_tools(case, case_path, latest, state, requests):
    root = case_path.parent
    rows = {r["number"]: r for r in (*state["rounds"], latest)}
    actions = {a.id: a for a in case_toolbox(case).actions if a.operation in MEASUREMENT_TOOLS}
    jobs = {}
    for request in requests:
        action = actions[request["tool_id"]]
        window = request.get("contact_window")
        if window and action.operation not in WINDOW_MEASUREMENTS:
            raise ValueError(f"{action.id} does not accept a time window")
        for number in request.get("measurement_rounds") or [latest["number"]]:
            if number not in rows:
                raise ValueError(f"unknown measurement round {number}")
            row = rows[number]
            rollout = root / row["directory"]
            args = {"contact_window": window} if window else {}
            folder = measurement_directory(case_path, action, rollout, args)
            jobs.setdefault(number, {})[folder] = (action, args)

    results = []
    for number, group in jobs.items():
        row = rows[number]
        rollout = root / row["directory"]
        scene = measured_scene(rollout / "scene.yaml", row["scene_sha256"])
        versions = row.get("artifacts", {})
        for name in MEASUREMENT_FILES:
            file = rollout / name
            if (file.exists() or name in versions) and digest(file) != versions.get(name):
                raise ValueError(f"measurement capture changed: {name}")
        windows = {
            f: (a.operation, q["contact_window"])
            for f, (a, q) in group.items()
            if a.operation in POINT_READBACKS and q and not (f / "receipt.json").exists()
        }
        if windows and "contacts.npz" not in versions:
            raise ValueError("capture_contacts is required for impulse windows")
        readings = contact_readbacks(scene, rollout, windows) if windows else {}
        for folder, (action, args) in group.items():
            result = dict(round=number, tool=action.id, status="unavailable")
            results.append(result)
            if not has_capture(action, versions):
                result["reason"] = "required capture missing"
                continue
            ledger = None
            if OPERATIONS[action.operation].capability == "gpu":
                ledger = Path(saved(root / "inputs.json")["ledger"]).parent
                if (ledger / "PAUSE").exists() and not (folder / "receipt.json").exists():
                    result.update(status="deferred", reason="GPU work paused")
                    continue

            def read(folder=folder, readings=readings):
                value = readings[folder]
                if isinstance(value, Exception):
                    raise value
                return value

            receipt = prepare_tool(
                case_path,
                rollout / "scene.yaml",
                action,
                folder,
                args,
                rollout=rollout,
                workbench=ledger,
                readback=read if folder in readings else None,
            )
            path = folder / "receipt.json"
            result.update(
                status=receipt["status"],
                reason=receipt.get("reason"),
                receipt=str(path),
                sha256=digest(path),
                facts=receipt.get("measurement") or {},
            )
    return results


def _summary(item):
    result = {
        k: item[k]
        for k in ("round", "tool", "status", "sha256", "reason")
        if item.get(k) is not None
    }

    def brief(value):
        if isinstance(value, dict):
            return {
                k: brief(v)
                for k, v in value.items()
                if v is not None and k not in {"path", "receipt", "file"}
            }
        if (
            isinstance(value, list)
            and len(value) > 6
            and all(isinstance(v, dict) for v in value)
            and not any("phase" in v for v in value)
        ):
            return {"count": len(value), "first": brief(value[0]), "last": brief(value[-1])}
        return round(value, 6) if isinstance(value, float) else value

    raw = dict(item.get("facts", {}))
    if "action_state_identity" in raw:
        raw.pop("source_sha256", None)
        samples = raw.pop("samples", {})
        if "matched_openings" not in raw:
            raw["samples"] = {
                name: {
                    k: v
                    for k, v in arm.items()
                    if k in {"first_contact", "last_contact", "peak_recorded_joint_speed"}
                }
                for name, arm in samples.items()
            }
    if boundary := raw.pop("asset_boundaries", None):
        raw["boundary_valid"] = boundary.get("valid")
        raw["assets"] = {
            Path(key).name: dict(
                active=len(part["declared_active_colliders"]),
                unexpected=len(part["unexpected_active_colliders"]),
                valid=part.get("valid"),
            )
            for key, part in boundary["assets"].items()
        }
    if "events" in raw:
        raw["events"] = [
            {
                k: event[k]
                for k in ("subject", "arm", "start_s", "end_s", "all_fingers_s", "unsupported_load")
                if k in event
            }
            for event in raw["events"]
        ]
        raw["peaks"] = [
            {
                k: peak[k]
                for k in ("subject", "other", "penetration_max_m", "penetration_time_s")
                if k in peak
            }
            for peak in raw.get("peaks", ())
        ]
    facts = brief(raw)
    if window := facts.get("contact_window"):
        # Keep every phase and force pair. Point coordinates remain in the local receipt.
        for pair in window.get("partners", {}).values():
            for mode, reading in pair.items():
                pair[mode] = {
                    k: v
                    for k, v in reading.items()
                    if k
                    in {
                        "active_ticks",
                        "active_extent_s",
                        "sum_magnitudes_Ns",
                        "weighted_median_slip_mm_s",
                        "axis_raising_impulse_Nms",
                    }
                }
        motion = window.get("motion") or {}
        for sample in motion.get("samples", []):
            for key in (
                "part_xyz_mm",
                "part_axis_up",
                "held_axis_tilt_at_window_end_deg",
                "native_body_span_along_finger_origins_mm",
            ):
                sample.pop(key, None)
        window.pop("scope", None)
    if len(_packet_text(facts).encode()) > 3200:
        result.update(status="unavailable", reason="Inspect the full measurement locally.")
    else:
        result["facts"] = facts
    return result
