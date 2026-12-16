"""Compact, recording-scoped physical history. Never supplies a score or a control target."""

from __future__ import annotations

from math import dist


def observation(row):
    physics = row.get("physics", {})
    predicate = physics.get("predicate") or {}
    checks = physics.get("item_checks") or predicate.get("seated") or {}
    peak = next(iter(physics.get("contact_peaks") or ()), {})
    target = peak.get("other", "")
    pair = [peak.get("subject"), target.partition("/")[0]] if target else []
    depth = peak.get("penetration_max_m")
    dwell = (predicate.get("settling") or {}).get("dwell_s")
    result = {
        "status": row["task"]["status"],
        "protocol": predicate.get("version"),
        "passed": sorted(n for n, ok in checks.items() if ok is True),
        "missing": sorted(n for n, ok in checks.items() if ok is False),
        "unobserved_items": sorted(n for n, ok in checks.items() if ok is None),
        "peak_pair": pair,
        "peak_mm": round(1000 * depth, 3) if depth is not None else None,
        "peak_link": target or None,
        "peak_s": peak.get("penetration_time_s"),
        "approach_mm": {
            name: item["radial_mm"]
            for name, item in (physics.get("rim_approach") or {}).items()
            if "radial_mm" in item and item.get("guide_already_loaded") is not True
        },
        "dwell_s": round(dwell, 4) if dwell is not None else None,
        "completed_preparations": [
            item["id"] for item in row.get("tool_attempts", ()) if item["status"] == "completed"
        ],
        "stable_supported_pairs": physics.get("stable_supported_pairs"),
    }
    if native := row["task"].get("native_outcome"):
        result["native_success"] = native.get("success")
    if checks := physics.get("checks"):
        result["failed_audits"] = sorted(k for k, v in checks.items() if v is False)
    focus = physics.get("focus") or {}
    if result["status"] in {"failure", "unverified"}:
        for phase in ("empty_grasp", "early_separation", "settling"):
            if focus.get(phase) and focus.get("end_s") is not None:
                load = focus.get("early_load") or {}
                result["event"] = {
                    "phase": phase,
                    "subject": focus.get("subject"),
                    "arm": focus.get("arm"),
                    "links": focus.get("links"),
                    "start_s": focus.get("start_s"),
                    "end_s": round(focus["end_s"], 3),
                    **{
                        k: load[k]
                        for k in ("part_rise_mm", "palm_rise_mm", "drift_deg")
                        if k in load
                    },
                }
                if carry := focus.get("unsupported_load"):
                    result["event"].update(
                        carry_s=round(carry["end_s"] - carry["start_s"], 3),
                        carry_rotation_deg=carry.get("drift_deg"),
                        next_contact=(focus.get("new_contact_during_load") or {}).get("other"),
                    )
                break
    return result


def _mechanism(facts):
    if event := facts.get("event"):
        return (event["phase"], event["subject"], event["arm"], facts["missing"])
    if facts["status"] == "unverified" and facts.get("peak_s") is not None:
        return ("overlap", facts.get("peak_pair"), facts.get("peak_link"), facts["missing"])
    return None


def _same_failure(a, b):
    if not _mechanism(a) or _mechanism(a) != _mechanism(b):
        return False
    if "event" not in a:
        return abs(a["peak_s"] - b["peak_s"]) <= 0.75
    x, y = a["event"], b["event"]
    if abs(x["end_s"] - y["end_s"]) > 0.75 or x.get("next_contact") != y.get("next_contact"):
        return False
    if x.get("links") and y.get("links") and x["links"] != y["links"]:
        return False
    first, second = x.get("start_s"), y.get("start_s")
    if first is not None and second is not None and abs(first - second) > 0.75:
        return False
    if ("carry_s" in x) != ("carry_s" in y):
        return False
    if "carry_s" in x and abs(x["carry_s"] - y["carry_s"]) > max(
        0.08, 0.4 * min(x["carry_s"], y["carry_s"])
    ):
        return False
    if all(e.get("palm_rise_mm", 0) >= 8 and "part_rise_mm" in e for e in (x, y)):
        return (
            abs(x["part_rise_mm"] / x["palm_rise_mm"] - y["part_rise_mm"] / y["palm_rise_mm"])
            <= 0.25
        )
    return True


def _experiment(row, parents):
    if not (plan := row.get("applied_plan")):
        return {}
    parent = row.get("parent", plan.get("candidate_parent"))
    verdict = row.get("review", {}).get("trial_verdict") or "unmeasured"
    return {
        "round": row["number"],
        "parent": parent,
        "parent_scene_sha256": parents.get(parent, {}).get("scene_sha256"),
        "change": row.get("change", plan.get("goal", ""))[:240],
        "predicted": plan.get("check"),
        "verdict": verdict,
        "next_test": plan.get("if_rejected"),
        "refuted_hypothesis": plan.get("hypothesis") if verdict == "refuted" else None,
        "native_evidence": {
            "directory": row.get("directory"),
            "replay_sha256": row.get("artifacts", {}).get("replay.npz"),
        },
    }


def history(state, current):
    """Keep decisions scoped to the recording and evidence available at this start."""
    epoch = state.get("episode")
    parents = {
        r["number"]: r
        for r in (*state.get("rounds", ()), current)
        if r["number"] <= current["number"] and r.get("episode", epoch) == epoch
    }
    archive = state.get("recorded_candidates", {})
    start = current.get("recording_start") or archive.get(current.get("job"), {}).get(
        "recording_start"
    )
    now = observation(current)
    records = {
        job: (item["recording_start"], item["observation"], {})
        for job, item in archive.items()
        if start is not None
        and item.get("episode", epoch) == epoch
        and item.get("recording_start", start) < start
        and item.get("observation")
    }
    for r in parents.values():
        if r.get("native_state") == "completed":
            job = r.get("job") or ("local", r["number"])
            ordinal = r.get("recording_start") or archive.get(job, {}).get("recording_start")
            if start is None or ordinal is None or ordinal <= start:
                records[job] = (ordinal, observation(r), r)
    rows = sorted(
        (v for v in records.values() if v[1].get("protocol") == now["protocol"]),
        key=lambda v: (v[0] or 0, v[2].get("number", 0)),
    )
    if not rows:
        return {}
    repeats = 0
    for _, facts, _ in reversed(rows):
        if not _same_failure(now, facts):
            break
        repeats += 1
    retained = parents.get(state.get("best_round") or state.get("best_diagnostic_round"))
    held = observation(retained) if retained else {}
    counterexamples = []
    for ordinal, facts, r in reversed(rows[:-1]):
        if (r.get("review") or {}).get("trial_verdict") != "refuted":
            continue
        if not (_same_failure(now, facts) or r.get("parent") == current.get("parent")):
            continue
        if exp := _experiment(r, parents):
            counterexamples.append({**exp, "start": ordinal, "observed": facts.get("event")})
            if len(counterexamples) == 2:
                break
    return {
        "protocol": now["protocol"],
        "trials": [
            {"start": n, "change": r.get("change", "")[:120], **facts} for n, facts, r in rows[-2:]
        ],
        "same_failure": repeats,
        "reconsider_scene": repeats >= 2,
        "retained_parent": retained["number"] if retained else None,
        "retained_subgoals": held.get("passed", []),
        "retained_supports": held.get("stable_supported_pairs") or [],
        "latest_experiment": _experiment(current, parents),
        "counterexamples": counterexamples,
    }


def layout(scene, contact_subjects=()):
    task = scene.task
    subjects = set(task.objects) | set(task.containers) | set(contact_subjects)
    assets = {i.asset for i in scene.instances if i.name in subjects}
    bases = {r.name: [*r.pose.position_m, *r.pose.quaternion_xyzw] for r in scene.robots}
    result = {
        "world_frame": scene.world_frame,
        "bases_m_xyzw": bases,
        "mesh_proxies": {
            a.name: dict(
                convex_parts=len(a.collision_sources), separate_visual=bool(a.visual_asset)
            )
            for a in scene.assets
            if a.name in assets and a.shape == "mesh"
        },
        "shapes_m": {a.name: [a.shape, *a.dimensions_m] for a in scene.assets if a.name in assets},
    }
    if len(bases) == 2:
        result["base_distance_mm"] = round(1000 * dist(*(v[:3] for v in bases.values())), 2)
    if task.seating:
        result["seating"] = task.seating.model_dump(mode="json")
    if task.hanging:
        result["pegs_m"] = task.hanging.pegs_m
    return result


def stable_pairs(physics, trace_path):
    """Record retained pair relationships for a parent choice, outside the task score."""
    from itertools import permutations

    import numpy as np

    protocol = physics.get("predicate") or {}
    if protocol.get("version") != "nested-bowls-1":
        return None
    band = protocol.get("settling") or {}
    if not {"required_s", "linear_limit_m_s", "angular_limit_rad_s"} <= band.keys():
        return None
    with np.load(trace_path, allow_pickle=False) as data:
        if "contacts_force_xyz_N_depth_m_count" not in data:
            return None
        t = data["time_s"]
        start = int(t.searchsorted(t[-1] - band["required_s"], side="right")) - 1
        if start < 0:
            return None
        names = data["object_names"].tolist()
        subjects = data["contact_object_names"].tolist()
        filters = data["contact_filter_names"].tolist()
        pose = data["objects_pose"][start:]
        speed = np.linalg.norm(
            data["objects_velocity"][start:].reshape(len(pose), len(names), 2, 3), axis=-1
        )
        bounded = (speed <= [band["linear_limit_m_s"], band["angular_limit_rad_s"]]).all(
            axis=(0, 2)
        )
        force = data["contacts_force_xyz_N_depth_m_count"][start:]
        vertical = 1 - 2 * (pose[:, :, 3:5] ** 2).sum(axis=2)
        upright = (vertical >= np.cos(np.deg2rad(protocol["upright_max_deg"]))).all(axis=0)
        pairs = []
        for low, high in permutations(range(len(names)), 2):
            if not (bounded[low] and bounded[high] and upright[low] and upright[high]):
                continue
            gap = pose[:, high, :3] - pose[:, low, :3]
            if not (
                (gap[:, 2] >= protocol["center_z_min_m"]).all()
                and (np.linalg.norm(gap[:, :2], axis=1) <= protocol["xy_max_m"]).all()
                and names[high] in subjects
                and names[low] in filters
            ):
                continue
            loads = force[:, subjects.index(names[high]), filters.index(names[low])]
            if ((loads[:, 2] > 0) & (loads[:, 4] > 0)).any():
                pairs.append([names[low], names[high]])
        return pairs
