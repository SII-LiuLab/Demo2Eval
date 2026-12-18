"""Build matched reviewer evidence and request a decision for a measured round."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from demo2eval.domain.contracts import (
    PhysicsSpec,
    SceneSpec,
    read_contract,
)
from demo2eval.refinement.agent import AGENT_ERRORS, Decision, Review, run_agent
from demo2eval.refinement.boundaries import measure_boundaries
from demo2eval.refinement.candidate import measured_scene
from demo2eval.refinement.closeups import (
    capture_closeup,
    focus_frames,
    signed_image,
    source_picture,
)
from demo2eval.refinement.config import Case
from demo2eval.refinement.memory import history, layout, stable_pairs
from demo2eval.refinement.responses import provider_limit
from demo2eval.refinement.selection import _untried_tools, candidate_parents, replay_allowance
from demo2eval.refinement.session import checkpoint_state
from demo2eval.refinement.tools import (
    GEOMETRY_TOOLS,
    MEASUREMENT_TOOLS,
    tool_cards,
)
from demo2eval.refinement.tools.readback import _measure_tools, _summary
from demo2eval.refinement.verify import read_report
from demo2eval.rendering.media import paired_review
from demo2eval.runtime.layout import atomic_json, saved
from demo2eval.runtime.provenance import digest


def _grasp_registration(case, scene, bundle, directory):
    path = directory / "grasp-registration.json"
    if path.is_file():
        return saved(path)
    if (directory / "receipt.json").is_file():
        return None

    from demo2eval.refinement.session import clearance_plan

    try:
        reach = clearance_plan(case, scene, bundle).get("nominal_reset_reach")
    except (OSError, RuntimeError, ValueError) as error:
        report = {"status": "unavailable", "reason": str(error)[:500]}
    else:
        if not reach:
            return None
        report = {
            "reset_reach": reach,
            "scope": (
                "Sampled CAD, recorded joints and opening, and the current scene's reset poses. "
                "A positive pad gap places the declared surfaces apart at that sample. A zero "
                "gap leaves contact undetermined."
            ),
            "review_check": (
                "Before tuning a failed pickup, compare both pad gaps and native contacts at the "
                "observed reset. For repeated misses on one arm, compare fixed-view object "
                "placement with moving wrist and tool-to-support alignment. Distinguish a shared "
                "mount or geometry error from per-object reset errors."
            ),
        }
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(path, report)
    return report


def _decision_context(case, root, state, row, choices, *, bundle=None, scene=None):
    parents = candidate_parents(case, state, row, choices)
    result = {
        "task": state["task"],
        "recorded_instruction": getattr(bundle, "task_description", "")[:600],
        "source_channels": sorted({stream.kind for stream in getattr(bundle, "streams", ())}),
        "source_outcome": case.source_outcome,
        "remaining_replays": replay_allowance(case, state, row["number"], row["task"]["status"]),
        "tool_choices": tool_cards(choices),
        "native_finger_filters": row["physics"].get("finger_filters"),
        "candidate_parent_options": [
            {
                "round": n,
                **{k: r[k] for k in ("recording_start", "change", "scene_sha256") if k in r},
            }
            for n, r in parents.items()
            if r.get("native_state") == "completed"
        ],
    }
    retained = parents.get(state.get("best_round") or state.get("best_diagnostic_round"), row)
    if retained is not row or scene is None:
        if version := retained.get("scene_sha256"):
            path = root / retained["directory"] / "scene.yaml"
            scene = measured_scene(path, version)
    if scene is not None:
        result["parent_scene"] = {
            "round": retained["number"],
            "scene_sha256": retained.get("scene_sha256"),
            "layout": layout(scene, case.contact_subjects),
            "scored_instances": [*scene.task.objects, *scene.task.containers],
            "assets": {
                a.name: {"physics": a.physics.model_dump(mode="json", exclude={"provenance"})}
                for a in scene.assets
                if a.dynamic and a.physics
            },
            "instances": {
                i.name: {"asset": i.asset, "pose": i.pose.model_dump(mode="json")}
                for i in scene.instances
                if i.name in {*scene.task.objects, *scene.task.containers, *case.contact_subjects}
            },
        }
    return result


def _views(row, focused=False):
    views = row.get("comparisons", ())
    broad = [v for v in views if v.get("scope") != "closeup"]
    crops = [v for v in views if v.get("scope") == "closeup"]

    def first_each(items):
        result = {}
        for view in items:
            result.setdefault(view["camera"], view)
        return list(result.values())

    first = first_each(broad)
    if focused:
        events = [v for v in crops if v.get("phase")]
        if not first:
            return events[:4]
        acting = [v for v in events if v.get("acting")] or events
        acting.sort(key=lambda v: v["pairs"][0]["source_frame"] if v["pairs"] else -1)
        if acting:
            middle = next(
                (v for v in acting if v["phase"] in {"load", "contact"}), acting[len(acting) // 2]
            )
            return first[:1] + list(
                {v["file"]: v for v in (acting[0], middle, acting[-1])}.values()
            )
    if first:
        terminal = max(
            (v for v in broad if v["camera"] == first[0]["camera"]),
            key=lambda v: max((p["source_frame"] for p in v.get("pairs", ())), default=-1),
        )
        if focused:
            return first[:1] + [terminal]
        first.append(terminal)
    views_by_file = {}
    for view in (*first, *first_each(crops), *crops, *broad):
        views_by_file.setdefault(view["file"], view)
    return list(views_by_file.values())[:6]


def _review_images(row: dict, root: Path, *, focused=False) -> tuple[Path, ...]:
    directory = root / row["directory"]
    images = []
    for view in _views(row, focused):
        path = signed_image(root, directory / view["file"], view["sha256"])
        if path is None:
            raise ValueError("review image failed capture hash verification")
        images.append(path)
    return tuple(images)


def _supplemental_views(case: Case) -> tuple[Path, ...]:
    return tuple(p for p in case.assets if p.name.endswith(".review-source.jpg"))[:3]


def _source_recheck(case, root, row, bundle, memory):
    focus = row.get("physics", {}).get("focus") or {}
    if not memory.get("reconsider_scene") or not focus or not getattr(bundle, "streams", None):
        return None
    views = [v for v in row.get("comparisons", ()) if v.get("phase") and v.get("pairs")]
    if not views:
        return None
    acting = [view for view in views if view.get("acting")] or views
    fixed = next((view for view in views if view["camera"] != acting[0]["camera"]), None)
    selected = {
        (v["camera"], v["pairs"][0]["source_frame"]): v["pairs"][0].get("source_s")
        for v in (*acting[:3], *([fixed] if fixed else ()))
    }
    frames = [
        {"camera": cam, "source_frame": i, "source_s": stamp}
        for (cam, i), stamp in selected.items()
    ]
    images = tuple(source_picture(bundle, root, cam, index) for cam, index in selected)
    scope = (
        memory["protocol"],
        focus.get("subject"),
        focus.get("arm"),
        (memory["trials"][-1].get("event") or {}).get("phase"),
        frames,
        [digest(p) for p in images],
        case.agents.model,
        case.agents.reviewer_effort,
        digest(Path(__file__).parent / "prompts/source.md"),
    )
    directory = root / "source-rechecks" / sha256(repr(scope).encode()).hexdigest()[:16]
    try:
        value = run_agent(
            case.agents,
            "source",
            directory,
            {"recorded_instruction": bundle.task_description, "original_frames": frames},
            images,
        )
        return {"observation": value.model_dump(mode="json"), "id": directory.name}
    except AGENT_ERRORS as error:
        if provider_limit(str(error)) == "quota":
            raise
        return {"unavailable": type(error).__name__}


def _source_observations(case: Case, episode: str) -> list[dict]:
    result = []
    for path in reversed(case.assets):
        if not path.name.endswith(".review-observation.json"):
            continue
        try:
            observation = saved(path) if path.stat().st_size <= 4500 else None
        except (OSError, ValueError):
            observation = None
        if not isinstance(observation, dict):
            result.append(
                {
                    "artifact": path.name,
                    "status": "unavailable",
                    "reason": "unreadable or over 4500 bytes",
                }
            )
        elif observation.get("episode") == episode:
            result.append({**observation, "artifact": path.name, "sha256": digest(path)})
        if len(result) == 4:
            break
    return result[::-1]


def _physical_focus(physics):
    focus = physics.get("focus") or {}
    moving = (physics.get("trace_summary") or {}).get("terminal_motion") or {}
    if focus.get("settling") and len(moving) == 1 and focus.get("subject") not in moving:
        subject = next(iter(moving))
        arm = next(
            (
                event["arm"]
                for event in reversed(physics.get("interactions", ()))
                if event["subject"] == subject
            ),
            None,
        )
        return {**focus, "subject": subject, "arm": arm}
    return focus


def _rim_cues(components, guide, trace_path):
    result = {
        name: {**rim, "first_guide_load_s": None, "guide_already_loaded": None}
        for name, item in components.get("objects", {}).items()
        if (rim := item.get("rim_approach"))
    }
    if not result:
        return result
    import numpy as np

    with np.load(trace_path, allow_pickle=False) as trace:
        subjects = trace.get("contact_object_names", np.array([])).tolist()
        partners = trace.get("contact_filter_names", np.array([])).tolist()
        if guide not in partners or "contacts_force_xyz_N_depth_m_count" not in trace:
            return result
        values = trace["contacts_force_xyz_N_depth_m_count"][:, :, partners.index(guide)]
        clock = trace["time_s"]
        for name, rim in result.items():
            if name in subjects:
                pair = values[:, subjects.index(name)]
                start = rim.get("unsupported_since_s", clock[0])
                loaded = np.flatnonzero(
                    (clock >= start - 1e-9)
                    & (pair[:, 4] > 0)
                    & (np.linalg.norm(pair[:, :3], axis=1) > 0)
                )
                if loaded.size:
                    first_load = round(float(clock[loaded[0]]), 6)
                    rim.update(
                        first_guide_load_s=first_load,
                        guide_already_loaded=first_load <= rim["time_s"],
                    )
    return result


def _take(values, names):
    return {k: values[k] for k in names.split() if k in values and values[k] is not None}


def _review_context(row: dict, *, brief=False) -> dict:
    packet = _take(row, "number change paired_round render_readback fixture_boundary_evidence")
    packet["task"] = _take(row.get("task", {}), "status reason")
    physics = row.get("physics", {})
    native = _take(physics, "metrics checks predicate rim_approach")
    if physics.get("focus"):
        native["focus"] = _physical_focus(physics)
    elif physics.get("interactions"):
        native["first_interaction"] = physics["interactions"][0]
    native["trace_summary"] = _take(
        physics.get("trace_summary") or {},
        "failure_components motion_window precontact_motion terminal_motion",
    )
    native["peaks"] = [
        _take(x, "subject other penetration_max_m penetration_time_s normal_force_max_N")
        for x in physics.get("contact_peaks", [])[:2]
    ]
    if not brief:
        packet["visual"] = _take(row.get("visual", {}), "status metrics")
    packet["physics"] = native
    packet["comparisons"] = [
        dict(
            camera=v["camera"], phase=v.get("phase"), frames=[p["source_frame"] for p in v["pairs"]]
        )
        for v in _views(row, focused=brief)
    ]
    return packet


def _memory_view(memory):

    def trial(e):
        result = _take(e, "round start parent verdict observed")
        for name in ("change", "predicted", "refuted_hypothesis", "next_test"):
            if e.get(name):
                result[name] = e[name][:300]
        return result

    data = _take(
        memory, "protocol same_failure retained_parent retained_subgoals retained_supports"
    )
    data["trials"] = [
        _take(r, "start status passed missing event failed_audits")
        for r in memory.get("trials", ())
    ]
    data["counterexamples"] = [trial(e) for e in memory.get("counterexamples", ())]
    data["latest_experiment"] = trial(memory.get("latest_experiment") or {})
    return data


def _review_closeups(bundle, directory, row, cameras, requests):
    if not requests:
        return []
    path = directory / "closeups.json"
    if path.exists():
        images = saved(path)
        if [request.model_dump(mode="json") for request in requests] != [
            _take(c, "camera source_frame question") | {"crop": c.get("crop")} for c in images
        ]:
            raise ValueError("saved crops do not match this request")
        if any(
            c.get("image") and not signed_image(directory, c["image"], c["sha256"]) for c in images
        ):
            raise ValueError("saved closeup changed")
        return images
    images = []
    for i, request in enumerate(requests, 1):
        if request.source_frame >= cameras.get(request.camera, {}).get("frames", 0):
            raise ValueError("camera/frame outside recording")
        output = directory / "pairs" / f"closeup-{i:02}.jpg"
        capture = capture_closeup(bundle, request, output, (directory, row["artifacts"]), None)
        images.append({**request.model_dump(mode="json"), "status": "available", **capture})
    atomic_json(path, images)
    return images


def _paired_turn(config, role, folder, packet, images):
    if config.transport != "responses" or config.architect_effort != config.reviewer_effort:
        return run_agent(config, role, folder, packet, images)
    # Both calls see the same frames. Only the planner sees the verdict and editable fields.
    details = dict(packet)
    shared = {"task": details.pop("task"), "feedback": {"step": role, **details}}
    result = run_agent(config, "visual", folder, shared, images).result
    if not isinstance(result, Review if role == "reviewer" else Decision):
        raise ValueError(f"unexpected visual result for {role}")
    return result


def _decide(case, root, row, state, bundle, scene, directory):
    physical = row["task"]["status"] != "success"
    paired = row.get("paired_round") is not None
    images = _review_images(row, root, focused=physical)
    current = _review_context(row, brief=physical)
    review = {
        "status": "completed",
        "preference": "insufficient_evidence",
        "remaining_gain": "unknown",
    }
    if paired and not physical and images and row["visual"]["status"] == "measured":
        verdict = _paired_turn(
            case.agents,
            "reviewer",
            directory / "reviewer",
            {
                "task": state["task"],
                "comparisons": current["comparisons"],
                "reference": row["paired_round"],
                "candidate": row["number"],
            },
            images,
        )
        witnessed = any(
            item["camera"] == verdict.camera and verdict.source_frame in item["frames"]
            for item in current["comparisons"]
        )
        if witnessed or verdict.preference == "insufficient_evidence":
            review.update(verdict.model_dump(mode="json"))
        else:
            review["evidence"] = "Reviewer cited a frame outside the comparison."
    try:
        return _next_experiment(
            case, root, row, state, bundle, scene, directory, current, images, review
        )
    except AGENT_ERRORS as error:
        if "evidence" not in review:
            raise
        return dict(review, kind="stop", reason=str(error)[:500])


def _next_experiment(case, root, row, state, bundle, scene, directory, current, images, review):
    physical = row["task"]["status"] != "success"
    remaining = replay_allowance(case, state, row["number"], row["task"]["status"])
    if remaining == 0 or (case.stop_on_success and not physical):
        return review
    _, choices = _untried_tools(case, state, row, root=root)
    if physical:
        from demo2eval.refinement.tools import before_success

        choices = [
            c
            for c in choices
            if before_success(c["operation"]) or c["operation"] in MEASUREMENT_TOOLS
        ]
    else:
        choices = [c for c in choices if c["operation"] not in GEOMETRY_TOOLS]
    memory = history(state, row)
    if (
        not physical
        and row["visual"]["status"] == "measured"
        and (not state["best_round"] or review["preference"] == "candidate")
    ):
        state = {**state, "best_round": row["number"]}
    packet = _decision_context(case, root, state, row, choices, bundle=bundle, scene=scene)
    packet["preferred_parent"] = packet["parent_scene"]["round"]
    packet.update(
        current=current,
        history=_memory_view(memory),
        cameras={
            s.name: {"frames": state["cameras"][s.name]["frames"], "resolution": s.resolution}
            for s in scene.sensors
        },
        physics_fields=sorted(PhysicsSpec.model_fields.keys() - {"provenance"}),
        examples=[
            m for m in state["plan"].get("methods", ()) if m["trigger"] == row["task"]["status"]
        ],
        supplemental=_source_observations(case, scene.case)[-1:] or None,
    )
    if physical:
        packet["registration"] = (
            _grasp_registration(case, scene, bundle, directory / "scene_architect-1")
            if case.support_instance
            else None
        )
        packet["independent_source"] = _source_recheck(case, root, row, bundle, memory)
    else:
        packet["appearance"] = {
            a.name: {
                "shape": a.shape,
                "color_rgb": a.color_rgb,
                "material": {"roughness": a.material.roughness} if a.material else None,
            }
            for a in scene.assets
        }
        packet["comparison"] = review.copy()
    inputs = images
    if case.agents.event_first and physical and getattr(bundle, "streams", ()):
        sensor = next((s for s in scene.sensors if not s.mount), scene.sensors[0])
        inputs = (source_picture(bundle, root, sensor.name, 0), *inputs)
        packet["first_image"] = {"camera": sensor.name, "source_frame": 0}
    inputs += _supplemental_views(case)[:1]
    if not physical and case.review_reference:
        packet["reference_note"] = case.review_reference.note
        inputs += case.review_reference.images
    turn = _paired_turn if not physical and row.get("paired_round") is not None else run_agent
    decision = turn(case.agents, "scene_architect", directory / "scene_architect-1", packet, inputs)
    if decision.kind == "observe":
        measurements = [m.model_dump(mode="json") for m in decision.measurements]
        known = {t["id"] for t in choices if t["operation"] in MEASUREMENT_TOOLS}
        if any(m["tool_id"] not in known for m in measurements):
            raise ValueError("requested measurement is unavailable for this capture")
        results = _measure_tools(case, root / "case.yaml", row, state, measurements)
        crops = _review_closeups(bundle, directory, row, state["cameras"], decision.closeups)
        extra = tuple(Path(c["image"]) for c in crops if c["status"] == "available")
        review["new_measurements"] = [{k: v for k, v in m.items() if k != "facts"} for m in results]
        facts = [_summary(m) for m in results]
        already_seen = {
            m.get("sha256")
            for prior in state["rounds"]
            for m in prior.get("review", {}).get("new_measurements", ())
        }
        new_images = {digest(p) for p in extra} - {digest(p) for p in inputs}
        if not (
            new_images
            or any(
                m["status"] == "measured" and m.get("facts") and m.get("sha256") not in already_seen
                for m in facts
            )
        ):
            return dict(review, kind="stop", reason="No new evidence", priority=decision.evidence)
        packet["feedback"] = {
            "question": decision.evidence,
            "new_image_count": len(new_images),
            "measurements": facts,
            "frames": [
                {k: v for k, v in c.items() if k in ("camera", "source_frame", "crop", "status")}
                for c in crops
            ],
            "allowed": ["propose", "stop"],
        }
        decision = run_agent(
            case.agents, "scene_architect", directory / "scene_architect-2", packet, inputs + extra
        )
        if decision.kind == "observe":
            raise ValueError("observation budget exhausted")
    review.update(
        kind=decision.kind,
        assessment=decision.evidence,
        trial_verdict=decision.trial_verdict,
        priority=decision.evidence,
    )
    if experiment := decision.experiment:
        if experiment.tool_id and experiment.tool_id not in {
            t["id"] for t in packet["tool_choices"] if t["kind"] != "measure"
        }:
            raise ValueError("experiment requires a listed preparation")
        if experiment.parent not in {p["round"] for p in packet["candidate_parent_options"]}:
            raise ValueError("experiment needs a measured parent")
        review.update(experiment=experiment.model_dump(mode="json"), remaining_gain="meaningful")
    else:
        review.update(remaining_gain="marginal", reason=decision.evidence)
    return review


def _review(case: Case, root: Path, row: dict, state: dict, bundle):
    directory = root / row["directory"]
    if row["task"]["status"] == "unavailable" and "replay.npz" not in row.get("artifacts", {}):
        return {
            "status": "unavailable",
            "reason": row["task"]["reason"],
        }
    incumbent = next((r for r in state["rounds"] if r["number"] == state["best_round"]), None)
    scene_path = directory / "scene.yaml"
    version = row.get("scene_sha256")
    scene = measured_scene(scene_path, version) if version else read_contract(scene_path, SceneSpec)
    if not row.get("review_evidence_complete"):
        row.pop("paired_round", None)
        row["comparisons"] = []
        contacts = {}
        if {"replay.yaml", "replay.npz"} <= row.get("artifacts", {}).keys():
            from demo2eval.simulation.diagnostics import diagnose

            try:
                trace = diagnose(directory / "scene.yaml", directory, limit=3)
                components = trace.get("task_components", {})
                contacts = components.get("actor_contacts", {})
                row["physics"]["interactions"] = contacts.get("events", [])
                row["physics"]["rim_approach"] = _rim_cues(
                    components, scene.task.container, directory / "replay.npz"
                )
                row["physics"]["finger_filters"] = {
                    arm: info["finger_filters"]
                    for part in contacts.get("objects", {}).values()
                    for arm, info in part["actors"].items()
                }
                row["physics"]["trace_summary"] = {
                    "objects": trace["objects"],
                    "tracking_peaks": trace["largest_target_tracking_errors"],
                    "failure_components": components.get("failure_components"),
                    "motion_window": components.get("motion_window"),
                    "precontact_motion": contacts.get("precontact_motion"),
                    "terminal_motion": {
                        name: [
                            round(item["final_speed_m_s"], 5),
                            round(item["final_angular_speed_rad_s"], 5),
                        ]
                        for name, item in components.get("objects", {}).items()
                        if item.get("final_still") is False
                    },
                }
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                row["physics"]["trace_summary_error"] = str(error)[:500]
        try:
            reference = (
                root / incumbent["directory"]
                if incumbent
                and row["visual"].get("status") == incumbent["visual"].get("status") == "measured"
                else None
            )
            versions = [(row, directory)]
            if reference is not None:
                versions.append((incumbent, reference))
            for item, folder in versions:
                for name in (
                    "replay.npz",
                    "frames.npz",
                    *(f"{view}.mp4" for view in state["cameras"]),
                ):
                    artifact = folder / name
                    if artifact.is_file() and digest(artifact) != item["artifacts"].get(name):
                        raise ValueError(f"review input failed capture hash verification: {name}")
            if "replay.npz" in row.get("artifacts", {}):
                row["physics"]["stable_supported_pairs"] = stable_pairs(
                    row["physics"], directory / "replay.npz"
                )
            packet = paired_review(
                bundle, directory, tuple(state["cameras"]), directory / "pairs", incumbent=reference
            )
            selections = packet.get("views", ())
            if reference is not None and {
                view["camera"] for view in selections if view.get("compared_incumbent")
            } == set(state["cameras"]):
                row["paired_round"] = incumbent["number"]
            row["comparisons"] = [
                {
                    "camera": view["camera"],
                    "file": str(Path(view["image"]).relative_to(directory)),
                    "sha256": view["sha256"],
                    "pairs": view["pairs"],
                }
                for view in selections
            ]
            row["comparison_error"] = packet.get("reason")
            if (
                row["task"]["status"] in {"failure", "unverified"}
                and "replay.npz" in row.get("artifacts", {})
                and not case.diagnostic_until_s
            ):
                row["comparisons"] += focus_frames(
                    bundle,
                    directory,
                    row,
                    state["cameras"],
                    contacts.get("events"),
                    mounts={s.name: s.mount for s in scene.sensors},
                    settling_s=scene.task.stable_s,
                )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            row["comparison_error"] = str(error)[:1000]
        row["review_evidence_complete"] = not row.get("comparison_error")
        if state.get("pending") is row:
            checkpoint_state(root / "run.json", state)
    for version in (row, incumbent):
        if version is None:
            continue
        captured = root / version["directory"]
        if "replay.yaml" in version.get("artifacts", {}):
            import yaml

            try:
                sensor = read_report(captured / "replay.yaml").get("sensor_backend") or {}
                static = sensor.get("static_background_pixels")
                opaque = sensor.get("gaussian_opaque_supported_pixels")
                if static and opaque is not None:
                    version["render_readback"] = {
                        "opaque_fraction_on_native_static_labels": opaque / static,
                        "native_static_pixels": static,
                        "native_foreground_preserved_pixels": sensor.get(
                            "native_foreground_preserved_pixels"
                        ),
                    }
            except (OSError, ValueError, yaml.YAMLError):
                version["render_readback"] = {"status": "unavailable"}
        if "fixture_boundary_evidence" in version:
            continue
        try:
            edge_report = measure_boundaries(case.assets, scene.case, captured / "semantic.npz")
            if edge_report is not None:
                version["fixture_boundary_evidence"] = edge_report
        except (OSError, ValueError, KeyError) as error:
            version["fixture_boundary_evidence"] = {"status": "unavailable", "reason": str(error)}

    if not case.agents:
        return {"status": "local_review"}
    try:
        result = _decide(case, root, row, state, bundle, scene, directory)
    except AGENT_ERRORS as error:
        result = {"status": "unavailable", "reason": str(error)[:500]}
    result["calls"] = [
        {k: v for k, v in saved(p).items() if k in ("role", "state", "elapsed_s", "provider")}
        for role in ("reviewer", "scene_architect-1", "scene_architect-2")
        if (p := directory / role / "receipt.json").is_file()
    ]
    return result
