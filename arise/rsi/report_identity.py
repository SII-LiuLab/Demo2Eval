"""Project scene identities without mixing another source, owner, method or epoch."""

from __future__ import annotations

import re
from pathlib import Path

from arise.rsi.report_data import read_action


def run_views(task, events, points, methods, media):
    labels = {m["candidate"]: m["label"] for m in methods}
    entities = list(dict.fromkeys(e["entity"] for e in events))
    runs = []
    for entity in entities:
        own = [e for e in events if e["entity"] == entity]
        identity = next((e["detail"] for e in own if e["kind"] == "scene_identity"), None)
        if identity is None:
            version = re.search(r"-v(\d+)-", entity)
            epoch = re.search(r"-e(\d+)-", entity)
            identity = {
                "entity": entity,
                "task": task,
                "phase": "comparison"
                if "-comparison-" in entity or "-trial-" in entity
                else "formal"
                if "-formal-" in entity
                else "source"
                if entity.startswith("bootstrap-")
                else "warmup",
                "round": int(version[1]) + 1 if version else None,
                "implementation_epoch": int(epoch[1]) if epoch else 0,
                "binding": "legacy identity inferred; no method/source invented",
            }
        measured = [p for p in points if p["entity"] == entity]
        turns = [e for e in own if e["kind"] == "agent_turn"]
        actions = [e for e in own if e["kind"] == "scene_action_received"]
        checkpoints = [e for e in own if e["kind"] == "research_checkpoint"]
        session = {**turns[-1]["detail"], "entity": entity} if turns else None
        if session:
            session["role"] = (
                "源准备"
                if identity["phase"] == "source"
                else "方法对照"
                if identity["phase"] == "comparison"
                else "场景重建"
            )
            session = {
                k: v
                for k, v in session.items()
                if k
                in {
                    "state",
                    "session",
                    "entity",
                    "model",
                    "effort",
                    "elapsed_s",
                    "item_counts",
                    "worker",
                    "role",
                }
            }
        appraisal = None
        if actions:
            a = read_action(actions[-1])
            if a:
                appraisal = {
                    "author": "scene agent",
                    "text": a.get("rationale"),
                    "intent": a.get("iteration"),
                    "entity": entity,
                    "created": actions[-1]["created"],
                }
        visual = next(
            (
                e
                for e in reversed(checkpoints)
                if e["detail"].get("feedback", {}).get("review_images")
            ),
            None,
        )
        feedback = visual["detail"]["feedback"] if visual else {}
        pin = (measured[-1].get("method_pin") if measured else None) or identity.get("method")
        for point in measured:
            point["identity"] = identity
            if not point.get("method_pin"):
                point["method_pin"] = identity.get("method")
                point["method"] = labels.get(
                    (point["method_pin"] or {}).get("version"), "未绑定方法"
                )
        method = labels.get(
            (pin or {}).get("version"), "试验方法 " + pin["version"][:10] if pin else "未绑定方法"
        )
        capabilities = measured[-1].get("capability_pins", {}) if measured else {}
        checkpoint_capabilities = (
            checkpoints[-1]["detail"].get("capabilities", {}) if checkpoints else {}
        )
        if not capabilities:
            capabilities = checkpoint_capabilities
        runs.append(
            {
                "entity": entity,
                "identity": identity,
                "warmup_round": identity.get("round"),
                "scene_iteration": measured[-1]["round"] or 0 if measured else 0,
                "points": measured,
                "session": session,
                "appraisal": appraisal,
                "method": method,
                "method_pin": pin,
                "capability_pins": capabilities,
                "round": measured[-1]["round"] or 0 if measured else 0,
                "images": [media(p) for p in feedback.get("review_images", []) if media(p)],
                "image_evidence_at": visual["created"] if visual else None,
                "image_candidate": feedback.get("candidate"),
                "image_binding": feedback.get("measurement_identity"),
                "last_assessment_at": measured[-1]["created"] if measured else None,
                "videos": [
                    {"view": p.stem, "url": media(p)}
                    for p in (Path(actions[-1]["detail"].get("output", "")).parent / "final").glob(
                        "*.mp4"
                    )
                ]
                if actions
                else [],
                "created": own[0]["created"],
            }
        )
    running = [r for r in runs if (r["session"] or {}).get("state") in {"running", "starting"}]
    active = (running or runs)[-1]["entity"] if runs else None
    return runs, active
