"""Reuse attested unchanged dynamics; appearance and formal repeat verification stay separate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arise.runtime.provenance import digest
from arise.runtime.store import Store


def admitted_capture(root, experiment, directory, benchmark):
    """Read an attested fitting capture, including assessment and same-source ancestors."""
    import yaml

    from arise.domain.contracts import SceneSpec, read_contract
    from arise.rsi.memory import fitting_lineage

    directory = directory.resolve()
    owners = fitting_lineage(root / "ledger.sqlite", experiment)
    allowed = [root / kind / owner for kind in ("agents", "assessments") for owner in owners]
    if not any(directory.is_relative_to(path.resolve()) for path in allowed):
        raise ValueError("diagnostics require this fitting owner's capture, not another source")
    source, report, trace = (
        directory / name for name in ("scene.yaml", "replay.yaml", "replay.npz")
    )
    scene = read_contract(source, SceneSpec)
    native = yaml.safe_load(report.read_text())
    if scene.case != benchmark.template.case or scene.task != benchmark.template.task:
        raise ValueError("diagnostic capture has another source or predicate")
    if native.get("episode") != scene.case or native.get("scene_sha256") != digest(source):
        raise ValueError("diagnostic capture scene binding changed")
    with Store(root / "ledger.sqlite") as store:
        rows = store.db.execute(
            "SELECT id,result FROM runs WHERE capability='isaac' AND state='completed'"
        ).fetchall()
    for row in rows:
        result = json.loads(row["result"])
        outputs = result.get("outputs", {})
        if str(report) not in outputs or str(trace) not in outputs:
            continue
        if any(digest(path) != outputs[str(path)] for path in (report, trace)):
            raise ValueError("diagnostic capture bytes changed")
        return {"run": row["id"], "scene": scene, "report": native}
    raise ValueError("diagnostic capture has no completed native execution attestation")


def physics_identity(scene, evaluator, benchmark_identity):
    effective, source = evaluator._replay_configuration(scene)
    value = effective.model_dump(mode="json")
    for key in ("version", "render", "sensors", "execution_profile", "replay_response"):
        value.pop(key, None)
    for asset in value["assets"]:
        for key in ("color_rgb", "visual_asset", "visual_materials", "material", "surface_bands"):
            asset.pop(key, None)

    def stable(node):
        if isinstance(node, dict):
            return {k: stable(v) for k, v in node.items() if k not in {"provenance", "basis"}}
        if isinstance(node, list):
            return [stable(v) for v in node]
        if isinstance(node, str) and Path(node).is_absolute() and Path(node).is_file():
            return {"sha256": digest(Path(node))}
        return node

    return hashlib.sha256(
        json.dumps([benchmark_identity, source, stable(value)], sort_keys=True).encode()
    ).hexdigest()


def reuse(root, experiment, identity, *, contacts=False, until_s=None):
    with Store(root / "ledger.sqlite") as store:
        rows = store.db.execute(
            "SELECT detail FROM events WHERE entity=? "
            "AND kind='native_physics_observed' ORDER BY id DESC",
            (experiment,),
        ).fetchall()
    for row in rows:
        saved = json.loads(row[0])
        if saved["physics_identity"] != identity:
            continue
        paths = saved["evidence"]
        if any(not Path(p).is_file() or digest(Path(p)) != sha for p, sha in paths.items()):
            raise ValueError("retained native physics evidence changed")
        result = saved["result"]
        directory = Path(result["report_path"]).parent
        if contacts and not (directory / "contacts.npz").is_file():
            continue
        if until_s is not None and until_s > saved["source_duration_s"]:
            continue
        result = {
            **result,
            "reused_physics": True,
            "cached": True,
            "review_images": [],
            "visual_evidence": None,
            "requested_window_s": [0, until_s] if until_s else None,
            "scope": "Attested unchanged dynamics reused; no new experiment or current "
            "appearance claim. Task outcome belongs to the saved full replay. Use native.render "
            "for changed appearance, or change a physical hypothesis for a new native test.",
        }
        with Store(root / "ledger.sqlite") as store:
            store.event(
                experiment,
                "native_physics_reused",
                {"physics_identity": identity, "run": result["run"], "window_until_s": until_s},
            )
        return result
    return None


def remember(root, experiment, identity, result):
    import yaml

    from arise.rsi.evidence import physical_constraints

    report = Path(result["report_path"])
    native = yaml.safe_load(report.read_text())
    full = physical_constraints(native).get("full_replay") is True
    directory = report.parent
    files = [directory / "scene.yaml", report, directory / "replay.npz"]
    files.extend(
        directory / name
        for name in ("interaction-colliders.json", "interaction-colliders.npz")
        if (directory / name).is_file()
    )
    if (directory / "contacts.npz").is_file():
        files.append(directory / "contacts.npz")
    if result.get("proposal_scene"):
        files.append(Path(result["proposal_scene"]))
    if result.get("proposal_initial_state"):
        files.append(Path(result["proposal_initial_state"]))
    with Store(root / "ledger.sqlite") as store:
        store.event(
            experiment,
            "native_physics_observed" if full else "native_phase_observed",
            {
                "physics_identity": identity,
                "full_replay": full,
                "source_duration_s": native["source_duration_s"],
                "evidence": {str(p): digest(p) for p in files},
                "result": result,
            },
        )


def frontier(root, experiment, limit=8):
    """Keep pre-profile candidate paths and effective R evidence even before formal grading."""
    with Store(root / "ledger.sqlite") as store:
        rows = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind IN "
            "('native_physics_observed','native_phase_observed') ORDER BY id DESC",
            (experiment,),
        ).fetchall()
    result = []
    seen = set()
    for row in rows:
        saved = json.loads(row[0])
        key = saved["physics_identity"]
        if key in seen:
            continue
        seen.add(key)
        item = saved["result"]
        result.append(
            {
                "physics_identity": key,
                "run": item.get("run"),
                "proposal_scene": item.get("proposal_scene"),
                "proposal_initial_state": item.get("proposal_initial_state"),
                "effective_R_scene": item.get("captured_scene"),
                "native_report": item.get("report_path"),
                "full_replay": saved.get("full_replay", True),
                "task_outcome": item.get("diagnostics", {}).get("task_outcome"),
                "actor_contacts": item.get("diagnostics", {})
                .get("motion", {})
                .get("task_components", {})
                .get("actor_contacts"),
                "scope": "Measured fitting frontier, not certified reconstruction. Restore "
                "R and source assets and validate associated reset metadata before continuation.",
            }
        )
        if len(result) >= limit:
            break
    return result
