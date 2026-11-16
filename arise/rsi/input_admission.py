"""Explicit, metadata-only source admission before freezing a new input version."""

from pathlib import Path

from arise.domain.contracts import SceneSpec, read_contract
from arise.domain.embodiment import Embodiment


def fitting_read_access(root: Path | None, workspace: Path, config):
    """Read-only same-source history; callers still snapshot exact consumed files."""
    import json
    import sqlite3

    from arise.rsi.memory import fitting_lineage
    from arise.runtime.provenance import digest

    root = root.resolve() if root is not None else None
    workspace = workspace.resolve()
    admitted = {Path(p).resolve() for p in getattr(config, "method_inputs", ())}
    summary = getattr(config, "resources", {}).get("summary_recovery")
    if summary and Path(summary).is_file():
        admitted.add(Path(summary).resolve())
    if root is None:
        return (workspace,), admitted
    ledger = root / "ledger.sqlite"
    if workspace.parent != root / "agents" or not ledger.exists():
        return (workspace,), admitted
    owners = fitting_lineage(ledger, workspace.name)
    roots = tuple(root / "agents" / owner for owner in owners)
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        rows = [(kind, json.loads(raw)) for kind, raw in db.execute(
            "SELECT kind,detail FROM events WHERE entity IN ("
            + ",".join("?" for _ in owners)
            + ") AND kind IN ('review_requested','review_result') ORDER BY id", owners
        )]
    complete = {v["review_id"] for k, v in rows
                if k == "review_result" and v.get("state") == "completed"}
    for kind, value in rows:
        versions = {}
        if kind == "review_requested" and value.get("review_id") in complete:
            definition = value.get("definition", {})
            if definition.get("packet", {}).get("split") == "fit":
                versions = {**definition.get("files", {}), **definition.get("images", {})}
        elif kind == "review_result" and value.get("state") == "completed":
            directory = Path(value.get("report", "")).resolve().parent
            if directory.is_relative_to(root / "agents") and directory.name.startswith(
                tuple(owner + "-review-" for owner in owners)
            ):
                versions = {p: sha for p, sha in value.get("artifacts", {}).items()
                            if Path(p).resolve().is_relative_to(directory)}
        for name, sha in versions.items():
            path = Path(name).resolve()
            if path.is_file() and digest(path) == sha:
                admitted.add(path)
    return roots, admitted


def normalize_declarations(scene: SceneSpec) -> tuple[SceneSpec, list[dict]]:
    changes, robots, assets = [], [], []
    for robot in scene.robots:
        if robot.description is not None:
            description = read_contract(robot.description, Embodiment)
            usd = (robot.description.parent / description.usd).resolve()
            if Path(robot.model).is_absolute() and Path(robot.model).resolve() == usd:
                changes.append(
                    {
                        "path": f"robots/{robot.name}/model",
                        "before": robot.model,
                        "after": description.family,
                        "native_usd": str(usd),
                    }
                )
                robot = robot.model_copy(update={"model": description.family})
        robots.append(robot)
    for asset in scene.assets:
        if (
            asset.shape == "curtain"
            and not asset.dynamic
            and asset.physics
            and asset.physics.contact_offset_m is not None
        ):
            changes.append(
                {
                    "path": f"assets/{asset.name}/physics/contact_offset_m",
                    "before": asset.physics.contact_offset_m,
                    "after": None,
                    "reason": "visual curtain authoring emits no collision shapes",
                }
            )
            asset = asset.model_copy(
                update={"physics": asset.physics.model_copy(update={"contact_offset_m": None})}
            )
        assets.append(asset)
    return SceneSpec.model_validate(
        scene.model_copy(update={"robots": tuple(robots), "assets": tuple(assets)}).model_dump()
    ), changes
