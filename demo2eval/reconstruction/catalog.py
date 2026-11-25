from __future__ import annotations

from demo2eval.domain.contracts import EvidenceBundle, SceneSpec
from demo2eval.domain.protocol import (
    ObjectCatalog,
)
from demo2eval.runtime.provenance import digest


def audit_catalog(scene: SceneSpec, bundle: EvidenceBundle, catalog: ObjectCatalog) -> dict:
    """Verify reference integrity; curated identity annotations are not automated metrology."""
    if scene.case != bundle.episode or scene.case != catalog.episode:
        raise ValueError("task inventory and source evidence refer to different episodes")
    expected = {o.name for o in catalog.task_objects}
    if set(scene.task.objects) != expected:
        raise ValueError(
            f"task inventory differs: missing={sorted(expected - set(scene.task.objects))}, "
            f"unexpected={sorted(set(scene.task.objects) - expected)}"
        )
    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    sensors = {s.name: s for s in bundle.sensors}
    assets = {a.name: a for a in scene.assets}
    instances = {i.name: i for i in scene.instances}
    verified = {}
    for item in catalog.task_objects:
        if assets[instances[item.name].asset].class_label != item.semantic_class:
            raise ValueError("catalog semantic identity differs from the declared asset")
        for observation in item.observations:
            if observation.sensor not in streams:
                raise ValueError("catalog observation refers to an absent RGB stream")
            stream = streams[observation.sensor]
            if observation.frame >= stream.samples:
                raise ValueError("catalog observation lies outside the recorded stream")
            if str(stream.resource) not in verified:
                verified[str(stream.resource)] = digest(stream.resource)
            if verified[str(stream.resource)] != catalog.source_sha256[observation.sensor]:
                raise ValueError("catalog source hash changed")
            if observation.bbox_xyxy is not None:
                width, height = sensors[observation.sensor].resolution
                x0, y0, x1, y1 = observation.bbox_xyxy
                if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                    raise ValueError("catalog pixels exceed the native image bounds")
    return {
        "verified": True,
        "episode": catalog.episode,
        "objects": sorted(expected),
        "references": verified,
        "scope": "curated object identities and source integrity; not pose or task-success truth",
    }
