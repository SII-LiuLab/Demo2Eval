"""Deterministic retrieval from immutable, evidence-linked experience snapshots."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

RETRIEVER = "experience-conditions-lexical-2"
_COMMON = frozenset(
    "the a an and or of to in on at for from with is are be by this that only use "
    "source fitting observed method compare comparison evidence measured procedure "
    "recorded supported scope when remains should".split()
)


def identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def entry_key(entry: dict) -> str:
    return entry.get("key") or "content:" + identity(_content(entry))


def _content(entry):
    return {
        key: value
        for key, value in entry.items()
        if (key, value) not in (("program", None), ("outcome", "unmeasured"))
    }


def merge_entries(inherited, additions) -> list[dict]:
    """A stable key denotes a revision lineage; identical entries add no new memory."""
    memory = {entry_key(entry): entry for entry in inherited}
    for entry in additions:
        key = entry_key(entry)
        previous = memory.get(key)
        if (
            previous
            and _content(previous) != _content(entry)
            and previous["version"] == entry["version"]
        ):
            raise ValueError("changed experience requires a new version for its stable key")
        memory[key] = entry
    return [memory[key] for key in sorted(memory)]


def _terms(value: str) -> set[str]:
    terms = set(re.findall(r"[a-z][a-z0-9_]+", value.casefold())) - _COMMON
    for phrase in re.findall(r"[\u4e00-\u9fff]+", value):
        terms.update(phrase[i : i + 2] for i in range(len(phrase) - 1))
    return terms


def compatible(required, current):
    """Declared requirements must match before lexical ranking can transfer advice."""
    for name, values in required.items():
        available = set((current or {}).get(name, ()))
        if not available or not set(values) <= available:
            return False
    return True


def scene_conditions(config, scene):
    from arise.rsi.evaluation import execution_references

    references = execution_references(config)
    values = {
        "backend": ("isaac-physx",),
        "replay_arm": (references["replay_arm"],),
        "replay_gripper": (references.get("replay_gripper") or references["replay_arm"],),
        "plant_reference": (references["plant_command_source"],),
        "embodiment": tuple(sorted({r.model for r in scene.robots})),
        "contact_topology": (scene.task.kind,),
        "observations": tuple(sorted({s.kind for s in scene.sensors})),
        "gripper": tuple(
            sorted(
                {
                    a.joint_type
                    for r in scene.robots
                    for a in r.actuators
                    if set(a.joints) - set(r.joints)
                }
            )
        ),
    }
    return {
        key: value
        for key, value in values.items()
        if value and all(isinstance(v, str) for v in value)
    }


def retrieve(
    entries, query: str, *, max_entries=6, byte_limit=12000, conditions=None
) -> list[dict]:
    if not 1 <= max_entries <= 16 or not 256 <= byte_limit <= 24000:
        raise ValueError("experience retrieval exceeds its bounded protocol")
    terms = _terms(query)
    active = [
        entry
        for entry in entries
        if entry.get("status", "active") == "active"
        and compatible(entry.get("conditions", {}), conditions)
    ]
    fields = [
        (
            _terms(" ".join(entry.get("applicability", ()))),
            _terms(entry["context"]),
            _terms(entry["procedure"]),
        )
        for entry in active
    ]
    frequency = Counter(term for groups in fields for term in set.union(*groups))
    ranked = []
    for entry, groups in zip(active, fields, strict=True):
        score = sum(
            weight / frequency[term]
            for weight, group in zip((3, 2, 1), groups, strict=True)
            for term in terms & group
        )
        if score:
            ranked.append((-score, entry_key(entry), entry))
    selected = []
    for _, _, entry in sorted(ranked, key=lambda row: row[:2]):
        if len(json.dumps([*selected, entry], ensure_ascii=False).encode()) <= byte_limit:
            selected.append(entry)
        if len(selected) >= max_entries:
            break
    return selected


def render(entries) -> str:
    if not entries:
        return ""
    return (
        "\nRelevant archived experience; applicability must be checked against current "
        "observations. Retrieval is not execution or measured benefit. Unpublished "
        "program branches are alternatives, not the selected default.\n"
        + json.dumps(entries, ensure_ascii=False)
    )
