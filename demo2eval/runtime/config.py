"""Resolve named machine paths once; never merge hidden parameter override layers."""

from __future__ import annotations

import re
import tomllib
from importlib.resources import files
from pathlib import Path

import yaml

from demo2eval.runtime.provenance import digest

TOKEN = re.compile(r"\$\{([a-z][a-z0-9_]*)\}")
REFERENCE_SOURCES = tomllib.loads(
    files("demo2eval.runtime").joinpath("reference-sources.toml").read_text(encoding="utf-8")
)


def resolve_document(
    path: Path, *, allow_unconfigured: bool = False
) -> tuple[dict, tuple[Path, ...]]:
    path = path.resolve()
    text = path.read_text()
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    inputs = [path]
    if "${" not in text:
        return value, tuple(inputs)
    project = next((p for p in path.parents if (p / "pyproject.toml").is_file()), None)
    if project is None:
        raise ValueError("named paths require a configuration inside an DEMO2EVAL project")
    local = project / "configs/local.yaml"
    aliases = {"project": str(project)}
    if local.is_file():
        data = yaml.safe_load(local.read_text())
        if not isinstance(data, dict) or set(data) != {"paths"}:
            raise ValueError("configs/local.yaml contains only a paths mapping")
        if not isinstance(data["paths"], dict):
            raise ValueError("machine paths must be a mapping")
        if "project" in data["paths"] or any(
            not isinstance(v, str) for v in data["paths"].values()
        ):
            raise ValueError("machine paths must be strings; project is supplied by the host")
        aliases.update(data["paths"])
        inputs.append(local)

    def expand(text: str, trail: tuple[str, ...] = ()) -> str:
        def replace(match):
            name = match.group(1)
            if name not in aliases:
                if allow_unconfigured:
                    return match.group(0)
                raise ValueError(f"missing machine path {name!r}; configure {local}")
            if name in trail:
                raise ValueError("cyclic machine path: " + " -> ".join((*trail, name)))
            return expand(aliases[name], (*trail, name))

        result = TOKEN.sub(replace, text)
        if "${" in result and not allow_unconfigured:
            raise ValueError(f"invalid named path syntax in {path}")
        return result

    def visit(node):
        if isinstance(node, str):
            return expand(node)
        if isinstance(node, list):
            return [visit(v) for v in node]
        if isinstance(node, dict):
            return {k: visit(v) for k, v in node.items()}
        return node

    return visit(value), tuple(inputs)


def resolved_snapshot(paths: dict[str, Path]) -> dict:
    documents, versions = {}, {}
    for name, path in paths.items():
        document, inputs = resolve_document(path)
        documents[name] = document
        versions.update({str(p): digest(p) for p in inputs})
    return {"documents": documents, "inputs_sha256": versions}


def write_snapshot(path: Path, value: dict):
    """One complete resolved configuration per experiment; resume cannot replace it."""
    if path.is_file():
        if yaml.safe_load(path.read_text()) != value:
            raise ValueError("resolved run configuration changed; use a new experiment")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))
