"""Discover capabilities without loading a model or booting a simulator."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field

from demo2eval.domain.contracts import Contract
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.jobs import JobSpec, Runner


class Description(Contract):
    name: str
    version: str
    kind: str
    executable: Path
    modules: tuple[str, ...] = ()
    resources: tuple[Path, ...] = ()
    libraries: tuple[Path, ...] = ()
    native_libraries: tuple[Path, ...] = ()
    supports: tuple[str, ...]
    limitations: tuple[str, ...] = ()
    enabled: bool = True
    source: str | None = None
    license: str = "not-reviewed"
    configuration_error: str | None = None
    protocol: Literal["command", "request-bridge-1", "codex-imagegen-1"] = "command"
    remote: bool = False
    gpu: bool = False
    gpu_reservation_gib: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Capability(Protocol):
    def describe(self) -> Description: ...
    def probe(self) -> dict: ...
    def run(self, runner: Runner, spec: JobSpec) -> dict: ...


def dependency_inputs(description: Description) -> tuple[Path, ...]:
    libraries = list(description.libraries)
    for root in description.libraries:
        libraries.extend(p.resolve() for p in root.iterdir() if p.is_symlink() and p.is_dir())
    sources = tuple(
        p
        for root in libraries
        for p in root.rglob("*")
        if p.is_file() and p.suffix in {".py", ".so", ".h", ".hpp", ".cpp", ".cu"}
    )
    binaries = tuple(
        p
        for root in description.native_libraries
        for p in ((root,) if root.is_file() else root.iterdir())
        if p.is_file() and ".so" in p.name
    )
    return tuple(dict.fromkeys((*description.resources, *sources, *binaries)))


class CommandCapability:
    def __init__(self, description: Description):
        self.description = description

    def describe(self):
        return self.description

    def probe(self):
        d = self.description
        if d.configuration_error:
            return {
                "available": False,
                "configured": False,
                "inference_verified": False,
                "error": d.configuration_error,
                "limitations": d.limitations,
            }
        resources = {str(p): p.is_file() for p in d.resources}
        executable = d.executable.is_file()
        libraries = {str(p): p.is_dir() for p in d.libraries}
        native_libraries = {str(p): p.is_dir() or p.is_file() for p in d.native_libraries}
        modules = {}
        if executable and d.modules:
            code = (
                "import importlib.util,json,sys;"
                f"sys.path[:0]={list(map(str, d.libraries))!r};"
                f"names={list(d.modules)!r};"
                "print(json.dumps({x:importlib.util.find_spec(x) is not None for x in names}))"
            )
            try:
                r = subprocess.run(
                    [str(d.executable), "-B", "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                return {"available": False, "inference_verified": False, "error": str(error)}
            if r.returncode == 0:
                modules = json.loads(r.stdout)
            else:
                return {"available": False, "error": r.stderr[-1000:]}
        return {
            "available": d.enabled
            and executable
            and all(resources.values())
            and all(libraries.values())
            and all(native_libraries.values())
            and all(modules.values()),
            "enabled": d.enabled,
            "configured": True,
            "executable": executable,
            "resources": resources,
            "libraries": libraries,
            "native_libraries": native_libraries,
            "modules": modules,
            "inference_verified": False,
            "limitations": d.limitations,
        }

    def run(self, runner: Runner, spec: JobSpec):
        if self.description.configuration_error:
            raise ValueError(self.description.configuration_error)
        if not self.description.enabled:
            raise ValueError("capability is disabled")
        if spec.capability != self.description.name or spec.version != self.description.version:
            raise ValueError("job must bind the selected capability version")
        # Venv interpreters can share a symlink target while loading different dependencies.
        if Path(spec.argv[0]).absolute() != self.description.executable.absolute():
            raise ValueError("job executable differs from the registered capability")
        environment = dict(spec.environment)
        if self.description.libraries:
            environment["DEMO2EVAL_TOOL_LIBRARIES"] = ":".join(map(str, self.description.libraries))
        if self.description.native_libraries:
            environment["DEMO2EVAL_NATIVE_LIBRARIES"] = ":".join(
                str(p.parent if p.is_file() else p) for p in self.description.native_libraries
            )
        inputs = tuple(dict.fromkeys((*spec.inputs, *dependency_inputs(self.description))))
        return runner.run(spec.model_copy(update={"environment": environment, "inputs": inputs}))


class Registry:
    def __init__(self):
        self.capabilities: dict[str, Capability] = {}
        self.inputs: tuple[Path, ...] = ()

    def register(self, capability: Capability, replace: bool = False):
        name = capability.describe().name
        if name in self.capabilities and not replace:
            raise ValueError(f"capability already registered: {name}")
        self.capabilities[name] = capability

    def disable(self, name: str):
        item = self.capabilities[name]
        self.capabilities[name] = CommandCapability(
            item.describe().model_copy(update={"enabled": False})
        )

    @classmethod
    def load(cls, path: Path):
        registry = cls()
        base = path.resolve().parent
        document, registry.inputs = resolve_document(path)
        values = list(document["capabilities"])
        inputs = list(registry.inputs)
        for catalog in document.get("optional_catalogs", ()):
            optional, dependencies = resolve_document(base / catalog, allow_unconfigured=True)
            values.extend(optional["capabilities"])
            inputs.extend(dependencies)
        registry.inputs = tuple(dict.fromkeys(inputs))
        for value in values:
            if value["name"] in registry.capabilities:
                continue
            if "${" in json.dumps(value):
                value = {
                    **value,
                    "configuration_error": "optional capability has unconfigured machine paths; "
                    "bind its installed runtime in configs/local.yaml or choose an alternative",
                }
            description = Description.model_validate(value)
            # Resolving an interpreter symlink would bypass its virtual environment.
            paths = {"executable": (base / description.executable).absolute()}
            for key in ("libraries", "native_libraries", "resources"):
                paths[key] = tuple((base / p).resolve() for p in getattr(description, key))
            registry.register(CommandCapability(description.model_copy(update=paths)))
        # Only an explicitly installed plugin contributes executable Python code.
        for entry in importlib.metadata.entry_points(group="demo2eval.capabilities"):
            registry.register(entry.load()())
        return registry
