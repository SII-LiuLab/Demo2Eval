"""Advisory experts explore through the scene's existing host operations and records."""

from __future__ import annotations

import copy
from pathlib import Path

from arise.domain.contracts import SceneSpec, read_contract, write_contract
from arise.rsi.expert import guard_counterfactual
from arise.rsi.liveness import action_identity
from arise.rsi.protocol import ResearchAction
from arise.rsi.tools import HostTools, ToolCall
from arise.runtime.artifacts import referenced_files
from arise.runtime.provenance import digest

# Method admission/publication remains with the owner; its expert proposes an intervention.
OWNER_OPERATIONS = frozenset(
    {"capability.repair", "capability.invoke", "method.invoke", "geometry.apply_method"}
)
OBSERVATIONS = frozenset({"asset.inspect", "asset.compare", "asset.library", "scene.validate"})
SCENE_OPERATIONS = frozenset(
    {
        "scene.validate",
        "initialization.fit",
        "calibration.audit",
        "calibration.fit",
        "control.fit",
        "native.inspect",
        "native.physics",
        "native.response",
        "native.render",
    }
)


def review_catalog(host):
    catalog = host.catalog()
    for name, value in catalog.items():
        value["expert_access"] = (
            "owner_intervention" if name in OWNER_OPERATIONS else "managed_tool"
        )
        if name in SCENE_OPERATIONS:
            schema = value["arguments"]
            schema["required"] = [key for key in schema.get("required", []) if key != "source"]
            schema["properties"]["source"]["description"] = (
                "Omit for the current host-bound authored scene; alternatives must be review-owned"
            )
    return catalog


class ExplorationTools:
    def __init__(self, owner, evaluator, original, *, source=None):
        benchmark = copy.copy(owner.benchmark)
        benchmark.frozen = copy.copy(owner.benchmark.frozen)
        benchmark.frozen.evaluate = evaluator
        benchmark.frozen.runner = evaluator.runner
        # Other layouts remain available to their owners, never to this advisory role.
        benchmark.episodes = {original.case: owner.benchmark.episodes[original.case]}
        benchmark.frozen.batch = copy.deepcopy(owner.benchmark.frozen.batch)
        benchmark.frozen.batch["groups"] = {
            owner.benchmark.config.group: {"fit": [original.case], "validation": [], "test": []}
        }
        self.host = HostTools(
            owner.registry, evaluator.runner, benchmark, review_cameras=owner.review_cameras
        )
        self.original = original
        self.source = Path(source or owner.benchmark.config.scene).resolve()
        self.cache = {}
        self._catalog = None

    def execute(self, value, destination):
        call = ToolCall.model_validate(value)
        if call.name in OWNER_OPERATIONS:
            raise ValueError("request method development/adoption through the owner's intervention")
        if self._catalog is None:
            self._catalog = self.host.catalog()
        catalog = self._catalog
        item = catalog.get(call.name)
        if item is None or not item["available"]:
            return {
                "valid": False,
                "state": "unavailable",
                "tool": call.name,
                "scope": "Choose another admitted operation; no resource acquisition attempted",
            }
        workspace = destination.parent.parent.resolve()
        arguments = dict(call.arguments)
        if call.name == "replay.diagnose":
            rollout = Path(arguments["rollout"]).resolve()
            guard_counterfactual(
                self.original,
                read_contract(rollout / "scene.yaml", SceneSpec),
                rollout / "scene.yaml",
                workspace,
                self.host.benchmark,
            )
        if call.name in SCENE_OPERATIONS:
            source = arguments.get("source")
            if source is None or Path(source).resolve() == self.source:
                if read_contract(self.source, SceneSpec) != self.original:
                    raise ValueError("the expert's bound source scene changed")
                path = workspace / "host-authored-scene.yaml"
                if path.exists() and read_contract(path, SceneSpec) != self.original:
                    raise ValueError("the host-authored expert input changed")
                write_contract(path, self.original)
                arguments["source"] = str(path)
            else:
                path = Path(source)
                guard_counterfactual(
                    self.original,
                    read_contract(path, SceneSpec),
                    path,
                    workspace,
                    self.host.benchmark,
                )
        call = call.model_copy(update={"arguments": arguments})
        key = action_identity(
            ResearchAction(
                kind="tool",
                route="expert-exploration",
                rationale="Run a scoped advisory exploration, without adopting it for the owner",
                tool=call,
            )
        )
        dependencies = []
        if call.name == "scene.validate":
            dependencies = referenced_files(read_contract(Path(arguments["source"]), SceneSpec))
        elif call.name == "asset.library":
            from arise.adapters.assets import AffordCraftLibrary

            index, manifest = self.host.registry.capabilities["affordcraft"].describe().resources
            dependencies = [index, manifest]
            if arguments.get("candidate"):
                library = AffordCraftLibrary(index, manifest.parent, manifest)
                dependencies.append(library.source_file(arguments["candidate"]))
        key = (key, tuple((str(p), digest(p)) for p in dependencies))
        if call.name in OBSERVATIONS and key in self.cache:
            if any(
                not Path(p).is_file() or digest(Path(p)) != sha
                for p, sha in self.cache[key].get("artifact_versions", {}).items()
            ):
                raise ValueError("retained expert exploration artifacts changed")
            return {
                **self.cache[key],
                "cached": True,
                "scope": "Unchanged expert exploration reused; no new experiment/quality gain",
            }
        result = self.host.execute(call, workspace, destination)
        result = {
            **result,
            "tool": call.name,
            "purpose": "expert-exploration",
            "adoption": "advisory_only",
            "scope": result.get("scope", "")
            + "; expert prototype only, owner adoption/native quality remain separate",
        }
        if result.get("state") == "completed" or result.get("valid") is True:
            files = [p for p in destination.rglob("*") if p.is_file()]
            result["artifact_versions"] = {str(p): digest(p) for p in files}
            if call.name in OBSERVATIONS:
                self.cache[key] = result
        return result
