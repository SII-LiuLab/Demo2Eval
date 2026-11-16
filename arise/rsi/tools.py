"""Versioned host operations, including owned candidate-specific CPU asset programs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, get_args

from pydantic import Field, StrictBool, model_validator

from arise.adapters.datasets import read_episode
from arise.adapters.geometry.materials import MaterialEdit
from arise.domain.contracts import Contract, Finite, SceneSpec, Vec3, read_contract, write_contract
from arise.domain.control_alignment import ControlFitArguments
from arise.rsi.methods.geometry import PREPARED_CONTRACT
from arise.runtime.artifacts import referenced_files
from arise.runtime.capabilities import Registry
from arise.runtime.jobs import JobSpec, Runner


class ToolCall(Contract):
    name: str
    arguments: dict


class MethodArguments(Contract):
    evidence: Path


class RepairArguments(Contract):
    capability: str = Field(default="scene.procedure", min_length=1)
    problem: str = Field(min_length=20, max_length=6000)
    reproduction: Path | None = None


class CapabilityArguments(Contract):
    capability: str
    evidence: Path | None = Field(
        default=None,
        description="Owned fitting input document. Prepared capabilities may add newly "
        "measured context/files through it; explicit scene/reset stay host-bound.",
    )
    source: Path | None = None
    initial_state: Path | None = None


class BackgroundFitArguments(Contract):
    dataset: Path


class BackgroundGenerateArguments(Contract):
    request: Path


class BackgroundObservationsArguments(Contract):
    pass


class ProviderArguments(Contract):
    provider: str
    request: Path


LocalModelName = Literal[
    "da3-metric", "da3-joint", "da3-giant", "vggt-omega", "sam3d-objects", "hunyuan-omni"
]
LOCAL_MODELS = get_args(LocalModelName)


class LocalModelArguments(Contract):
    capability: LocalModelName
    source: Path
    indices: tuple[int, ...] = Field(default=(), max_length=8)
    seed: int = Field(default=0, ge=0)
    mask: Path | None = None


class BlenderArguments(Contract):
    script: Path
    inputs: tuple[Path, ...] = ()


class LibraryArguments(Contract):
    category: str = Field(min_length=1)
    candidate: str | None = None
    limit: int = Field(default=10, ge=1, le=20)


class CompleteArguments(Contract):
    source: Path
    support: Path


class SegmentArguments(Contract):
    source: Path
    prompts: tuple[str, ...] = Field(min_length=1, max_length=32)
    box_prompts: StrictBool = False
    crop_boxes: StrictBool = False
    confidence: Finite = Field(default=0.3, gt=0, lt=1)

    @model_validator(mode="after")
    def explicit_prompts(self):
        if self.box_prompts and (self.crop_boxes or len(self.prompts) != 1):
            raise ValueError("geometric instance prompts require one alias and no crop mode")
        if len(set(self.prompts)) != len(self.prompts) or any(
            not p.strip() or p.startswith("-") for p in self.prompts
        ):
            raise ValueError("segmentation needs distinct nonempty prompts, not command flags")
        return self


class BackgroundPrepareArguments(Contract):
    masks: tuple[Path, ...] = Field(min_length=1)
    exclude_prompts: tuple[str, ...] = Field(min_length=1)
    required_groups: tuple[tuple[str, ...], ...]
    dilation_px: int = Field(ge=0, le=64, strict=True)


class RecordingArguments(Contract):
    source: Path
    bindings: Path | None = None
    preview: bool = False
    cameras: tuple[str, ...] = ()
    times_s: tuple[Finite, ...] = Field(
        default=(),
        max_length=12,
        description="Requested times from earliest RGB sample of this fitting demo. "
        "Nearest actual source frame/time is recorded for each view; empty selects frame zero.",
    )
    include_trajectory: StrictBool = Field(
        default=False,
        description="Export this fitting demo's original measured joints/opening and clocks "
        "as an owned NPZ for reconstruction diagnostics; never policy observations.",
    )


class SceneArguments(Contract):
    source: Path


class NativeArguments(SceneArguments):
    initial_state: Path | None = None
    frames: int | None = Field(
        default=24,
        ge=2,
        le=240,
        description="Sampled images per view; null requests the complete source-clock "
        "video capture for native.render. Neither mode changes physics or task criteria.",
    )
    capture_contacts: StrictBool = False


class CameraFitArguments(SceneArguments):
    camera: str
    initial_state: Path | None = None


class GeometryMethodArguments(SceneArguments):
    initial_state: Path | None = None


class PhysicsArguments(SceneArguments):
    initial_state: Path | None = None
    until_s: Finite | None = Field(default=None, gt=0)
    capture_contacts: StrictBool = False
    repeat: StrictBool = False
    reuse_only: StrictBool = Field(
        default=False,
        description="Return saved matching physics only; "
        "never launch a simulator to repair transport or missing previews.",
    )
    basis: str = ""

    @model_validator(mode="after")
    def repeat_reason(self):
        if self.repeat and self.reuse_only:
            raise ValueError("reuse-only requests cannot also request a native repeat")
        if self.repeat and len(self.basis.strip()) < 8:
            raise ValueError("a deliberate native repeat needs an explicit verification basis")
        return self


class DiagnosisArguments(Contract):
    rollout: Path


class AssetInspectArguments(Contract):
    source: Path


class ObservabilityArguments(AssetInspectArguments):
    pixel_sigma: Finite = Field(default=1, gt=0)
    translation_scale_m: Finite = Field(default=0.1, gt=0)
    rotation_scale_rad: Finite = Field(default=0.1, gt=0)


class AssetPrepareArguments(AssetInspectArguments):
    destination: Path
    dimensions_m: Vec3


class AssetEditArguments(MaterialEdit):
    source: Path
    destination: Path


class AssetCompareArguments(AssetInspectArguments):
    reference: Path


class AssetRetrieveArguments(Contract):
    catalog: Path
    query: Path
    limit: int = Field(default=20, ge=1, le=20)


class SurfacePatchArguments(Contract):
    source: Path
    destination: Path
    corners: tuple[
        tuple[Finite, Finite], tuple[Finite, Finite], tuple[Finite, Finite], tuple[Finite, Finite]
    ]
    resolution: int = Field(default=256, ge=2, le=2048, strict=True)


ARGUMENTS = {
    "capability.repair": RepairArguments,
    "capability.invoke": CapabilityArguments,
    "asset.library": LibraryArguments,
    "asset.blender": BlenderArguments,
    "model.infer": LocalModelArguments,
    "provider.generate": ProviderArguments,
    "control.fit": ControlFitArguments,
    "background.observations": BackgroundObservationsArguments,
    "background.prepare": BackgroundPrepareArguments,
    "perception.segment": SegmentArguments,
    "perception.complete": CompleteArguments,
    "background.fit": BackgroundFitArguments,
    "background.generate": BackgroundGenerateArguments,
    "background.refine": BackgroundGenerateArguments,
    "method.invoke": MethodArguments,
    "geometry.apply_method": GeometryMethodArguments,
    "asset.surface_patch": SurfacePatchArguments,
    "asset.preview": AssetInspectArguments,
    "asset.retrieve": AssetRetrieveArguments,
    "asset.inspect": AssetInspectArguments,
    "asset.edit_material": AssetEditArguments,
    "asset.compare": AssetCompareArguments,
    "asset.prepare": AssetPrepareArguments,
    "recording.inspect": RecordingArguments,
    "scene.validate": SceneArguments,
    "initialization.fit": SceneArguments,
    "calibration.audit": SceneArguments,
    "calibration.observability": ObservabilityArguments,
    "calibration.fit": CameraFitArguments,
    "replay.diagnose": DiagnosisArguments,
    "native.inspect": NativeArguments,
    "native.physics": PhysicsArguments,
    "native.response": PhysicsArguments,
    "native.render": NativeArguments,
    "appearance.audit": SceneArguments,
}

DESCRIPTIONS = {
    "capability.repair": "Ask the admitted developer to repair a reusable capability now. "
    "The same scene conversation waits for version comparison/publication, then continues. "
    "Give a concrete failure and input/output need; never change raw data or evaluation.",
    "capability.invoke": "Execute an exact published capability admitted by the host. "
    "Use source/initial_state for prepared geometry, or evidence for a diagnostic package.",
    "background.refine": "Owned JSON request; operation select/prepare/compose/partition/coverage. "
    "Select clear unoccluded temporal views, prepare masked plates for provider.generate, restore "
    "observed pixels using a verified completion receipt, exclude full covariance support, "
    "and audit declared moving-camera frusta against shared surface geometry. "
    "Request contracts: arise.reconstruction.background_refine. Generated pixels remain priors.",
    "asset.library": "Search the registered local AffordCraft index or resolve one candidate "
    "into owned storage. Borrowed libraries remain read-only; no implicit asset downloads.",
    "asset.blender": "Run an owned, bounded CPU Blender geometry/material program. It receives "
    "--output asset.glb after --. Declared inputs are hashed read-only files, not injected "
    "command-line flags; use their explicit owned paths. Complete exports synchronously; no GUI "
    "shutdown or background workers. Use CPU geometry/material edits; scale is unverified.",
    "model.infer": "Run a registered local DA3/VGGT-Omega geometry prior, SAM 3D Objects "
    "masked mesh/texture prior, or optional Hunyuan fallback "
    "on owned fitting images. Lazy isolated inference, at most eight selected views, no downloads.",
    "provider.generate": "Invoke a configured file-based generation/retrieval provider. "
    "No desktop task identity or implicit uploads; unavailable providers need an alternative.",
    "control.fit": "Fit source response with separate non-contact fit/check windows. "
    "target_profile=plant revises C; replay explicitly revises R from its effective prior "
    "while preserving C, clocks and effort/velocity ceilings. No task-label or "
    "policy SR objective.",
    "background.observations": "Stage only admitted fitting RGB/K/E/IDs into owned NPZ packets "
    "grouped by resolution, using the frozen background recipe; no weights or held RGB.",
    "background.prepare": "Exclude explicit SAM mask prompts from canonical fitting pixels; "
    "require full fitting-ID coverage and exact pixel sizes. Return a refit dataset; masks "
    "are estimates, not geometry truth or generated RGB.",
    "perception.complete": "Complete owned RGB using an owned NPZ boolean observed-support mask "
    "and the registered local LaMa checkpoint. Preserve observed pixels; estimates, no acceptance.",
    "perception.segment": "Segment owned source NPZ images with explicit prompts and the "
    "registered SAM3 checkpoint. Source-pixel boxes use the existing worker; no acceptance.",
    "background.fit": "Fit an owned prepared fitting-only dataset with the frozen case recipe "
    "and pinned official 3dgut backend; return field/report paths and run status, no acceptance.",
    "background.generate": "Generate an owned metric FlashWorld prior from an owned single "
    "704x480 clean RGB image and 24 metric camera queries. Uses frozen local weights, "
    "separate text/field processes, and returns field.npz; generated regions remain priors.",
    "method.invoke": "Execute the session-pinned published method on an owned diagnostic input; "
    "no calibration or task acceptance.",
    "geometry.apply_method": "Execute the pinned geometric method using frozen fitting evidence. "
    "Run its bounded operations or return its owned prepared scene/state; no acceptance.",
    "asset.surface_patch": "Rectify four ordered source-pixel corners of an owned photo "
    "into a new RGB material patch; CPU fitting initializer, no albedo or geometry acceptance.",
    "asset.preview": "Render an owned GLB for retrieval using EGL; no native/physics acceptance.",
    "asset.retrieve": "Rank owned two-view previews against a fitting image with local DINOv2; "
    "visual shortlist only; host stages source assets separately.",
    "asset.inspect": "Inspect an owned self-contained GLB candidate; CPU only.",
    "asset.edit_material": "Patch one exact GLB material into a new GLB; CPU only; no acceptance.",
    "asset.compare": "Diagnose per-part asset differences without alignment; CPU only.",
    "asset.prepare": "Uniformly align/scale an owned GLB into a new versioned GLB; CPU only.",
    "recording.inspect": "Inspect this fitting demo's identities/clocks/units. Select manipulation "
    "times for actual source contact sheets; optionally export original measured trajectories "
    "and per-channel clocks as an owned fitting NPZ. No other source or policy access.",
    "scene.validate": "Check a candidate's contract and referenced resources without simulation.",
    "initialization.fit": "Fit all declared episode objects/assemblies against frozen frame-zero "
    "source masks using the host's recipe_initialization. Preserve camera, shape and task; "
    "return an owned scene and bound EpisodeState. No future grasp positions or acceptance.",
    "calibration.audit": "Check all source cameras at fitting and withheld times against frozen "
    "image correspondences; conditional registration, not independent geometry truth.",
    "calibration.observability": "Diagnose camera-pose ambiguities from an owned NPZ with "
    "points_camera_m (N,3) and intrinsics (fx,fy,cx,cy). Report scaled Jacobian singular "
    "values/null directions. Conditional on fixed points/intrinsics; no calibration acceptance.",
    "calibration.fit": "Fit one fixed/mounted camera using at least two reference entities at "
    "each frozen fitting time and host bounds; "
    "audit untouched check times and return a candidate plus rebound initial-state metadata. "
    "No object-pose changes or task acceptance.",
    "replay.diagnose": "Summarize an owned rollout DIRECTORY containing replay.yaml, replay.npz "
    "and its captured scene.yaml; tracking and contacts, no extra simulation.",
    "native.inspect": "Inspect loaded Isaac properties and candidate initial images.",
    "native.physics": "Run the pinned R command-replay profile with sparse matched images. "
    "until_s is a short diagnostic that cannot satisfy full replay acceptance.",
    "native.response": "Replay recorded commands through the unmodified plant profile with "
    "sparse images, for response identification. No firm replay gains and no learned policy; "
    "not policy success-rate evidence. Optional until_s is a partial diagnostic.",
    "native.render": "Run full fitting dynamics in all declared views. frames=null saves "
    "complete source-clock videos; an integer selects diagnostic frames. Initial-state "
    "snapshots bind the actual candidate, not the old template layout.",
    "appearance.audit": "Audit a local appearance-audit-1 manifest: identity, complete capture "
    "inventory and per-view/task-phase source-region errors. CPU diagnosis only; no fitting.",
}

ASSET_CAPABILITIES = {"asset.preview": "asset-preview", "asset.retrieve": "dino-retrieval"}


class HostTools:
    def __init__(
        self, registry: Registry, runner: Runner, benchmark=None, method=None, review_cameras=()
    ):
        self.registry, self.runner, self.benchmark = registry, runner, benchmark
        self.method = method
        self.review_cameras = tuple(review_cameras)
        self.repair_handler = None
        self.capabilities = {}

    def camera_fit_admission(self) -> dict:
        """Expose supported source cameras before a model spends a turn requesting a fit."""
        from arise.domain.protocol import CameraMaskReference
        from arise.reconstruction.camera_evidence import fitting_frames, read_reference

        path = getattr(self.benchmark, "camera_reference_path", None)
        workflow = getattr(self.benchmark, "workflow", None)
        if path is None or getattr(workflow, "camera_search", None) is None:
            return {"available": False, "reason": "no host-admitted camera reference/search"}
        reference = read_reference(path)
        if not isinstance(reference, CameraMaskReference):
            return {"available": False, "reason": "this fitter requires source-mask evidence"}
        supported, unsupported = [], {}
        for name in reference.source_sha256:
            try:
                fitting_frames(reference, name)
                supported.append(name)
            except ValueError as error:
                unsupported[name] = str(error)
        return {
            "available": bool(supported),
            "eligible_cameras": supported,
            "unsupported_cameras": unsupported,
        }

    def catalog(self) -> dict:
        allowed = set(getattr(self.benchmark, "permitted_tools", ARGUMENTS))
        if self.method is not None:
            allowed.add("method.invoke")
        if self.repair_handler is not None:
            allowed.add("capability.repair")
        if self.capabilities:
            allowed.add("capability.invoke")
        camera_admission = self.camera_fit_admission()

        def configured(tool):
            if tool is None:
                return False
            description = tool.describe()
            return bool(
                description.enabled
                and not description.configuration_error
                and description.executable.is_file()
                and all(p.is_file() for p in description.resources)
                and all(p.is_dir() for p in description.libraries)
                and all(p.exists() for p in description.native_libraries)
            )

        def available(name):
            if name == "capability.repair":
                return self.repair_handler is not None
            if name == "capability.invoke":
                return bool(self.capabilities)
            if name == "asset.library":
                tool = self.registry.capabilities.get("affordcraft")
                return bool(configured(tool) and len(tool.describe().resources) == 2)
            if name == "asset.blender":
                tool = self.registry.capabilities.get("blender")
                return configured(tool)
            if name == "model.infer":
                return any(
                    configured(t)
                    for key, t in self.registry.capabilities.items()
                    if key in LOCAL_MODELS
                )
            if name == "provider.generate":
                return any(
                    t.describe().protocol in {"request-bridge-1", "codex-imagegen-1"}
                    and configured(t)
                    for t in self.registry.capabilities.values()
                )
            if name == "control.fit":
                return bool(
                    self.benchmark
                    and (
                        getattr(self.benchmark.config, "actuator_search", ())
                        or getattr(self.benchmark.config, "resources", {}).get(
                            "recipe_control_alignment"
                        )
                    )
                )
            if name == "geometry.apply_method":
                from arise.rsi.methods.geometry import available as geometry_available

                return geometry_available(self)
            if name == "initialization.fit":
                config = getattr(self.benchmark, "config", None)
                return bool(
                    getattr(self.benchmark, "reference_path", None)
                    and getattr(config, "resources", {}).get("recipe_initialization")
                )
            if name == "calibration.fit":
                return camera_admission["available"]
            if name == "calibration.audit":
                return getattr(self.benchmark, "camera_reference_path", None) is not None
            if name in {"background.observations", "background.prepare", "perception.segment"}:
                from arise.rsi.background import preparation_available

                return preparation_available(self, name)
            if name == "perception.complete":
                from arise.rsi.completion import available as completion_available

                return completion_available(self)
            if name == "background.fit":
                from arise.rsi.background import available as background_available

                return background_available(self)
            if name == "background.generate":
                from arise.rsi.background import generation_available

                return generation_available(self)
            if name == "method.invoke":
                return bool(
                    self.method
                    and self.method.definition.get("output_contract") != PREPARED_CONTRACT
                )
            if name == "asset.surface_patch":
                from importlib.util import find_spec

                return find_spec("cv2") is not None
            if name == "appearance.audit":
                return bool(
                    self.benchmark and getattr(self.benchmark.frozen, "appearance_resources", ())
                )
            if name in ASSET_CAPABILITIES:
                tool = self.registry.capabilities.get(ASSET_CAPABILITIES[name])
                return tool is not None and tool.probe()["available"]
            if name.startswith("native."):
                return self.benchmark is not None and hasattr(
                    self.benchmark.frozen.evaluate, "phase"
                )
            return True

        return {
            name: {
                "description": DESCRIPTIONS[name],
                "arguments": model.model_json_schema(),
                "available": available(name),
                **(
                    {
                        "providers": {
                            key: {
                                "version": t.describe().version,
                                "enabled": t.describe().enabled,
                                "configured": not t.describe().configuration_error,
                                "executable_exists": t.describe().executable.is_file(),
                                "resources_present": all(
                                    p.is_file() for p in t.describe().resources
                                ),
                                "inference_verified": False,
                                "readiness_scope": "Configured local dependencies; module probe "
                                "and actual inference are checked at execution",
                            }
                            for key, t in self.registry.capabilities.items()
                            if (name == "model.infer" and key in LOCAL_MODELS)
                            or (
                                name == "provider.generate"
                                and t.describe().protocol
                                in {"request-bridge-1", "codex-imagegen-1"}
                            )
                        }
                    }
                    if name in {"model.infer", "provider.generate"}
                    else {}
                ),
                **({"source_admission": camera_admission} if name == "calibration.fit" else {}),
                **(
                    {"capabilities": list(getattr(self.repair_handler, "names", ()))}
                    if name == "capability.repair"
                    else {}
                ),
                **(
                    {
                        "capabilities": {
                            k: {
                                "method": m.pin.model_dump(),
                                "input_contract": m.definition.get("input_contract"),
                                "output_contract": m.definition.get("output_contract"),
                            }
                            for k, m in self.capabilities.items()
                        }
                    }
                    if name == "capability.invoke"
                    else {}
                ),
                **(
                    {
                        key: self.method.definition[key]
                        for key in ("input_contract", "output_contract")
                        if self.method.definition.get(key) is not None
                    }
                    if name == "method.invoke" and self.method is not None
                    else {}
                ),
            }
            for name, model in ARGUMENTS.items()
            if name in allowed
        }

    def operation(self, name, arguments, workspace, output):
        return self.execute(ToolCall(name=name, arguments=arguments), workspace, output)

    def execute(self, call: ToolCall, workspace: Path, output: Path) -> dict:
        if call.name not in ARGUMENTS:
            raise ValueError("unregistered high-level tool: " + call.name)
        if call.name not in getattr(self.benchmark, "permitted_tools", ARGUMENTS) and not (
            call.name == "method.invoke"
            and self.method is not None
            or call.name == "capability.repair"
            and self.repair_handler is not None
            or call.name == "capability.invoke"
            and self.capabilities
        ):
            raise ValueError("tool is outside this case's admitted operations: " + call.name)
        args = ARGUMENTS[call.name].model_validate(call.arguments)
        if isinstance(args, RecordingArguments) and self.review_cameras:
            if args.cameras and not set(args.cameras) <= set(self.review_cameras):
                raise ValueError("source review exceeds the permitted camera inventory")
            args = args.model_copy(update={"cameras": self.review_cameras, "preview": True})
            call = call.model_copy(update={"arguments": args.model_dump(mode="json")})

        def inside(path):
            return path.is_absolute() and path.resolve().is_relative_to(workspace.resolve())

        if not inside(output):
            raise ValueError("tool outputs must stay inside the owned proposal workspace")
        if any(isinstance(p, Path) and not p.is_absolute() for p in vars(args).values()):
            raise ValueError("high-level tool paths must be absolute")

        if call.name == "capability.repair":
            if self.repair_handler is None:
                raise ValueError("no capability developer is admitted for this case")
            if args.reproduction is not None:
                import yaml

                if (
                    not inside(args.reproduction)
                    or not args.reproduction.is_file()
                    or args.reproduction.stat().st_size > 65536
                ):
                    raise ValueError("repair reproduction needs a bounded owned document")
                return self.repair_handler(
                    args.capability,
                    args.problem,
                    workspace,
                    output,
                    reproduction=yaml.safe_load(args.reproduction.read_text()),
                )
            return self.repair_handler(args.capability, args.problem, workspace, output)

        if call.name == "capability.invoke":
            import copy

            method = self.capabilities.get(args.capability)
            if method is None:
                raise ValueError("capability has no host-admitted published pin")
            if method.definition.get("output_contract") == PREPARED_CONTRACT:
                if args.source is None or not inside(args.source):
                    raise ValueError("prepared capability needs an owned scene")
                if args.initial_state is not None and not inside(args.initial_state):
                    raise ValueError("prepared capability needs an owned initial state")
                from arise.rsi.methods.geometry import execute_published

                host = copy.copy(self)
                host.method = method
                return execute_published(host, args, workspace, output)
            if args.evidence is None or not inside(args.evidence) or not args.evidence.is_file():
                raise ValueError("diagnostic capability needs an owned input document")
            output.mkdir(parents=True, exist_ok=False)
            extra = tuple(getattr(self.benchmark.config, "resources", {}).values())
            result = method.invoke(
                args.evidence, output / "report.yaml", workspace.name, extra_inputs=extra
            )
            return {
                **result,
                "method": method.pin.model_dump(),
                "report_path": str(output / "report.yaml"),
                "scope": "Published capability execution; reconstruction gain is separate",
            }

        if call.name in {"background.observations", "background.prepare", "perception.segment"}:
            from arise.rsi.background import prepare_tool

            return prepare_tool(self, call.name, args, workspace, output)

        if call.name == "provider.generate":
            from arise.adapters.models.provider import generate

            return generate(self, args.provider, args.request, workspace, output)

        if call.name == "background.refine":
            from arise.reconstruction.background_refine import execute

            return execute(self, args.request, workspace, output)

        if call.name == "model.infer":
            from arise.adapters.models.local import infer

            return infer(self, args, workspace, output)

        if call.name == "asset.blender":
            from arise.adapters.geometry import blender

            if not inside(args.script) or args.script.suffix != ".py" or not args.script.is_file():
                raise ValueError("Blender needs an owned candidate-specific CPU asset program")
            if args.script.stat().st_size > 65536 or any(
                not inside(p) or not p.is_file() for p in args.inputs
            ):
                raise ValueError("Blender programs/inputs must be bounded owned files")
            output.mkdir(parents=True, exist_ok=False)
            asset = output / "asset.glb"
            capability = self.registry.capabilities["blender"]
            tool = capability.describe()
            result = capability.run(
                self.runner,
                JobSpec(
                    capability=tool.name,
                    version=tool.version,
                    argv=(
                        str(tool.executable),
                        "--factory-startup",
                        "--background",
                        "-noaudio",
                        "--threads",
                        "4",
                        "--python-exit-code",
                        "1",
                        "--python",
                        blender.__file__,
                        "--",
                        str(args.script),
                        "--output",
                        str(asset),
                    ),
                    inputs=(
                        Path(blender.__file__),
                        args.script,
                        *args.inputs,
                        *self.registry.inputs,
                    ),
                    outputs=(asset,),
                    timeout_s=180,
                    memory_gib=8,
                ),
            )
            if result["state"] == "completed":
                from arise.adapters.geometry.visual import load_visual

                result["asset"] = str(asset)
                result["summary"] = load_visual(asset).report()
            return result

        if call.name == "asset.library":
            import shutil

            from arise.adapters.assets import AffordCraftLibrary
            from arise.runtime.provenance import digest

            capability = self.registry.capabilities["affordcraft"]
            tool = capability.describe()
            if len(tool.resources) != 2 or tool.configuration_error:
                raise ValueError("AffordCraft needs its configured local index and manifest")
            index, manifest = tool.resources
            library = AffordCraftLibrary(index, manifest.parent, manifest)
            output.mkdir(parents=True, exist_ok=False)
            report = output / "library.json"
            argv = (
                ("resolve", "--candidate", args.candidate)
                if args.candidate
                else ("search", "--category", args.category, "--limit", str(args.limit))
            )
            inputs = (
                index,
                manifest,
                *((library.source_file(args.candidate),) if args.candidate else ()),
            )
            result = capability.run(
                self.runner,
                JobSpec(
                    capability=tool.name,
                    version=tool.version,
                    argv=(
                        str(tool.executable),
                        "-m",
                        "arise.cli.assets",
                        "asset",
                        *argv,
                        "--index",
                        str(index),
                        "--manifest",
                        str(manifest),
                        "--root",
                        str(manifest.parent),
                        "--output",
                        str(report),
                    ),
                    inputs=(*inputs, *self.registry.inputs),
                    outputs=(report,),
                    timeout_s=120,
                ),
            )
            if result["state"] == "completed":
                summary = json.loads(report.read_text())
                if args.candidate:
                    source = Path(summary["source"])
                    if not inside(source):
                        target = output / source.name
                        shutil.copyfile(source, target)
                        source = target
                    summary.update(owned_source=str(source), sha256=digest(source))
                result["summary"] = summary
            return result

        if call.name == "control.fit":
            self.benchmark.frozen.assert_frozen()
            if args.source is not None:
                if not inside(args.source):
                    raise ValueError("source-response candidate must belong to this owner")
                from arise.rsi.control_recipe import prepare

                recipe = prepare(self.benchmark, args, output.with_name(output.name + "-source"))
            else:
                recipe = self.benchmark.config.resources["recipe_control_alignment"]
            result = self.benchmark.frozen.evaluate.control_fit(recipe, output)
            if args.target_profile == "replay" and result.get("state") == "completed":
                from arise.rsi.control_recipe import replay_candidate

                original = recipe.parent / "original-scene.yaml"
                derived = replay_candidate(original, result, output)
                from arise.runtime.provenance import digest
                from arise.runtime.store import Store

                with Store(self.runner.root / "ledger.sqlite") as store:
                    store.event(
                        workspace.name,
                        "replay_response_proposed",
                        {
                            "run": result["run"],
                            "original": str(original),
                            "original_sha256": digest(original),
                            "proposal": derived["candidate_scene"],
                            "proposal_sha256": digest(Path(derived["candidate_scene"])),
                            "adopted": derived["replay_revision_adopted"],
                            "scope": "Source-response R proposal; original C remains unchanged",
                        },
                    )
                return derived
            return result

        if call.name == "perception.complete":
            from arise.rsi.completion import complete

            return complete(self, args.source, args.support, workspace, output)

        if call.name == "background.fit":
            from arise.rsi.background import fit

            return fit(self, args.dataset, workspace, output)

        if call.name == "background.generate":
            from arise.rsi.background import generate

            return generate(self, args.request, workspace, output)

        if call.name == "method.invoke":
            if self.method is None:
                raise ValueError("this session has no published method pin")
            if self.method.definition.get("output_contract") == PREPARED_CONTRACT:
                raise ValueError(
                    "prepared geometry uses geometry.apply_method with frozen fitting inputs"
                )
            if not inside(args.evidence) or not args.evidence.is_file():
                raise ValueError("method input must be an owned diagnostic file")
            output.mkdir(parents=True, exist_ok=False)
            return self.method.invoke(args.evidence, output / "report.yaml", workspace.name)

        if call.name in ASSET_CAPABILITIES:
            if call.name == "asset.preview":
                if not inside(args.source) or args.source.suffix.lower() != ".glb":
                    raise ValueError("asset previews require an owned self-contained GLB")
                inputs = (args.source,)
                name = "asset-preview"
                argv = (
                    "preview",
                    "--source",
                    str(args.source),
                    "--output",
                    str(output / "preview.png"),
                )
                outputs = (output / "preview.png",)
            else:
                inputs = (args.catalog, args.query)
                if any(not inside(p) or not p.is_file() for p in inputs):
                    raise ValueError("retrieval catalog/query must be owned workspace files")
                rows = json.loads(args.catalog.read_text())["records"]
                previews = tuple(Path(r["preview"]) for r in rows if r["state"] == "rendered")
                if any(not inside(p) or not p.is_file() for p in previews):
                    raise ValueError("retrieval previews must be owned workspace files")
                inputs += previews
                name = "dino-retrieval"
                outputs = (output / "ranked.json", output / "ranked.npz")
                if name not in self.registry.capabilities:
                    raise ValueError("tool requires configured capability: " + name)
                model = self.registry.capabilities[name].describe().resources[0].parent
                argv = (
                    "retrieve",
                    "--catalog",
                    str(args.catalog),
                    "--query",
                    str(args.query),
                    "--model",
                    str(model),
                    "--output",
                    str(outputs[0]),
                    "--limit",
                    str(args.limit),
                )
            if name not in self.registry.capabilities:
                raise ValueError("tool requires configured capability: " + name)
            if call.name == "asset.preview":
                outputs += (output / "preview.json",)
            request = output / "request.yaml"
            write_contract(request, call)
            tool = self.registry.capabilities[name]
            description = tool.describe()
            result = tool.run(
                self.runner,
                JobSpec(
                    capability=name,
                    version=description.version,
                    argv=(str(description.executable), "-m", "arise.cli.assets", "asset", *argv),
                    inputs=(*inputs, request, *self.registry.inputs),
                    outputs=outputs,
                    gpu=True,
                    timeout_s=600,
                ),
            )
            if result["state"] == "completed":
                report = outputs[0] if call.name == "asset.retrieve" else outputs[1]
                result["summary"] = json.loads(report.read_text())
            return {
                k: result[k]
                for k in ("id", "state", "error", "outputs", "elapsed_s", "log", "summary")
                if k in result
            }

        if isinstance(args, ObservabilityArguments):
            if not inside(args.source) or args.source.suffix != ".npz" or not args.source.is_file():
                raise ValueError("observability accepts only an owned fitting NPZ")
            inputs = (args.source,)
        elif isinstance(args, SurfacePatchArguments):
            if not inside(args.source) or not args.source.is_file():
                raise ValueError("patch donor must be an owned workspace image")
            if (
                not inside(args.destination)
                or not args.destination.resolve().is_relative_to(output.resolve())
                or args.destination.suffix.lower() != ".png"
                or args.destination.exists()
            ):
                raise ValueError("patch destination must be a new PNG within the tool output")
            inputs = (args.source,)
        elif call.name.startswith("asset."):
            if not inside(args.source) or args.source.suffix.lower() != ".glb":
                raise ValueError("asset tools accept owned self-contained GLB candidates only")
            if isinstance(args, (AssetPrepareArguments, AssetEditArguments)):
                if (
                    args.destination.suffix.lower() != ".glb"
                    or not inside(args.destination)
                    or not args.destination.resolve().is_relative_to(output.resolve())
                    or args.destination.exists()
                ):
                    raise ValueError(
                        "asset destination must be a new GLB path within this tool output"
                    )
            inputs = (args.source,)
            if not args.source.is_file():
                raise ValueError("asset source must be an owned workspace file")
            if isinstance(args, AssetCompareArguments):
                if (
                    not inside(args.reference)
                    or not args.reference.is_file()
                    or args.reference.suffix.lower() != ".glb"
                ):
                    raise ValueError("asset reference must be an owned workspace file")
                inputs += (args.reference,)
            if isinstance(args, AssetEditArguments) and args.base_color_texture is not None:
                if not inside(args.base_color_texture) or not args.base_color_texture.is_file():
                    raise ValueError("asset texture must be an owned workspace file")
                inputs += (args.base_color_texture,)
        elif call.name == "appearance.audit":
            from arise.rendering.audit import AppearanceAudit, audit_inputs
            from arise.rendering.gaussian.composite import GaussianComposite

            admitted = set()
            selected_source = None
            if self.benchmark is not None:
                self.benchmark.frozen.assert_frozen()
                admitted.update(self.benchmark.frozen.appearance_resources)
                admitted.update(self.benchmark.config.resources.values())
                admitted.add(self.benchmark.config.scene)
                selected_source = self.benchmark.episodes[self.benchmark.template.case].resolve()
                admitted.add(selected_source)
            admitted = {p.resolve() for p in admitted}

            def admit(path):
                if not path.is_absolute() or (not inside(path) and path.resolve() not in admitted):
                    raise ValueError("appearance audit resource must be selected/frozen or owned")

            inputs = audit_inputs(args.source, admit)
            plan = read_contract(args.source, AppearanceAudit)
            if selected_source is not None and plan.recording.resolve() != selected_source:
                raise ValueError("appearance audit requires the selected fitting recording")
            recipe = read_contract(plan.recipe, GaussianComposite)
            scene = read_contract(recipe.scene, SceneSpec)
            if self.benchmark is not None:
                if scene.case != self.benchmark.template.case:
                    raise ValueError("appearance audit scene differs from selected case")
                self.benchmark.guard(scene)
        elif call.name == "recording.inspect":
            admitted = set()
            admitted_binding = None
            if self.benchmark is not None and hasattr(self.benchmark, "episodes"):
                group = self.benchmark.frozen.batch["groups"][self.benchmark.config.group]
                admitted = {self.benchmark.episodes[n].resolve() for n in group.get("fit", [])}
                bindings = getattr(self.benchmark.config, "recording_bindings", {})
                admitted_binding = next(
                    (
                        bindings[name].resolve()
                        for name in group.get("fit", [])
                        if name in bindings
                        and self.benchmark.episodes[name].resolve() == args.source.resolve()
                    ),
                    None,
                )
            if args.source.resolve() not in admitted and not inside(args.source):
                raise ValueError("recording inspection is limited to the selected fitting source")
            if (
                args.bindings
                and not inside(args.bindings)
                and args.bindings.resolve() != admitted_binding
            ):
                raise ValueError("adapter bindings must be owned or frozen for this fitting source")
            bindings = args.bindings
            inputs = read_episode(args.source, bindings=bindings).input_files
            if args.bindings:
                inputs += (args.bindings,)
        else:
            source = (
                args.rollout / "scene.yaml" if isinstance(args, DiagnosisArguments) else args.source
            )
            baseline = getattr(getattr(self.benchmark, "config", None), "scene", None)
            diagnostic = isinstance(args, DiagnosisArguments)
            if diagnostic:
                from arise.rsi.native_memory import admitted_capture

                admitted_capture(self.runner.root, workspace.name, args.rollout, self.benchmark)
            if not diagnostic and not inside(source) and source.resolve() != baseline:
                raise ValueError(
                    "tools accept the selected baseline or an owned scene candidate; "
                    "copy an admitted parent scene/reset into the current proposal workspace"
                )
            scene = read_contract(source, SceneSpec)
            if self.benchmark is not None and not diagnostic:
                self.benchmark.guard(scene)
            inputs = (source,)
            if isinstance(args, DiagnosisArguments):
                inputs += (args.rollout / "replay.yaml", args.rollout / "replay.npz")
            else:
                inputs += referenced_files(scene)
                admitted = set()
                if self.benchmark is not None and hasattr(self.benchmark, "template"):
                    admitted.update(referenced_files(self.benchmark.template))
                    admitted.update(self.benchmark.config.resources.values())
                    admitted.update(self.benchmark.frozen.background_fit_inputs)
                if any(not inside(p) and p.resolve() not in admitted for p in inputs[1:]):
                    raise ValueError("candidate references an asset outside its admitted resources")
        physics_key = None
        if (
            call.name in {"native.physics", "native.render"}
            and self.benchmark is not None
            and hasattr(self.benchmark.frozen.evaluate, "_replay_configuration")
        ):
            from arise.rsi.native_memory import physics_identity, reuse

            physics_key = physics_identity(
                scene, self.benchmark.frozen.evaluate, self.benchmark.frozen.identity
            )
            saved = (
                reuse(
                    self.runner.root,
                    workspace.name,
                    physics_key,
                    contacts=args.capture_contacts,
                    until_s=args.until_s,
                )
                if call.name == "native.physics" and not args.repeat
                else None
            )
            if saved is not None:
                return saved
            if call.name == "native.physics" and not args.repeat and args.capture_contacts:
                saved = reuse(
                    self.runner.root,
                    workspace.name,
                    physics_key,
                    contacts=False,
                    until_s=args.until_s,
                )
                if saved is not None:
                    return {
                        **saved,
                        "missing_observations": ["native_contact_points"],
                        "next_action": "Reuse the saved full replay and pair-force/link traces. "
                        "Contact points were not captured. Request repeat=true with a specific "
                        "discriminating observation only when those points are necessary.",
                        "scope": "Existing physical result retained; requested contact-point "
                        "data are unknown, and no simulation was launched",
                    }
            if call.name == "native.physics" and args.reuse_only:
                return {
                    "state": "unavailable",
                    "failure_kind": "observation_transport",
                    "execution_started": False,
                    "next_action": "No matching registered capture was found. Use "
                    "replay.diagnose on this owner's completed assessment directory, or "
                    "name a new physical hypothesis/missing native observation explicitly.",
                    "scope": "Reuse-only request honored; no simulation was launched",
                }
        output.mkdir(parents=True, exist_ok=False)
        if call.name == "geometry.apply_method":
            from arise.rsi.methods.geometry import execute_published

            return execute_published(self, args, workspace, output)
        if call.name == "initialization.fit":
            plan = getattr(getattr(self.benchmark, "config", None), "resources", {}).get(
                "recipe_initialization"
            )
            reference = getattr(self.benchmark, "reference_path", None)
            if plan is None or reference is None:
                raise ValueError("initialization.fit requires a host-frozen initialization plan")
            self.benchmark.frozen.assert_frozen()
            if str(plan.resolve()) not in self.benchmark.frozen.frozen:
                raise ValueError("initialization plan was not frozen before the experiment")
            return self.benchmark.frozen.evaluate.initialize(
                scene, self.benchmark.episodes[scene.case], output, reference, plan
            )
        if call.name in {"calibration.audit", "calibration.fit"}:
            path = getattr(self.benchmark, "camera_reference_path", None)
            if path is None:
                raise ValueError("camera audit requires a host-frozen multi-time reference")
            fitting = call.name == "calibration.fit"
            if fitting:
                self.benchmark.prepare(args.source, initial_state=args.initial_state)
                if self.benchmark.workflow.camera_search is None:
                    raise ValueError("camera search is not admitted for this case")
            result = self.benchmark.frozen.evaluate.camera_evidence(
                scene,
                self.benchmark.episodes[scene.case],
                output,
                path,
                self.benchmark.workflow.multiframe_rmse_max_px,
                fit_camera=args.camera if fitting else None,
                search=self.benchmark.workflow.camera_search if fitting else None,
            )
            if fitting and result["valid"]:
                from arise.domain.protocol import EpisodeState
                from arise.reconstruction.state import station_signature

                candidate = read_contract(output / "candidate.yaml", SceneSpec)
                state_path = args.initial_state or self.benchmark.config.initial_states[scene.case]
                state = read_contract(state_path, EpisodeState)
                state = state.model_copy(
                    update={"station_sha256": station_signature(candidate, state.context_instances)}
                )
                write_contract(output / "initial-state.yaml", state)
                result.update(
                    candidate_scene=str(output / "candidate.yaml"),
                    initial_state=str(output / "initial-state.yaml"),
                )
            return result
        if call.name.startswith("native."):
            if self.benchmark is None or not hasattr(self.benchmark.frozen.evaluate, "phase"):
                raise ValueError("this case has no admitted native phase adapter")
            state_path = getattr(args, "initial_state", None)
            if state_path is not None:
                self.benchmark.prepare(args.source, initial_state=state_path)
            else:
                state_path = getattr(self.benchmark.config, "initial_states", {}).get(scene.case)
            snapshot_state = None
            if state_path:
                from arise.domain.protocol import EpisodeState
                from arise.reconstruction.state import snapshot_episode_state

                state = snapshot_episode_state(
                    scene, read_contract(state_path, EpisodeState), str(args.source)
                )
                snapshot_state = output / "proposal-initial-state.yaml"
                write_contract(snapshot_state, state)
            phase = {
                "native.inspect": "inspect",
                "native.physics": "physics",
                "native.response": "physics",
                "native.render": "appearance",
            }[call.name]
            result = self.benchmark.frozen.evaluate.phase(
                scene,
                self.benchmark.episodes[scene.case],
                output,
                phase,
                frames=getattr(args, "frames", None),
                diagnostic_until_s=getattr(args, "until_s", None),
                **({"execution_profile": "plant"} if call.name == "native.response" else {}),
                **({"capture_contacts": True} if args.capture_contacts else {}),
            )
            if result.get("valid"):
                full = result.pop("report")
                result["report_path"] = str(
                    output / ("inspect.yaml" if phase == "inspect" else "replay.yaml")
                )
                result["captured_scene"] = str(output / "scene.yaml")
                write_contract(output / "proposal-scene.yaml", scene)
                result["proposal_scene"] = str(output / "proposal-scene.yaml")
                if snapshot_state:
                    result["proposal_initial_state"] = str(snapshot_state)
                    self.latest_proposal = {
                        "scene": result["proposal_scene"],
                        "initial_state": str(snapshot_state),
                        "native_feedback": result["report_path"],
                        "run": result.get("run"),
                        "review_images": result.get("review_images", []),
                    }
                from arise.runtime.provenance import digest
                from arise.runtime.store import Store

                input_sha = digest(args.source)
                with Store(self.runner.root / "ledger.sqlite") as store:
                    constructed = store.db.execute(
                        "SELECT detail FROM events WHERE entity=? AND kind='method_constructed' "
                        "AND json_extract(detail,'$.scene_sha256')=? ORDER BY id DESC LIMIT 1",
                        (workspace.name, input_sha),
                    ).fetchone()
                result["measurement_identity"] = {
                    "episode": scene.case,
                    "input_scene_sha256": input_sha,
                    "effective_scene_sha256": digest(output / "scene.yaml"),
                    "execution_profile": full.get("execution_profile"),
                    "diagnostic_until_s": full.get("diagnostic_until_s"),
                    "method_pin": self.method.pin.model_dump() if self.method else None,
                    "available_capabilities": {
                        k: v.pin.model_dump() for k, v in self.capabilities.items()
                    },
                    "constructed_by": json.loads(constructed[0]) if constructed else None,
                    "scope": "Bound to this capture; available programs do not prove application",
                }
                result["diagnostics"] = {
                    name: full[name]
                    for name in (
                        "episode",
                        "scope",
                        "task_outcome",
                        "duration_s",
                        "source_duration_s",
                        "joint_rmse_rad",
                        "gripper_rmse_normalized",
                        "pose_injections_after_reset",
                        "initial_state_errors",
                        "recording_evidence_missing",
                        "capture_mode",
                        "contact_penetration_max_m",
                        "contact_measurement_active",
                    )
                    if name in full
                }
                if "robots" in full:
                    result["diagnostics"]["robots"] = [
                        {
                            name: robot[name]
                            for name in (
                                "joint_names",
                                "geometry_coverage",
                                "joint_position",
                                "loaded_stiffness",
                                "loaded_damping",
                                "loaded_effort_limits",
                            )
                            if name in robot
                        }
                        for robot in full["robots"]
                    ]
                if phase == "inspect":
                    from arise.simulation.diagnostics import camera_image_diagnostics

                    result["diagnostics"]["camera_images"] = camera_image_diagnostics(
                        output / "inspect.npz", tuple(s.name for s in scene.sensors)
                    )
                else:
                    from arise.simulation.diagnostics import diagnose

                    result["diagnostics"]["motion"] = diagnose(output / "scene.yaml", output)
                if self.review_cameras:
                    from subprocess import SubprocessError

                    from arise.rendering.media import paired_review

                    bundle = self.benchmark.frozen.evaluate.recording(
                        self.benchmark.episodes[scene.case], scene.case
                    )
                    try:
                        visual = paired_review(
                            bundle, output, self.review_cameras, output / "review"
                        )
                    except (ValueError, OSError, RuntimeError, SubprocessError) as error:
                        visual = {
                            "available": False,
                            "error": str(error)[:1000],
                            "scope": "Completed native measurement retained. Repair the "
                            "read-only media export; do not repeat physics for an image error.",
                        }
                        with Store(self.runner.root / "ledger.sqlite") as store:
                            store.event(
                                workspace.name,
                                "native_review_export_failed",
                                {
                                    "run": result["run"],
                                    **visual,
                                },
                            )
                    result["visual_evidence"] = visual
                    result["review_images"] = visual.get("images", [])
            result = {
                **result,
                "scope": "fitting diagnostic tool; host stage acceptance is separate",
            }
            if physics_key is not None and result.get("valid"):
                from arise.rsi.native_memory import remember

                remember(self.runner.root, workspace.name, physics_key, result)
            return result
        request = output / "request.yaml"
        write_contract(request, call)
        worker_args = ()
        if call.name == "appearance.audit":
            import yaml

            from arise.runtime.provenance import digest

            manifest = output / "inputs.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "sha256": {str(p.resolve()): digest(p) for p in inputs},
                        "recording": str(plan.recording.resolve()),
                    }
                )
            )
            inputs += (manifest,)
            worker_args = ("--audit-inputs", str(manifest))
        report = output / "report.yaml"
        outputs = (report,)
        if isinstance(args, (AssetPrepareArguments, AssetEditArguments, SurfacePatchArguments)):
            outputs += (args.destination,)
        if isinstance(args, RecordingArguments) and args.preview:
            outputs += (output / "preview.jpg",)
            if args.cameras:
                outputs += tuple(
                    output / f"preview-camera-{i:02d}.png" for i in range(len(args.cameras))
                )
        if isinstance(args, RecordingArguments) and args.include_trajectory:
            outputs += (output / "source-trajectory.npz",)
        tool = self.registry.capabilities["python"]
        description = tool.describe()
        result = tool.run(
            self.runner,
            JobSpec(
                capability=description.name,
                version=description.version,
                argv=(
                    str(description.executable),
                    "-m",
                    "arise.cli.tools",
                    str(request),
                    "--output",
                    str(report),
                    *worker_args,
                ),
                inputs=(*inputs, request, *self.registry.inputs),
                outputs=outputs,
                timeout_s=180,
            ),
        )
        if result["state"] == "completed":
            result["summary"] = read_yaml(report)
            if isinstance(args, RecordingArguments) and args.preview and self.review_cameras:
                result["review_images"] = [
                    str(output / "preview.jpg"),
                    *(row["path"] for row in result["summary"]["review_files"]),
                ]
            if call.name == "appearance.audit":
                from arise.rendering.audit import audit_summary

                result["summary"] = audit_summary(result["summary"])
                result["summary"]["report_path"] = str(report)
        return {
            k: result[k]
            for k in (
                "id",
                "state",
                "error",
                "outputs",
                "elapsed_s",
                "log",
                "summary",
                "review_images",
            )
            if k in result
        }


def read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())
