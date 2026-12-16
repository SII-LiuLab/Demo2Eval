"""Relocatable reconstruction inputs, compiled through the existing RoboDojo bridge.

Portable scenes use explicit bundle:// resource references. Installation resolves them
once; ordinary SceneSpec and the native compiler remain the execution contracts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

import yaml
from pydantic import Field, model_validator

from demo2eval.adapters.backends.robodojo import compile_bundle, scene_layout, snapshot
from demo2eval.adapters.robots.description import describe
from demo2eval.domain.contracts import (
    Claim,
    Contract,
    ExecutionProfile,
    Finite,
    Pose,
    SceneSpec,
    apply_execution_profile,
    read_contract,
    write_contract,
)
from demo2eval.domain.timing import EvaluationTiming
from demo2eval.runtime.layout import package_root, source_files
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store

PREFIX = "bundle://"


class CaseSource(Contract):
    scene: Path
    robot_asset: Path
    # Relative to robot_asset's directory. None discovers USD dependencies with OpenUSD.
    robot_dependencies: tuple[Path, ...] | None = None
    reference_run: Path | None = None
    reference_kind: Literal["replay", "conformance"] = "replay"
    reference_ledger: Path | None = None
    evidence_run: str | None = None
    require_reference_success: bool = False
    target_interpolation: Literal["dojo_ramp", "direct"] = "dojo_ramp"
    observation_hz: float = Field(gt=0, allow_inf_nan=False)
    camera_hz: float = Field(gt=0, allow_inf_nan=False)
    frequency_basis: str = Field(min_length=1)
    background: Path | None = None
    background_instances: tuple[str, ...] = ()
    background_classes: tuple[str, ...] = ()
    non_colliding_links: tuple[str, ...] = ()
    execution_profiles: tuple[ExecutionProfile, ...] = ()

    @model_validator(mode="after")
    def named_profiles(self):
        if self.execution_profiles and sorted(p.name for p in self.execution_profiles) != [
            "policy",
            "replay",
        ]:
            raise ValueError("declare exactly one replay and one policy execution profile")
        return self


class BundleSource(Contract):
    version: Literal["dojo-bundle-source-1"]
    name: str = Field(pattern=r"^[a-z][a-z0-9-]*$")
    cases: dict[str, CaseSource] = Field(min_length=1)


class TimingProfile(Contract):
    version: Literal["dojo-evaluation-timing-1"]
    policy_hz: float = Field(gt=0, allow_inf_nan=False)
    camera_hz: float = Field(gt=0, allow_inf_nan=False)
    physics_hz: dict[str, float]
    render_interval: int = Field(default=10, gt=0)
    cadence: Literal["integral", "quantized"] = "integral"


class CameraCalibration(Contract):
    pose: Pose
    intrinsics: tuple[float, float, float, float]


class RobotReset(Contract):
    initial_joint_rad: tuple[Finite, ...]
    initial_gripper: tuple[Finite, ...]


class CaseInitialization(Contract):
    version: Literal["dojo-initialization-1"]
    name: str = Field(min_length=1)
    instances: dict[str, Pose] = Field(default_factory=dict)
    cameras: dict[str, CameraCalibration] = Field(default_factory=dict)
    robots: dict[str, RobotReset] = Field(default_factory=dict)
    provenance: Claim

    @model_validator(mode="after")
    def has_condition(self):
        if not self.instances and not self.cameras and not self.robots:
            raise ValueError(
                "initialization needs instance poses, camera calibration or robot reset"
            )
        return self


def initialize_scene(scene: SceneSpec, initial: CaseInitialization) -> SceneSpec:
    """Apply source conditions; preserve task, physics, robot definition and visual assets."""
    unknown = set(initial.instances) - {item.name for item in scene.instances}
    if unknown:
        raise ValueError(f"initialization references unknown instances: {sorted(unknown)}")
    unknown = set(initial.cameras) - {item.name for item in scene.sensors}
    if unknown:
        raise ValueError(f"initialization references unknown cameras: {sorted(unknown)}")
    unknown = set(initial.robots) - {item.name for item in scene.robots}
    if unknown:
        raise ValueError(f"initialization references unknown robots: {sorted(unknown)}")
    data = scene.model_dump(mode="python")
    for item in data["instances"]:
        if item["name"] in initial.instances:
            item["pose"] = initial.instances[item["name"]].model_dump(mode="python")
    for item in data["sensors"]:
        if item["name"] in initial.cameras:
            item.update(initial.cameras[item["name"]].model_dump(mode="python"))
    for item in data["robots"]:
        if item["name"] in initial.robots:
            item.update(initial.robots[item["name"]].model_dump(mode="python"))
    return SceneSpec.model_validate(data)


def _contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("bundle resource escapes its root")
    return path


def _robot_file(root: Path, path: Path) -> Path:
    path = path.absolute()
    resolved = path.resolve(strict=True)
    if (
        not resolved.is_relative_to(root)
        or not resolved.is_file()
        or any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root))
        or Path(os.path.normpath(path)) != resolved
    ):
        raise ValueError(f"robot dependency must be a regular file under {root}: {path}")
    return resolved


def _urdf_dependencies(urdf: Path, root: Path) -> set[Path]:
    files = {urdf}
    for node in ET.parse(urdf).getroot().iter():
        if node.tag not in {"mesh", "texture"} or "filename" not in node.attrib:
            continue
        uri = urlsplit(node.attrib["filename"])
        path = Path(unquote(uri.path))
        if not uri.path or any(
            (uri.scheme, uri.netloc, uri.query, uri.fragment, path.is_absolute())
        ):
            raise ValueError(
                f"use a relative robot resource filename in {urdf}: {node.attrib['filename']}"
            )
        files.add(_robot_file(root, urdf.parent / path))
    return files


def _usd_dependencies(usd: Path, root: Path) -> set[Path]:
    try:
        from pxr import Ar, Sdf, UsdUtils
    except ImportError as error:
        raise ValueError(
            "USD dependency discovery requires OpenUSD Python bindings or explicit "
            "robot_dependencies in the case source"
        ) from error
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd)))
    if unresolved or not layers:
        raise ValueError(f"unresolved USD dependencies in {usd}: {', '.join(unresolved)}")
    files = set()
    for path in [*(layer.realPath for layer in layers), *assets]:
        if Ar.IsPackageRelativePath(path):
            path = Ar.SplitPackageRelativePathOuter(path)[0]
        files.add(_robot_file(root, Path(path)))
    return files


def _checkout_commit() -> str | None:
    checkout = package_root().parent
    if not (checkout / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _resolve(value, root: Path):
    if isinstance(value, str) and value.startswith(PREFIX):
        path = _contained(root, value[len(PREFIX) :])
        if not path.is_file():
            raise ValueError(f"missing bundle resource: {path}")
        return str(path)
    if isinstance(value, dict):
        return {key: _resolve(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, root) for item in value]
    return value


def load_scene(bundle: Path, name: str, *, profile: str | None = None) -> SceneSpec:
    manifest = yaml.safe_load((bundle / "bundle.yaml").read_text())
    if manifest.get("version") != "dojo-bundle-1":
        raise ValueError("unsupported deployment bundle")
    if name not in manifest["cases"]:
        raise ValueError(f"unknown bundle case: {name}")
    path = _contained(bundle, manifest["cases"][name]["scene"])
    scene = SceneSpec.model_validate(_resolve(yaml.safe_load(path.read_text()), bundle))
    if profile is not None:
        profiles = manifest["cases"][name].get("execution_profiles", ())
        selected = next((p for p in profiles if p["name"] == profile), None)
        if selected is None:
            raise ValueError("bundle has no explicitly named execution profile: " + profile)
        return apply_execution_profile(scene, ExecutionProfile.model_validate(selected))
    return scene


def freeze_runtime(runtime: Path, bundle: Path):
    """Retain only the patched Dojo execution code, not assets, logs or experiments."""
    archive = bundle / "software/dojo-runtime.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    roots = [runtime / name for name in ("env", "src", "utils", "XPolicyLab")]
    files = [p for root in roots for p in root.rglob("*") if p.is_file()]
    files += [
        runtime / name
        for name in (
            "task/RoboDojo/task_registry.py",
            "env_cfg/camera/template.py",
            "LICENSE",
        )
    ]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in files:
            if "__pycache__" not in path.parts and path.suffix != ".pyc":
                zipped.write(path, path.relative_to(runtime).as_posix())
    return archive


def create(
    source: Path,
    output: Path,
    *,
    project: Path,
    robodojo: Path | None = None,
    timing_profile: Path | None = None,
    policy_adapters: tuple[str, ...] = (),
) -> dict:
    """Copy the declared scene inputs and robot dependencies into a relocatable bundle."""
    spec = read_contract(source, BundleSource)
    if policy_adapters and robodojo is None:
        raise ValueError("selected policy adapters require --robodojo when freezing the runtime")
    profile = read_contract(timing_profile, TimingProfile) if timing_profile else None
    if profile and set(profile.physics_hz) != set(spec.cases):
        raise ValueError("timing profile must name every exported case exactly once")
    if output.exists() or output.is_symlink():
        raise ValueError("export into a new bundle directory")
    output = output.resolve()
    robots = {}
    for name, item in spec.cases.items():
        if not name.isidentifier():
            raise ValueError("bundle case names must be identifiers")
        requested = project / item.robot_asset
        root = requested.parent.resolve(strict=True)
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError("bundle output must be outside all source robot directories")
        robots[name] = _robot_file(root, root / requested.name)
    output.mkdir(parents=True)
    cases = {}
    try:
        for name, item in spec.cases.items():
            original = (project / item.scene).resolve(strict=True)
            robot = robots[name]
            scene = read_contract(original, SceneSpec)
            if scene.execution_profile == "replay":
                raise ValueError("package the shared plant, not a derived replay-servo scene")
            reference = (
                (project / item.reference_run).resolve(strict=True) if item.reference_run else None
            )
            reference_file = (
                reference
                / ("report.yaml" if item.reference_kind == "conformance" else "replay.yaml")
                if reference
                else None
            )
            raw_report = (
                yaml.safe_load(reference_file.read_text())
                if reference_file
                else {
                    "scene_sha256": digest(original),
                    "episode": scene.case,
                    "task_outcome": {"success": None},
                    "pose_injections_after_reset": None,
                    "diagnostic_until_s": None,
                    "target_sources": {},
                    "scope": "runnable export; native/replay/policy quality unmeasured",
                }
            )
            report = raw_report
            if item.reference_kind == "conformance" and reference_file:
                from demo2eval.runtime.artifacts import reference_identity

                if item.reference_ledger is None or item.evidence_run is None:
                    raise ValueError(
                        "conformance packaging requires a completed native evidence job"
                    )
                ledger = (project / item.reference_ledger).resolve(strict=True)
                with Store(ledger) as store:
                    identity = reference_identity(
                        store,
                        ledger.parent,
                        item.evidence_run,
                        reference_file,
                        modes=("conformance",),
                    )
                if (
                    not raw_report.get("accepted")
                    or raw_report.get("pose_injections_after_reset") != 0
                    or not raw_report.get("object_binding_audit", {}).get("valid")
                ):
                    raise ValueError("native conformance evidence failed its execution audits")
                report = {
                    "scene_sha256": identity["scene_sha256"],
                    "episode": identity["case"],
                    "task_outcome": raw_report["task_result"],
                    "pose_injections_after_reset": 0,
                    "diagnostic_until_s": None,
                    "target_sources": {
                        "arm": "synthetic-conformance",
                        "gripper": "synthetic-conformance",
                    },
                }
            if report["scene_sha256"] != digest(original):
                raise ValueError(f"{name}: reference replay belongs to different scene bytes")
            source_dt = scene.physics_dt_s
            timing = EvaluationTiming(
                physics_hz=profile.physics_hz[name] if profile else 1 / source_dt,
                policy_hz=profile.policy_hz if profile else item.observation_hz,
                camera_hz=profile.camera_hz if profile else item.camera_hz,
                render_interval=profile.render_interval if profile else 10,
                cadence=profile.cadence if profile else "integral",
            )
            if profile:
                scene = scene.model_copy(update={"physics_dt_s": timing.physics_dt_s})
                item = item.model_copy(
                    update={
                        "observation_hz": timing.policy_hz,
                        "camera_hz": timing.camera_hz,
                        "frequency_basis": (
                            "Explicit synchronous evaluation timing; "
                            "not inferred hardware frequency. "
                            f"Physics {timing.physics_hz:g} Hz, policy/camera "
                            f"{timing.policy_hz:g}/{timing.camera_hz:g} Hz; "
                            f"cadence={timing.cadence}."
                        ),
                    }
                )
            if (
                report["episode"] != scene.case
                or (item.require_reference_success and not report["task_outcome"]["success"])
                or (reference_file and report["pose_injections_after_reset"] != 0)
                or (reference_file and report["diagnostic_until_s"] is not None)
            ):
                raise ValueError(
                    f"{name}: reference must be a complete legal execution "
                    "satisfying the declared success requirement"
                )
            if item.background:
                background = (project / item.background).resolve(strict=True)
                value = scene.model_dump(mode="python")
                raster = background.suffix == ".npz"
                recipe = output / "cases" / name / "render.yaml"
                if raster:
                    recipe.parent.mkdir(parents=True, exist_ok=True)
                    recipe.write_text(
                        yaml.safe_dump(
                            {
                                "version": "raster-camera-1",
                                "rasterize_mode": "classic",
                                "world_frame": scene.world_frame,
                            }
                        )
                    )
                value["render"]["neural_background"] = {
                    "asset": background,
                    "sha256": digest(background),
                    "world_frame": scene.world_frame,
                    "superseded_static_instances": () if raster else item.background_instances,
                    "backend": "isolated-gsplat" if raster else "native",
                    "render_recipe": recipe if raster else None,
                    "background_classes": item.background_classes if raster else (),
                }
                scene = SceneSpec.model_validate(value)
            if scene.render and scene.render.neural_background:
                if scene.render.neural_background.backend == "isolated-official":
                    raise ValueError("official fitted-field packaging needs a runtime profile")
            robot_dir = output / "assets" / name / "robot"
            root = robot.parent
            robot_files = {robot}
            if item.robot_dependencies is None:
                robot_files.update(_usd_dependencies(robot, root))
            else:
                for dependency in item.robot_dependencies:
                    if dependency.is_absolute() or ".." in dependency.parts:
                        raise ValueError(f"expected a relative robot dependency: {dependency}")
                    robot_files.add(_robot_file(root, root / dependency))
            descriptions = []
            for actor in scene.robots:
                description = describe(actor, robot)
                urdf = _robot_file(root, description.urdf)
                robot_files.update(_urdf_dependencies(urdf, root))
                description = description.model_copy(
                    update={
                        "urdf": urdf.relative_to(root),
                        "usd": Path(robot.name),
                        "non_colliding_links": item.non_colliding_links,
                    }
                )
                path = robot_dir / f"{actor.name}-embodiment.yaml"
                write_contract(path, description)
                descriptions.append(actor.model_copy(update={"description": path}))
            packed_robot = {actor.description for actor in descriptions}
            for source_file in sorted(robot_files):
                target = robot_dir / source_file.relative_to(root)
                if target in packed_robot:
                    raise ValueError(f"robot dependency conflicts with generated {target.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(_robot_file(root, source_file), target)
                packed_robot.add(target)
            if item.robot_dependencies is None:
                # Re-resolve from the copied files so absolute authored paths cannot pass.
                _usd_dependencies(robot_dir / robot.name, robot_dir)
            scene = scene.model_copy(update={"robots": tuple(descriptions)})
            copied = {}

            def pack(value, location=(), *, copied=copied, name=name, scene=scene):
                if isinstance(value, Path):
                    path = value.resolve(strict=True)
                    if path.is_relative_to(output):
                        return PREFIX + path.relative_to(output).as_posix()
                    if path not in copied:
                        # Preserve role and original basename without content-hash filenames.
                        if location[:1] == ("assets",):
                            role = Path(
                                "objects", scene.assets[int(location[1])].name, *location[2:]
                            )
                        elif location[:2] == ("render", "neural_background"):
                            role = Path("background")
                        else:
                            role = Path(*location)
                        target = output / "assets" / name / role
                        target = target / path.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
                        copied[path] = target
                    return PREFIX + copied[path].relative_to(output).as_posix()
                if isinstance(value, dict):
                    return {key: pack(child, (*location, str(key))) for key, child in value.items()}
                if isinstance(value, (list, tuple)):
                    return [pack(child, (*location, str(i))) for i, child in enumerate(value)]
                return value

            scene_path = output / "cases" / name / "scene.yaml"
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            portable = json.loads(json.dumps(pack(scene.model_dump(mode="python"))))
            scene_path.write_text(yaml.safe_dump(portable, sort_keys=False))
            (scene_path.parent / "layout.json").write_text(
                json.dumps(scene_layout(scene), indent=2)
            )
            (scene_path.parent / "evaluation.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": "dojo-evaluation-1",
                        "observation_hz": item.observation_hz,
                        "camera_hz": item.camera_hz,
                        "frequency_basis": item.frequency_basis,
                        "timing": timing.model_dump(mode="json"),
                        "scheduling": (
                            "synchronous; policy wall-clock inference does not advance physics"
                        ),
                        "image_format": "RGB uint8 HWC, original sensor resolution, no resize/crop",
                        "camera_metadata": (
                            "current simulation seconds, SDK K, camera-to-world metres/xyzw"
                        ),
                        "action_semantics": "joint_position_rad_and_normalized_gripper_opening",
                        "native_action_processing": item.target_interpolation,
                        "policy_inputs": list(scene.task.observation),
                        "reset": "fixed declared layout, initial robot state, no randomization",
                        "non_colliding_robot_links": list(item.non_colliding_links),
                        "task_success": (
                            "unchanged scene predicate, separate from interface acceptance"
                        ),
                    },
                    sort_keys=False,
                )
            )
            evidence = output / "validation" / name
            evidence.mkdir(parents=True)
            if reference_file:
                shutil.copyfile(reference_file, evidence / "reference.yaml")
            else:
                (evidence / "reference.yaml").write_text(
                    yaml.safe_dump(raw_report, sort_keys=False)
                )
            execution_profiles = item.execution_profiles or (
                ExecutionProfile(
                    name="replay",
                    replay_source="state-trajectory",
                    provenance=Claim(
                        kind="estimated",
                        source="Explicit default measured-state replay diagnostic",
                        note="Select a delivered-command profile when its source exists; "
                        "no hardware equivalence inferred.",
                    ),
                ),
                ExecutionProfile(
                    name="policy",
                    provenance=Claim(
                        kind="estimated",
                        source="Shared declared plant; identification status unchanged",
                    ),
                ),
            )
            cases[name] = {
                "scene": scene_path.relative_to(output).as_posix(),
                "task": scene.task.name,
                "episode": scene.case,
                "robot_asset": robot_dir.relative_to(output).as_posix() + "/" + robot.name,
                "robot_files": {
                    path.relative_to(output).as_posix(): digest(path)
                    for path in sorted(packed_robot)
                },
                "usd_dependencies": "openusd" if item.robot_dependencies is None else "declared",
                "observation_hz": item.observation_hz,
                "camera_hz": item.camera_hz,
                "frequency_basis": item.frequency_basis,
                "source_scene": str(original),
                "source_physics_dt_s": source_dt,
                "timing": timing.model_dump(mode="json"),
                "reference_run": str(reference) if reference else None,
                "source_control": report["target_sources"],
                "policy_validated": False,
                "reference_kind": item.reference_kind if reference else "unmeasured",
                "reference_success": report["task_outcome"]["success"],
                "reference_complete_legal": True if reference else None,
                "replay_validated": False,
                "target_interpolation": item.target_interpolation,
                "visual_scope": "native GS attachment requires deployment observation validation",
                "non_colliding_links": list(item.non_colliding_links),
                "control_pipeline": (
                    "Direct declared joint targets with explicit gripper transmission; "
                    "a deployment condition, not an identified real controller."
                    if item.target_interpolation == "direct"
                    else "RoboDojo joint targets: 80% interval linear interpolation, then hold; "
                    "native 20%-travel per-step gripper limiter. This differs from measured-target "
                    "replay and is an explicit evaluation condition, not an identified real servo."
                ),
                "execution_profiles": [p.model_dump(mode="json") for p in execution_profiles],
            }
        commit = _checkout_commit()
        manifest = {
            "version": "dojo-bundle-1",
            "name": spec.name,
            "demo2eval_package_sha256": hashlib.sha256(
                json.dumps(
                    {
                        str(p.relative_to(package_root())): digest(p)
                        for p in source_files(package_root())
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest(),
            "demo2eval_commit": commit,
            "demo2eval_source": "git_checkout" if commit else "source_without_git",
            "cases": cases,
            "policy_adapters": list(policy_adapters),
            "limitations": [
                "Replay success does not establish learned-policy success or identified dynamics.",
                "Static GS is appearance only; collision remains explicit native geometry.",
                "Timing, camera calibration and physical estimates retain their uncertainty.",
                "One environment per process; use separate processes for independent instances.",
            ],
        }
        (output / "bundle.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        if robodojo:
            staging = output / ".runtime-staging"
            snapshot(
                robodojo,
                staging,
                project / "workbench/ledger.sqlite",
                policy_adapters=policy_adapters,
            )
            freeze_runtime(staging, output)
            shutil.rmtree(staging)
        validate(output)
        return manifest
    except BaseException:
        # The directory was created by this call and has never been admitted as a bundle.
        shutil.rmtree(output)
        raise


def validate(bundle: Path) -> dict:
    """Check resource closure and layout semantics; this is not simulator admission."""
    if any(path.is_symlink() for path in bundle.rglob("*")):
        raise ValueError("deployment bundles must not contain symlinks")
    manifest = yaml.safe_load((bundle / "bundle.yaml").read_text())
    result = {}
    for name, case in manifest["cases"].items():
        if not name.isidentifier():
            raise ValueError("bundle case names must be identifiers")
        scene = load_scene(bundle, name)

        def paths(value):
            if isinstance(value, Path):
                yield value
            elif isinstance(value, dict):
                for child in value.values():
                    yield from paths(child)
            elif isinstance(value, (tuple, list)):
                for child in value:
                    yield from paths(child)

        for resource in paths(scene.model_dump(mode="python")):
            if not resource.is_file() or not resource.resolve().is_relative_to(bundle.resolve()):
                raise ValueError(f"scene resource is missing or outside bundle: {resource}")
        robot = _contained(bundle, case["robot_asset"])
        robot_files = case.get("robot_files")
        declared = set()
        if robot_files is not None:
            if case["robot_asset"] not in robot_files:
                raise ValueError("bundle robot file list lacks the primary USD")
            for relative, expected_hash in robot_files.items():
                path = _contained(bundle, relative)
                if (
                    not path.is_relative_to(robot.parent)
                    or not path.is_file()
                    or digest(path) != expected_hash
                ):
                    raise ValueError(f"missing or altered bundle robot file: {relative}")
                declared.add(path)
        for actor in scene.robots:
            description = describe(actor, robot)
            for path in (description.usd, description.urdf):
                if not path.is_file() or not path.is_relative_to(bundle.resolve()):
                    raise ValueError("robot dependencies must be within bundle")
            if robot_files is not None:
                required = {actor.description, *_urdf_dependencies(description.urdf, robot.parent)}
                if not required <= declared:
                    raise ValueError("bundle robot file list is missing embodiment resources")
        expected = json.loads((bundle / "cases" / name / "layout.json").read_text())
        if scene_layout(scene) != expected:
            raise ValueError("packaged layout differs from the authoritative scene")
        result[name] = {
            "resources_resolved": True,
            "layout_matches": True,
            "views": len(scene.sensors),
        }
    return {"scope": "CPU resource/layout validation only", "cases": result}


def install(
    bundle: Path,
    name: str,
    robodojo: Path | None,
    output: Path,
    ledger: Path,
    *,
    render_runtime: Path | None = None,
    initialization: Path | None = None,
    evaluation_timeout_s: float | None = None,
    execution_profile: str = "policy",
) -> dict:
    """Build a pinned Dojo runtime without changing its original checkout or source bundle."""
    bundle, output = bundle.resolve(), output.absolute()
    validate(bundle)
    if output.is_relative_to(bundle):
        raise ValueError("install outside the immutable source bundle")
    if output.exists():
        raise ValueError("install into a new runtime directory")
    case = yaml.safe_load((bundle / "bundle.yaml").read_text())["cases"][name]
    # The copied inputs make an installed runtime independent of its export location.
    inputs = output / "bundle"
    for directory in ("assets", "cases", "validation"):
        shutil.copytree(bundle / directory / name, inputs / directory / name)
    manifest = yaml.safe_load((bundle / "bundle.yaml").read_text())
    manifest["cases"] = {name: case}
    (inputs / "bundle.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    scene = load_scene(inputs, name)
    if case.get("execution_profiles"):
        scene = load_scene(inputs, name, profile=execution_profile)
    elif execution_profile != "policy":
        raise ValueError("legacy bundle has no replay execution profile")
    if evaluation_timeout_s is not None:
        task = scene.task.model_copy(update={"timeout_s": evaluation_timeout_s})
        scene = SceneSpec.model_validate({**scene.model_dump(), "task": task.model_dump()})
        portable = inputs / case["scene"]
        data = yaml.safe_load(portable.read_text())
        data["task"]["timeout_s"] = evaluation_timeout_s
        portable.write_text(yaml.safe_dump(data, sort_keys=False))
        case.update(evaluation_timeout_s=evaluation_timeout_s, policy_validated=False)
        (inputs / "bundle.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    if initialization is not None:
        initial = read_contract(initialization, CaseInitialization)
        scene = initialize_scene(scene, initial)
        # This installed candidate owns a derived scene; the exported best bundle stays immutable.
        portable = inputs / case["scene"]
        data = yaml.safe_load(portable.read_text())
        for instance in data["instances"]:
            if instance["name"] in initial.instances:
                instance["pose"] = initial.instances[instance["name"]].model_dump(mode="json")
        for sensor in data["sensors"]:
            if sensor["name"] in initial.cameras:
                sensor.update(initial.cameras[sensor["name"]].model_dump(mode="json"))
        for robot in data["robots"]:
            if robot["name"] in initial.robots:
                robot.update(initial.robots[robot["name"]].model_dump(mode="json"))
        portable.write_text(yaml.safe_dump(data, sort_keys=False))
        (portable.parent / "layout.json").write_text(json.dumps(scene_layout(scene), indent=2))
        write_contract(portable.parent / "initialization.yaml", initial)
        case.update(initialization=initial.name, policy_validated=False, replay_validated=False)
        (inputs / "bundle.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    background = scene.render.neural_background if scene.render else None
    if background and background.backend == "isolated-gsplat":
        if render_runtime is None:
            raise ValueError("background raster installation needs --render-runtime")
        from demo2eval.rendering.gaussian.raster_sensor import RasterRecipe
        from demo2eval.runtime.config import resolve_document

        profile, _ = resolve_document(render_runtime)
        profile.update(
            yaml.safe_load(background.render_recipe.read_text()),
            field=str(background.asset),
        )
        recipe = RasterRecipe.model_validate(profile)
        path = output / "render.yaml"
        write_contract(path, recipe)
        data = scene.model_dump(mode="python")
        data["render"]["neural_background"]["render_recipe"] = path
        scene = SceneSpec.model_validate(data)
    scene_path = output / "scenes" / f"{scene.task.name}.yaml"
    write_contract(scene_path, scene)
    if robodojo:
        snapshot(
            robodojo,
            output,
            ledger,
            policy_adapters=tuple(manifest.get("policy_adapters", ())),
        )
    else:
        with zipfile.ZipFile(bundle / "software/dojo-runtime.zip") as zipped:
            for member in zipped.infolist():
                _contained(output, member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("runtime archive cannot contain symlinks")
            zipped.extractall(output)
    robot = _contained(inputs, case["robot_asset"])
    compile_bundle(
        scene,
        scene_path,
        output,
        robot,
        observation_hz=case["observation_hz"],
        camera_hz=case["camera_hz"],
        render_interval=case.get("timing", {}).get("render_interval", 10),
        quantized_control=case.get("timing", {}).get("cadence") == "quantized",
    )
    robots = output / "Assets" / "Robots"
    for link in tuple(robots.rglob("*")):
        if link.is_symlink():
            target = link.resolve(strict=True)
            link.unlink()
            if target.is_dir():
                shutil.copytree(target, link)
            else:
                shutil.copyfile(target, link)
    result = {
        "version": "dojo-bundle-install-1",
        "case": name,
        "scene": str(scene_path),
        "robot_asset": str(robot),
        "runtime": str(output),
        "source_bundle": str(bundle),
        "observation_hz": case["observation_hz"],
        "camera_hz": case["camera_hz"],
        "target_interpolation": case.get("target_interpolation", "dojo_ramp"),
        "execution_profile": execution_profile,
        "scope": "installed inputs/configuration; simulator validation is separate",
    }
    (output / "installation.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    return result


def validate_installation(runtime: Path, scene_path: Path, robot_asset: Path):
    installation = yaml.safe_load((runtime / "installation.yaml").read_text())
    if scene_path.resolve() != Path(installation["scene"]) or robot_asset.resolve() != Path(
        installation["robot_asset"]
    ):
        raise ValueError("installed runtime must use its declared scene and robot")
    scene = read_contract(scene_path, SceneSpec)
    expected = load_scene(runtime / "bundle", installation["case"])
    case = yaml.safe_load((runtime / "bundle/bundle.yaml").read_text())["cases"][
        installation["case"]
    ]
    if case.get("execution_profiles"):
        expected = load_scene(
            runtime / "bundle",
            installation["case"],
            profile=installation.get("execution_profile", "policy"),
        )
    if expected.render and expected.render.neural_background:
        if expected.render.neural_background.backend == "isolated-gsplat":
            from demo2eval.rendering.gaussian.raster_sensor import read_recipe

            recipe = read_recipe(runtime / "render.yaml")
            if recipe.field != expected.render.neural_background.asset:
                raise ValueError("installed raster field changed")
            data = expected.model_dump(mode="python")
            data["render"]["neural_background"]["render_recipe"] = runtime / "render.yaml"
            expected = SceneSpec.model_validate(data)
    if scene != expected:
        raise ValueError("installed scene differs from bundle; export a new candidate")
    layout = runtime / f"Assets/Eval_Layout/RoboDojo/demo2eval/0/{scene.task.name}_0.json"
    if json.loads(layout.read_text()) != scene_layout(scene):
        raise ValueError("installed layout differs from the scene")
    config = yaml.safe_load((runtime / "env_cfg/demo2eval.yml").read_text())
    if config["observation"]["collect_freq"] != installation["observation_hz"]:
        raise ValueError("installed observation frequency changed")
    camera = yaml.safe_load((runtime / f"env_cfg/camera/{scene.task.name}.yml").read_text())
    sim = yaml.safe_load((runtime / "env_cfg/sim/demo2eval.yml").read_text())
    case = yaml.safe_load((runtime / "bundle/bundle.yaml").read_text())["cases"][
        installation["case"]
    ]
    if installation.get("target_interpolation", "dojo_ramp") != case.get(
        "target_interpolation", "dojo_ramp"
    ):
        raise ValueError("installed target interpolation differs from its pinned bundle")
    quantized = case.get("timing", {}).get("cadence") == "quantized"
    if (
        camera["default_frequency"] != (None if quantized else installation["camera_hz"])
        or config["observation"].get("quantized_control", False) != quantized
    ):
        raise ValueError("installed camera trigger or control cadence changed")
    if (
        sim["dt"] != scene.physics_dt_s
        or sim["decimation"] != 1
        or sim["render_interval"] != case.get("timing", {}).get("render_interval", 10)
    ):
        raise ValueError("installed simulation timing differs from its bundle")
    return installation
