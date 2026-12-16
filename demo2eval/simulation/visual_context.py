"""Optional legacy NuRec visual reference, isolated from physical scene opinions.

This module imports neither Isaac nor model code. USD is loaded only on attachment.
The supported input is a closed, flat USDZ with static, identity-transformed Volumes;
training, registration, covariance bounds and renderer capability are upstream gates.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol

from demo2eval.domain.contracts import SceneSpec
from demo2eval.runtime.provenance import digest

_NAMESPACE = "/World/Demo2EvalNeuralBackground"
_TYPES = {"Xform", "Scope", "Volume", "OmniNuRecFieldAsset"}
_COMMON = {"visibility", "purpose", "xformOpOrder", "xformOp:transform"}
_VOLUME = {
    "extent",
    "omni:nurec:isNuRecVolume",
    "omni:nurec:useProxyTransform",
    "omni:nurec:offset",
    "omni:nurec:crop:minBounds",
    "omni:nurec:crop:maxBounds",
}
_FIELD = {
    "filePath",
    "fieldName",
    "fieldRole",
    "fieldDataType",
    "omni:nurec:ccmR",
    "omni:nurec:ccmG",
    "omni:nurec:ccmB",
}
_ATTR_TYPES = {
    "visibility": "token",
    "purpose": "token",
    "xformOpOrder": "token[]",
    "xformOp:transform": "matrix4d",
    "extent": "float3[]",
    "omni:nurec:isNuRecVolume": "bool",
    "omni:nurec:useProxyTransform": "bool",
    "omni:nurec:offset": "float3",
    "omni:nurec:crop:minBounds": "float3",
    "omni:nurec:crop:maxBounds": "float3",
    "filePath": "asset",
    "fieldName": "token",
    "fieldRole": "token",
    "fieldDataType": "token",
    "omni:nurec:ccmR": "float4",
    "omni:nurec:ccmG": "float4",
    "omni:nurec:ccmB": "float4",
}


class _CompositingSettings(Protocol):
    def set_bool(self, path: str, value: bool) -> None: ...

    def get(self, path: str) -> object: ...


def configure_neural_color_transport(settings: _CompositingSettings) -> dict[str, bool]:
    """Apply the official NuRec registered-compositing inverses and verify readback.

    Referencing the export's USDZ does not apply its root-layer renderSettings.
    The caller supplies native settings only after the neural actor lifecycle is ready.
    """
    paths = (
        "/rtx/post/registeredCompositing/invertToneMap",
        "/rtx/post/registeredCompositing/invertColorCorrection",
    )
    for path in paths:
        settings.set_bool(path, True)
    actual: dict[str, bool] = {}
    for path in paths:
        value = settings.get(path)
        if value is not True:
            raise RuntimeError(
                f"NuRec registered compositing requires {path}=True; read back {value!r}"
            )
        actual[path] = value
    return actual


def _composition_errors(stage):
    # PrimIndex.localErrors is available in Isaac's bundled USD as well as newer
    # standalone USD. Stage.GetCompositionErrors is absent from the older binding.
    return [str(error) for prim in stage.TraverseAll() for error in prim.GetPrimIndex().localErrors]


def _member(path: str, members: set[str]) -> str:
    # The published legacy exporter writes flat packages. No resolver escape is needed.
    name = path[2:] if path.startswith("./") else path
    if name not in members or PurePosixPath(name).name != name:
        raise ValueError(f"NuRec dependency must be inside the flat USDZ: {path}")
    return name


def _package_stage(asset: Path):
    """Inspect uncomposed layers before USD may resolve any composition arcs."""
    from pxr import Ar, Sdf, Usd

    try:
        with zipfile.ZipFile(asset) as archive:
            entries = archive.infolist()
            members = {e.filename for e in entries}
            if not entries or len(members) != len(entries):
                raise ValueError("NuRec USDZ has empty or duplicate members")
            for entry in entries:
                name = entry.filename
                if (
                    PurePosixPath(name).name != name
                    or "\\" in name
                    or PurePosixPath(name).suffix not in {".usd", ".usda", ".usdc", ".nurec"}
                    or entry.compress_type != zipfile.ZIP_STORED
                    or entry.flag_bits & 1
                ):
                    raise ValueError("NuRec requires flat, uncompressed USD and .nurec members")
            if PurePosixPath(entries[0].filename).suffix not in {".usd", ".usda", ".usdc"}:
                raise ValueError("NuRec USDZ must start with its root USD layer")
    except zipfile.BadZipFile as exc:
        raise ValueError("neural background is not a USDZ package") from exc

    fresh_layers = {}
    for name in sorted(members):
        if name.endswith(".nurec"):
            continue
        identifier = Ar.JoinPackageRelativePath(str(asset), name)
        layer = Sdf.Layer.OpenAsAnonymous(identifier)
        if layer is None:
            raise ValueError(f"cannot read NuRec USD layer: {name}")
        if layer.subLayerPaths:
            raise ValueError("NuRec sublayers are unsupported; use internal references")
        for dependency in layer.GetExternalReferences():
            _member(dependency, members)
        for dependency in layer.GetExternalAssetDependencies():
            _member(dependency, members)

        def inspect(path, layer=layer):
            spec = layer.GetObjectAtPath(path)
            if path == Sdf.Path.absoluteRootPath:
                if set(spec.ListInfoKeys()) - {
                    "defaultPrim",
                    "metersPerUnit",
                    "upAxis",
                    "customLayerData",
                    "documentation",
                    "timeCodesPerSecond",
                    "framesPerSecond",
                    "startTimeCode",
                    "endTimeCode",
                }:
                    raise ValueError("unsupported NuRec layer metadata")
                return
            if isinstance(spec, Sdf.PrimSpec):
                if spec.typeName and spec.typeName not in _TYPES:
                    raise ValueError(f"unsupported NuRec schema: {spec.typeName}")
                if set(spec.ListInfoKeys()) - {"specifier", "typeName", "references"}:
                    raise ValueError(f"unsupported NuRec prim metadata at {path}")
                for reference in spec.referenceList.GetAppliedItems():
                    if (
                        not reference.assetPath
                        or not _member(reference.assetPath, members).endswith(
                            (".usd", ".usda", ".usdc")
                        )
                        or reference.layerOffset != Sdf.LayerOffset()
                    ):
                        raise ValueError("unsupported NuRec reference or time mapping")
            elif isinstance(spec, Sdf.AttributeSpec):
                if layer.ListTimeSamplesForPath(path) or spec.connectionPathList.GetAppliedItems():
                    raise ValueError("animated or connected NuRec attributes are unsupported")
                if spec.name not in _ATTR_TYPES or str(spec.typeName) != _ATTR_TYPES[spec.name]:
                    raise ValueError(f"unsupported NuRec attribute/type: {spec.name}")
                if spec.typeName in {Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray}:
                    if spec.name != "filePath" or not isinstance(spec.default, Sdf.AssetPath):
                        raise ValueError("only a single NuRec filePath asset is supported")
                    member = _member(spec.default.path, members)
                    if not member.endswith(".nurec"):
                        raise ValueError("NuRec field must reference a packaged .nurec payload")
            elif isinstance(spec, Sdf.RelationshipSpec):
                if spec.name not in {"field:density", "field:emissiveColor", "proxy"}:
                    raise ValueError(f"unsupported NuRec relationship: {spec.name}")

        layer.Traverse(Sdf.Path.absoluteRootPath, inspect)
        fresh_layers[name] = layer.ExportToString()
        cached = Sdf.Layer.Find(identifier)
        if cached and cached.ExportToString() != fresh_layers[name]:
            raise ValueError("NuRec USD cache differs from package bytes; use a versioned path")
    cached_root = Sdf.Layer.Find(str(asset))
    if cached_root and cached_root.ExportToString() != fresh_layers[entries[0].filename]:
        raise ValueError("NuRec USD cache differs from package bytes; use a versioned path")

    # All arcs are now known to be internal and all layers inspected, including unused ones.
    stage = Usd.Stage.Open(str(asset), load=Usd.Stage.LoadAll)
    if stage is None or _composition_errors(stage):
        raise ValueError("NuRec USDZ composition failed")
    return stage


def _metric_stage(stage):
    from pxr import UsdGeom

    if (
        not stage.HasAuthoredMetadata("metersPerUnit")
        or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
        or not stage.HasAuthoredMetadata("upAxis")
        or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
    ):
        raise ValueError("neural background and native stage require authored metres=1 and Z-up")


def _identity(prim):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    if xform and (xform.GetResetXformStack() or xform.GetLocalTransformation() != Gf.Matrix4d(1)):
        raise ValueError(f"NuRec attachment requires identity transforms: {prim.GetPath()}")


def _bounds(value):
    return (
        value is not None
        and len(value) == 2
        and all(v is not None and len(v) == 3 for v in value)
        and all(math.isfinite(float(x)) for v in value for x in v)
        and all(value[0][i] < value[1][i] for i in range(3))
    )


def _validate_content(stage):
    from pxr import Usd, UsdGeom

    _metric_stage(stage)
    root = stage.GetDefaultPrim()
    if (
        not root
        or root.GetTypeName() != "Xform"
        or list(stage.GetPseudoRoot().GetAllChildren()) != [root]
    ):
        raise ValueError("NuRec requires a single Xform default prim containing all content")
    volumes = []
    fields = set()
    for prim in stage.TraverseAll():
        kind = prim.GetTypeName()
        if kind not in _TYPES or prim.GetAppliedSchemas() or prim.IsInstanceable():
            raise ValueError(f"unsupported NuRec schema/API at {prim.GetPath()}")
        if not prim.IsActive() or not prim.IsDefined():
            raise ValueError("inactive or undefined NuRec prims are unsupported")
        _identity(prim)
        allowed = _COMMON | (
            _VOLUME if kind == "Volume" else _FIELD if kind == "OmniNuRecFieldAsset" else set()
        )
        for prop in prim.GetAuthoredProperties():
            if isinstance(prop, Usd.Attribute):
                if (
                    prop.GetName() not in allowed
                    or prop.GetNumTimeSamples()
                    or prop.GetConnections()
                ):
                    raise ValueError(f"unsupported NuRec attribute: {prop.GetPath()}")
            elif prop.GetName() not in (
                {"field:density", "field:emissiveColor", "proxy"} if kind == "Volume" else set()
            ):
                raise ValueError(f"unsupported NuRec relationship: {prop.GetPath()}")
        image = UsdGeom.Imageable(prim)
        if image and image.ComputeVisibility() != UsdGeom.Tokens.inherited:
            raise ValueError("hidden NuRec content is unsupported")
        if kind != "Volume":
            continue
        if (
            prim.GetAttribute("omni:nurec:isNuRecVolume").Get() is not True
            or prim.GetAttribute("omni:nurec:useProxyTransform").Get() is not False
            or tuple(prim.GetAttribute("omni:nurec:offset").Get() or ()) != (0, 0, 0)
        ):
            raise ValueError("Volume must be legacy NuRec with zero offset and no proxy transform")
        extent = prim.GetAttribute("extent").Get()
        crop = [prim.GetAttribute(f"omni:nurec:crop:{edge}Bounds").Get() for edge in ("min", "max")]
        if not _bounds(extent) or not _bounds(crop):
            raise ValueError("NuRec extent and crop require finite ordered metric bounds")
        proxy = prim.GetRelationship("proxy")
        if proxy and proxy.GetTargets():
            raise ValueError("NuRec proxy shadows/reflections are unsupported")
        payloads = set()
        for role, dtype in (("density", "float"), ("emissiveColor", "float3")):
            relation = prim.GetRelationship(f"field:{role}")
            targets = relation.GetTargets() if relation else []
            if len(targets) != 1 or not targets[0].IsPrimPath():
                raise ValueError(f"NuRec Volume requires one {role} field")
            field = stage.GetPrimAtPath(targets[0])
            if (
                not field
                or field.GetParent() != prim
                or field.GetTypeName() != "OmniNuRecFieldAsset"
            ):
                raise ValueError("NuRec fields must be children of their Volume")
            if any(
                field.GetAttribute(name).Get() != value
                for name, value in (
                    ("fieldName", role),
                    ("fieldRole", role),
                    ("fieldDataType", dtype),
                )
            ):
                raise ValueError("NuRec field role/type differs from the legacy exporter")
            file = field.GetAttribute("filePath").Get()
            if file is None or not file.resolvedPath:
                raise ValueError("NuRec payload did not resolve inside its package")
            payloads.add(file.resolvedPath)
            fields.add(field.GetPath())
        if len(payloads) != 1:
            raise ValueError("NuRec density and colour must share one serialized payload")
        volumes.append(str(prim.GetPath()))
    if not volumes or any(
        p.GetPath() not in fields
        for p in stage.TraverseAll()
        if p.GetTypeName() == "OmniNuRecFieldAsset"
    ):
        raise ValueError("neural background requires legacy NuRec Volumes without orphan fields")
    return volumes


def _instance_paths(stage, scene, manager, names):
    from pxr import Sdf, Usd, UsdGeom

    objects = [
        *manager._rigid_and_dynamic_objects[0].values(),
        *manager._geometry_objects[0].values(),
    ]
    inventory = {obj.instance_config["label"]: obj for obj in objects}
    if len(inventory) != len(objects):
        raise ValueError("native instance labels are not unique")
    if set(inventory) != {i.name for i in scene.instances}:
        raise ValueError("native instance inventory differs from scene instances")
    paths = {name: Sdf.Path(obj._prim_path) for name, obj in inventory.items()}
    if len(set(paths.values())) != len(paths):
        raise ValueError("native instances must resolve to distinct prims")
    selected = {}
    for name in names:
        path = paths[name]
        if (
            not path.IsPrimPath()
            or not path.HasPrefix(Sdf.Path("/World"))
            or path == Sdf.Path("/World")
            or path.HasPrefix(Sdf.Path(_NAMESPACE))
            or any(
                other != name and (p.HasPrefix(path) or path.HasPrefix(p))
                for other, p in paths.items()
            )
        ):
            raise ValueError("superseded native path could hide another instance")
        prim = stage.GetPrimAtPath(path)
        if not prim or not UsdGeom.Imageable(prim) or prim.IsInstanceProxy():
            raise ValueError(f"native static instance is not an editable imageable: {name}")
        ancestor = prim.GetParent()
        while ancestor and not ancestor.IsPseudoRoot():
            if any(
                "RigidBody" in api or "Articulation" in api for api in ancestor.GetAppliedSchemas()
            ):
                raise ValueError("superseded static instance is below a dynamic/articulated body")
            ancestor = ancestor.GetParent()
        # Also reject a loaded articulation or dynamic subtree contradicting its static contract.
        for child in Usd.PrimRange(prim):
            if any(
                "RigidBody" in api or "Articulation" in api for api in child.GetAppliedSchemas()
            ):
                raise ValueError(
                    "superseded static instance contains a loaded dynamic/articulated body"
                )
            if child.GetTypeName() == "Camera" or "Light" in child.GetTypeName():
                raise ValueError("superseded static instance contains a camera/light")
        selected[name] = str(path)
    return selected


@dataclass
class NeuralBackgroundBinding:
    report: dict
    layer: object
    superseded: bool = False


def prepare_neural_background(stage, scene: SceneSpec):
    """Prepare the reference before PhysX tensor views or scene actors initialize.

    Inserting a session sublayer can resync the entire native physics scene. Runtime
    reset therefore separates this structural edit from later visual-only opinions.
    """
    background = scene.render.neural_background if scene.render else None
    if background is None:
        return None
    scene = SceneSpec.model_validate(scene.model_dump(mode="python"))
    background = scene.render.neural_background
    asset = background.asset.resolve(strict=True)
    actual_sha = digest(asset)
    if actual_sha != background.sha256:
        raise ValueError("neural background SHA256 differs from the declared bytes")
    from pxr import Sdf, Usd, UsdGeom

    _metric_stage(stage)
    world = stage.GetPrimAtPath("/World")
    if not world or world.GetTypeName() not in {"", "Scope", "Xform"}:
        raise ValueError("neural background requires an existing /World namespace")
    if world.GetTypeName() != "Xform" and any(
        prop.GetName() == "xformOpOrder" or prop.GetName().startswith("xformOp:")
        for prop in world.GetAuthoredProperties()
    ):
        raise ValueError("untyped /World namespace has unsupported transform opinions")
    _identity(world)
    if stage.GetPrimAtPath(_NAMESPACE) or any(
        layer.GetPrimAtPath(_NAMESPACE) for layer in stage.GetLayerStack()
    ):
        raise ValueError(
            "neural background namespace already exists; duplicate attachment rejected"
        )
    isolated = background.backend != "native"
    if isolated:
        if background.backend == "isolated-official":
            from demo2eval.rendering.gaussian.sensor import read_recipe, require_opaque_scene

            require_opaque_scene(scene)
        else:
            from demo2eval.rendering.gaussian.raster_sensor import read_recipe

        recipe = read_recipe(background.render_recipe)
        if recipe.field.resolve() != asset or recipe.world_frame != scene.world_frame:
            raise ValueError("isolated official field/frame differs from native scene")
        source, volumes = None, []
    else:
        source = _package_stage(asset)
        volumes = _validate_content(source)
    session = stage.GetSessionLayer()
    if not session.permissionToEdit:
        raise ValueError("neural background requires an editable session layer")
    prior_errors = set(_composition_errors(stage))
    layer = Sdf.Layer.CreateAnonymous("demo2eval-neural-background.usda")
    overlay = Usd.Stage.Open(layer)
    target = UsdGeom.Xform.Define(overlay, _NAMESPACE).GetPrim()
    if source is not None and not target.GetReferences().AddReference(
        str(asset), source.GetDefaultPrim().GetPath()
    ):
        raise ValueError("could not author NuRec reference")
    try:
        session.subLayerPaths.insert(0, layer.identifier)
        loaded = stage.GetPrimAtPath(_NAMESPACE)
        new_errors = set(_composition_errors(stage)) - prior_errors
        if not loaded or loaded.GetTypeName() != "Xform" or new_errors:
            raise ValueError(
                "native NuRec reference composition failed: " + "; ".join(sorted(new_errors))
            )
        _identity(loaded)
        for volume in volumes:
            relative = Sdf.Path(volume).MakeRelativePath(source.GetDefaultPrim().GetPath())
            prim = stage.GetPrimAtPath(Sdf.Path(_NAMESPACE).AppendPath(relative))
            if (
                not prim
                or prim.GetTypeName() != "Volume"
                or prim.GetAttribute("omni:nurec:isNuRecVolume").Get() is not True
            ):
                raise ValueError("legacy NuRec Volume was not attached")
        if digest(asset) != actual_sha:
            raise ValueError("neural background bytes changed during attachment")
    except BaseException:
        if layer.identifier in session.subLayerPaths:
            session.subLayerPaths.remove(layer.identifier)
        raise
    return NeuralBackgroundBinding(
        report={
            "asset": str(asset),
            "sha256": actual_sha,
            "world_frame": background.world_frame,
            "namespace": _NAMESPACE,
            "format": (
                "isolated-raster-npz"
                if background.backend == "isolated-gsplat"
                else "isolated-official-ply"
                if isolated
                else "legacy-nurec-volume"
            ),
            **({"backend": background.backend, "sensor": {}} if isolated else {}),
            "superseded_static_instances": {},
            "source_volumes": volumes,
            "preexisting_scene_composition_errors": len(prior_errors),
            "scope": "visual RGB attachment only; renderer acceptance requires native capture",
            "unsupported": [
                "semantic/depth AOV truth",
                "proxy shadows/reflections",
                "refraction",
                "policy performance/fidelity certification",
            ],
        },
        layer=layer,
    )


def supersede_static_context(stage, scene, scene_manager, binding, *, num_envs=1):
    """After actor creation, author visibility only in the already-attached layer."""
    if binding is None:
        return None
    if num_envs != 1:
        raise ValueError("one registered neural world currently requires num_envs=1")
    scene = SceneSpec.model_validate(scene.model_dump(mode="python"))
    background = scene.render.neural_background if scene.render else None
    if (
        background is None
        or background.sha256 != binding.report["sha256"]
        or str(background.asset.resolve()) != binding.report["asset"]
    ):
        raise ValueError("prepared neural binding differs from the declared scene asset")
    if binding.superseded:
        return binding.report
    from pxr import Usd, UsdGeom

    if binding.layer.identifier not in stage.GetSessionLayer().subLayerPaths:
        raise ValueError("prepared neural layer was removed before native actor reset")
    selected = _instance_paths(
        stage,
        scene,
        scene_manager,
        (*background.superseded_static_instances, *background.static_task_appearance),
    )
    before = binding.layer.ExportToString()
    try:
        with Usd.EditContext(stage, binding.layer):
            for path in selected.values():
                UsdGeom.Imageable(stage.OverridePrim(path)).CreateVisibilityAttr().Set(
                    UsdGeom.Tokens.invisible
                )
        for path in selected.values():
            if (
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility()
                != UsdGeom.Tokens.invisible
            ):
                raise ValueError("stronger native visibility opinion blocks supersession")
        if digest(background.asset) != background.sha256:
            raise ValueError("neural background bytes changed during visibility setup")
    except BaseException:
        binding.layer.ImportFromString(before)
        raise
    binding.report["superseded_static_instances"] = selected
    if background.static_task_appearance:
        binding.report["static_task_appearance"] = {
            name: selected[name] for name in background.static_task_appearance
        }
    binding.superseded = True
    return binding.report


def attach_neural_background(stage, scene: SceneSpec, scene_manager, *, num_envs: int = 1):
    """Atomic convenience for static stages before physics initialization.

    A live Isaac task uses prepare before physics and supersede after actor creation.
    """
    binding = prepare_neural_background(stage, scene)
    try:
        return supersede_static_context(stage, scene, scene_manager, binding, num_envs=num_envs)
    except BaseException:
        if binding and binding.layer.identifier in stage.GetSessionLayer().subLayerPaths:
            stage.GetSessionLayer().subLayerPaths.remove(binding.layer.identifier)
        raise
