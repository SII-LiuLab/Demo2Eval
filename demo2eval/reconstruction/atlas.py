"""Admit an Atlas SPZ as static demo2eval radiance and verify it in the original cameras."""

from __future__ import annotations

import gzip
import importlib
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit

from demo2eval.adapters.atlas import _depth, checked, load, save
from demo2eval.domain.contracts import (
    NeuralBackgroundSpec,
    Pose,
    RenderSpec,
    SceneSpec,
    read_contract,
    write_contract,
)
from demo2eval.rendering.gaussian.field import GaussianCloud
from demo2eval.rendering.gaussian.partition import Workspace, partition_cloud
from demo2eval.rendering.gaussian.raster_sensor import RasterRecipe, RasterSensor, read_recipe
from demo2eval.rendering.gaussian.registration import Sim3
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.provenance import digest


def decode_spz(
    path: Path,
    to_atlas,
    world_frame: str,
    site: Path | None,
    max_points: int,
    *,
    atlas_to_world: Sim3 | None = None,
    spz_world_axes: str = "rub",
):
    with path.open("rb") as source:
        header = source.read(16)
    if header.startswith(b"\x1f\x8b"):
        with gzip.open(path, "rb") as source:
            header = source.read(16)
    if len(header) != 16:
        raise ValueError("truncated SPZ header")
    magic, version, points, degree = struct.unpack_from("<4sIIB", header)
    if magic != b"NGSP" or version not in (1, 2, 3, 4) or not 0 < points <= max_points:
        raise ValueError("unsupported or oversized Atlas SPZ header")
    if degree > 3:
        raise ValueError("demo2eval raster fields require SH degree 0–3")
    if site is not None:
        sys.path.insert(0, str(site.resolve()))
    try:
        spz = importlib.import_module("spz")
    except ImportError as exc:
        raise ValueError("install the official Niantic SPZ bindings or pass --spz-site") from exc
    finally:
        if site is not None:
            sys.path.pop(0)
    opts = spz.UnpackOptions()
    opts.to_coord = spz.CoordinateSystem.RUB
    cloud = spz.load_spz(str(path), opts)
    if cloud.num_points != points or cloud.sh_degree != degree:
        raise ValueError("SPZ decoder returned incompatible points or SH degree")
    decoder_binary = Path(sys.modules[type(cloud).__module__].__file__).resolve()
    dc = np.asarray(cloud.colors).reshape(points, 3)
    rest = np.asarray(cloud.sh).reshape(points, (degree + 1) ** 2 - 1, 3)
    unpack_quaternion = np.asarray(cloud.rotations).reshape(points, 4)
    unpack_quaternion = unpack_quaternion / np.linalg.norm(unpack_quaternion, axis=1, keepdims=True)
    atlas_to_world = atlas_to_world or Sim3(1, np.asarray(to_atlas).T, np.zeros(3))
    if spz_world_axes == "rdf":
        atlas_to_world = Sim3(
            atlas_to_world.scale,
            atlas_to_world.rotation @ np.diag([1.0, -1.0, -1.0]),
            atlas_to_world.translation,
        )
    elif spz_world_axes != "rub":
        raise ValueError("SPZ world axes must be rub or rdf")
    metric = atlas_to_world.gaussians(
        means=np.asarray(cloud.positions).reshape(points, 3),
        scales=np.exp(np.asarray(cloud.scales)).reshape(points, 3),
        quaternions_wxyz=unpack_quaternion[:, [3, 0, 1, 2]],
        opacity=expit(np.asarray(cloud.alphas)).reshape(points),
        colors_srgb=np.clip(0.5 + 0.28209479177387814 * dc, 0, 1),
        sh_coefficients=np.concatenate((dc[:, None], rest), axis=1),
        world_frame=world_frame,
    )
    return metric, {
        "spz_version": version,
        "points": points,
        "sh_degree": degree,
        "decoder": str(decoder_binary),
        "decoder_sha256": digest(decoder_binary),
        "antialiased": bool(cloud.antialiased),
        "atlas_to_world_rotation": atlas_to_world.rotation.tolist(),
        "scale_m_per_atlas_unit": atlas_to_world.scale,
        "atlas_to_world_translation_m": atlas_to_world.translation.tolist(),
        "spz_world_axes_assumed": spz_world_axes,
    }


def stage(
    plan_path: Path,
    state_path: Path,
    output: Path,
    *,
    scene_version: str,
    decoder_site: Path | None = None,
    max_points: int = 4_000_000,
    raster_profile: Path | None = None,
    background_classes: tuple[str, ...] = (),
    spz_world_axes: str = "rub",
) -> dict:
    plan = load(plan_path)
    receipt = load(state_path)
    if receipt["plan_sha256"] != digest(plan_path) or not receipt.get("operation_id"):
        raise ValueError("SPZ receipt does not belong to the prepared Atlas operation")
    field_source = checked(receipt["result"])
    parent_path = checked(plan["scene"])
    scene = read_contract(parent_path, SceneSpec)
    if scene.world_frame != plan["world_frame"] or scene.case != plan["episode"]:
        raise ValueError("candidate and Atlas inputs must share the same episode and world")
    parent = scene.render.neural_background if scene.render else None
    if parent is not None:
        background_classes = background_classes or parent.background_classes
        if raster_profile is None and parent.backend == "isolated-gsplat":
            raster_profile = parent.render_recipe
    if raster_profile is None or not background_classes:
        raise ValueError(
            "supply a registered RasterRecipe and the scene's native background classes"
        )
    template = resolve_document(raster_profile)[0]
    recipe = RasterRecipe.model_validate(
        {
            "field": str(field_source),
            "world_frame": scene.world_frame,
            **template,
        }
    )
    if recipe.world_frame != scene.world_frame:
        raise ValueError("raster profile is configured in a different metric world")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"stage the Atlas candidate in a new directory: {output}")
    similarity = plan.get("atlas_to_world")
    cloud, facts = decode_spz(
        field_source,
        plan["world_to_atlas_rotation"],
        scene.world_frame,
        decoder_site,
        max_points,
        atlas_to_world=Sim3(**similarity) if similarity is not None else None,
        spz_world_axes=spz_world_axes,
    )
    recipe = recipe.model_copy(
        update={
            "rasterize_mode": "antialiased" if facts["antialiased"] else "classic",
        }
    )
    facts.update(
        operation_id=receipt["operation_id"],
        result=receipt["result"],
        plan_sha256=digest(plan_path),
        parent_scene_sha256=plan["scene"]["sha256"],
    )
    return _write_field(scene, cloud, recipe, output, scene_version, background_classes, facts)


def _write_field(scene, cloud, recipe, output, version, classes, facts):
    output.mkdir(parents=True)
    field = output / "atlas-field.npz"
    cloud.save(field)
    raster = output / "raster.yaml"
    recipe = recipe.model_copy(update={"field": field})
    write_contract(raster, recipe)
    background = NeuralBackgroundSpec(
        asset=field,
        sha256=digest(field),
        world_frame=scene.world_frame,
        backend="isolated-gsplat",
        render_recipe=raster,
        background_classes=classes,
    )
    manifest = output / "background.yaml"
    write_contract(manifest, background)
    new_scene = scene.model_copy(
        update={
            "version": version,
            "render": (scene.render or RenderSpec(renderer="RayTracedLighting")).model_copy(
                update={"neural_background": background}
            ),
        }
    )
    scene_path = output / "scene.yaml"
    write_contract(scene_path, new_scene)
    if read_contract(scene_path, SceneSpec) != new_scene:
        raise ValueError("written Atlas candidate scene did not round-trip")
    facts.update(
        scene=str(scene_path),
        scene_sha256=digest(scene_path),
        field_sha256=background.sha256,
        raster_sha256=digest(raster),
        artifact=str(manifest),
        artifact_sha256=digest(manifest),
    )
    save(output / "import.json", facts)
    return facts


def trim(
    plan_path: Path, staged: Path, recipe_path: Path, output: Path, *, scene_version: str
) -> dict:
    """Remove only the covariance support overlapping verified native geometry."""
    plan = load(plan_path)
    receipt = load(staged / "import.json")
    if receipt["plan_sha256"] != digest(plan_path):
        raise ValueError("the imported field belongs to a different Atlas plan")
    scene_path = checked(
        {"file": str((staged / "scene.yaml").resolve()), "sha256": receipt["scene_sha256"]}
    )
    scene = read_contract(scene_path, SceneSpec)
    background = scene.render.neural_background
    if background is None or background.backend != "isolated-gsplat":
        raise ValueError("trim expects a metric gsplat background")
    recipe = load(recipe_path)
    if (
        recipe["source_scene_sha256"] != plan["scene"]["sha256"]
        or recipe["world_frame"] != scene.world_frame
    ):
        raise ValueError("trim volumes were measured in another native scene")
    boxes = [
        Workspace(
            scene.world_frame,
            tuple(box["lower_m"]),
            tuple(box["upper_m"]),
            Pose.model_validate(box.get("pose", {})),
        )
        for box in recipe["volumes"]
    ]
    field = checked({"file": str(background.asset), "sha256": receipt["field_sha256"]})
    raster = checked({"file": str(background.render_recipe), "sha256": receipt["raster_sha256"]})
    cloud = GaussianCloud.load(field, expected_frame=scene.world_frame)
    clean, retained = partition_cloud(cloud, boxes, sigma=float(recipe["sigma"]))
    output = output.resolve()
    facts = receipt | {
        "points": int(retained.sum()),
        "trim": {
            "source_field": str(field),
            "source_field_sha256": receipt["field_sha256"],
            "recipe": str(recipe_path.resolve()),
            "recipe_sha256": digest(recipe_path),
            "removed_splats": int((~retained).sum()),
            "input_splats": len(retained),
        },
    }
    return _write_field(
        scene,
        clean,
        read_recipe(raster),
        output,
        scene_version,
        background.background_classes,
        facts,
    )


def _audit_view(sensor, plan, view, output):
    cam = view["camera"]["intrinsics"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    size = cam["width"], cam["height"]
    world_to_camera = np.linalg.inv(np.asarray(view["camera_to_world_cv"]))
    view_result = sensor.render(world_to_camera, k, size)
    rgb, alpha, depth = (view_result[key] for key in ("rgb", "alpha", "depth_z_m"))
    ref_depth = _depth(checked(plan.get("reference_depths", plan["assets"])[view["depth_slot"]]))
    if ref_depth.shape != depth.shape:
        raise ValueError(f"{view['key']}: diagnostic depth and rendered camera grids differ")
    valid = np.isfinite(ref_depth) & (ref_depth > 0)
    joint = valid & (alpha >= 0.25) & np.isfinite(depth) & (depth > 0)
    with Image.open(checked(view["observed"])) as image:
        if image.size != size:
            raise ValueError(f"{view['key']}: observed RGB and rendered camera grids differ")
        ref_rgb = np.array(image.convert("RGB")) / 255.0
    samples = int(valid.sum())
    fraction = float(joint.sum() / samples) if samples else None
    if joint.any():
        absolute = np.abs(depth[joint] - ref_depth[joint])
        relative = absolute / ref_depth[joint]
        median = float(np.median(relative))
        p90 = float(np.quantile(relative, 0.9))
        psnr = float(-10 * np.log10(max(1e-10, np.mean((rgb[joint] - ref_rgb[joint]) ** 2))))
    else:
        median = p90 = psnr = None
    preview = Image.new("RGB", (size[0] * 2, size[1]))
    for i, pixels in enumerate((ref_rgb, rgb)):
        rgb8 = np.uint8(np.rint(255 * np.clip(np.nan_to_num(pixels), 0, 1)))
        preview.paste(Image.fromarray(rgb8), (i * size[0], 0))
    preview.save(output / f"{view['key']}.jpg", quality=90)
    return {
        "key": view["key"],
        "role": view["role"],
        "screened_depth_pixels": samples,
        "overlap_pixels": int(joint.sum()),
        "covered_fraction": fraction,
        "median_relative_depth_error": median,
        "p90_relative_depth_error": p90,
        "observed_overlap_psnr_db": psnr,
    }


def audit(plan_path: Path, staged: Path) -> dict:
    plan = load(plan_path)
    imported = load(staged / "import.json")
    if (
        digest(plan_path) != imported["plan_sha256"]
        or digest(staged / "scene.yaml") != imported["scene_sha256"]
    ):
        raise ValueError("candidate or Atlas plan changed since import")
    checked(
        {"file": str((staged / "atlas-field.npz").resolve()), "sha256": imported["field_sha256"]}
    )
    raster = checked(
        {"file": str((staged / "raster.yaml").resolve()), "sha256": imported["raster_sha256"]}
    )
    output = staged / "camera-audit"
    output.mkdir(exist_ok=True)
    sensor = RasterSensor(raster)
    try:
        views = [_audit_view(sensor, plan, view, output) for view in plan["views"]]
    finally:
        sensor.close()
    report = {
        "status": "measured",
        "episode": plan["episode"],
        "world_frame": plan["world_frame"],
        "views": views,
        "raster_sha256": imported["raster_sha256"],
        "field_sha256": imported["field_sha256"],
        "plan_sha256": digest(plan_path),
        "import_sha256": digest(staged / "import.json"),
        "scope": "Camera diagnostics against the supplied EXR. Adoption uses native replay.",
    }
    save(output / "report.json", report)
    return report
