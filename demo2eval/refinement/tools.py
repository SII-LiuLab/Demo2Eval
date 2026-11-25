"""Bounded, local visual operations selected by the replay reviewer."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Literal
from uuid import UUID
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.adapters.datasets import frame, read_episode
from demo2eval.domain.contracts import (
    Claim,
    Contract,
    Finite,
    MaterialBand,
    MaterialSpec,
    NeuralBackgroundSpec,
    RenderSpec,
    SceneSpec,
    read_contract,
    write_contract,
)
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.process import spawn_process, terminate_process
from demo2eval.runtime.provenance import digest


class RoomExclusion(Contract):
    instance: str
    lower_padding_m: tuple[Finite, Finite, Finite] = (0.012, 0.012, 0.012)
    upper_padding_m: tuple[Finite, Finite, Finite] = (0.012, 0.012, 0.012)


class Action(Contract):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    operation: Literal[
        "surface",
        "gaussian",
        "blender-shell",
        "catalog-match",
        "pet",
        "imagegen-surface",
        "room-gaussian",
        "observed-room",
        "room-completion",
        "pet-optics",
        "bucket-detail",
        "belt-detail",
        "timer-detail",
        "turntable-detail",
        "robot-finish",
        "fitted-visual",
        "support-fit",
        "wrist-fit",
        "scene-edits",
        "background-artifact",
        "flashworld",
    ]
    target: str
    camera: str = "top"
    texture: Path | None = None
    reference: Path | None = None
    environment: Path | None = None
    field: Path | None = None
    registration: Path | None = None
    mesh: Path | None = None
    anchor: str | None = None
    members: tuple[str, ...] = ()
    exclusions: tuple[RoomExclusion, ...] = ()
    aim: str = Field(default="", max_length=350)
    auto: bool = True


class Toolbox(Contract):
    actions: tuple[Action, ...]
    blender: Path | None = None
    raster_profile: Path | None = None
    catalog_index: Path | None = None
    catalog_root: Path | None = None


def toolbox(path: Path) -> Toolbox:
    profile = Toolbox.model_validate(resolve_document(path)[0])
    if len({a.id for a in profile.actions}) != len(profile.actions):
        raise ValueError("duplicate tool action ID")
    return profile


def case_toolbox(case) -> Toolbox:
    profile = toolbox(case.tool_profile) if case.tool_profile else Toolbox(actions=())
    declared = {path.resolve() for path in case.assets}
    additions = []
    for path in sorted(declared):
        if not path.name.endswith(".review-tool.yaml"):
            continue
        value, _ = resolve_document(path)
        action = Action.model_validate(value)
        for resource in (
            action.texture,
            action.reference,
            action.field,
            action.registration,
            action.mesh,
            action.environment,
        ):
            if resource and resource.resolve() not in declared:
                raise ValueError(f"review tool requires a declared local input: {resource}")
        if action.operation == "background-artifact" and action.reference is not None:
            artifact = read_contract(action.reference, NeuralBackgroundSpec)
            if (
                artifact.render_recipe is None
                or {artifact.asset.resolve(), artifact.render_recipe.resolve()} - declared
            ):
                raise ValueError("room field and recipe must be declared with the reviewer tool")
        if action.operation == "flashworld" and action.reference is not None:
            from demo2eval.refinement.background import packet_inputs

            if set(packet_inputs(action.reference)) - declared:
                raise ValueError("FlashWorld conditioning and audit views must be declared assets")
        additions.append(action)
    actions = (*profile.actions, *additions)
    if len({a.id for a in actions}) != len(actions):
        raise ValueError("duplicate local reviewer action ID")
    return profile.model_copy(update={"actions": actions})


def profile_inputs(path: Path) -> tuple[Path, ...]:
    profile = toolbox(path)
    files = [path]
    for action in profile.actions:
        files.extend(
            p
            for p in (
                action.texture,
                action.reference,
                action.field,
                action.registration,
                action.mesh,
                action.environment,
            )
            if p
        )
        if action.operation == "flashworld" and action.reference:
            from demo2eval.refinement.background import packet_inputs

            files.extend(packet_inputs(action.reference))
    files.extend(p for p in (profile.blender, profile.catalog_index) if p)
    if profile.catalog_root:
        manifest = profile.catalog_root / "manifest.json"
        files.append(manifest)
        files.extend(
            profile.catalog_root / item["path"]
            for item in json.loads(manifest.read_text())["files"]
        )
    if profile.raster_profile:
        _, aliases = resolve_document(profile.raster_profile)
        files.extend(aliases)
    return tuple(dict.fromkeys(files))


def actions_for(profile: Toolbox, tried: set[str]) -> list[dict]:
    return [
        a.model_dump(
            mode="json", exclude={"texture", "field", "registration", "mesh"}, exclude_defaults=True
        )
        for a in profile.actions
        if a.id not in tried
    ]


def _owned(argv: list[str], log: Path, deadline: int, *, env=None):
    with log.open("w") as stream:
        process = spawn_process(argv, stdout=stream, stderr=stream, env=env)
        try:
            if process.wait(timeout=deadline) != 0:
                lines = log.read_text(errors="replace").splitlines()
                raise RuntimeError(lines[-1][:500] if lines else "local visual worker exited")
        except TimeoutExpired as error:
            raise RuntimeError(f"visual tool exceeded {deadline} s") from error
        finally:
            terminate_process(process)


def prepare_tool(
    case_path: Path,
    scene_path: Path,
    action: Action,
    directory: Path,
    review: dict,
    *,
    rollout: Path | None = None,
    workbench: Path | None = None,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "receipt.json"
    if result.is_file():
        return json.loads(result.read_text())
    request = {
        key: review[key] for key in ("assessment", "evidence", "priority", "plan") if key in review
    }
    atomic_json(directory / "request.json", request)
    argv = [
        sys.executable,
        "-m",
        "demo2eval.refinement.tools",
        str(case_path),
        str(scene_path),
        action.id,
        str(directory),
    ]
    if rollout is not None:
        argv += ["--rollout", str(rollout)]
    if workbench is not None:
        argv += ["--workbench", str(workbench)]
    receipt = {
        "id": action.id,
        "operation": action.operation,
        "parent_sha256": digest(scene_path),
        "request_sha256": digest(directory / "request.json"),
        "argv": argv,
    }
    try:
        deadline = 470 if action.operation == "imagegen-surface" else 180
        if action.operation == "flashworld":
            from demo2eval.refinement.background import read_profile

            if workbench is None or action.environment is None:
                raise ValueError("FlashWorld needs a local workbench and model environment")
            deadline = int(read_profile(action.environment).timeout_s) + 900
        _owned(argv, directory / "tool.log", deadline)
        receipt.update(json.loads((directory / "output.json").read_text()))
        receipt["status"] = "completed" if (directory / "scene.yaml").is_file() else "rejected"
        if receipt["status"] == "completed":
            receipt["scene_sha256"] = digest(directory / "scene.yaml")
    except (OSError, RuntimeError, ValueError) as error:
        receipt.update(status="failed", reason=str(error))
    atomic_json(result, receipt)
    return receipt


def _generated_surface(case, action, asset, evidence, directory):
    from demo2eval.refinement.agent import run_agent

    if case.agents is None:
        raise ValueError("ImageGen requires an explicitly configured agent")
    if (
        asset.shape != "box"
        or asset.dynamic
        or asset.visual_asset is not None
        or not action.reference
    ):
        raise ValueError("ImageGen tabletop needs a native static box and a source crop")
    worker = directory / "imagegen"
    result = run_agent(
        case.agents,
        "texture",
        worker,
        {
            "target": asset.name,
            "metric_size": asset.dimensions_m[:2],
            "review": json.loads((directory / "request.json").read_text()),
        },
        (action.reference,),
    )
    receipt_path = worker / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    session = str(UUID(receipt["session_id"]))
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    scope = (home / "generated_images" / session).resolve(strict=True)
    if result.image_path is None:
        raise ValueError("ImageGen returned no texture asset")
    output = Path(result.image_path).resolve(strict=True)
    if (
        output.parent != scope
        or output.suffix.lower() != ".png"
        or output.stat().st_mtime < receipt["started"]
    ):
        raise ValueError("ImageGen output is not from the current texture session")
    texture = directory / "table-albedo.png"
    with Image.open(output) as image:
        if min(image.size) < 512 or max(image.size) > 4096 or image.mode not in {"RGB", "RGBA"}:
            raise ValueError(
                "ImageGen output must be an RGB texture between 512 and 4096 pixels per axis"
            )
        size = image.size
        image.verify()
    shutil.copyfile(output, texture)
    if digest(texture) != digest(output):
        raise ValueError("ImageGen result changed during local admission")
    previous = asset.material or MaterialSpec(roughness=0.65, provenance=evidence)
    material = previous.model_copy(
        update={
            "texture": texture,
            "uv_projection": "planar",
            "uv_axes": (0, 1),
            "uv_extent_m": asset.dimensions_m[:2],
            "uv_height_m": None,
            "uv_origin_m": (0, 0, 0),
            "provenance": evidence,
        }
    )
    return material, {
        "provider": "Codex built-in ImageGen",
        "session": session,
        "texture": str(texture),
        "texture_sha256": digest(texture),
        "resolution": size,
        "reference": str(action.reference),
        "reference_sha256": digest(action.reference),
        "generation_receipt": str(receipt_path),
    }


def surface_preview(case, parent, candidate, target, rollout, directory):
    """Project a proposed box-top texture in saved camera poses before replay."""
    import cv2
    from PIL import ImageDraw

    from demo2eval.reconstruction.geometry import texture_uv

    old = next((item for item in parent.assets if item.name == target), None)
    asset = next((item for item in candidate.assets if item.name == target), None)
    if (
        not old
        or not asset
        or not asset.material
        or not asset.material.texture
        or asset.material == old.material
        or asset.material.uv_projection != "planar"
        or asset.visual_asset
        or asset.shape != "box"
        or asset.dynamic
        or asset.dimensions_m != old.dimensions_m
        or candidate.sensors != parent.sensors
    ):
        return None
    instances = [i for i in candidate.instances if i.asset == target]
    if len(instances) != 1 or instances[0] not in parent.instances:
        return None
    instance = instances[0]
    obj_from_world = Rotation.from_quat(instance.pose.quaternion_xyzw).inv()
    half = np.asarray(asset.dimensions_m) / 2
    material = asset.material
    with Image.open(material.texture) as loaded:
        if loaded.width * loaded.height > 4096**2:
            raise ValueError("texture is too large for the bounded surface preview")
        texture = np.asarray(loaded.convert("RGB"))
    height, width = texture.shape[:2]
    bundle = read_episode(case.recording, bindings=case.bindings)
    views = []
    with (
        np.load(rollout / "semantic.npz", allow_pickle=False) as semantic,
        np.load(rollout / "frames.npz", allow_pickle=False) as rgb,
        np.load(rollout / "replay.npz", allow_pickle=False) as poses,
    ):
        if str(poses["capture_pose_frame"]) != parent.world_frame:
            raise ValueError("surface projection needs native poses in the scene frame")
        if str(poses["capture_pose_axes"]) != "opencv_right_down_forward":
            raise ValueError("surface projection needs the native pinhole pose convention")
        label = list(semantic["classes"]).index(asset.class_label) + 1
        for sensor in parent.sensors:
            if not sensor.intrinsics or any(sensor.distortion):
                continue
            key = sensor.name
            ids = [
                semantic[f"indices_{key}"],
                rgb[f"indices_{key}"],
                poses[f"capture_{key}_indices"],
            ]
            shared = np.intersect1d(np.intersect1d(*ids[:2]), ids[2])
            if not len(shared):
                continue
            masks = semantic[f"labels_{key}"]
            measured = rgb[f"rgb_{key}"]
            fx, fy, cx, cy = sensor.intrinsics
            for index in np.unique(shared[[0, -1]]):
                mask_idx, rgb_idx, pose_idx = (np.flatnonzero(a == index).item() for a in ids)
                y, x = np.nonzero(masks[mask_idx] == label)
                camera = poses[f"capture_pose_{key}_m_xyzw"][pose_idx]
                origin = obj_from_world.apply(camera[:3] - np.asarray(instance.pose.position_m))
                world_from_camera = Rotation.from_quat(camera[3:])
                rays = (obj_from_world * world_from_camera).apply(
                    np.c_[(x - cx) / fx, (y - cy) / fy, np.ones_like(x)]
                )
                length = np.divide(
                    half[2] - origin[2],
                    rays[:, 2],
                    out=np.zeros(len(x)),
                    where=abs(rays[:, 2]) > 1e-8,
                )
                local = origin + rays * length[:, None]
                use = (length > 0.005) & (np.abs(local[:, :2]) <= half[:2]).all(axis=1)
                if use.sum() < 600:
                    continue
                uv = texture_uv(local[use], material, upper_left=True)
                tx, ty = (uv * [width - 1, height - 1]).astype(np.float32).T
                rgb_out = measured[rgb_idx].copy()
                y, x = y[use], x[use]
                # Chunk samples to fit OpenCV's remap dimensions.
                for lo in range(0, len(tx), 12000):
                    limit = slice(lo, lo + 12000)
                    projection = cv2.remap(
                        texture,
                        tx[None, limit],
                        ty[None, limit],
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_WRAP,
                    )[0]
                    rgb_out[y[limit], x[limit]] = projection
                source = frame(bundle, key, int(index))
                views.append((f"{key} source frame {index}", source, rgb_out))
    if not views:
        return {"status": "unavailable", "reason": "no matched native tabletop pixels"}
    sheet = Image.new("RGB", (704, len(views) * 260), (27, 35, 43))
    draw = ImageDraw.Draw(sheet)
    for i, (label, source, candidate_rgb) in enumerate(views):
        y0 = i * 260
        draw.text((8, y0 + 6), label, fill="white")
        draw.text(
            (360, y0 + 6), "Albedo projection on native mask. Lighting is untested.", fill="white"
        )
        for j, pixels in enumerate((source, candidate_rgb)):
            tile = Image.fromarray(pixels)
            tile.thumbnail((352, 234), Image.Resampling.LANCZOS)
            sheet.paste(tile, (352 * j + (352 - tile.width) // 2, y0 + 24))
    preview = directory / "surface-projection.jpg"
    sheet.save(preview, quality=91)
    return {
        "status": "projected",
        "image": str(preview),
        "sha256": digest(preview),
        "views": [v[0] for v in views],
    }


def _projected_surface(scene, case, action, asset, instance, directory, rollout=None):
    """One metric texture, with recorded visibility and a neutral hidden-region prior."""
    import cv2

    from demo2eval.reconstruction.calibration import project
    from demo2eval.rendering.appearance import fuse_views

    camera = next(s for s in scene.sensors if s.name == action.camera)
    if camera.motion != "fixed" or any(camera.distortion):
        raise ValueError("plane fitting requires an undistorted fixed camera")
    curtain = asset.shape == "curtain"
    if not curtain and (asset.shape != "box" or asset.dynamic):
        raise ValueError("plane tool needs a static curtain or support box")
    axes = (1, 2) if curtain else (0, 1)
    width, height = (192, 132) if action.operation == "gaussian" else (448, 288)
    a, b = (asset.dimensions_m[i] for i in axes)
    u, v = np.meshgrid(
        (np.arange(width) + 0.5) * a / width - a / 2,
        b / 2 - (np.arange(height) + 0.5) * b / height,
    )
    local = np.zeros((height * width, 3))
    local[:, axes[0]], local[:, axes[1]] = u.ravel(), v.ravel()
    if not curtain:
        local[:, 2] = asset.dimensions_m[2] / 2
    rotate = Rotation.from_quat(instance.pose.quaternion_xyzw)
    xyz = rotate.apply(local) + instance.pose.position_m
    pixels, in_front = project(xyz, camera.pose, camera.intrinsics)
    x, y = pixels.reshape(height, width, 2).astype(np.float32).transpose(2, 0, 1)
    w, h = camera.resolution
    visible = in_front.reshape(height, width) & (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
    bundle = read_episode(case.recording, bindings=case.bindings)
    samples = next(s.samples for s in bundle.streams if s.name == camera.name and s.kind == "rgb")
    selection = np.unique(np.linspace(0, samples - 1, min(11, samples), dtype=int))
    if not curtain:
        fit = np.r_[np.linspace(0.08, 0.31, 7), np.linspace(0.61, 0.86, 7)]
        selection = np.unique(np.rint(fit * (samples - 1)).astype(int))
    native_masks = {}
    if action.anchor == "native-mask":
        if rollout is None or curtain:
            raise ValueError("a clean source texture needs a measured box support")
        measured = read_contract(rollout / "scene.yaml", SceneSpec)
        if camera not in measured.sensors:
            raise ValueError("texture masks require the measured projection")
        with np.load(rollout / "semantic.npz", allow_pickle=False) as captured:
            classes = list(captured["classes"])
            indices = captured[f"indices_{camera.name}"]
            category = classes.index(asset.class_label) + 1
            labels = captured[f"labels_{camera.name}"]
            target = np.unique([int(np.argmin(abs(indices - frame_id))) for frame_id in selection])
            for index in target:
                original = cv2.erode(
                    np.uint8(labels[index] == category), np.ones((15, 15), np.uint8)
                )
                native_masks[int(indices[index])] = cv2.remap(
                    original, x, y, cv2.INTER_NEAREST
                ).astype(bool)
        selection = np.asarray(list(native_masks))
    colors, support = [], []
    # Keep the source region of the support and filter out robot/foreground pixels.
    for index in selection:
        raw = frame(bundle, camera.name, int(index))
        rgb = cv2.remap(raw, x, y, cv2.INTER_LINEAR)
        r, g, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        if curtain:
            valid = (blue >= r - 2) & (r > 40) & (y < h * 0.52)
        else:
            valid = (r > blue + 12) & (g > blue + 4)
            # Trim mixed foreground pixels before the temporal support vote.
            valid = cv2.erode((visible & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if native_masks:
            valid &= native_masks[int(index)]
        colors.append(rgb)
        support.append(visible & valid)
    rgb, mask, _ = fuse_views(
        np.asarray(colors, np.float32),
        np.asarray(support),
        np.ones_like(support, dtype=float),
        np.zeros(len(colors), dtype=int),
        0,
    )
    if not curtain:
        mask &= np.asarray(support).sum(axis=0) >= 3
    if mask.mean() < 0.12:
        raise ValueError("source visibility does not support the proposed static material")
    _, nearest = cv2.distanceTransformWithLabels(
        (~mask).astype(np.uint8),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    filled = rgb[mask][nearest - 1]
    unseen = "nearest observed prior"
    if native_masks:
        # Fill missing texels at object scale with a small patch supported by
        # the true visible material, mirrored to avoid a stretched border.
        window = (48, 30)
        coverage = cv2.boxFilter(mask.astype(np.float32), -1, window)
        coverage[: window[1], :] = coverage[-window[1] :, :] = 0
        coverage[:, : window[0]] = coverage[:, -window[0] :] = 0
        v0, u0 = np.unravel_index(coverage.argmax(), coverage.shape)
        if coverage[v0, u0] > 0.96:
            a0, b0 = window
            patch = rgb[v0 - b0 // 2 : v0 + b0 // 2, u0 - a0 // 2 : u0 + a0 // 2]
            strip = np.concatenate((patch, patch[:, ::-1]), axis=1)
            tile = np.concatenate((strip, strip[::-1]), axis=0)
            repeats = tuple(
                int(np.ceil(n / m)) for n, m in zip(mask.shape, tile.shape[:2], strict=True)
            )
            fill = np.tile(tile, (*repeats, 1))[:height, :width]
            filled[~mask] = fill[~mask]
            unseen = "mirrored patch from observed interior; brush fill only where unobserved"
    if not native_masks and not curtain and asset.material and asset.material.texture:
        # Preserve grain across unobserved texels from the declared object-fixed
        # prior. Only trusted temporally stable source pixels set the hue/bands.
        with Image.open(asset.material.texture) as prior:
            donor = prior.convert("RGB")
            if asset.material.uv_axes == (1, 0):
                donor = donor.transpose(Image.Transpose.ROTATE_90)
            size = (1024, max(256, round(1024 * min(b / a, 1))))
            detail = np.asarray(donor.resize(size, Image.Resampling.LANCZOS), np.float32)
        confidence = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3.2)
        source = cv2.GaussianBlur(rgb.astype(np.float32) * mask[..., None], (0, 0), 3.2)
        measured = source / (confidence[..., None] + 1e-6)
        # Keep support-confidence weighting object-fixed, and blend unseen holes
        # with the current grain after a single measured color shift.
        shifted = detail + (np.median(rgb[mask], axis=0) - np.median(detail, axis=(0, 1)))
        factor = np.clip(cv2.resize(confidence, size, interpolation=cv2.INTER_LINEAR) * 3, 0, 1)[
            ..., None
        ]
        observed = cv2.resize(measured, size, interpolation=cv2.INTER_LINEAR)
        grain = detail - cv2.GaussianBlur(detail, (0, 0), 8)
        filled = np.uint8(
            np.rint(
                np.clip(observed * factor + shifted * (1 - factor) + 0.55 * grain * factor, 0, 255)
            )
        )
        unseen = "object-fixed prior grain; temporal masks and source color support retained"
    png = directory / "projected-rgb.png"
    Image.fromarray(filled).save(png)
    info = {
        "frames": selection.tolist(),
        "camera": camera.name,
        "observed_fraction": float(mask.mean()),
        "native_foreground_excluded": bool(native_masks),
        "unseen_texels": unseen,
        "texture": str(png),
        "sha256": digest(png),
    }
    return axes, (a, b), filled, xyz, rotate, info


def bind_background(scene: SceneSpec, artifact: Path) -> SceneSpec:
    """Import a locally delivered, metric Gaussian artifact without a provider call."""
    from demo2eval.rendering.gaussian.field import GaussianCloud
    from demo2eval.rendering.gaussian.raster_sensor import read_recipe, render_inputs

    field = read_contract(artifact, NeuralBackgroundSpec)
    if field.backend != "isolated-gsplat" or field.world_frame != scene.world_frame:
        raise ValueError(
            "background import requires a converted metric raster field in scene frame"
        )
    if digest(field.asset) != field.sha256:
        raise ValueError("background asset failed SHA256 verification")
    GaussianCloud.load(field.asset, expected_frame=scene.world_frame)
    recipe = read_recipe(field.render_recipe)
    if recipe.world_frame != scene.world_frame:
        raise ValueError("raster recipe world frame differs from scene")
    render_inputs(field.render_recipe, field)
    data = scene.model_dump(mode="python")
    data["render"] = (scene.render or RenderSpec(renderer="RayTracedLighting")).model_dump()
    data["render"]["neural_background"] = field
    return SceneSpec.model_validate(data)


def _gaussian(scene, profile, asset, directory, projection):
    from demo2eval.rendering.gaussian.field import GaussianCloud

    if asset.shape != "curtain" or not profile.raster_profile:
        raise ValueError("Gaussian tool needs a static curtain and a configured local renderer")
    _, (a, b), rgb, xyz, rotate, report = projection
    height, width = rgb.shape[:2]
    n = len(xyz)
    # Plane texels have the same object-fixed map as the source-derived curtain.
    field_path = directory / "static-field.npz"
    GaussianCloud(
        xyz.astype(np.float32),
        np.tile(rotate.as_quat()[[3, 0, 1, 2]], (n, 1)).astype(np.float32),
        np.tile([0.003, a / width * 0.76, b / height * 0.76], (n, 1)).astype(np.float32),
        np.full(n, 0.95, np.float32),
        rgb.reshape(-1, 3).astype(np.float32) / 255,
        world_frame=scene.world_frame,
    ).save(field_path)
    candidate, manifest = _bind_raster(scene, profile, field_path, (asset.class_label,), directory)
    return candidate, {**report, "artifact": str(manifest), "splats": n}


def _bind_raster(scene, profile, field, classes, directory):
    from demo2eval.rendering.gaussian.raster_sensor import RasterRecipe

    if not profile.raster_profile:
        raise ValueError("Gaussian preparation needs a local raster profile")
    template, _ = resolve_document(profile.raster_profile)
    recipe_path = directory / "raster.yaml"
    write_contract(
        recipe_path,
        RasterRecipe.model_validate(
            {
                **template,
                "field": field,
                "world_frame": scene.world_frame,
                "startup_timeout_s": 55,
            }
        ),
    )
    manifest = directory / "background.yaml"
    write_contract(
        manifest,
        NeuralBackgroundSpec(
            asset=field,
            sha256=digest(field),
            world_frame=scene.world_frame,
            backend="isolated-gsplat",
            render_recipe=recipe_path,
            background_classes=classes,
        ),
    )
    return bind_background(scene, manifest), manifest


def _room_gaussian(scene, profile, action, table, instance, directory):
    from demo2eval.rendering.gaussian.field import GaussianCloud

    if not action.field or not action.registration:
        raise ValueError("room field needs a local archive and registration receipt")
    provenance = json.loads(action.registration.read_text())
    if provenance.get("sha256") != digest(action.field):
        raise ValueError("room field differs from its registration receipt")
    with ZipFile(action.field) as archive:
        if sum(member.file_size for member in archive.infolist()) > 256 * 1024**2:
            raise ValueError("local room field exceeds the 256 MiB decoded preparation budget")
    frame = provenance.get("source_frame", scene.world_frame)
    cloud = GaussianCloud.load(action.field, expected_frame=frame)
    transform = provenance.get("world_from_field")
    if transform:
        from demo2eval.rendering.gaussian.registration import Sim3

        if provenance.get("world_frame") != scene.world_frame or not provenance.get("scale_basis"):
            raise ValueError(
                "field transform requires the destination frame and independent scale basis"
            )
        sh = cloud.sh_rest
        if sh is not None:
            dc = (
                cloud.sh_dc
                if cloud.sh_dc is not None
                else (cloud.colors_srgb - 0.5) / 0.28209479177387814
            )
            sh = np.concatenate((dc[:, None], sh), axis=1)
        cloud = Sim3(**transform).gaussians(
            means=cloud.means_m,
            scales=cloud.scales_m,
            quaternions_wxyz=cloud.quaternions_wxyz,
            opacity=cloud.opacity,
            colors_srgb=cloud.colors_srgb,
            world_frame=scene.world_frame,
            sh_coefficients=sh,
        )
    elif cloud.world_frame != scene.world_frame:
        raise ValueError("differently registered fields require a declared similarity transform")

    def overlap(body, asset, lower_pad, upper_pad):
        half = np.array(asset.dimensions_m) / 2
        rotation = Rotation.from_quat(body.pose.quaternion_xyzw).as_matrix()
        return cloud.overlaps_box(
            body.pose.position_m, rotation, -half - lower_pad, half + upper_pad
        )

    count = len(cloud.means_m)
    inside, slab = np.zeros(count, bool), np.zeros(count, bool)
    protected = {}
    if action.exclusions:
        definitions = {asset.name: asset for asset in scene.assets}
        instances = {body.name: body for body in scene.instances}
        for volume in action.exclusions:
            body = instances[volume.instance]
            asset = definitions[body.asset]
            if (
                asset.shape != "box"
                or asset.dynamic
                or asset.kinematic
                or volume.instance in protected
                or min(*volume.lower_padding_m, *volume.upper_padding_m) < 0
            ):
                raise ValueError(
                    "room exclusions need distinct static boxes and nonnegative padding"
                )
            mask = overlap(body, asset, volume.lower_padding_m, volume.upper_padding_m)
            inside |= mask
            protected[body.name] = {"asset": asset.name, "overlapping_splats": int(mask.sum())}
    else:
        if table.shape != "box" or table.dynamic or table.kinematic:
            raise ValueError(
                "default room clipping needs a static table; otherwise supply exclusions"
            )
        half = np.array(table.dimensions_m) / 2
        rotation = Rotation.from_quat(instance.pose.quaternion_xyzw).as_matrix()
        top = np.array(instance.pose.position_m) + rotation[:, 2] * half[2]
        local = (cloud.means_m - top) @ rotation
        z = local[:, 2]
        slab = (np.abs(local[:, :2]) < half[:2] + 0.18).all(1) & (z > -0.145) & (z < 0.10)
        inside = cloud.overlaps_box(
            top,
            rotation,
            [-half[0] - 0.012, -half[1] - 0.012, -0.045],
            [half[0] + 0.012, half[1] + 0.012, 0.50],
        )
        protected[instance.name] = {"asset": table.name, "overlapping_splats": int(inside.sum())}
    keep = ~(inside | slab)
    if not keep.any():
        raise ValueError("workspace cleanup removed the complete room field")
    output = directory / "room-field.npz"
    GaussianCloud(
        **{
            name: value[keep] if isinstance(value, np.ndarray) else value
            for name, value in vars(cloud).items()
        }
    ).save(output)
    excluded_assets = {row["asset"] for row in protected.values()}
    if excluded_assets.intersection(action.members):
        raise ValueError("room replacement cannot include a protected workspace asset")
    classes = tuple(
        asset.class_label
        for asset in scene.assets
        if asset.name in action.members and not asset.dynamic and not asset.kinematic
    )
    if len(classes) != len(action.members):
        raise ValueError("room replacement classes must name static context assets")
    if set(classes) & {
        asset.class_label for asset in scene.assets if asset.name in excluded_assets
    }:
        raise ValueError("room replacement class is shared with a protected workspace asset")
    candidate, manifest = _bind_raster(scene, profile, output, classes, directory)
    return candidate, {
        "artifact": str(manifest),
        "input_field_sha256": provenance["sha256"],
        "registration": str(action.registration),
        "registration_sha256": digest(action.registration),
        "input_splats": count,
        "protected_instances": protected,
        "world_from_field": transform,
        "workspace_overlap_removed": int(inside.sum()),
        "additional_table_band_removed": int((slab & ~inside).sum()),
        "table_band": None
        if action.exclusions
        else {"padding_xy_m": 0.18, "height_relative_to_top_m": [-0.145, 0.10]},
        "splats": int(keep.sum()),
        "replacement_classes": classes,
    }


def _catalog(profile, asset, directory):
    from demo2eval.adapters.assets import AffordCraftLibrary
    from demo2eval.adapters.geometry.visual import load_visual, prepare

    library = AffordCraftLibrary(
        profile.catalog_index, profile.catalog_root, cache=directory / "mesh"
    )
    hits = library.search(asset.shape, limit=5)
    documents = []
    accepted = []
    target = np.sort(asset.dimensions_m) / max(asset.dimensions_m)
    for hit in hits:
        record = library.resolve(hit["candidate_id"])
        report = load_visual(Path(record["source"]), up_axis=record.get("up_axis")).report()
        dims = np.sort(report["dimensions"])
        error = float(np.max(abs(dims / max(dims) - target)))
        name = record["source_object"].casefold()
        drink = any(word in name for word in ("water", "beverage", "juice", "soda", "tea"))
        match = error < 0.16 and asset.shape == "bottle" and drink
        documents.append(
            {
                "candidate": record,
                "geometry": report,
                "relative_aspect_error": error,
                "decision": "candidate drink vessel" if match else "instance or geometry mismatch",
            }
        )
        if match:
            accepted.append((error, record))
    receipt = {
        "shortlist": documents,
        "reason": "local catalog inspected; no accepted source-instance material match",
    }
    if not accepted:
        return None, receipt
    _, match = min(accepted, key=lambda pair: pair[0])
    output = directory / "matched-visual.glb"
    prepare(Path(match["source"]), output, asset.dimensions_m, up_axis=match.get("up_axis"))
    receipt.update(reason="visual catalog candidate", sha256=digest(output))
    return output, receipt


def execute(
    case,
    scene,
    action: Action,
    profile: Toolbox,
    directory: Path,
    *,
    rollout: Path | None = None,
    workbench: Path | None = None,
):
    if action.operation == "flashworld":
        from demo2eval.refinement.background import prepare_flashworld
        from demo2eval.runtime.jobs import Runner

        parent = scene.render.neural_background if scene.render else None
        raster_profile = profile.raster_profile or (parent.render_recipe if parent else None)
        if not all((action.reference, action.environment, raster_profile, workbench)):
            raise ValueError(
                "FlashWorld needs a packet, model environment, raster profile and workbench"
            )
        return prepare_flashworld(
            scene,
            action.reference,
            action.environment,
            raster_profile,
            directory,
            Runner(workbench, budget_path=case.budget),
        )
    if action.operation == "robot-finish":
        from demo2eval.refinement.robot_finish import standalone_usd_env

        if action.reference is None:
            raise ValueError("robot finish requires a named body-local paint recipe")
        source = directory / "paint-input.yaml"
        write_contract(source, scene)
        _owned(
            [
                str(case.isaac_python),
                "-m",
                "demo2eval.refinement.robot_finish",
                str(case.robot_asset),
                str(action.reference),
                str(source),
                str(directory),
            ],
            directory / "usd-paint.log",
            90,
            env=standalone_usd_env(case.isaac_python, dict(os.environ)),
        )
        package = directory / "painted-robot" / "finish.json"
        return read_contract(directory / "scene.yaml", SceneSpec), {
            "physics_equivalence": str(package),
            "equivalence_sha256": digest(package),
        }
    if action.operation == "background-artifact":
        if not action.reference:
            raise ValueError("room artifact preparation needs a local background manifest")
        candidate = bind_background(scene, action.reference)
        report = {
            "artifact": str(action.reference),
            "artifact_sha256": digest(action.reference),
        }
        if action.registration:
            audit = json.loads(action.registration.read_text())
            field = candidate.render.neural_background
            if (
                not isinstance(audit, dict)
                or audit.get("raster_sha256") != digest(field.render_recipe)
                or audit.get("field_sha256") != field.sha256
                or audit.get("episode") != scene.case
                or audit.get("world_frame") != scene.world_frame
            ):
                raise ValueError("camera diagnostic receipt does not describe this background")
            report["metric_audit"] = str(action.registration)
        if action.mesh:
            target = next((a for a in scene.assets if a.name == action.target), None)
            if target is None or target.shape != "curtain" or target.dynamic:
                raise ValueError("background proxy mesh requires a designated static curtain")
            candidate = candidate.model_copy(
                update={
                    "assets": tuple(
                        a.model_copy(update={"visual_asset": action.mesh}) if a == target else a
                        for a in scene.assets
                    )
                }
            )
            report["visual_assets"] = {str(action.mesh): digest(action.mesh)}
        return candidate, report
    if action.operation == "scene-edits":
        from demo2eval.refinement.agent import Proposal
        from demo2eval.refinement.candidate import apply_edits
        from demo2eval.runtime.artifacts import referenced_files

        if not action.reference:
            raise ValueError("scene edit tool needs a source-bound proposal")
        document, _ = resolve_document(action.reference)
        if document.pop("episode", None) != scene.case:
            raise ValueError("prepared proposal belongs to a different source")
        proposal = Proposal.model_validate(document)
        allowed = set(referenced_files(scene)) | {p.resolve() for p in case.assets}
        candidate = apply_edits(scene, proposal, allowed)
        return candidate, {
            "source_sha256": digest(action.reference),
            "change": proposal.change,
            "evidence": proposal.evidence,
            "edited_paths": [entry.path for entry in proposal.edits],
        }
    asset = next(a for a in scene.assets if a.name == action.target)
    instance = next(i for i in scene.instances if i.asset == asset.name)
    evidence = Claim(
        kind="estimated",
        source=str(case.recording),
        note="Local visual candidate; collision shapes and task geometry retained.",
    )
    if action.operation == "support-fit":
        from demo2eval.refinement.station import fit_support

        if not action.reference or rollout is None:
            raise ValueError(
                "support fit needs declared source landmarks and an accepted native replay"
            )
        return fit_support(scene, asset, instance, action.reference, rollout / "replay.npz")
    if action.operation == "wrist-fit":
        from demo2eval.refinement.station import fit_wrist_edges

        if rollout is None:
            raise ValueError("wrist fitting needs a measured native replay")
        measured = read_contract(rollout / "scene.yaml", SceneSpec)
        camera = next(s for s in scene.sensors if s.name == action.camera)
        if camera not in measured.sensors:
            raise ValueError("wrist fit needs the matching measured parent calibration")
        return fit_wrist_edges(
            scene,
            asset,
            instance,
            camera,
            read_episode(case.recording, bindings=case.bindings),
            rollout / "replay.npz",
        )
    if action.operation == "room-gaussian":
        return _room_gaussian(scene, profile, action, asset, instance, directory)
    if action.operation == "observed-room":
        from demo2eval.refinement.room import build_room

        field, support, report = build_room(scene, case, action, asset, rollout, directory)
        scene = scene.model_copy(
            update={
                "assets": tuple(
                    current.model_copy(update={"visual_asset": support})
                    if current.name == asset.name
                    else current
                    for current in scene.assets
                )
            }
        )
        candidate, manifest = _bind_raster(
            scene, profile, field, (asset.class_label, "floor"), directory
        )
        return candidate, {**report, "artifact": str(manifest)}
    if action.operation == "room-completion":
        from demo2eval.refinement.room import complete_room

        field, classes, report = complete_room(scene, action, directory)
        candidate, manifest = _bind_raster(scene, profile, field, classes, directory)
        return candidate, {**report, "artifact": str(manifest)}
    if action.operation == "pet-optics":
        from demo2eval.refinement.foreground import pet_optics

        selected = action.members or (asset.name,)
        labels = None
        if action.reference:
            value, _ = resolve_document(action.reference)
            if value["episode"] != scene.case or set(value["labels"]) - set(selected):
                raise ValueError("PET print observations must identify this episode and assets")
            labels = {}
            declared = {p.resolve() for p in case.assets}
            for name, sample in value["labels"].items():
                image = Path(sample["image"]).resolve()
                lo, hi = sample["axial_fraction"]
                if image not in declared or not -0.47 <= lo < hi <= 0.24:
                    raise ValueError("PET print needs a declared crop and a bounded body band")
                labels[name] = (image, (lo, hi))
        return pet_optics(scene, selected, evidence, directory, labels)
    if action.operation in {"bucket-detail", "belt-detail", "timer-detail", "turntable-detail"}:
        from demo2eval.refinement.mechanisms import finish_mechanism

        return finish_mechanism(scene, asset, action, directory)
    if action.operation == "fitted-visual":
        from demo2eval.refinement.foreground import fitted_visual

        visual, report = fitted_visual(asset, action.mesh, action.anchor, directory)
        updates = {"visual_asset": visual}
    elif action.operation == "imagegen-surface":
        material, report = _generated_surface(case, action, asset, evidence, directory)
        updates = {"material": material}
    elif action.operation == "catalog-match":
        visual, report = _catalog(profile, asset, directory)
        if visual is None:
            return None, report
        updates = {"visual_asset": visual}
    elif action.operation in {"surface", "gaussian"}:
        projection = _projected_surface(
            scene, case, action, asset, instance, directory, rollout=rollout
        )
        if action.operation == "gaussian":
            return _gaussian(scene, profile, asset, directory, projection)
        axes, extent, _, _, _, report = projection
        material = MaterialSpec(
            texture=directory / "projected-rgb.png",
            uv_axes=axes,
            uv_extent_m=extent,
            roughness=0.76,
            provenance=evidence,
        )
        updates = {"material": material}
    elif action.operation == "blender-shell":
        if not profile.blender or not action.texture or asset.shape != "box":
            raise ValueError(
                "Blender shell requires installed Blender, a box and local roof texture"
            )
        mesh = directory / "visual.glb"
        argv = [
            str(profile.blender),
            "--background",
            "--factory-startup",
            "--python",
            str(Path(__file__).with_name("blender_shell.py")),
            "--",
            str(mesh),
            str(action.texture),
            *map(str, asset.dimensions_m),
        ]
        _owned(argv, directory / "blender.log", 45)
        from demo2eval.adapters.geometry.visual import load_visual

        report = {
            "blender_argv": argv,
            "geometry": load_visual(mesh).report(),
            "texture_sha256": digest(action.texture),
            "visual_sha256": digest(mesh),
        }
        updates = {"visual_asset": mesh}
    else:
        if asset.shape != "bottle":
            raise ValueError("PET material applies to a declared bottle")
        axial = asset.dimensions_m[2]
        label = MaterialSpec(roughness=0.43, provenance=evidence)
        body = MaterialSpec(
            transmission=0.88, ior=1.47, thin_walled=True, roughness=0.22, provenance=evidence
        )
        updates = {
            "color_rgb": (0.91, 0.94, 0.97),
            "material": body,
            "surface_bands": (
                MaterialBand(
                    name="label",
                    interval_m=(-0.30 * axial, 0.02 * axial),
                    color_rgb=asset.color_rgb,
                    material=label,
                ),
            ),
        }
        report = {
            "material": "thin PET appearance prior with original label color",
            "label_interval_m": [-0.30 * axial, 0.02 * axial],
        }
    candidate = scene.model_copy(
        update={
            "assets": tuple(
                a.model_copy(update=updates) if a.name == asset.name else a for a in scene.assets
            )
        }
    )
    return SceneSpec.model_validate(candidate.model_dump(mode="python")), report


def main():
    from demo2eval.refinement.config import load_case

    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("action")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rollout", type=Path)
    parser.add_argument("--workbench", type=Path)
    args = parser.parse_args()
    case = load_case(args.case)
    profile = case_toolbox(case)
    scene = read_contract(args.scene, SceneSpec)
    action = next(a for a in profile.actions if a.id == args.action)
    result, report = execute(
        case,
        scene,
        action,
        profile,
        args.output.resolve(),
        rollout=args.rollout or args.scene.parent,
        workbench=args.workbench,
    )
    if result is not None:
        write_contract(args.output / "scene.yaml", result)
        if args.rollout and action.operation in {"surface", "imagegen-surface", "scene-edits"}:
            try:
                preview = surface_preview(
                    case, scene, result, action.target, args.rollout, args.output
                )
                if preview:
                    report["surface_preview"] = preview
            except (ImportError, OSError, IndexError, KeyError, RuntimeError, ValueError) as error:
                report["surface_preview"] = {"status": "unavailable", "reason": str(error)}
    atomic_json(args.output / "output.json", report)


if __name__ == "__main__":
    main()
