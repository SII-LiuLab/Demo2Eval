from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from uuid import UUID

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from demo2eval.adapters.datasets import frame, read_episode
from demo2eval.domain.contracts import (
    MaterialSpec,
    SceneSpec,
    read_contract,
)
from demo2eval.runtime.provenance import digest


def generate_surface(case, action, asset, evidence, directory):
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


def project_surface(scene, case, action, asset, instance, directory, rollout=None):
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
    for index in selection:
        raw = frame(bundle, camera.name, int(index))
        rgb = cv2.remap(raw, x, y, cv2.INTER_LINEAR)
        r, g, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        if curtain:
            valid = (blue >= r - 2) & (r > 40) & (y < h * 0.52)
        elif native_masks:
            valid = visible & native_masks[int(index)]
            if valid.any():
                # Estimate the support palette inside the eroded semantic mask.
                center = np.median(rgb[valid], axis=0)
                valid &= np.abs(rgb - center).max(axis=-1) <= 28
        else:
            valid = (r > blue + 12) & (g > blue + 4)
            valid = cv2.erode((visible & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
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
    palette = np.median(rgb[mask], axis=0)
    if native_masks and palette.min() >= 160 and np.ptp(palette) < 20:
        # For neutral supports, fit only broad shading. Never bake occluder edges into albedo.
        grid = np.stack((np.ones_like(u), u, v, u * u, u * v, v * v), axis=-1)
        fit = np.linalg.lstsq(grid[mask], rgb[mask], rcond=None)[0]
        smooth = grid @ fit
        white = max(1.0, np.percentile(smooth[mask], 99))
        filled = np.uint8(np.clip(np.rint(smooth * (255 / white)), 0, 255))
        unseen = "quadratic fit to visible neutral support, normalized to its white point"
    elif native_masks:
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
        with Image.open(asset.material.texture) as prior:
            donor = prior.convert("RGB")
            if asset.material.uv_axes == (1, 0):
                donor = donor.transpose(Image.Transpose.ROTATE_90)
            size = (1024, max(256, round(1024 * min(b / a, 1))))
            detail = np.asarray(donor.resize(size, Image.Resampling.LANCZOS), np.float32)
        confidence = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3.2)
        source = cv2.GaussianBlur(rgb.astype(np.float32) * mask[..., None], (0, 0), 3.2)
        measured = source / (confidence[..., None] + 1e-6)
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
