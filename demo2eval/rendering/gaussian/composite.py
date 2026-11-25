"""Diagnostic shared Gaussian appearance at exact native foreground capture poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from demo2eval.domain.contracts import Contract, Finite, SceneSpec, read_contract
from demo2eval.reconstruction.handeye import matrix
from demo2eval.rendering.gaussian.field import (
    GaussianCloud,
    GaussianRenderer,
    blend_static_appearance,
    configure_toolkit,
)
from demo2eval.rendering.rig import NativeTraceRig
from demo2eval.runtime.provenance import digest


class GaussianComposite(Contract):
    version: Literal["native-static-gaussian-1"] = "native-static-gaussian-1"
    scene: Path
    native: Path
    cloud: Path
    models: Path
    toolkit: Path
    output: Path
    static_classes: tuple[str, ...] = ("curtain", "floor", "door")
    include_unlabelled_background: bool = False
    allow_fk: bool = False
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    table_depth_tolerance_m: Finite = Field(default=0.025, gt=0, le=0.1)
    background_feather_px: int = Field(default=4, ge=0, le=16, strict=True)
    surface_backing: Path | None = None
    surface_depth_tolerance_m: Finite = Field(default=0.05, gt=0, le=0.1)

    @model_validator(mode="after")
    def explicit_static_classes(self):
        if (
            (not self.static_classes and not self.include_unlabelled_background)
            or len(set(self.static_classes)) != len(self.static_classes)
            or any(not x.strip() for x in self.static_classes)
        ):
            raise ValueError("declare unique, nonempty static appearance classes")
        return self


def validate_capture(rgb, labels, indices, expected_indices, capture_times, resolution):
    width, height = resolution
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(np.diff(indices) <= 0)
        or rgb.dtype != np.uint8
        or rgb.shape != (len(indices), height, width, 3)
        or labels.shape != rgb.shape[:3]
        or not np.issubdtype(labels.dtype, np.integer)
        or len(capture_times) != len(indices)
        or not np.array_equal(indices, expected_indices)
    ):
        raise ValueError("native RGB, semantic labels and capture identities disagree")


def background_transition(static: np.ndarray, width_px: int) -> np.ndarray:
    """Feather only the background side; never blur or expand foreground silhouettes."""
    import cv2

    if static.ndim != 2 or static.dtype != np.bool_:
        raise ValueError("background transition needs a 2D boolean native static mask")
    if isinstance(width_px, bool) or not isinstance(width_px, int) or not 0 <= width_px <= 16:
        raise ValueError("background feather width must be an integer from 0 to 16 pixels")
    if width_px == 0 or static.all():
        return static.astype(np.float32)
    # Pixel-centre distances put the geometric boundary half a pixel from its first centre.
    distance = cv2.distanceTransform(
        static.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    # Pixel-centre squared distances are integers. Recover float64 distances
    # from OpenCV's float32 output before feathering to preserve the old weights.
    distance = np.sqrt(np.rint(distance.astype(np.float64) ** 2))
    weight = np.clip((distance - 0.5) / width_px, 0, 1)
    return (weight**2 * (3 - 2 * weight)).astype(np.float32)


def plane_depth(camera_to_world, intrinsics, resolution, normal, point):
    """Camera-Z intersection depth; rays use the same OpenCV convention as gsplat."""
    width, height = resolution
    yy, xx = np.mgrid[:height, :width]
    rays = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(intrinsics).T
    denominator = rays @ (normal @ camera_to_world[:3, :3])
    numerator = normal @ (point - camera_to_world[:3, 3])
    depth = np.full((height, width), np.nan)
    np.divide(numerator, denominator, out=depth, where=abs(denominator) > 1e-9)
    depth[depth <= 0] = np.nan
    return depth


def render(config: GaussianComposite):
    scene = read_contract(config.scene, SceneSpec)
    dynamic = {x.class_label for x in scene.assets if x.dynamic} | {"robot", "gripper"}
    known_static = {x.class_label for x in scene.assets if not x.dynamic}
    if set(config.static_classes) & dynamic or not set(config.static_classes) <= known_static:
        raise ValueError("Gaussian composition requires independently static scene assets")
    models = {}
    if config.allow_fk and scene.robots:
        if any(r.model != "yam" for r in scene.robots):
            raise ValueError("legacy Gaussian FK requires YAM robots; use native SDK readbacks")
        from demo2eval.adapters.robots.yam import RobotModel

        model = RobotModel.i2rt(config.models)
        models = {r.name: model for r in scene.robots}
    rig = NativeTraceRig(
        scene,
        config.native / "replay.npz",
        models,
        allow_fk=config.allow_fk,
    )
    with np.load(config.native / "frames.npz", allow_pickle=False) as data:
        native = {k: data[k] for k in data.files}
    with np.load(config.native / "semantic.npz", allow_pickle=False) as data:
        semantic = {k: data[k] for k in data.files}
    with np.load(config.native / "replay.npz", allow_pickle=False) as data:
        indices = {s.name: data[f"capture_{s.name}_indices"] for s in scene.sensors}
    classes = list(map(str, semantic["classes"]))
    if not set(config.static_classes) <= set(classes):
        raise ValueError("native semantics lack a declared static appearance class")
    codes = [classes.index(x) + 1 for x in config.static_classes]
    if config.include_unlabelled_background:
        # Capture encodes every named native actor as a positive class. Zero is
        # the unlabelled room, matching the isolated native raster camera's mask.
        codes.append(0)
    tables = [x for x in scene.assets if x.class_label == "table"]
    table_instances = [x for x in scene.instances if x.asset in {a.name for a in tables}]
    table_plane = None
    if "table" in config.static_classes:
        if len(tables) != 1 or len(table_instances) != 1 or tables[0].shape != "box":
            raise ValueError("table appearance needs one explicitly validated box support plane")
        transform = matrix(table_instances[0].pose)
        normal = transform[:3, 2]
        point = transform[:3, 3] + normal * tables[0].dimensions_m[2] / 2
        table_plane = normal, point
    for sensor in scene.sensors:
        validate_capture(
            native[f"rgb_{sensor.name}"],
            semantic[f"labels_{sensor.name}"],
            native[f"indices_{sensor.name}"],
            indices[sensor.name],
            rig.captures[sensor.name],
            sensor.resolution,
        )
    configure_toolkit(config.toolkit)
    renderer = GaussianRenderer(
        GaussianCloud.load(config.cloud, expected_frame=scene.world_frame),
        rasterize_mode=config.rasterize_mode,
    )
    backing = None
    if config.surface_backing:
        from demo2eval.rendering.gaussian.surface import SurfaceRadiance

        backing = SurfaceRadiance(
            scene, read_contract(config.surface_backing, SceneSpec), config.static_classes
        )
    config.output.mkdir(parents=True, exist_ok=True)
    arrays, statistics, first = {}, [], []
    for sensor in scene.sensors:
        name = sensor.name
        fx, fy, cx, cy = sensor.intrinsics
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        rendered, changed, coverage, rejected = [], [], [], []
        for row, rgb in enumerate(native[f"rgb_{name}"]):
            camera = matrix(rig.camera(name, row))
            e = np.linalg.inv(camera)
            gs, alpha, depth = renderer.render(
                e, k, sensor.resolution, world_frame=scene.world_frame
            )
            static = np.isin(semantic[f"labels_{name}"][row], codes)
            transition = background_transition(static, config.background_feather_px)
            supported = static & np.isfinite(depth) & (depth > 0)
            if table_plane is not None:
                expected = plane_depth(camera, k, sensor.resolution, *table_plane)
                table = semantic[f"labels_{name}"][row] == classes.index("table") + 1
                consistent = np.isfinite(expected) & (
                    abs(depth - expected) <= config.table_depth_tolerance_m
                )
                # A semantic pixel alone cannot distinguish tabletop radiance from a
                # learned robot fragment floating in front of the physical surface.
                rejected.append(float((table & ~consistent).sum() / max(table.sum(), 1)))
                supported &= ~table | consistent
            if backing is None:
                mixed = blend_static_appearance(
                    rgb.astype("float32") / 255, gs, alpha, supported, transition=transition
                )
            else:
                from demo2eval.rendering.gaussian.surface import surface_composite

                surface_rgb, surface_depth = backing.render(
                    rig.camera(name, row), sensor.intrinsics, sensor.resolution
                )
                mixed, _ = surface_composite(
                    rgb.astype("float32") / 255,
                    static,
                    gs,
                    alpha,
                    depth,
                    surface_rgb,
                    surface_depth,
                    transition,
                    tolerance_m=config.surface_depth_tolerance_m,
                )
            image = np.uint8(np.rint(mixed.clip(0, 1) * 255))
            if not np.array_equal(image[~static], rgb[~static]):
                raise RuntimeError("a native foreground pixel changed during static composition")
            rendered.append(image)
            changed.append(float((image != rgb).any(2).mean()))
            coverage.append(float(((alpha > 0.98) & supported).sum() / max(static.sum(), 1)))
        arrays[f"rgb_{name}"] = np.asarray(rendered)
        arrays[f"indices_{name}"] = native[f"indices_{name}"]
        statistics.append(
            {
                "camera": name,
                "captures": len(rendered),
                "changed_image_fraction_mean": float(np.mean(changed)),
                "static_alpha98_coverage_mean": float(np.mean(coverage)),
                "native_camera_pose_source": rig.source[name],
                "table_depth_rejected_fraction_mean": float(np.mean(rejected))
                if rejected
                else None,
            }
        )
        first.append((native[f"rgb_{name}"][0], rendered[0]))
        print(name, len(rendered), "done", flush=True)
    np.savez_compressed(config.output / "frames.npz", **arrays)
    width, height = scene.sensors[0].resolution
    if all(s.resolution == (width, height) for s in scene.sensors):
        sheet = Image.new("RGB", (2 * width, len(first) * height))
        for row, (old, new) in enumerate(first):
            sheet.paste(Image.fromarray(old), (0, row * height))
            sheet.paste(Image.fromarray(new), (width, row * height))
        sheet.save(config.output / "initial-comparison.jpg", quality=95)
    report = {
        "config": config.model_dump(mode="json"),
        "scope": (
            "Diagnostic shared metric Gaussian primary-ray appearance at actual native poses. "
            "No source masks in composition. Native non-static pixels are byte-identical. "
            "A smooth transition occupies only the native background side of silhouettes. "
            "Static captured shadows are radiance, not newly simulated illumination. "
            "Table appearance must agree with its physical support-plane depth. "
            "No new secondary rays, glass refraction or policy-observation certification."
        ),
        "cloud_sha256": digest(config.cloud),
        "native_reference": str(config.native),
        "world_frame": scene.world_frame,
        "views": statistics,
        "foreground_pixels_preserved": True,
        "surface_backing_sha256": digest(config.surface_backing) if backing else None,
        "surface_backing_scope": (
            "Same-geometry captured-radiance atlas with explicit estimated hole completion. "
            "It replaces inconsistent native background fallback, not foreground pixels. "
            "Gaussian alpha blends continuously; no 0.9 alpha acceptance cutoff."
        )
        if backing
        else None,
        "physics_changed": False,
        "accepted": False,
    }
    (config.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    render(read_contract(args.spec, GaussianComposite))


if __name__ == "__main__":
    main()
