"""Native CPU readback avoids the local tiled Warp ABI crash without changing optics."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from demo2eval.domain.contracts import RenderSpec


def capture_rgb(environment, camera_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Fence the current state once and read only the requested recording cameras."""
    names = tuple(camera_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("recording capture needs distinct nonempty camera names")
    if environment.num_envs != 1:
        raise ValueError("recorded replay captures one shared environment")
    installed = tuple(sensor.name for sensor in environment.spec.sensors)
    if len(environment.camera_manager.camera_names[0]) != len(installed):
        raise ValueError("native camera inventory differs from the declared source sensors")
    if any(name not in installed for name in names):
        raise ValueError("recording camera is not installed in the native environment")
    indices = [installed.index(name) for name in names]
    with environment.policy_capture_guard():
        environment.obs_manager.render_for_capture()
        captures = environment.capture_manager.step(env_ids=[0], cam_ids=indices)
    if len(captures) != len(names):
        raise RuntimeError("native capture returned a different camera count")
    result = {}
    for name, capture in zip(names, captures, strict=True):
        frame = np.asarray(capture["rgb"][0]["data"])
        if frame.ndim != 3 or frame.shape[-1] not in (3, 4) or frame.dtype != np.uint8:
            raise RuntimeError("native recording requires uint8 RGB camera buffers")
        result[name] = frame[..., :3]
    return result


class _TonemapSettings(Protocol):
    def set_int(self, path: str, value: int) -> None: ...

    def get(self, path: str) -> object: ...


def apply_tonemap_operator(settings: _TonemapSettings, operator: Literal[2, 6] | None) -> None:
    """Apply only an explicit native profile; reject coercion or refused readback."""
    if operator is None:
        return
    if type(operator) is not int or operator not in (2, 6):
        raise ValueError("tonemap_operator must be None or an integer 2 or 6")
    path = "/rtx/post/tonemap/op"
    settings.set_int(path, operator)
    actual = settings.get(path)
    if type(actual) is not int or actual != operator:
        raise RuntimeError(f"tonemap requires {path}={operator}; read back {actual!r}")


def apply_path_limits(settings: _TonemapSettings, profile: RenderSpec) -> None:
    """Keep declared optical path depths after stage/reset settings are applied."""
    for name, path in (
        ("path_max_bounces", "/rtx/pathtracing/maxBounces"),
        ("path_transmission_bounces", "/rtx/pathtracing/maxSpecularAndTransmissionBounces"),
    ):
        value = getattr(profile, name)
        if value is not None:
            settings.set_int(path, value)
            actual = settings.get(path)
            if type(actual) is not int or actual != value:
                raise RuntimeError(f"optical profile requires {path}={value}; read back {actual!r}")


def render_settings():
    import carb

    settings = carb.settings.get_settings()
    return {
        name: settings.get(path)
        for name, path in {
            "renderer": "/rtx/rendermode",
            "tonemap_operator": "/rtx/post/tonemap/op",
            "direct_samples": "/rtx/directLighting/sampledLighting/samplesPerPixel",
            "path_samples": "/rtx/pathtracing/spp",
            "path_accumulation": "/rtx/pathtracing/totalSpp",
            "dome_strategy": "/rtx/domeLight/upperLowerStrategy",
            "path_denoiser": "/rtx/pathtracing/optixDenoiser/enabled",
            "path_max_bounces": "/rtx/pathtracing/maxBounces",
            "path_transmission_bounces": "/rtx/pathtracing/maxSpecularAndTransmissionBounces",
            "realtime_max_bounces": "/rtx/rtpt/maxBounces",
            "realtime_transmission_bounces": "/rtx/rtpt/maxSpecularAndTransmissionBounces",
            "legacy_refraction_bounces": "/rtx/translucency/maxRefractionBounces",
            "realtime_2_mode": "/persistent/rtx/modes/rt2/enabled",
            "registered_invert_tonemap": "/rtx/post/registeredCompositing/invertToneMap",
            "registered_color_inverse": "/rtx/post/registeredCompositing/invertColorCorrection",
            "refraction_enabled": "/rtx/material/enableRefraction",
            "matte_enabled": "/rtx/matteObject/enabled",
            "matte_secondary_rays": "/rtx/matteObject/visibility/secondaryRays",
        }.items()
    }


class DirectCapture:
    def __init__(self, num_envs, config, camera_manager, device):
        self.num_envs = num_envs
        self.camera_manager = camera_manager
        self.products = []
        self.annotators = []
        self.semantic = []
        self.depth = []
        self.scene = None
        self.sensor = None
        self.sensor_report = None
        self.sim = None
        self._transition_cache = {}

    def initialize(self, sim):
        self.sim = sim
        if os.environ.get("DEMO2EVAL_SCENE"):
            from demo2eval.simulation.registration import scene

            self.scene = scene()

    def _isolated(self):
        background = (
            self.scene.render.neural_background if self.scene and self.scene.render else None
        )
        return background is not None and background.backend != "native"

    def pose(self, cam_id: int, env_id: int = 0):
        """Read the delivered camera's metric CV pose, without rendering or stepping."""
        camera = self.camera_manager.cameras[env_id][cam_id]
        position, wxyz = camera.get_world_pose(camera_axes="ros")
        position, wxyz = [
            np.asarray(x.detach().cpu() if hasattr(x, "detach") else x) for x in (position, wxyz)
        ]
        if (
            position.shape != (3,)
            or wxyz.shape != (4,)
            or not np.isfinite(position).all()
            or not np.isfinite(wxyz).all()
            or not np.isclose(np.linalg.norm(wxyz), 1, atol=1e-5)
        ):
            raise RuntimeError("native camera returned an invalid metric pose")
        return np.r_[position, wxyz[[1, 2, 3, 0]]].astype(np.float64)

    def reset(self, *args, **kwargs):
        import omni.replicator.core as rep

        self._transition_cache.clear()
        if self.products:
            return
        for cam_id in range(self.camera_manager.num_cams):
            row = []
            labels = []
            depths = []
            for env_id in range(self.num_envs):
                camera = self.camera_manager.cameras[env_id][cam_id]
                product = rep.create.render_product(camera.prim_path, camera.get_resolution())
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach([product])
                self.products.append(product)
                row.append(annotator)
                label = rep.AnnotatorRegistry.get_annotator(
                    "semantic_segmentation",
                    init_params={"semanticTypes": ["class", "demo2eval_instance"]},
                )
                label.attach([product])
                labels.append(label)
                if self._isolated():
                    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                    depth.attach([product])
                    depths.append(depth)
            self.annotators.append(row)
            self.semantic.append(labels)
            self.depth.append(depths)
        before = self.sim.sim.current_time
        for _ in range(16):
            self.sim.render()
        if self.sim.sim.current_time != before:
            raise RuntimeError("material warm-up advanced physical time")

    def labels(
        self,
        cam_id: int,
        classes: tuple[str, ...],
        env_id: int = 0,
        *,
        semantic_type: str = "class",
    ):
        result = self.semantic[cam_id][env_id].get_data(device="cpu")
        data = np.asarray(result["data"])
        if data.ndim != 2:
            raise RuntimeError("native semantic image has an unexpected shape")
        image = np.zeros(data.shape, np.uint16)
        for identity, description in result["info"]["idToLabels"].items():
            label = description.get(semantic_type)
            if label in classes:
                image[data == int(identity)] = classes.index(label) + 1
        return image

    def step(self, env_ids=None, cam_ids=None):
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        cam_ids = list(range(self.camera_manager.num_cams)) if cam_ids is None else list(cam_ids)
        result = []
        for cam_id in cam_ids:
            frames = []
            for env_id in env_ids:
                # Read the simulator's delivered image; no custom GPU reshape or image warp.
                for _attempt in range(16):
                    frame = np.asarray(self.annotators[cam_id][env_id].get_data(device="cpu"))
                    if frame.ndim == 3 and frame.shape[-1] in {3, 4} and frame.size:
                        if frame.dtype != np.uint8:
                            raise RuntimeError(
                                "native RGB output contradicts its uint8 pixel contract"
                            )
                        break
                    before = self.sim.sim.current_time
                    self.sim.render()
                    if self.sim.sim.current_time != before:
                        raise RuntimeError("rendering advanced physical time")
                else:
                    raise RuntimeError(
                        f"camera has no valid native RGB buffer: shape={frame.shape}"
                    )
                delivered = frame.copy()
                info = {"backend": "replicator_cpu"}
                if self._isolated():
                    try:
                        delivered[..., :3], diagnostic = self._compose(
                            cam_id, env_id, frame[..., :3]
                        )
                    except BaseException:
                        if self.sensor is not None:
                            self.sensor.close()
                            self.sensor = None
                        raise
                    info = {"backend": "isolated-official", "composition": diagnostic}
                frames.append({"data": delivered, "info": info})
            result.append({"rgb": frames})
        return result

    def _compose(self, cam_id, env_id, rgb):
        from scipy.spatial.transform import Rotation

        from demo2eval.rendering.gaussian.sensor import (
            OfficialSensor,
            compose,
            require_opaque_scene,
            require_opaque_stage,
        )

        if self.num_envs != 1:
            raise ValueError(
                "isolated official cameras currently require one shared world/environment"
            )
        if self.sensor is None:
            from omni.usd import get_context

            background = self.scene.render.neural_background
            if background.backend == "isolated-official":
                require_opaque_scene(self.scene)
                require_opaque_stage(get_context().get_stage())
            if any(
                any(s.distortion) or s.model not in {"pinhole", "opencv"}
                for s in self.scene.sensors
            ):
                raise ValueError("isolated official cameras require undistorted pinhole optics")
            if background.backend == "isolated-gsplat":
                from demo2eval.rendering.gaussian.raster_sensor import RasterSensor

                self.sensor = RasterSensor(background.render_recipe)
            else:
                self.sensor = OfficialSensor(background.render_recipe)
            if (
                self.sensor.recipe.world_frame != self.scene.world_frame
                or self.sensor.recipe.field.resolve() != background.asset.resolve()
            ):
                self.sensor.close()
                self.sensor = None
                raise ValueError("isolated sensor recipe field/frame differs from scene")
            self.sensor_report = self.sensor.report
        camera = self.camera_manager.cameras[env_id][cam_id]
        width, height = map(int, camera.get_resolution())
        if rgb.shape[:2] != (height, width):
            raise RuntimeError("current SDK camera resolution differs from delivered RGB")
        # Isaac SDK returns principal point first, followed by focal lengths.
        cx, cy, fx, fy = camera.get_opencv_pinhole_properties()[:4]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        pose = self.pose(cam_id, env_id)
        to_world = np.eye(4)
        to_world[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        to_world[:3, 3] = pose[:3]
        background = self.scene.render.neural_background
        audit_root = os.environ.get("DEMO2EVAL_SENSOR_AUDIT_ROOT")
        scoped = (
            self.sensor.recipe.foreground_occlusion
            if background.backend == "isolated-gsplat"
            else None
        )
        use_depth = background.backend != "isolated-gsplat" or audit_root
        native_z = None
        if use_depth or scoped:
            native_z = np.asarray(self.depth[cam_id][env_id].get_data(device="cpu"))
            if native_z.shape == (height, width, 1):
                native_z = native_z[..., 0]
        semantics = self.semantic[cam_id][env_id].get_data(device="cpu")
        labels = np.asarray(semantics["data"])
        if labels.shape != (height, width):
            raise RuntimeError("current semantic pixels differ from SDK camera resolution")
        if use_depth:
            ids = [
                int(identity)
                for identity, description in semantics["info"]["idToLabels"].items()
                if any(
                    str(description.get(key, "")).strip().lower()
                    not in {"", "background", "unlabelled", "none"}
                    for key in ("class", "demo2eval_instance")
                )
            ]
            foreground = np.isin(labels, ids)
        gaussian = self.sensor.render(np.linalg.inv(to_world), k, (width, height))
        if background.backend == "isolated-gsplat":
            from demo2eval.rendering.gaussian.composite import background_transition
            from demo2eval.rendering.gaussian.field import blend_static_appearance
            from demo2eval.rendering.gaussian.raster_sensor import depth_occlusion_mask

            static_ids = [
                int(identity)
                for identity, description in semantics["info"]["idToLabels"].items()
                if description.get("class") in background.background_classes
            ]
            static = np.isin(labels, static_ids)
            admitted = static
            if scoped:
                receiver_ids = [
                    int(identity)
                    for identity, description in semantics["info"]["idToLabels"].items()
                    if description.get("class") in scoped.native_classes
                ]
                occluded = depth_occlusion_mask(
                    native_z, np.isin(labels, receiver_ids), gaussian, to_world, k, scoped
                )
                admitted = static | occluded
            previous = self._transition_cache.get((cam_id, env_id))
            if previous is not None and np.array_equal(previous[0], admitted):
                transition = previous[1]
            else:
                transition = background_transition(admitted, self.sensor.recipe.transition_px)
                self._transition_cache[cam_id, env_id] = (admitted, transition)
            if scoped:
                transition = np.where(occluded, 1.0, transition)
            supported = admitted & np.isfinite(gaussian["depth_z_m"]) & (gaussian["depth_z_m"] > 0)
            mixed = blend_static_appearance(
                rgb.astype(np.float32) / 255,
                gaussian["rgb"],
                gaussian["alpha"],
                supported,
                transition=transition,
            )
            image = np.uint8(np.rint(np.clip(mixed, 0, 1) * 255))
            if not np.array_equal(image[~admitted], rgb[~admitted]):
                raise RuntimeError("background raster modified protected native foreground")
            diagnostic = {
                "static_background_pixels": int(static.sum()),
                "gaussian_opaque_supported_pixels": int(
                    (supported & (gaussian["alpha"] > 0.9)).sum()
                ),
                "native_foreground_preserved_pixels": int((~admitted).sum()),
            }
            if scoped:
                diagnostic["native_foreground_occluded_pixels"] = int((occluded & ~static).sum())
        else:
            image, diagnostic = compose(rgb, native_z, foreground, gaussian)
        if audit_root:
            # Keep one current-state depth diagnostic per camera, outside policy observations.
            path = Path(audit_root)
            path.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path / f"camera_{cam_id}.npz",
                rgb=rgb,
                native_z_m=native_z,
                gaussian_z_m=gaussian["depth_z_m"],
                gaussian_alpha=gaussian["alpha"],
                gaussian_rgb=gaussian["rgb"],
                composite_rgb=image,
                foreground=foreground,
                world_to_camera=np.linalg.inv(to_world),
                intrinsics=k,
            )
        for key, count in diagnostic.items():
            self.sensor_report[key] = self.sensor_report.get(key, 0) + count
        return image, diagnostic

    def destroy(self):
        if self.sensor is not None:
            self.sensor.close()
            self.sensor = None
        for row in self.annotators:
            for annotator in row:
                annotator.detach()
        for row in self.semantic:
            for annotator in row:
                annotator.detach()
        for row in self.depth:
            for annotator in row:
                annotator.detach()
        for product in self.products:
            product.destroy()
        self.products = []
        self.annotators = []
        self.semantic = []
        self.depth = []


@contextmanager
def _projection_visibility(stage, active_root: str):
    """Temporarily expose only one fixture's geometry, leaving cameras/lights intact."""
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    layer = stage.GetSessionLayer()
    backup = Sdf.Layer.CreateAnonymous("projection-visibility-backup")
    edits, created = [], set()
    try:
        with Usd.EditContext(stage, layer):
            for prim in stage.Traverse():
                if prim.IsInstance():
                    # The instance root is editable; its geometry proxies are not.
                    prototype = tuple(Usd.PrimRange(prim.GetPrototype()))
                    if not UsdGeom.Imageable(prim) or any(
                        p.IsA(UsdGeom.Camera) or p.HasAPI(UsdLux.LightAPI) for p in prototype
                    ):
                        raise RuntimeError(
                            "projection isolation cannot hide an instance containing cameras "
                            f"or lights: {prim.GetPath()}"
                        )
                    renderable = any(p.IsA(UsdGeom.Boundable) for p in prototype)
                else:
                    renderable = prim.IsA(UsdGeom.Boundable)
                if not renderable or prim.HasAPI(UsdLux.LightAPI):
                    continue
                path = prim.GetPath().AppendProperty("visibility")
                if layer.GetPropertyAtPath(path):
                    Sdf.CreatePrimInLayer(backup, prim.GetPath())
                    Sdf.CopySpec(layer, path, backup, path)
                for prefix in prim.GetPath().GetPrefixes():
                    if not layer.GetPrimAtPath(prefix):
                        created.add(prefix)
                # Register before authoring, so a partial Set failure also unwinds.
                edits.append(path)
                if layer.GetPropertyAtPath(path):
                    # A default value must not leave stronger time samples in effect.
                    layer.GetPrimAtPath(prim.GetPath()).RemoveProperty(
                        layer.GetPropertyAtPath(path)
                    )
                value = (
                    UsdGeom.Tokens.inherited
                    if prim.GetPath().HasPrefix(Sdf.Path(active_root))
                    else UsdGeom.Tokens.invisible
                )
                if not UsdGeom.Imageable(prim).GetVisibilityAttr().Set(value):
                    raise RuntimeError(f"could not isolate projection geometry: {prim.GetPath()}")
        yield
    finally:
        with Sdf.ChangeBlock():
            for path in reversed(edits):
                authored = layer.GetPropertyAtPath(path)
                if authored:
                    layer.GetPrimAtPath(path.GetPrimPath()).RemoveProperty(authored)
                if backup.GetPropertyAtPath(path):
                    Sdf.CopySpec(backup, path, layer, path)
            # Remove only overs created here; pre-existing inert specs are preserved.
            for path in sorted(created, key=lambda p: p.pathElementCount, reverse=True):
                spec = layer.GetPrimAtPath(path)
                if spec and spec.IsInert():
                    if path.IsRootPrimPath():
                        del layer.rootPrims[spec.name]
                    else:
                        del layer.GetPrimAtPath(path.GetParentPath()).nameChildren[spec.name]


def projection_probe(environment, frames_path: Path | None = None) -> dict:
    """Check delivered RGB/semantic projection independently of task-scene visibility."""
    import cv2
    from isaacsim.core.utils.semantics import add_labels
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.transform import Rotation

    from demo2eval.reconstruction.calibration import fit_projection
    from demo2eval.simulation.audit import render_guard

    # A top-level fixture cannot inherit task-world invisibility.
    stage, root = environment.stage, "/Demo2EvalProjectionProbe"
    if stage.GetPrimAtPath(root):
        raise RuntimeError("projection probe path is already occupied")
    fixtures, views, frames = [], {}, {}
    palette = [(1, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    try:
        # Create every identity before rendering: dynamic ID tables can otherwise lag geometry.
        for cam_id, spec in enumerate(environment.spec.sensors):
            if any(spec.distortion) or spec.model not in {"pinhole", "opencv"}:
                views[spec.name] = {"passed": False, "status": "unsupported optical model"}
                continue
            camera = environment.camera_manager.cameras[0][cam_id]
            origin, wxyz = camera.get_world_pose(camera_axes="ros")
            origin = np.asarray(origin.cpu() if hasattr(origin, "cpu") else origin)
            rotation = Rotation.from_quat(np.roll(wxyz.cpu() if hasattr(wxyz, "cpu") else wxyz, -1))
            width, height = spec.resolution
            fx, fy, cx, cy = spec.intrinsics
            pixels = np.array(
                [(u * width, v * height) for v in (0.25, 0.5, 0.75) for u in (0.25, 0.5, 0.75)]
            )
            depth = np.tile([0.10, 0.13, 0.17], 3)
            rays = np.column_stack(((pixels - [cx, cy]) / [fx, fy], np.ones(9))) * depth[:, None]
            classes = tuple(f"demo2eval_projection_{cam_id}_{i}" for i in range(9))
            camera_root = f"{root}/camera_{cam_id}"
            color = palette[cam_id % len(palette)]
            material = UsdShade.Material.Define(stage, f"{camera_root}/Material")
            shader = UsdShade.Shader.Define(stage, f"{camera_root}/Material/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            for i, point in enumerate(rotation.apply(rays) + origin):
                sphere = UsdGeom.Sphere.Define(stage, f"{camera_root}/point_{i}")
                sphere.CreateRadiusAttr(float(depth[i] * 5 / max(fx, fy)))
                UsdGeom.Xformable(sphere).AddTranslateOp().Set(Gf.Vec3d(*map(float, point)))
                UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
                add_labels(sphere.GetPrim(), [classes[i]])
            fixtures.append((cam_id, spec, pixels, rays, classes, color))
        with render_guard(environment):
            for cam_id, spec, pixels, rays, classes, color in fixtures:
                with _projection_visibility(stage, f"{root}/camera_{cam_id}"):
                    for _ in range(32):
                        environment.sim.render()
                    observation = environment.observation()[0]
                    labels = environment.capture_manager.labels(cam_id, classes)
                    direct = environment.capture_manager.step(cam_ids=[cam_id])[0]["rgb"][0]["data"]
                rgb = observation["vision"][spec.name]["color"][..., :3]
                frames[spec.name] = rgb.copy()
                frames[f"direct_{spec.name}"] = direct[..., :3].copy()
                frames[f"labels_{spec.name}"] = labels.copy()
                channels = rgb.astype(np.int16)
                high, low = np.flatnonzero(color), np.flatnonzero(np.array(color) == 0)
                # Channel contrast survives antialiasing against bright, neutral backgrounds.
                mask = channels[..., high].min(2) - channels[..., low].max(2) > 45
                count, _, statistics, centers = cv2.connectedComponentsWithStats(
                    mask.astype(np.uint8)
                )
                candidates = np.array(
                    [centers[i] + 0.5 for i in range(1, count) if 3 <= statistics[i, 4] <= 300]
                ).reshape(-1, 2)
                rgb_ids, measured_rgb = [], []
                if len(candidates):
                    costs = np.linalg.norm(pixels[:, None] - candidates[None], axis=2)
                    ids, matches = linear_sum_assignment(costs)
                    for source, target in zip(ids, matches, strict=True):
                        if costs[source, target] <= 60:
                            rgb_ids.append(int(source))
                            measured_rgb.append(candidates[target])
                ids, measured = [], []
                for i in range(9):
                    y, x = np.nonzero(labels == i + 1)
                    if len(x) >= 4:
                        ids.append(i)
                        measured.append([float(x.mean() + 0.5), float(y.mean() + 0.5)])
                error = np.linalg.norm(np.array(measured) - pixels[ids], axis=1) if ids else None
                rgb_error = (
                    np.linalg.norm(np.array(measured_rgb) - pixels[rgb_ids], axis=1)
                    if rgb_ids
                    else None
                )
                semantic_pass = len(ids) == 9 and bool(error.max() <= 1)
                rgb_pass = len(rgb_ids) == 9 and bool(rgb_error.max() <= 1)
                views[spec.name] = {
                    "requested_intrinsics": list(spec.intrinsics),
                    "delivered_fit": fit_projection(rays[ids], measured) if len(ids) >= 6 else None,
                    "visible_markers": len(ids),
                    "expected_markers": 9,
                    "reprojection_max_px": float(error.max()) if error is not None else None,
                    "rgb_delivered_fit": fit_projection(rays[rgb_ids], measured_rgb)
                    if len(rgb_ids) >= 6
                    else None,
                    "rgb_visible_markers": len(rgb_ids),
                    "rgb_reprojection_max_px": float(rgb_error.max())
                    if rgb_error is not None
                    else None,
                    "rgb_passed": rgb_pass,
                    "passed": semantic_pass and rgb_pass,
                }
                if len(ids) != 9:
                    raw = environment.capture_manager.semantic[cam_id][0].get_data(device="cpu")
                    views[spec.name]["annotation_labels"] = raw["info"]["idToLabels"]
    finally:
        if stage.GetPrimAtPath(root):
            stage.RemovePrim(root)
    if frames_path:
        np.savez_compressed(frames_path, **frames)
    return {
        "accepted": bool(fixtures) and all(v["passed"] for v in views.values()),
        "version": "metric-fiducials-rgb-semantic-isolated-3",
        "tolerance_px": 1.0,
        "views": views,
        "scope": "isolated RGB/semantic projection implementation check at unchanged camera poses",
        "visibility_scope": "one nine-marker fixture; unrelated geometry hidden only during probe",
        "observation_quality": (
            "not assessed; task occlusion and real calibration need native.inspect/replay"
        ),
    }
