from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from demo2eval.adapters.backends.bundle import CaseInitialization, initialize_scene
from demo2eval.domain.contracts import (
    Claim,
    Contract,
    Pose,
    SceneSpec,
    Vec3,
    read_contract,
    write_contract,
)
from demo2eval.reconstruction.calibration import project, ray_plane, silhouette
from demo2eval.reconstruction.geometry import geometry
from demo2eval.runtime.config import resolve_document


class ImageSupport(Contract):
    """Case-owned appearance recipe; no task or robot names in the fitting algorithm."""

    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]
    region_xy: tuple[tuple[int, int], ...] = Field(min_length=3)
    area_px: tuple[int, int]
    count: int = Field(gt=0)
    templates: Path | None = None
    template_boxes_xywh: tuple[tuple[int, int, int, int], ...] = ()
    score_min: float = Field(default=0.68, ge=0, le=1)
    radius_px: int = Field(default=9, gt=0)
    visibility: Literal["complete", "partial"] = "complete"


class LayoutDirection(Contract):
    """An observed undirected edge/slot axis, in object-local metres and source pixels."""

    local_points_m: tuple[Vec3, Vec3]
    pixels_xy: tuple[tuple[float, float], tuple[float, float]]
    tolerance_deg: float = Field(default=5, gt=0, lt=90, allow_inf_nan=False)
    provenance: Claim

    @model_validator(mode="after")
    def observable_axis(self):
        if (
            self.local_points_m[0] == self.local_points_m[1]
            or self.pixels_xy[0] == self.pixels_xy[1]
            or not np.isfinite(self.pixels_xy).all()
        ):
            raise ValueError("direction needs two distinct finite local points and source pixels")
        return self


class LayoutReference(Contract):
    """Photograph corresponding to the base initialization, under the same fixed rig."""

    image: Path
    provenance: Claim
    directions: dict[str, LayoutDirection] = Field(default_factory=dict)


class LayoutViewCheck(Contract):
    camera: str
    masks: Path
    directions: dict[str, LayoutDirection] = Field(default_factory=dict)


class LayoutGroup(Contract):
    """Each anchor and its rigidly coupled members share one supported placement."""

    anchors: tuple[str, ...] = Field(min_length=1)
    coupled: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    detection: ImageSupport
    yaw_span_rad: float = Field(default=np.pi / 4, ge=0, le=np.pi)
    reference_detection: ImageSupport | None = None


class LayoutRecipe(Contract):
    version: str = "supported-layout-1"
    scene: Path
    base_initialization: Path
    images: Path
    camera: str
    support: str
    groups: tuple[LayoutGroup, ...] = Field(min_length=1)
    tolerance_px: float = Field(default=5, gt=0, allow_inf_nan=False)
    reference: LayoutReference | None = None
    directions: dict[str, dict[str, LayoutDirection]] = Field(default_factory=dict)
    additional_checks: dict[str, tuple[LayoutViewCheck, ...]] = Field(default_factory=dict)
    provenance: Claim | None = None

    @model_validator(mode="after")
    def associations(self):
        anchors = [name for group in self.groups for name in group.anchors]
        members = [
            name for group in self.groups for names in group.coupled.values() for name in names
        ]
        if len(anchors + members) != len(set(anchors + members)):
            raise ValueError("each instance belongs to exactly one layout group")
        if any(
            group.detection.count != len(group.anchors)
            or not set(group.coupled) <= set(group.anchors)
            for group in self.groups
        ):
            raise ValueError("group detections/couplings must match declared anchors")
        direction_groups = [*self.directions.values()]
        if self.reference:
            direction_groups.append(self.reference.directions)
        if any(not set(group) <= set(anchors) for group in direction_groups):
            raise ValueError("direction references must identify fitted anchors")
        if not self.reference and any(g.reference_detection for g in self.groups):
            raise ValueError("reference detection requires a corresponding base photograph")
        return self


class LayoutCheck(LayoutViewCheck):
    tolerance_px: float = Field(default=5, gt=0, allow_inf_nan=False)
    additional_views: tuple[LayoutViewCheck, ...] = ()

    @model_validator(mode="after")
    def distinct_views(self):
        cameras = [view.camera for view in self.views]
        if len(cameras) != len(set(cameras)):
            raise ValueError("each layout-check camera must occur once")
        return self

    @property
    def views(self) -> tuple[LayoutViewCheck, ...]:
        return (
            LayoutViewCheck(camera=self.camera, masks=self.masks, directions=self.directions),
            *self.additional_views,
        )


def direction_error_deg(direction: LayoutDirection, pose: Pose, camera) -> float:
    points = Rotation.from_quat(pose.quaternion_xyzw).apply(direction.local_points_m)
    pixels, valid = project(points + pose.position_m, camera.pose, camera.intrinsics)
    predicted = pixels[1] - pixels[0]
    observed = np.subtract(direction.pixels_xy[1], direction.pixels_xy[0])
    length = np.linalg.norm(predicted) * np.linalg.norm(observed)
    if not valid.all() or length < 1e-9:
        return 180.0  # Unobservable, never an accepted direction.
    return float(np.rad2deg(np.arccos(np.clip(abs(predicted @ observed) / length, 0, 1))))


def relative_layout_pose(prior: Pose, reference_fit: Pose, target_fit: Pose) -> Pose:
    delta = (
        Rotation.from_quat(target_fit.quaternion_xyzw)
        * Rotation.from_quat(reference_fit.quaternion_xyzw).inv()
    )
    shift = np.subtract(target_fit.position_m, reference_fit.position_m)
    if abs(shift[2]) > 1e-6 or not np.allclose(delta.apply([0, 0, 1]), [0, 0, 1], atol=1e-6):
        raise ValueError("relative supported placement requires unchanged rest height and XY/yaw")
    return Pose(
        position_m=tuple(np.asarray(prior.position_m) + shift),
        quaternion_xyzw=tuple((delta * Rotation.from_quat(prior.quaternion_xyzw)).as_quat()),
    )


def alignment_passed(metrics: dict, tolerance_px: float, direction=None) -> bool:
    return bool(
        max(metrics["contour_p95_px"], metrics["centroid_px"]) <= tolerance_px
        and (direction is None or metrics["direction_error_deg"] <= direction.tolerance_deg)
    )


def detect_support(image: np.ndarray, recipe: ImageSupport) -> list[np.ndarray]:
    """HSV components or appearance-template seeds, followed by local measured support."""
    mask = cv2.inRange(
        cv2.cvtColor(image, cv2.COLOR_BGR2HSV), np.array(recipe.hsv_low), np.array(recipe.hsv_high)
    )
    region = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(region, [np.array(recipe.region_xy, np.int32)], 1)
    mask *= region
    supports = []
    if recipe.templates:
        source = cv2.imread(str(recipe.templates))
        if source is None or not recipe.template_boxes_xywh:
            raise ValueError("template support needs a readable image and explicit boxes")
        score = np.zeros(mask.shape, np.float32)
        for x, y, w, h in recipe.template_boxes_xywh:
            template = source[y : y + h, x : x + w]
            if template.shape[:2] != (h, w) or np.std(template) < 1:
                raise ValueError("invalid or uninformative template")
            result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
            target = score[h // 2 : h // 2 + result.shape[0], w // 2 : w // 2 + result.shape[1]]
            np.maximum(target, result, out=target)
        density = cv2.boxFilter((mask > 0).astype(np.float32), -1, (9, 9))
        score *= region * (density > 0.22)
        for _ in range(recipe.count):
            _, confidence, _, (x, y) = cv2.minMaxLoc(score)
            if confidence < recipe.score_min:
                raise ValueError(f"ambiguous template support: confidence {confidence:.3f}")
            local = np.zeros_like(mask)
            radius = recipe.radius_px
            local[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = 1
            measured = mask * local
            contours, _ = cv2.findContours(measured, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise ValueError("template seed lacks measured foreground support")
            contour = min(contours, key=lambda c: abs(cv2.pointPolygonTest(c, (x, y), True)))
            containing = [c for c in contours if cv2.pointPolygonTest(c, (x, y), False) >= 0]
            if containing:
                contour = max(containing, key=cv2.contourArea)
            supports.append(cv2.convexHull(contour))
            cv2.circle(score, (x, y), radius * 2, 0, -1)
    else:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        supports = [
            cv2.convexHull(c)
            for c in contours
            if recipe.area_px[0] <= cv2.contourArea(c) <= recipe.area_px[1]
        ]
        if len(supports) != recipe.count:
            raise ValueError(f"expected {recipe.count} supports, found {len(supports)}")
    result = []
    for contour in supports:
        measured = np.zeros_like(mask)
        cv2.fillConvexPoly(measured, contour, 1)
        if not recipe.area_px[0] <= measured.sum() <= recipe.area_px[1]:
            raise ValueError("detected support area outside declared bounds")
        result.append(measured.astype(bool))
    return sorted(result, key=lambda m: float(np.nonzero(m)[1].mean()))


def contour_metrics(target: np.ndarray, predicted: np.ndarray) -> dict:
    if not target.any() or not predicted.any():
        raise ValueError("cannot score an empty observed or projected object")

    def boundary(mask):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        edge = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(edge, contours, -1, 1, 1)
        return edge.astype(bool)

    a, b = boundary(target), boundary(predicted)
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    distances = np.r_[da[b], db[a]]
    return {
        "contour_mean_px": float(distances.mean()),
        "contour_p95_px": float(np.quantile(distances, 0.95)),
        "centroid_px": float(
            np.linalg.norm(np.argwhere(target).mean(0) - np.argwhere(predicted).mean(0))
        ),
        "iou": float((target & predicted).sum() / (target | predicted).sum()),
    }


def project_supported_pose(vertices, target, camera, pose, direction=None):
    world = Rotation.from_quat(pose.quaternion_xyzw).apply(vertices) + pose.position_m
    predicted = silhouette([world], camera.pose, camera.intrinsics, camera.resolution)
    metrics = contour_metrics(target, predicted)
    if direction is not None:
        metrics["direction_error_deg"] = direction_error_deg(direction, pose, camera)
    return predicted, metrics


def fit_supported_pose(vertices, target, camera, support_z, prior, yaw_span, *, direction=None):
    """Bounded x/y/yaw search; support contact determines z, rest orientation roll/pitch."""
    if not target.any():
        raise ValueError("pose fitting needs nonempty image support")
    prior_rotation = Rotation.from_quat(prior.quaternion_xyzw)
    rotated = prior_rotation.apply(vertices)
    centre = np.nonzero(target)
    initial = ray_plane(
        np.array([centre[1].mean(), centre[0].mean()]),
        camera.pose,
        camera.intrinsics,
        support_z - rotated[:, 2].min(),
    )
    ys, xs = centre
    margin = 24
    x0, y0 = max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin)
    x1, y1 = (
        min(target.shape[1], int(xs.max()) + margin + 1),
        min(target.shape[0], int(ys.max()) + margin + 1),
    )
    crop = target[y0:y1, x0:x1]
    fx, fy, cx, cy = camera.intrinsics
    k = (fx, fy, cx - x0, cy - y0)
    size = (x1 - x0, y1 - y0)

    def placement(values):
        rotation = Rotation.from_euler("z", values[2] if yaw_span else 0) * prior_rotation
        points = rotation.apply(vertices)
        position = np.array([values[0], values[1], support_z - points[:, 2].min()])
        return rotation, position, points + position

    def objective(values):
        rotation, position, world = placement(values)
        predicted = silhouette([world], camera.pose, k, size)
        if not predicted.any():
            return 1e6
        metrics = contour_metrics(crop, predicted)
        error = metrics["contour_mean_px"] + 0.2 * metrics["centroid_px"] + (1 - metrics["iou"])
        if direction is not None:
            pose = Pose(position_m=tuple(position), quaternion_xyzw=tuple(rotation.as_quat()))
            error += direction_error_deg(direction, pose, camera) / direction.tolerance_deg
        return error

    bounds = [
        (initial[0] - 0.035, initial[0] + 0.035),
        (initial[1] - 0.035, initial[1] + 0.035),
    ]
    if yaw_span:
        bounds.append((-yaw_span, yaw_span))
    candidates = [
        minimize(
            objective,
            [*initial[:2], yaw] if yaw_span else initial[:2],
            method="Powell",
            bounds=bounds,
            options={"maxiter": 30, "xtol": 1e-5, "ftol": 1e-5},
        )
        for yaw in (np.linspace(-yaw_span, yaw_span, 7) if yaw_span else [0])
    ]
    best = min(candidates, key=lambda r: (r.fun, abs(r.x[2]) if yaw_span else 0))
    rotation, position, _ = placement(best.x)
    pose = Pose(position_m=tuple(position), quaternion_xyzw=tuple(rotation.as_quat()))
    prediction, metrics = project_supported_pose(vertices, target, camera, pose, direction)
    return pose, prediction, metrics


def register_layouts(recipe: LayoutRecipe, output: Path) -> dict:
    """Write one standard CaseInitialization per photograph and one compact result table."""
    import yaml

    started_registration = time.monotonic()
    output = output.resolve()
    if output.exists():
        raise ValueError("registration output must be new; preserve previous evidence")
    scene = read_contract(recipe.scene, SceneSpec)
    base = read_contract(recipe.base_initialization, CaseInitialization)
    scene = initialize_scene(scene, base)
    camera = next(s for s in scene.sensors if s.name == recipe.camera)
    if (
        camera.motion != "fixed"
        or camera.pose is None
        or not camera.intrinsics
        or any(camera.distortion)
    ):
        raise ValueError("layout photograph needs a calibrated undistorted fixed camera")
    instances = {i.name: i for i in scene.instances}
    assets = {a.name: a for a in scene.assets}
    support = instances[recipe.support]
    support_asset = assets[support.asset]
    if support_asset.shape != "box" or not np.allclose(
        Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1]), [0, 0, 1]
    ):
        raise ValueError("declare a horizontal box support")
    support_z = support.pose.position_m[2] + support_asset.dimensions_m[2] / 2
    meshes = {a: geometry(assets[instances[a].asset])[0] for g in recipe.groups for a in g.anchors}
    images = sorted(recipe.images.glob("*.png"))
    if not images:
        raise ValueError("no layout photographs")
    if not (set(recipe.directions) | set(recipe.additional_checks)) <= {
        image.stem for image in images
    }:
        raise ValueError("layout observations reference an unknown photograph")
    reference_fits = {}
    reference_metrics = {}
    reference_image = None
    if recipe.reference:
        reference_image = cv2.imread(str(recipe.reference.image))
        if reference_image is None or reference_image.shape[1::-1] != camera.resolution:
            raise ValueError("base photograph must match the fixed calibrated camera resolution")
    for group in recipe.groups:
        detection = group.reference_detection or group.detection
        if group.detection.visibility != "complete" or (
            recipe.reference and detection.visibility != "complete"
        ):
            raise ValueError(
                "partial support is not a complete silhouette; use a clear observation with "
                "stationarity evidence or the multiview assembly tool"
            )
        if reference_image is not None:
            for name, target in zip(
                group.anchors, detect_support(reference_image, detection), strict=True
            ):
                pose, _, metrics = fit_supported_pose(
                    meshes[name].vertices,
                    target,
                    camera,
                    support_z,
                    instances[name].pose,
                    group.yaw_span_rad,
                    direction=recipe.reference.directions.get(name),
                )
                reference_fits[name] = pose
                if not alignment_passed(
                    metrics, recipe.tolerance_px, recipe.reference.directions.get(name)
                ):
                    raise ValueError(f"base photograph fit failed projection tolerance for {name}")
                reference_metrics[name] = {
                    **metrics,
                    "parent_minus_image_fit_m": (
                        np.subtract(instances[name].pose.position_m, pose.position_m).tolist()
                    ),
                }
    output.mkdir(parents=True)
    rows = []
    for path in images:
        started = time.monotonic()
        image = cv2.imread(str(path))
        if image is None or image.shape[1::-1] != camera.resolution:
            raise ValueError("layout photograph and calibrated camera resolution differ")
        poses, metrics, masks = {}, {}, {}
        overlay = image.copy()
        for group in recipe.groups:
            targets = detect_support(image, group.detection)
            if len(group.anchors) != len(targets):
                raise ValueError("each associated anchor needs one observed support")
            for name, target in zip(group.anchors, targets, strict=True):
                old = instances[name].pose
                direction = recipe.directions.get(path.stem, {}).get(name)
                fitted, predicted, result = fit_supported_pose(
                    meshes[name].vertices,
                    target,
                    camera,
                    support_z,
                    old,
                    group.yaw_span_rad,
                    direction=direction,
                )
                if recipe.reference:
                    fitted = relative_layout_pose(old, reference_fits[name], fitted)
                    predicted, result = project_supported_pose(
                        meshes[name].vertices, target, camera, fitted, direction
                    )
                poses[name] = fitted
                result["accepted"] = alignment_passed(result, recipe.tolerance_px, direction)
                metrics[name] = result
                masks[f"{name}_reference"], masks[f"{name}_prediction"] = target, predicted
                delta = (
                    Rotation.from_quat(fitted.quaternion_xyzw)
                    * Rotation.from_quat(old.quaternion_xyzw).inv()
                )
                for member in group.coupled.get(name, ()):
                    original = instances[member].pose
                    poses[member] = Pose(
                        position_m=tuple(
                            np.array(fitted.position_m)
                            + delta.apply(np.array(original.position_m) - old.position_m)
                        ),
                        quaternion_xyzw=tuple(
                            (delta * Rotation.from_quat(original.quaternion_xyzw)).as_quat()
                        ),
                    )
                for mask, color in [(target, (0, 255, 0)), (predicted, (0, 0, 255))]:
                    contours, _ = cv2.findContours(
                        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(overlay, contours, -1, color, 1)
        initial = CaseInitialization(
            version="dojo-initialization-1",
            name=f"{scene.task.name}/{path.stem}/supported-layout-1",
            instances=poses,
            cameras=base.cameras,
            robots=base.robots,
            provenance=Claim(
                kind="estimated",
                source=str(path),
                note=(
                    "CPU outer-silhouette x/y/yaw fit; z from fixed support; roll/pitch, camera, "
                    "metric geometry and coupled transforms are priors. Identical anchors sorted "
                    "left-to-right in the photograph. Not independent six-DoF or native acceptance."
                    + (
                        " Changes transferred relative to the declared base photograph; parent "
                        "registration residual retained as a hypothesis, not corrected calibration."
                        if recipe.reference
                        else ""
                    )
                ),
            ),
        )
        initialize_scene(scene, initial)
        write_contract(output / f"{path.stem}.yaml", initial)
        np.savez_compressed(output / f"{path.stem}.npz", **masks)
        cv2.imwrite(str(output / f"{path.stem}.jpg"), overlay)
        native_check = LayoutCheck(
            camera=recipe.camera,
            tolerance_px=recipe.tolerance_px,
            masks=output / f"{path.stem}.npz",
            directions=recipe.directions.get(path.stem, {}),
            additional_views=recipe.additional_checks.get(path.stem, ()),
        )
        rows.append(
            {
                "layout": path.stem,
                "reference": str(path),
                "initialization": str(output / f"{path.stem}.yaml"),
                "accepted": all(m["accepted"] for m in metrics.values()),
                "objects": metrics,
                "native_check": native_check.model_dump(mode="json"),
                "wall_s": time.monotonic() - started,
            }
        )
    report = {
        "version": recipe.version,
        "scope": "CPU projection conditional on image support and declared priors",
        "tolerance_px": recipe.tolerance_px,
        "recipe": recipe.model_dump(mode="json"),
        "reference_fit": reference_metrics,
        "acceptance_scope": "conditional CPU projection only; native reset/replay still required",
        "wall_s": time.monotonic() - started_registration,
        "layouts": rows,
    }
    (output / "alignment.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    return report


def read_recipe(path: Path) -> LayoutRecipe:
    data, _ = resolve_document(path)
    return LayoutRecipe.model_validate(data)


def audit_native_projection(
    scene: SceneSpec, masks: Path, camera_name: str, report: dict, *, directions=None
) -> dict:
    """Compare saved masks against actual settled bodies and measured native camera poses."""
    native = report["initial_cameras"][camera_name]
    transform = native["camera_to_world_m_xyzw"]
    pose = Pose(position_m=tuple(transform[:3]), quaternion_xyzw=tuple(transform[3:]))
    intrinsic = np.array(native["intrinsic_matrix"])
    k = (intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2])
    camera = next(sensor for sensor in scene.sensors if sensor.name == camera_name).model_copy(
        update={"pose": pose, "intrinsics": k, "resolution": tuple(native["resolution"])}
    )
    assets = {a.name: a for a in scene.assets}
    instances = {i.name: i for i in scene.instances}
    metrics = {}
    with np.load(masks, allow_pickle=False) as references:
        for key in references.files:
            if not key.endswith("_reference"):
                continue
            name = key.removesuffix("_reference")
            if references[key].shape != (camera.resolution[1], camera.resolution[0]):
                raise ValueError("layout reference mask and native camera resolution differ")
            body = Pose.model_validate(report["initial_body_poses"][name])
            mesh = geometry(assets[instances[name].asset])[0]
            _, metrics[name] = project_supported_pose(
                mesh.vertices, references[key], camera, body, (directions or {}).get(name)
            )
        if not set(directions or {}) <= set(metrics):
            raise ValueError("native direction check lacks corresponding object mask support")
    return {
        "scope": "native settled poses/camera projected through exported visual geometry",
        "objects": metrics,
    }


def audit_layout_check(scene: SceneSpec, check: LayoutCheck, report: dict) -> dict:
    views = {}
    for view in check.views:
        result = audit_native_projection(
            scene, view.masks, view.camera, report, directions=view.directions
        )
        result["accepted"] = bool(result["objects"]) and all(
            alignment_passed(row, check.tolerance_px, view.directions.get(name))
            for name, row in result["objects"].items()
        )
        views[view.camera] = result
    result = dict(views[check.camera])
    if check.additional_views:
        result["views"] = views
    result["accepted"] = all(view["accepted"] for view in views.values())
    return result


def fit_masks(scene, observations, camera_name, prompt, members, *, yaw_deg=0):
    """Refit the reset on its existing support, never on a later grasp observation."""
    from demo2eval.reconstruction.initialization import associate_masks, initial_masks
    from demo2eval.runtime.provenance import digest

    camera = next(s for s in scene.sensors if s.name == camera_name)
    if camera.motion != "fixed" or not camera.pose or any(camera.distortion):
        raise ValueError("mask fitting requires a calibrated fixed, undistorted camera")
    masks = initial_masks(observations, scene.case, camera.name, prompt, camera.resolution, 0.65)
    objects = [i for i in scene.instances if i.name in members]
    if len(members) != len(objects):
        raise ValueError("mask fit requires distinct known instances")
    matched = associate_masks(objects, masks, camera)
    changed, reports = {}, {}
    for item in objects:
        asset = next(a for a in scene.assets if a.name == item.asset)
        vertices = geometry(asset)[0].vertices
        target = masks[matched[item.name]]
        _, before = project_supported_pose(vertices, target, camera, item.pose)
        up = Rotation.from_quat(item.pose.quaternion_xyzw).as_matrix()[2]
        floor = item.pose.position_m[2] + np.min(vertices @ up)
        pose, _, after = fit_supported_pose(
            vertices, target, camera, floor, item.pose, np.deg2rad(yaw_deg)
        )
        if after["contour_mean_px"] < before["contour_mean_px"] and after["iou"] >= before["iou"]:
            changed[item.name] = item.model_copy(update={"pose": pose})
        reports[item.name] = dict(before=before, after=after, used=item.name in changed)
    if not changed:
        raise ValueError("no visible support improved, check camera and scale")
    updated = tuple(changed.get(i.name, i) for i in scene.instances)
    return scene.model_copy(update={"instances": updated}), {
        "source_sha256": digest(observations),
        "scope": "frame-zero XY/yaw conditional on support",
        "fits": reports,
    }
