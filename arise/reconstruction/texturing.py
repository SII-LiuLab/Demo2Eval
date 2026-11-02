"""CPU photographic atlas primitives; source registration remains the caller's job."""

from __future__ import annotations

import numpy as np


def cylindrical_grid(vertices: np.ndarray, height_m: float, resolution: int = 1024):
    """Sample a Z-up lathe's envelope in the native cylindrical UV convention.

    PNG rows run downward: z=(.5-v)*height, theta=2*pi*u-pi. This circular
    envelope is inappropriate for faceted, nonaxial or articulated geometry.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("atlas profile needs finite metric XYZ vertices")
    if height_m <= 0 or resolution < 2 or not len(vertices):
        raise ValueError("atlas needs positive height and at least two samples per axis")
    levels = np.unique(vertices[:, 2])
    radii = [np.linalg.norm(vertices[vertices[:, 2] == z, :2], axis=1).max() for z in levels]
    theta = (np.arange(resolution) + 0.5) / resolution * 2 * np.pi - np.pi
    z = (0.5 - (np.arange(resolution) + 0.5) / resolution) * height_m
    th, zz = np.meshgrid(theta, z)
    radius = np.interp(z, levels, radii)[:, None]
    points = np.stack([radius * np.cos(th), radius * np.sin(th), zz], axis=-1)
    return theta, z, points


def sample_image(image: np.ndarray, support: np.ndarray, source_xy: np.ndarray):
    """Bilinear RGB with nearest visible support at explicit source pixel coordinates.

    Support identifies allowed donor pixels, not opacity or evidence of an absent
    surface. The caller must reject back faces, occluders and uncertain print matches.
    No extrapolation, exposure fitting or cross-view registration happens here.
    """
    import cv2

    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("texture donor must be an HxWx3 uint8 RGB image")
    if support.shape != image.shape[:2]:
        raise ValueError("texture support must match the original donor resolution")
    if source_xy.ndim != 3 or source_xy.shape[2] != 2 or not np.isfinite(source_xy).all():
        raise ValueError("texture coordinates must be finite atlas HxWx2 source pixels")
    x, y = source_xy[..., 0].astype(np.float32), source_xy[..., 1].astype(np.float32)
    rgb = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = (
        cv2.remap(
            (support > 0).astype(np.uint8),
            x,
            y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        > 0
    )
    h, w = support.shape
    valid &= (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return rgb, valid


def surface_patch(source, output, corners, resolution=256):
    """Rectify one explicitly observed face interior; no pose or albedo inference.

    Ordered source corners map to output TL, TR, BR, BL. A patch is a material
    initializer. Extending it to a full face or another face is a stock prior.
    """
    import time
    from pathlib import Path

    import cv2
    from PIL import Image

    started = time.monotonic()
    source, output = Path(source), Path(output)
    if output.exists() or source.resolve() == output.resolve():
        raise ValueError("write a new patch; keep the source and earlier candidate intact")
    image = np.asarray(Image.open(source).convert("RGB"))
    quad = np.asarray(corners, np.float32)
    h, w = image.shape[:2]
    if (
        quad.shape != (4, 2)
        or not np.isfinite(quad).all()
        or not cv2.isContourConvex(quad)
        or abs(cv2.contourArea(quad)) < 1
        or np.any(quad < 0)
        or np.any(quad >= [w, h])
        or not 2 <= resolution <= 2048
    ):
        raise ValueError("patch needs a convex sensor-interior quad and resolution 2..2048")
    target = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32) * (resolution - 1)
    transform = cv2.getPerspectiveTransform(target, quad)
    yy, xx = np.mgrid[:resolution, :resolution].astype(np.float32)
    xy = cv2.perspectiveTransform(np.stack((xx, yy), -1).reshape(1, -1, 2), transform)
    xy = xy.reshape(resolution, resolution, 2)
    patch, valid = sample_image(image, np.ones((h, w), np.uint8), xy)
    if not valid.all():
        raise ValueError("selected patch projects outside the donor sensor")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(patch).save(output)
    srgb = np.median(patch.reshape(-1, 3), axis=0) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return {
        "version": "surface-patch-1",
        "source": str(source),
        "source_resolution_wh": [w, h],
        "corners_xy": quad.tolist(),
        "output": str(output),
        "output_resolution_wh": [resolution, resolution],
        "source_from_output_homography": transform.tolist(),
        "median_srgb_8bit": np.rint(srgb * 255).astype(int).tolist(),
        "median_linear_rgb": linear.tolist(),
        "elapsed_s": time.monotonic() - started,
        "scope": "Observed RGB patch only; source illumination retained. No metric scale, "
        "source pose, unobserved surfaces, material reflectance or native quality acceptance.",
    }
