"""Local pose observability for fixed, known 3-D camera-frame points.

Only NumPy is required. This diagnostic does not estimate calibration accuracy.
"""

import numpy as np


def _real_array(value, name):
    """Validate before conversion so complex values cannot lose their imaginary part."""
    try:
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
            raise ValueError(f"{name} must contain real numbers")
        with np.errstate(over="ignore", invalid="ignore"):
            array = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _positive_scalar(value, name):
    array = _real_array(value, name)
    if array.ndim != 0 or array.item() <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return array.item()


def analyze(
    points_camera_m,
    intrinsics,
    pixel_sigma=1.0,
    translation_scale_m=0.1,
    rotation_scale_rad=0.1,
):
    """Analyze the whitened 2N-by-6 local pinhole pixel Jacobian.

    ``intrinsics`` is (fx, fy, cx, cy), with positive focal lengths in pixels.
    Points are fixed, known correspondences expressed in the current camera frame
    in metres, with positive Z. Intrinsics and point geometry are held fixed.

    Columns use dimensionless perturbations in the order (tx, ty, tz, rx, ry, rz).
    A unit translation/rotation perturbation means ``translation_scale_m`` metres
    / ``rotation_scale_rad`` radians. Camera motion is expressed in the current
    camera frame: to first order, dp = -dt + [p]_cross dw. Rows alternate (u, v)
    per point and are divided by the common pixel standard deviation.

    ``weak_directions`` contains unit right singular vectors for the numerical
    nullspace, in the same scaled coordinates. Full rank gives an empty list;
    near-degeneracy remains visible in the singular values and condition number.
    Vector signs and bases within repeated singular subspaces are arbitrary.

    Raises ValueError for invalid inputs or a Jacobian/SVD outside finite float64
    range. All returned values are native JSON-compatible types, with no NaN/Inf.
    """
    points = _real_array(points_camera_m, "points_camera_m")
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3:
        raise ValueError("points_camera_m must have shape (N, 3), with N >= 3")
    if np.any(points[:, 2] <= 0):
        raise ValueError("points_camera_m must have strictly positive Z")

    camera = _real_array(intrinsics, "intrinsics")
    if camera.shape != (4,) or np.any(camera[:2] <= 0):
        raise ValueError("intrinsics must be (fx, fy, cx, cy), with fx and fy positive")
    sigma = _positive_scalar(pixel_sigma, "pixel_sigma")
    translation = _positive_scalar(translation_scale_m, "translation_scale_m")
    rotation = _positive_scalar(rotation_scale_rad, "rotation_scale_rad")

    fx, fy, _, _ = camera
    # Analytic projection derivative composed with the inverse camera twist.
    # Ratios avoid explicitly squaring metric depths.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        x = points[:, 0] / points[:, 2]
        y = points[:, 1] / points[:, 2]
        fx_z = fx / points[:, 2]
        fy_z = fy / points[:, 2]
        jacobian = np.zeros((len(points), 2, 6), dtype=np.float64)
        jacobian[:, 0, 0] = -fx_z
        jacobian[:, 0, 2] = fx_z * x
        jacobian[:, 1, 1] = -fy_z
        jacobian[:, 1, 2] = fy_z * y
        jacobian[:, 0, 3] = fx * x * y
        jacobian[:, 0, 4] = -fx * (1 + x * x)
        jacobian[:, 0, 5] = fx * y
        jacobian[:, 1, 3] = fy * (1 + y * y)
        jacobian[:, 1, 4] = -fy * x * y
        jacobian[:, 1, 5] = -fy * x
        jacobian[:, :, :3] *= translation
        jacobian[:, :, 3:] *= rotation
        jacobian /= sigma
    jacobian = jacobian.reshape(-1, 6)
    if not np.all(np.isfinite(jacobian)):
        raise ValueError("scaled pixel Jacobian is outside finite float64 range")

    try:
        _, singular_values, right_vectors = np.linalg.svd(jacobian, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("scaled pixel Jacobian SVD did not converge") from exc
    if not np.all(np.isfinite(singular_values)) or not np.all(np.isfinite(right_vectors)):
        raise ValueError("scaled pixel Jacobian SVD is outside finite float64 range")
    # Compare normalized singular values to avoid overflow in s_max * tolerance.
    relative_tolerance = float(max(jacobian.shape) * np.finfo(np.float64).eps)
    relative_values = (
        singular_values / singular_values[0] if singular_values[0] > 0 else np.zeros(6)
    )
    rank = int(np.count_nonzero(relative_values > relative_tolerance))
    return {
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "weak_directions": right_vectors[rank:].tolist(),
        "condition_number": float(1 / relative_values[-1]) if rank == 6 else None,
        "scope": {
            "analysis": "local camera-pose identifiability for fixed known points and intrinsics",
            "camera_model": "pinhole, no distortion",
            "parameter_order": ["tx", "ty", "tz", "rx", "ry", "rz"],
            "perturbation_frame": "current camera frame; dp = -dt + [p]_cross dw",
            "translation_scale_m": translation,
            "rotation_scale_rad": rotation,
            "pixel_sigma": sigma,
            "rank_relative_tolerance": relative_tolerance,
            "weak_directions": "numerical nullspace in dimensionless scaled coordinates",
            "scale_provenance": "declared priors, never measured calibration",
            "limits": (
                "Local full rank does not establish calibration accuracy, global uniqueness, "
                "physical acceptance, or real/sim acceptance. Assumes fixed exact points and "
                "intrinsics and independent equal pixel uncertainty; excludes their uncertainty, "
                "correspondence errors, distortion, and unmodelled effects."
            ),
        },
    }
