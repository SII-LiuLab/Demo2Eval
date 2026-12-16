import numpy as np


def background_transition(static: np.ndarray, width_px: int) -> np.ndarray:
    import cv2

    if static.ndim != 2 or static.dtype != np.bool_:
        raise ValueError("background transition needs a 2D boolean native static mask")
    if isinstance(width_px, bool) or not isinstance(width_px, int) or not 0 <= width_px <= 16:
        raise ValueError("background feather width must be an integer from 0 to 16 pixels")
    if width_px == 0 or static.all():
        return static.astype(np.float32)
    distance = cv2.distanceTransform(static.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance = np.sqrt(np.rint(distance.astype(np.float64) ** 2))
    weight = np.clip((distance - 0.5) / width_px, 0, 1)
    return (weight**2 * (3 - 2 * weight)).astype(np.float32)
