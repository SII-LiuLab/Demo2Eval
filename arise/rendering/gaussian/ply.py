"""Exact standard trained Gaussian PLY initialization; no activation round-trip."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, kw_only=True)
class TrainedPLY:
    path: Path
    world_frame: str
    provenance: str
    source_sha256: dict[str, str]


def inspect_ply(payload: bytes) -> dict:
    """Validate the pinned importer's standard little-endian float32 SH layout.

    Opacity and scales are finite *logits/log scales*, not activated attributes.
    Sigmoid saturation is legal here; bytes must never be rewritten or clipped.
    """
    marker = b"end_header\n"
    end = payload.find(marker, 0, 65536)
    if end < 0:
        raise ValueError("trained PLY requires a bounded standard binary float32 header")
    lines = payload[:end].decode("ascii").splitlines()
    if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
        raise ValueError("trained PLY supports only binary_little_endian 1.0 float32")
    count, names = None, []
    for line in lines[2:]:
        fields = line.split()
        if not fields or fields[0] in {"comment", "obj_info"}:
            continue
        if fields[:2] == ["element", "vertex"] and len(fields) == 3 and count is None:
            count = int(fields[2])
        elif fields[:2] == ["property", "float"] and len(fields) == 3 and count is not None:
            names.append(fields[2])
        else:
            raise ValueError("unsupported trained PLY element or non-float32 property")
    base = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    tail = ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    residuals = len(names) - len(base) - len(tail)
    degrees = {0: 0, 9: 1, 24: 2, 45: 3}
    if residuals not in degrees or names != base + [f"f_rest_{i}" for i in range(residuals)] + tail:
        raise ValueError("trained PLY needs the standard ordered Gaussian SH degree 0..3 layout")
    offset = end + len(marker)
    if count is None or count <= 0 or len(payload) - offset != count * len(names) * 4:
        raise ValueError("trained PLY vertex count or payload length differs")
    rows = np.frombuffer(payload, dtype="<f4", offset=offset).reshape(count, len(names))
    if not np.isfinite(rows).all():
        raise ValueError("trained PLY attributes must be finite float32")
    with np.errstate(over="ignore", under="ignore"):
        scales = np.exp(rows[:, -7:-4])
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("trained PLY log scales must activate to positive finite float32")
    # Standard trained PLY stores raw quaternion parameters; upstream normalizes them.
    if np.any(np.linalg.norm(rows[:, -4:].astype(np.float64), axis=1) == 0):
        raise ValueError("trained PLY rotations must be nonzero WXYZ")
    return {"sh_degree": degrees[residuals], "gaussians": count}
