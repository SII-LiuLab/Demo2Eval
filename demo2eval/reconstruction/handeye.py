from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import Claim, Contract, Finite, Pose


class FeatureObservation(Contract):
    frame: int = Field(ge=0)
    point: str
    pixel_xy: tuple[Finite, Finite]
    sigma_px: Finite = Field(gt=0)
    split: Literal["fit", "validation"] = "fit"
    provenance: Claim


def matrix(pose: Pose) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
    result[:3, 3] = pose.position_m
    return result
