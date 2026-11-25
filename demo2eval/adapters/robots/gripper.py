"""Native finger mappings; simulation consumes this interface without family branches."""

from typing import Protocol

import numpy as np

from demo2eval.domain.embodiment import Embodiment


class GripperAdapter(Protocol):
    def initialize(self, q, indices, names, limits, opening: float): ...

    def measured(self, names, positions: np.ndarray, limits: np.ndarray): ...

    def predicate(self, names, positions: np.ndarray) -> float: ...


class AffineGripper:
    def __init__(self, description: Embodiment):
        self.description = description

    def initialize(self, q, indices, names, limits, opening: float):
        targets, _ = self.description.targets(opening)
        q[:, indices] = q.new_tensor([targets[name] for name in names])

    def measured(self, names, positions: np.ndarray, limits: np.ndarray):
        return self.description.opening(names, positions)

    def predicate(self, names, positions: np.ndarray) -> float:
        return float(self.description.opening(names, positions))


def gripper_adapter(description: Embodiment) -> GripperAdapter:
    if description.family == "yam":
        from demo2eval.adapters.robots.yam import YamGripper, native_description

        calibrated = (
            AffineGripper(description)
            if description.fingers != native_description(description.usd).fingers
            else None
        )
        return YamGripper(calibrated)
    return AffineGripper(description)
