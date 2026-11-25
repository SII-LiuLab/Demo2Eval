"""Causal controller response models; recording clocks remain unchanged."""

from __future__ import annotations

from collections import deque

import numpy as np


def gravity_drive_target(command, gravity_effort, stiffness):
    """Express PD + gravity as one bounded implicit drive, in SI units.

    Kp*(q_cmd + gravity/Kp - q) + Kd*(v_cmd - v) equals motor PD plus
    gravity feedforward, including when gravity and PD oppose each other. The
    engine clips this combined effort once. Always start from the owned raw
    command, never from a previously biased drive target.
    """
    return command + gravity_effort / stiffness


class TargetDelay:
    def __init__(self, delay_s: float, initial: np.ndarray):
        self.initial = np.array(initial, float, copy=True)
        if not np.isfinite(delay_s) or delay_s < 0 or not np.isfinite(self.initial).all():
            raise ValueError("target delay needs a nonnegative duration and finite initial values")
        self.delay_s = float(delay_s)
        self.reset()

    def reset(self):
        self.history: deque[tuple[float, np.ndarray]] = deque()
        self.last_time = None

    def push(self, time_s: float, desired: np.ndarray) -> np.ndarray:
        value = np.array(desired, float, copy=True)
        if not np.isfinite(time_s) or time_s < 0 or not np.isfinite(value).all():
            raise ValueError("controller inputs require finite values and a nonnegative time")
        if value.shape != self.initial.shape:
            raise ValueError("controller target channels changed")
        if self.last_time is not None and time_s < self.last_time:
            raise ValueError("controller time moved backwards; reset the delay history")
        if self.history and self.history[-1][0] == time_s:
            self.history.pop()
        self.history.append((float(time_s), value))
        self.last_time = float(time_s)
        cutoff = time_s - self.delay_s
        while len(self.history) > 1 and self.history[1][0] <= cutoff:
            self.history.popleft()
        return (self.history[0][1] if self.history[0][0] <= cutoff else self.initial).copy()
