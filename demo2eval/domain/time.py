from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def relative_seconds(stamps: np.ndarray, unit: str, origin: int | float) -> np.ndarray:
    """Subtract the epoch before conversion so Unix-ns precision survives."""
    scales = {"unix_ns": 1e-9, "monotonic_ns": 1e-9, "unix_ms": 1e-3, "relative_s": 1}
    if unit not in scales:
        raise ValueError(f"unsupported clock unit: {unit}")
    return (stamps - origin).astype(np.float64) * scales[unit]


def clock_seconds(stamps: np.ndarray, unit: str, origin_ns: int) -> np.ndarray:
    """Preserve fractional camera milliseconds when relating them to a nanosecond epoch."""
    if unit == "unix_ms":
        whole_ms, remainder_ns = divmod(int(origin_ns), 1_000_000)
        return relative_seconds(stamps, unit, whole_ms) - remainder_ns * 1e-9
    if unit == "unix_ns":
        return relative_seconds(stamps, unit, int(origin_ns))
    raise ValueError("clock relation needs an explicit origin for non-Unix streams")


def unix_ns(value: int | float, unit: str) -> int:
    if unit == "unix_ns":
        if not isinstance(value, (int, np.integer)):
            raise ValueError("Unix nanoseconds must retain their integer representation")
        return int(value)
    if unit == "unix_ms":
        whole = int(value)
        return whole * 1_000_000 + round((value - whole) * 1_000_000)
    raise ValueError("a non-Unix clock needs an explicit epoch mapping")


@dataclass(frozen=True)
class CommandTimeline:
    times_s: np.ndarray
    positions: np.ndarray
    channels: tuple[str, ...]
    source: str
    origin_ns: int
    units: tuple[str, ...] = ()
    clock_kind: str = "unix_ns"

    def sample(self, time_s: float, initial: np.ndarray | None = None) -> np.ndarray:
        """Causal zero-order hold, never interpolation toward a future command."""
        indices = np.array(
            [
                np.searchsorted(self.times_s[:, j], time_s, side="right") - 1
                for j in range(self.positions.shape[1])
            ]
        )
        if np.any(indices < 0) and initial is None:
            raise ValueError("no command has been observed at this time")
        if initial is not None and initial.shape != (self.positions.shape[1],):
            raise ValueError("initialization hold must match the named command channels")
        return np.array(
            [self.positions[i, j] if i >= 0 else initial[j] for j, i in enumerate(indices)]
        )


class MeasuredTrajectory:
    """Offline measured-state interpolation, never a causal wire-command source."""

    def __init__(self, timeline: CommandTimeline):
        from scipy.interpolate import PchipInterpolator

        if timeline.source != "state" or not np.all(timeline.times_s == timeline.times_s[:, :1]):
            raise ValueError(
                "trajectory interpolation requires measured, common-clock state channels"
            )
        self.times_s = timeline.times_s
        self.positions = timeline.positions
        self.channels = timeline.channels
        self.origin_ns = timeline.origin_ns
        self.units = timeline.units
        self.clock_kind = timeline.clock_kind
        self.source = "offline_measured_state_trajectory"
        self.curve = PchipInterpolator(
            self.times_s[:, 0], self.positions, axis=0, extrapolate=False
        )
        self.derivative = self.curve.derivative()

    def sample(self, time_s: float, initial: np.ndarray | None = None) -> np.ndarray:
        if not np.isfinite(time_s):
            raise ValueError("trajectory sampling needs a finite time")
        if initial is not None and initial.shape != self.positions.shape[1:]:
            raise ValueError("initialization hold must match the named trajectory channels")
        if time_s < self.times_s[0, 0]:
            if initial is None:
                raise ValueError("trajectory precedes the first measured state")
            return initial.copy()
        if time_s > self.times_s[-1, 0]:
            return self.positions[-1].copy()
        return self.curve(time_s)

    def velocity(self, time_s: float) -> np.ndarray:
        if not np.isfinite(time_s):
            raise ValueError("trajectory sampling needs a finite time")
        if time_s < self.times_s[0, 0] or time_s > self.times_s[-1, 0]:
            return np.zeros(self.positions.shape[1])
        return self.derivative(time_s)
