"""Causal SDK-rate feedback for native policy actuation."""

from __future__ import annotations

import numpy as np


class MotorUpdateClock:
    """SDK command/compensation cadence, independent of physics and upstream servo.

    Missed ticks coalesce into one current update; they never replay future or stale
    commands in a burst. The phase convention matches SDKGripperController.
    """

    def __init__(self, update_hz: float):
        if not np.isfinite(update_hz) or update_hz <= 0:
            raise ValueError("motor update frequency must be positive and finite")
        self.update_hz = float(update_hz)
        self.reset()

    def reset(self):
        self.last_tick = -1
        self.updates = 0
        self.skipped_ticks = 0
        self.last_time_s = None
        self.first_time_s = None
        self.max_interval_s = 0.0

    def due(self, time_s):
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("motor clock time must be finite and nonnegative")
        if self.last_time_s is not None and time_s < self.last_time_s - 1e-12:
            raise ValueError("motor clock moved backwards; reset before a new episode")
        return time_s * self.update_hz + 1e-8 >= self.last_tick + 1

    def advance(self, time_s):
        if not self.due(time_s):
            raise ValueError("motor update requested before its next SDK tick")
        tick = int(np.floor(time_s * self.update_hz + 1e-8))
        self.skipped_ticks += max(0, tick - self.last_tick - 1)
        if self.last_time_s is not None:
            self.max_interval_s = max(self.max_interval_s, time_s - self.last_time_s)
        else:
            self.first_time_s = float(time_s)
        self.last_time_s = float(time_s)
        self.last_tick = tick
        self.updates += 1

    def report(self):
        return dict(
            update_hz=self.update_hz,
            updates=self.updates,
            skipped_ticks=self.skipped_ticks,
            first_time_s=self.first_time_s,
            last_time_s=self.last_time_s,
            max_interval_s=self.max_interval_s,
            scope=(
                "Sampled arm command and gravity bias held between SDK ticks; "
                "physics and motor PD integration remain independent."
            ),
        )


class SDKFeedbackCache:
    """SDK host-loop ordering: consume old feedback, then publish the next sample.

    This models a minimum causal boundary, not the independent CAN thread's
    unmeasured phase or firmware latency. Physics/motor PD retain live state.
    Caller owns the SDK clock; arrays are copied at the sampling boundary.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.published = self.pending = self.control = None
        self.source_time_s = self.pending_time_s = None
        self.trace = []

    def begin(self, time_s, values):
        if self.pending is not None or (
            self.source_time_s is not None and time_s <= self.source_time_s
        ):
            raise ValueError("SDK feedback transaction must advance and publish once")
        sample = np.array(values, float, copy=True)
        if not np.isfinite(sample).all() or sample.ndim != 2 or sample.shape[0] != 4:
            raise ValueError("SDK feedback needs finite position/velocity/effort/gravity rows")
        self.pending, self.pending_time_s = sample, float(time_s)
        self.control = sample if self.published is None else self.published
        source = float(time_s) if self.source_time_s is None else self.source_time_s
        self.trace.append((float(time_s), source, float(time_s) - source))

    def publish(self):
        if self.pending is None:
            raise ValueError("SDK feedback publication needs a sampled transaction")
        self.published, self.source_time_s = self.pending, self.pending_time_s
        self.pending = self.pending_time_s = None


class SDKJointSensor:
    """Causal SDK-rate joint encoder increments and native projected joint effort.

    No task, strategy, target or contact labels enter this sensor. Solver-internal
    end velocities and reward-only implicit-PD efforts remain diagnostic values.
    The derivative interval is the actual SDK sampling interval, not a free filter.
    Projected effort includes passive joint mechanisms; this profile does not add
    passive gripper friction. This is a model of feedback, not measured CAN current.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_position = self.last_time_s = None

    def sample(self, time_s, position, joint_effort, drive=None):
        t = float(time_s)
        p = np.array(position, float, copy=True)
        e = np.array(joint_effort, float, copy=True)
        if (
            not np.isfinite(t)
            or t < 0
            or p.ndim != 1
            or p.shape != e.shape
            or not np.isfinite(p).all()
            or not np.isfinite(e).all()
        ):
            raise ValueError(
                "SDK joint sensor needs finite equally sized encoder and effort channels"
            )
        valid = self.last_time_s is not None
        if valid:
            dt = t - self.last_time_s
            if dt <= 0 or p.shape != self.last_position.shape:
                raise ValueError(
                    "SDK encoder sampling must advance with fixed channels; "
                    "reset before a new episode"
                )
            velocity = (p - self.last_position) / dt
        else:
            velocity = np.zeros_like(p)
            e = np.zeros_like(e)  # legal-reset pose has no newly simulated force sample
        if valid and drive is not None:
            target, target_velocity, direct, kp, kd, limit = (np.asarray(x, float) for x in drive)
            if any(
                x.shape != p.shape or not np.isfinite(x).all()
                for x in (target, target_velocity, direct, kp, kd, limit)
            ):
                raise ValueError(
                    "MIT actuator current model needs matching finite delivered drive channels"
                )
            e = np.clip(
                kp * (target - p) + kd * (target_velocity - velocity) + direct, -limit, limit
            )
        self.last_position, self.last_time_s = p.copy(), t
        return velocity, e
