"""Causal NumPy proposal for i2rt's linear-gripper target correction.

Adapted from i2rt revision 5d47b358bafb30c65e397f2ece506550a0db4594,
robots/utils.py:599-680 and robots/motor_chain_robot.py:350-395.
Only the numerical rule is reproduced: this is not hardware equivalence.
Simulator motor torque will be an estimate; deployed SDK, force setting and
limiter cadence remain unmeasured. hold_torque_nm supplies the linear gripper's
force-map result in motor Nm, before the separate friction allowance.

Configuration uses the frozen GripperLimiterSpec contract with:
motor_closed_rad, motor_open_rad, motor_kp, hold_torque_nm, clog_effort_nm,
clog_speed_normalized_s, sign; optional effort_window_s=.1,
unclog_effort_nm=.2, filter_alpha=.1. No config/input objects are mutated.
Measured aperture and velocity are normalized opening and normalized opening/s;
effort is signed motor Nm. Raw positions are motor radians, reconstructed from
the declared linear endpoints. Feedback is not clipped. Requests are mapped
before final endpoint saturation, and remain separately observable.

Call once per declared limiter tick with simulation time, including in command
holds. Do not substitute wall time or feed delivered output back as the policy
request. reset(opening) is an explicit lifecycle operation, not a chunk boundary.

MIT License

Copyright (c) I2RT Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the “Software”), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from collections import deque

import numpy as np

from demo2eval.domain.contracts import GripperLimiterSpec


def motor_feedback(description, names, position, velocity, effort, config):
    """Virtual work sums both finger drives; effort is estimated, not CAN metrology."""
    by_name = {finger.joint: finger for finger in description.fingers}
    scales = np.array([by_name[name].scale for name in names])
    return (
        float(description.opening(names, np.asarray(position))),
        float(np.mean(np.asarray(velocity) / scales)),
        float(np.dot(effort, scales) / (config.motor_open_rad - config.motor_closed_rad)),
    )


def _scalar(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar")
    return float(array)


class SDKGripperController:
    """One motor's limiter state; no SDK, motor, physics or wall-clock imports."""

    def __init__(self, config: GripperLimiterSpec):
        self.config = config
        for name, value in config.model_dump(exclude={"provenance", "method"}).items():
            setattr(self, name, value)
        self._span = self.motor_open_rad - self.motor_closed_rad
        # Match the upstream maximum sample count without nonexistent zero rows.
        # At the proposed 500 Hz cadence, the default window contains ~50 rows.
        self._efforts = deque(maxlen=1000)
        self.reset(1.0)

    def _motor_position(self, opening):
        return self.motor_closed_rad + opening * self._span

    def reset(self, opening):
        """Clear history/filter/latch and permit a new simulation-clock origin."""
        opening = _scalar(opening, "opening")
        if not 0 <= opening <= 1:
            raise ValueError("reset opening must be in [0, 1]")
        self.samples = self.adjusted_samples = self.clogged_samples = 0
        self.max_adjustment = 0.0
        self._efforts.clear()
        self._last_time_s = None
        self._adjusted_motor_target_rad = None
        self.clogged = False
        self.last_delivered_motor_target_rad = self._motor_position(opening)
        self.diagnostics = {
            "time_s": None, "requested_opening": opening,
            "requested_motor_target_rad": self.last_delivered_motor_target_rad,
            "delivered_opening": opening,
            "delivered_motor_target_rad": self.last_delivered_motor_target_rad,
            "clogged": False, "average_effort_nm": 0.0, "effort_samples": 0,
        }

    def step(self, time_s, desired_opening, measured_opening,
             measured_normalized_speed, measured_motor_effort_nm):
        """Return the saturated delivered opening using only current/past inputs."""
        t, desired, measured, speed, effort = (
            _scalar(value, name) for value, name in (
                (time_s, "time_s"), (desired_opening, "desired_opening"),
                (measured_opening, "measured_opening"),
                (measured_normalized_speed, "measured_normalized_speed"),
                (measured_motor_effort_nm, "measured_motor_effort_nm"),
            )
        )
        if t < 0 or (self._last_time_s is not None and t < self._last_time_s):
            raise ValueError("simulation time must be nonnegative and nondecreasing; reset first")
        requested_raw = self._motor_position(desired)
        measured_raw = self._motor_position(measured)
        if not np.isfinite([requested_raw, measured_raw]).all():
            raise ValueError("motor positions must be finite")

        self._efforts.append((t, effort))
        cutoff = t - self.effort_window_s
        while self._efforts and self._efforts[0][0] <= cutoff:
            self._efforts.popleft()
        # Absolute value of signed mean, not mean of absolute effort.
        average = float(np.abs(np.mean([sample[1] for sample in self._efforts])))
        if self.clogged:
            if measured < desired or average < self.unclog_effort_nm:
                self.clogged = False
        elif average > self.clog_effort_nm and abs(speed) < self.clog_speed_normalized_s:
            self.clogged = True

        if self.clogged:
            direction = float(np.sign(requested_raw - measured_raw)) * self.sign
            zero_effort_raw = (
                self.last_delivered_motor_target_rad
                - direction * abs(effort) / self.motor_kp
            )
            corrected_raw = (
                zero_effort_raw
                + direction * abs(self.hold_torque_nm + self.friction_allowance_nm) / self.motor_kp
            )
            if self._adjusted_motor_target_rad is None:
                self._adjusted_motor_target_rad = corrected_raw
            a = self.filter_alpha
            self._adjusted_motor_target_rad = (
                (1 - a) * self._adjusted_motor_target_rad + a * corrected_raw
            )
            delivered_raw = self._adjusted_motor_target_rad
        else:
            # Upstream reanchors EMA at measured position, not requested position.
            self._adjusted_motor_target_rad = measured_raw
            delivered_raw = requested_raw

        # MotorChainRobot clips after the limiter. Keep the internal EMA uncut;
        # only the last actually delivered motor target becomes the next anchor.
        delivered_raw = float(np.clip(delivered_raw,
                                      min(self.motor_closed_rad, self.motor_open_rad),
                                      max(self.motor_closed_rad, self.motor_open_rad)))
        delivered = float(np.clip((delivered_raw - self.motor_closed_rad) / self._span, 0, 1))
        self.samples += 1
        self.clogged_samples += self.clogged
        self.adjusted_samples += abs(delivered - desired) > 1e-9
        self.max_adjustment = max(self.max_adjustment, abs(delivered - desired))
        self.last_delivered_motor_target_rad = delivered_raw
        self._last_time_s = t
        self.diagnostics = {
            "time_s": t, "requested_opening": desired,
            "requested_motor_target_rad": requested_raw,
            "delivered_opening": delivered,
            "delivered_motor_target_rad": delivered_raw,
            "clogged": self.clogged, "average_effort_nm": average,
            "effort_samples": len(self._efforts),
        }
        return delivered

    def summary(self):
        return {
            "configuration": self.config.model_dump(mode="json"),
            "samples": self.samples, "clogged_samples": int(self.clogged_samples),
            "adjusted_samples": int(self.adjusted_samples),
            "max_normalized_adjustment": float(self.max_adjustment),
            "last": self.diagnostics,
            "scope": (
                "causal target correction; native implicit-drive effort estimate, not CAN torque"
            ),
        }
