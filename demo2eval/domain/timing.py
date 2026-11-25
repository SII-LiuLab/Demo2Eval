"""Synchronous evaluation timing, independent of a simulator or policy implementation."""

import math
from fractions import Fraction
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Contract, Finite


class EvaluationTiming(Contract):
    physics_hz: Finite = Field(gt=0)
    policy_hz: Finite = Field(gt=0)
    camera_hz: Finite = Field(gt=0)
    render_interval: int = Field(default=10, gt=0)
    cadence: Literal["integral", "quantized"] = "integral"

    @staticmethod
    def integral_ratio(value: float) -> int:
        result = round(value)
        if result < 1 or not math.isclose(value, result, rel_tol=0, abs_tol=1e-9):
            raise ValueError("evaluation periods must contain integral native steps")
        return result

    @property
    def physics_dt_s(self) -> float:
        return 1 / self.physics_hz

    @property
    def action_steps(self) -> int:
        return self.integral_ratio(self.physics_hz / self.policy_hz)

    def boundary(self, action_number: int) -> int:
        period = 1 / (Fraction(str(self.physics_dt_s)) * Fraction(str(self.policy_hz)))
        return (action_number * period.numerator + period.denominator - 1) // period.denominator

    def steps_for_action(self, action_number: int) -> int:
        return self.boundary(action_number) - self.boundary(action_number - 1)

    @model_validator(mode="after")
    def compatible(self):
        if self.cadence == "integral":
            self.integral_ratio(self.physics_hz / self.policy_hz)
            self.integral_ratio(self.physics_hz / (self.render_interval * self.camera_hz))
        elif self.policy_hz != self.camera_hz or self.policy_hz > self.physics_hz:
            raise ValueError("request cameras need the policy clock below the physics rate")
        return self
