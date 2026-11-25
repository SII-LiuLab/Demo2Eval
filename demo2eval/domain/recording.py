"""Explicit bindings for recordings that omit clocks or named hardware channels."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite


class RateEstimate(Contract):
    hz: Finite = Field(gt=0)
    evidence: Path
    provenance: Claim


class HdfBindings(Contract):
    episode: str | None = None
    joints: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    joint_unit: Literal["rad", "deg"] | None = None
    gripper_unit: Literal["normalized_opening", "m", "mm"] | None = None
    rate_estimate: RateEstimate | None = None
    stream_rates: dict[str, RateEstimate] = Field(default_factory=dict)
    provenance: Claim | None = None

    @model_validator(mode="after")
    def sourced_bindings(self):
        if (self.joints or self.joint_unit or self.gripper_unit) and not self.provenance:
            raise ValueError("hardware channel/unit bindings need an explicit source claim")
        if any(not names or len(set(names)) != len(names) for names in self.joints.values()):
            raise ValueError("hardware channel bindings must be nonempty and unique")
        return self
