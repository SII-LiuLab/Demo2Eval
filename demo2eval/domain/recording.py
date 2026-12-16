from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite


class RateEstimate(Contract):
    hz: Finite = Field(gt=0)
    evidence: Path
    provenance: Claim


class EncodedColor(Contract):
    order: Literal["RGB", "BGR"]
    evidence: Path
    provenance: Claim


class HdfBindings(Contract):
    episode: str | None = None
    joints: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    joint_unit: Literal["rad", "deg"] | None = None
    gripper_unit: Literal["normalized_opening", "m", "mm"] | None = None
    rate_estimate: RateEstimate | None = None
    stream_rates: dict[str, RateEstimate] = Field(default_factory=dict)
    encoded_color: dict[str, EncodedColor] = Field(default_factory=dict)
    provenance: Claim | None = None

    @model_validator(mode="after")
    def sourced_bindings(self):
        if (self.joints or self.joint_unit or self.gripper_unit) and not self.provenance:
            raise ValueError("hardware channel/unit bindings need an explicit source claim")
        if any(not names or len(set(names)) != len(names) for names in self.joints.values()):
            raise ValueError("hardware channel bindings must be nonempty and unique")
        return self


def frame_key(value: str) -> tuple[str, str, str, int]:
    """Decode legacy group/episode/camera/frame, preserving the full episode path."""
    group, _, rest = str(value).partition("/")
    episode, camera, index = rest.rsplit("/", 2)
    if not group or not camera or not index.isdecimal() or not all(episode.split("/")):
        raise ValueError(f"invalid frame identity: {value!r}")
    return group, episode, camera, int(index)


def sample_index(names, episode: str) -> dict[tuple[str, int], int]:
    rows = {}
    for i, name in enumerate(names):
        _, case, camera, number = frame_key(name)
        if case != episode:
            continue
        key = camera, number
        if key in rows:
            raise ValueError(f"duplicate source frame {episode}/{camera}/{number}")
        rows[key] = i
    return rows
