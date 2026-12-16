"""Source-response identification, independent of policy success or strategy order."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from demo2eval.domain.contracts import Claim, Contract, Finite


def trajectory_identity(path):
    """Deduplicate repacked numeric records, including renamed NPZ copies."""
    import hashlib

    import numpy as np

    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as packet:
        for key in sorted(packet.files):
            a = packet[key]
            h.update(str((key, a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


class ResourcePin(Contract):
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ControlParameter(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    robots: tuple[str, ...] = Field(min_length=1)
    joints: tuple[str, ...] = Field(min_length=1)
    field: Literal[
        "stiffness_scale", "damping_scale", "armature", "friction_effort", "gravity_scale"
    ]
    lower: Finite = Field(ge=0)
    upper: Finite = Field(gt=0)
    prior: Finite = Field(ge=0)
    provenance: Claim

    @model_validator(mode="after")
    def bounded(self):
        if not self.lower < self.upper or not self.lower <= self.prior <= self.upper:
            raise ValueError("control bounds must be ordered and contain the prior")
        if self.field in {"stiffness_scale", "damping_scale"} and self.lower <= 0:
            raise ValueError("effective gains must remain positive")
        if len(set(self.robots)) != len(self.robots) or len(set(self.joints)) != len(self.joints):
            raise ValueError("control parameter has duplicate channels")
        return self


class ControlFitArguments(Contract):
    source: Path | None = None
    fit_window_s: tuple[Finite, Finite] | None = None
    check_window_s: tuple[Finite, Finite] | None = None
    basis: str = Field(default="", max_length=1500)
    evaluations: int = Field(default=16, ge=8, le=64)
    target_profile: Literal["plant", "replay"] = "plant"
    robots: tuple[str, ...] = Field(
        default=(),
        description="Select recorded robots whose response parameters may change; empty "
        "keeps the admitted shared fit. Source commands/telemetry remain unchanged.",
    )
    actuators: tuple[str, ...] = ()
    objective_joints: tuple[str, ...] = Field(
        default=(),
        description="Qualified source robot/joint names for the fitting loss. "
        "All telemetry, commands and per-joint diagnostics are retained.",
    )
    require_each_objective_improve: bool = False

    @model_validator(mode="after")
    def explicit_windows(self):
        if self.require_each_objective_improve and not self.objective_joints:
            raise ValueError("per-channel improvement needs explicit source objective joints")
        if len(set(self.robots)) != len(self.robots) or any(not n.strip() for n in self.robots):
            raise ValueError("response robot selection must contain unique names")
        if self.robots and self.source is None:
            raise ValueError("selected response robots require an owned source")
        for names in (self.actuators, self.objective_joints):
            if len(set(names)) != len(names) or any(not n.strip() for n in names):
                raise ValueError("response selections need unique nonempty names")
        if (self.actuators or self.objective_joints) and self.source is None:
            raise ValueError("response selections require an owned source")
        if self.target_profile == "replay" and self.source is None:
            raise ValueError(
                "R response fitting needs an owned source and explicit fit/check windows"
            )
        if self.source is not None and (
            self.fit_window_s is None or self.check_window_s is None or len(self.basis) < 8
        ):
            raise ValueError(
                "owned source fitting needs two non-contact windows and a source basis"
            )
        return self


def read_alignment(path: Path):
    import yaml

    data = yaml.safe_load(path.read_text())
    data["scene"] = (path.parent / data["scene"]).resolve()
    for episode in data["episodes"]:
        episode["trajectory"] = (path.parent / episode["trajectory"]).resolve()
        if episode.get("source_record"):
            episode["source_record"]["path"] = str(
                (path.parent / episode["source_record"]["path"]).resolve()
            )
    return ControlAlignment.model_validate(data)


class ControlEpisode(Contract):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    trajectory: Path
    split: Literal["fit", "validation"]
    command_stage: Literal["post_sdk", "upstream"]
    data_role: Literal["task-demo", "hardware-identification"]
    window_s: tuple[Finite, Finite]
    warmup_s: Finite = Field(default=0.2, ge=0)
    provenance: Claim
    source_record: ResourcePin | None = None

    @model_validator(mode="after")
    def window(self):
        if not (0 <= self.window_s[0] < self.window_s[1]) or self.warmup_s >= (
            self.window_s[1] - self.window_s[0]
        ):
            raise ValueError("source window must leave time after its legal-reset warmup")
        return self


class ControlAlignment(Contract):
    version: Literal["control-alignment-1"] = "control-alignment-1"
    scene: Path
    episodes: tuple[ControlEpisode, ...] = Field(min_length=2)
    parameters: tuple[ControlParameter, ...] = Field(min_length=1, max_length=16)
    timing_basis: Claim
    anchors: Claim
    validation_scope: Literal["whole-record", "within-record"] = "whole-record"
    search_mode: Literal["cobyqa", "differential_evolution"] = "cobyqa"
    evaluations: int = Field(default=32, ge=4, le=512)
    seed: int = Field(default=0, ge=0)
    paired_robots: tuple[str, str] | None = None
    joint_scale_rad: Finite = Field(default=0.02, gt=0)
    huber_delta: Finite = Field(default=1, gt=0)
    loss_clock: Literal["sample_mean", "elapsed_time"] = "elapsed_time"
    prior_weight: Finite = Field(default=0.02, ge=0)
    pair_weight: Finite = Field(default=0.02, ge=0)
    objective_joints: tuple[str, ...] = ()
    require_each_objective_improve: bool = False
    timeout_s: Finite = Field(default=3600, gt=0)

    @model_validator(mode="after")
    def identifiable_domain(self):
        if self.require_each_objective_improve and not self.objective_joints:
            raise ValueError("per-channel improvement needs explicit source objective joints")
        if len(set(self.objective_joints)) != len(self.objective_joints) or any(
            len(name.split("/")) != 2 or not all(name.split("/")) for name in self.objective_joints
        ):
            raise ValueError("control objective needs unique qualified source channels")
        if len({p.name for p in self.parameters}) != len(self.parameters):
            raise ValueError("optimization parameter identities must be unique")
        if len({e.name for e in self.episodes}) != len(self.episodes):
            raise ValueError("source record identities must be unique")
        fit = [e for e in self.episodes if e.split == "fit"]
        check = [e for e in self.episodes if e.split == "validation"]
        if not fit or not check:
            raise ValueError("declare fitting and validation source evidence")
        import hashlib

        def digest(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        identities = {}
        for e in self.episodes:
            if e.source_record and digest(e.source_record.path) != e.source_record.sha256:
                raise ValueError("control source identity changed")
            identities[e.name] = (
                trajectory_identity(e.trajectory),
                e.source_record.sha256 if e.source_record else None,
            )
        for a in fit:
            for b in check:
                same = identities[a.name][0] == identities[b.name][0] or (
                    identities[a.name][1] is not None
                    and identities[a.name][1] == identities[b.name][1]
                )
                if same and (
                    self.validation_scope == "whole-record"
                    or max(a.window_s[0], b.window_s[0]) < min(a.window_s[1], b.window_s[1])
                ):
                    raise ValueError("fit/check records or declared within-record windows overlap")
        touched = [(r, j, p.field) for p in self.parameters for r in p.robots for j in p.joints]
        if len(touched) != len(set(touched)):
            raise ValueError("control parameters have overlapping ownership")
        gain = {(r, j) for r, j, f in touched if f in {"stiffness_scale", "damping_scale"}}
        inertia = {(r, j) for r, j, f in touched if f == "armature"}
        if gain & inertia:
            raise ValueError("anchor inertia when identifying effective gains from positions")
        if self.paired_robots:
            a, b = self.paired_robots
            if a == b:
                raise ValueError("paired robot identities must differ")
            for p in self.parameters:
                if set(p.robots) not in ({a}, {b}):
                    continue
                counterpart = [
                    q
                    for q in self.parameters
                    if q.field == p.field
                    and set(q.joints) == set(p.joints)
                    and set(q.robots) == ({b} if p.robots == (a,) else {a})
                ]
                if len(counterpart) != 1 or any(
                    getattr(p, k) != getattr(counterpart[0], k) for k in ("lower", "upper", "prior")
                ):
                    raise ValueError("bilateral parameters need matching bounds and priors")
        return self
