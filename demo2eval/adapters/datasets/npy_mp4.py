from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from demo2eval.adapters.datasets.video import video_info
from demo2eval.domain.contracts import Claim, ClockSpec, EvidenceBundle, SensorSpec, StreamSpec
from demo2eval.domain.time import (
    CommandTimeline,
    relative_seconds,
)


class NpyMp4Adapter:
    name = "npy-mp4-v1"

    def stage_views(self, source: Path, destination: Path, cameras: tuple[str, ...]) -> dict:
        """Copy a source-preserving view projection; never link writable files to raw data."""
        import shutil

        metadata = json.loads((source / "metadata.json").read_text())
        names = {c["name"] for c in metadata["cameras"]}
        if not cameras or len(set(cameras)) != len(cameras) or not set(cameras) <= names:
            raise ValueError("select distinct source camera identities")
        if destination.exists() or destination.name != source.name:
            raise ValueError("use a fresh directory retaining the original episode identity")
        metadata["cameras"] = [c for c in metadata["cameras"] if c["name"] in cameras]
        camera_files = {
            f"{name}{suffix}" for name in names for suffix in ("-images-rgb.mp4", "-timestamp.npy")
        }
        selected = {
            f"{name}{suffix}"
            for name in cameras
            for suffix in ("-images-rgb.mp4", "-timestamp.npy")
        }
        robot_prefixes = tuple(
            prefix + arm + "-"
            for arm in metadata["arm_names"]
            for prefix in ("", "action-", "controller-", "sent-")
        )
        files = [
            p
            for p in source.iterdir()
            if p.name in selected
            or (
                p.is_file()
                and p.suffix == ".npy"
                and p.name not in camera_files
                and p.name.startswith(robot_prefixes)
            )
        ]
        if not selected <= {p.name for p in files}:
            raise ValueError("selected camera is missing RGB or its source clock")
        destination.mkdir(parents=True)
        for path in files:
            shutil.copyfile(path, destination / path.name)
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2))
        bundle = self.read(destination)
        return {
            "episode": bundle.episode,
            "cameras": list(cameras),
            "source": str(source.resolve()),
            "destination": str(destination.resolve()),
            "scope": "copied source-view projection; clocks/actions unchanged; "
            "process access contract, not malicious-read isolation",
        }

    def discover(self, root: Path) -> list[Path]:
        return sorted(p.parent for p in root.glob("*/*/metadata.json"))

    def select_episode(self, root: Path, identity: str) -> Path:
        """Accept a dataset root or one explicit episode, and reject ambiguous identities."""
        if (root / "metadata.json").is_file() or (root / "trajectory.h5").is_file():
            candidates = [root] if root.name == identity else []
        else:
            candidates = [p for p in self.discover(root) if p.name == identity]
        if len(candidates) != 1:
            raise ValueError(
                f"expected one episode {identity!r} under {root}; found {len(candidates)}. "
                "Pass the dataset root containing session/episode directories, "
                "or that episode's directory."
            )
        return candidates[0]

    def read(self, root: Path, check_video: bool = True) -> EvidenceBundle:
        meta = json.loads((root / "metadata.json").read_text())
        if meta["schema_version"] != 1:
            raise ValueError("unsupported recording schema; select another adapter")
        arms = tuple(meta["arm_names"])
        if not arms or len(set(arms)) != len(arms):
            raise ValueError("recording must name its distinct arms")
        streams = []
        joints = {}
        for arm in arms:
            arr = np.load(root / f"{arm}-joint_pos.npy", mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or arr.shape[1] != int(meta["num_arm_joints"]):
                raise ValueError(f"joint shape contradicts metadata: {arm}")
            # The recorder indexes joints; the robot adapter must validate these names.
            joints[arm] = tuple(f"joint{i + 1}" for i in range(arr.shape[1]))
            for prefix, filename, timefile, source in [
                (
                    "state",
                    f"{arm}-joint_pos.npy",
                    f"{arm}-feedback-timestamp-ns.npy",
                    "follower feedback",
                ),
                (
                    "controller",
                    f"controller-{arm}-joint.npy",
                    f"controller-{arm}-timestamp-ns.npy",
                    "sampled controller target",
                ),
                (
                    "action",
                    f"action-{arm}-joint.npy",
                    f"controller-{arm}-timestamp-ns.npy",
                    "recorded action target; exact actuation association unknown",
                ),
            ]:
                path = root / filename
                if not path.exists():
                    continue
                a = np.load(path, mmap_mode="r", allow_pickle=False)
                t = root / timefile
                if a.ndim != 2 or a.shape[1] != len(joints[arm]):
                    raise ValueError(f"action dimension mismatch: {filename}")
                if not t.is_file() or len(np.load(t, allow_pickle=False)) != len(a):
                    raise ValueError(f"missing or mismatched clock: {filename}")
                claim = Claim(kind="measured", source=f"{root.name}/{filename}", note=source)
                streams.append(
                    StreamSpec(
                        name=f"{arm}/{prefix}",
                        kind="state" if prefix == "state" else "action",
                        resource=path,
                        samples=len(a),
                        unit="rad",
                        frame=f"{arm}_base",
                        timestamps=t,
                        channels=joints[arm],
                        provenance=claim,
                        clock=ClockSpec(name=timefile, unit="unix_ns", provenance=claim),
                    )
                )
        sensors = []
        for cam in meta["cameras"]:
            name = cam["name"]
            video = root / f"{name}-images-rgb.mp4"
            stamps = root / f"{name}-timestamp.npy"
            t = np.load(stamps, allow_pickle=False)
            if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
                raise ValueError(f"invalid camera clock: {name}")
            resolution = (int(cam["width"]), int(cam["height"]))
            if check_video:
                v = video_info(video)
                if (int(v["width"]), int(v["height"])) != resolution or int(v["nb_frames"]) != len(
                    t
                ):
                    raise ValueError(f"video contradicts sensor metadata: {name}")
            claim = Claim(
                kind="measured",
                source=f"{root.name}/{name}",
                note="capture clock is Unix ms, not MP4 PTS",
            )
            sensors.append(
                SensorSpec(name=name, kind="rgb", resolution=resolution, provenance=claim)
            )
            streams.append(
                StreamSpec(
                    name=name,
                    kind="rgb",
                    resource=video,
                    samples=len(t),
                    unit="rgb_uint8",
                    timestamps=stamps,
                    provenance=claim,
                    clock=ClockSpec(name=name, unit="unix_ms", provenance=claim),
                )
            )
        return EvidenceBundle(
            episode=root.name,
            root=root.resolve(),
            source_files=tuple(sorted(p.resolve() for p in root.iterdir() if p.is_file())),
            task_description=meta["task_name"],
            arms=arms,
            joints_per_arm=joints,
            streams=tuple(streams),
            sensors=tuple(sensors),
            missing=(
                "depth",
                "force",
                "camera calibration",
                "shared arm-base transform",
                "full-rate motor commands",
                "measured object physics",
            ),
        )

    def audit(self, bundle: EvidenceBundle) -> dict:
        clocks = {}
        for s in bundle.streams:
            if s.timestamps is None or s.clock is None:
                continue
            a = np.load(s.timestamps, allow_pickle=False)
            t = relative_seconds(a, s.clock.unit, a[0])
            d = np.diff(t)
            clocks[s.name] = {
                "duration_s": float(t[-1]),
                "repeated": int((d == 0).sum()),
                "backwards": int((d < 0).sum()),
                "dt_p95_s": float(np.percentile(d, 95)),
            }
        return {"episode": bundle.episode, "clocks": clocks, "missing": bundle.missing}


def command_timeline(
    bundle: EvidenceBundle, arm: str, source: str, gripper_source: str | None = None
) -> CommandTimeline:
    root = bundle.root
    names = bundle.joints_per_arm[arm]
    if source == "wire":
        q = np.load(root / f"sent-{arm}-position.npy", allow_pickle=False)
        valid = np.load(root / f"sent-{arm}-valid.npy", allow_pickle=False)
        stamps = np.load(root / f"sent-{arm}-send-time-ns.npy", allow_pickle=False)
        sequence = np.load(root / f"sent-{arm}-sequence.npy", allow_pickle=False)
        if not valid.all() or not np.isfinite(q).all() or np.any(stamps < 0):
            raise ValueError("wire evidence is missing; choose an explicitly weaker source")
        keep = np.r_[True, np.diff(sequence) != 0]
        q, stamps = q[keep], stamps[keep]
        names += tuple(f"gripper{i}" for i in range(q.shape[1] - len(names)))
    elif source in {"controller", "state", "action"}:
        if source == "controller" and gripper_source not in {"action", "state"}:
            raise ValueError("controller has no gripper stream; request mixed evidence explicitly")
        prefix = {"controller": "controller-", "state": "", "action": "action-"}[source]
        suffix = "joint_pos" if source == "state" else "joint"
        q = np.load(root / f"{prefix}{arm}-{suffix}.npy", allow_pickle=False)
        gs = gripper_source if source == "controller" else source
        gripper_file = f"{arm}-gripper_pos.npy" if gs == "state" else f"action-{arm}-gripper.npy"
        gripper = np.load(root / gripper_file, allow_pickle=False)
        q = np.column_stack((q, gripper))
        names += tuple(f"gripper{i}" for i in range(gripper.shape[1]))
        clock = (
            f"{arm}-feedback-timestamp-ns.npy"
            if source == "state"
            else f"controller-{arm}-timestamp-ns.npy"
        )
        stamps = np.tile(np.load(root / clock, allow_pickle=False)[:, None], (1, q.shape[1]))
        if source == "controller":
            source = f"controller_with_{gs}_gripper"
    else:
        raise ValueError("source must be wire, controller, action or state")
    if not np.isfinite(q).all() or stamps.shape != q.shape or np.any(np.diff(stamps, axis=0) <= 0):
        raise ValueError("per-channel command times must increase strictly")
    origin = int(stamps[0].max())
    times = relative_seconds(stamps, "unix_ns", origin)
    units = ("rad",) * len(bundle.joints_per_arm[arm]) + ("normalized_opening",) * (
        len(names) - len(bundle.joints_per_arm[arm])
    )
    return CommandTimeline(times, q, names, source, origin, units)
