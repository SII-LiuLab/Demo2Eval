import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field

from demo2eval.adapters.datasets import (
    camera_times,
    command_timeline,
    read_episode,
    recording_origin,
)
from demo2eval.adapters.datasets.video import video_info
from demo2eval.domain.contracts import Contract
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest

IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}")


class ArmFiles(Contract):
    positions: Path
    gripper: Path
    timestamps_ns: Path
    joint_unit: Literal["rad", "deg"] = "rad"


class CameraFiles(Contract):
    rgb: Path
    timestamps_ms: Path


class Export(Contract):
    episode: str
    instruction: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    state: dict[str, ArmFiles] = Field(min_length=1)
    action: dict[str, ArmFiles] = Field(default_factory=dict)
    cameras: dict[str, CameraFiles] = Field(min_length=1)


def _array(root: Path, path: Path) -> np.ndarray:
    return np.load(root / path, allow_pickle=False)


def _clock(values: np.ndarray, *, integer: bool, label: str) -> None:
    codes = "iu" if integer else "fiu"
    if (
        values.ndim != 1
        or not len(values)
        or values.dtype.kind not in codes
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError(f"{label} needs a finite, increasing original timestamp for every sample")


def _arm_data(root: Path, files: ArmFiles, arm: str):
    joint, gripper, clock = (
        _array(root, p) for p in (files.positions, files.gripper, files.timestamps_ns)
    )
    _clock(clock, integer=True, label=f"{arm} command/state clock in Unix ns")
    if gripper.ndim == 1:
        gripper = gripper[:, None]
    if (
        joint.ndim != 2
        or joint.shape[1] < 1
        or len(joint) != len(clock)
        or gripper.shape != (len(clock), 1)
        or joint.dtype.kind not in "fiu"
        or gripper.dtype.kind not in "fiu"
        or not np.isfinite(joint).all()
        or not np.isfinite(gripper).all()
        or np.any((gripper < 0) | (gripper > 1))
    ):
        raise ValueError(f"{arm}: expected finite NxJ joints and one normalized opening per time")
    if files.joint_unit == "deg":
        joint = np.deg2rad(joint.astype(np.float64))
    return joint, gripper, clock


def adapt(source: Path, output: Path) -> dict:
    source = source.resolve()
    spec = Export.model_validate(resolve_document(source)[0])
    names = [spec.episode, *spec.state, *spec.cameras]
    if not all(IDENTITY.fullmatch(name) for name in names):
        raise ValueError("episode, arm and camera names must be simple path-safe identifiers")
    if set(spec.state) & set(spec.cameras):
        raise ValueError("camera and arm identities must be distinct")
    if spec.action and set(spec.action) != set(spec.state):
        raise ValueError("action export must cover exactly the state arms")
    destination = output.resolve()
    if destination.exists() or destination.name != spec.episode:
        raise ValueError("output must be a new episode directory named by the recording identity")
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs = {str(source): digest(source)}
    for rows in (spec.state, spec.action, spec.cameras):
        for files in rows.values():
            for resource in files.model_dump().values():
                if isinstance(resource, Path):
                    path = (source.parent / resource).resolve(strict=True)
                    inputs[str(path)] = digest(path)
    with TemporaryDirectory(prefix=".adapt-", dir=destination.parent) as temp:
        pending = Path(temp) / spec.episode
        pending.mkdir()
        widths = set()
        for kind, records in (("state", spec.state), ("action", spec.action)):
            for arm, files in records.items():
                joint, gripper, clock = _arm_data(source.parent, files, arm)
                widths.add(joint.shape[1])
                filenames = (
                    (
                        f"{arm}-joint_pos.npy",
                        f"{arm}-gripper_pos.npy",
                        f"{arm}-feedback-timestamp-ns.npy",
                    )
                    if kind == "state"
                    else (
                        f"action-{arm}-joint.npy",
                        f"action-{arm}-gripper.npy",
                        f"controller-{arm}-timestamp-ns.npy",
                    )
                )
                for name, values in zip(filenames, (joint, gripper, clock), strict=True):
                    np.save(pending / name, values, allow_pickle=False)
        if len(widths) != 1:
            raise ValueError(
                "canonical NPY recordings require one matching joint count across arms"
            )
        cameras = []
        for name, files in spec.cameras.items():
            video = source.parent / files.rgb
            capture = _array(source.parent, files.timestamps_ms)
            _clock(capture, integer=False, label=f"{name} capture clock in Unix ms")
            info = video_info(video)
            if video.suffix.lower() != ".mp4" or int(info["nb_frames"]) != len(capture):
                raise ValueError(f"{name}: MP4 frame count differs from its source clock")
            shutil.copyfile(video, pending / f"{name}-images-rgb.mp4")
            np.save(pending / f"{name}-timestamp.npy", capture, allow_pickle=False)
            cameras.append(
                {"name": name, "width": int(info["width"]), "height": int(info["height"])}
            )
        atomic_json(
            pending / "metadata.json",
            {
                "schema_version": 1,
                "arm_names": list(spec.state),
                "num_arm_joints": widths.pop(),
                "task_name": spec.instruction,
                "cameras": cameras,
            },
        )
        bundle = read_episode(pending)
        for kind in ("state", "action") if spec.action else ("state",):
            _timelines(bundle, kind, None)
        if any(digest(Path(path)) != sha for path, sha in inputs.items()):
            raise ValueError("an original input changed while staging the episode")
        atomic_json(
            pending / "adaptation.json",
            {
                "originals_sha256": inputs,
                "provenance": spec.provenance,
                "joint_order": bundle.joints_per_arm,
                "units": {
                    "joints": "rad",
                    "gripper": "normalized_opening",
                    "arms": "Unix ns",
                    "cameras": "Unix ms",
                },
            },
        )
        pending.rename(destination)
    return {"episode": spec.episode, "output": str(destination), "status": "validated"}


def _timelines(bundle, replay_source, gripper_source):
    timelines = [
        command_timeline(bundle, arm, replay_source, gripper_source) for arm in bundle.arms
    ]
    origin = recording_origin(bundle, timelines)
    coverage = {}
    for arm, timeline in zip(bundle.arms, timelines, strict=True):
        start = float(timeline.times_s.min())
        stop = float(timeline.times_s.max())
        shift = (timeline.origin_ns - origin) * 1e-9
        coverage[arm] = {"channels": timeline.channels, "range_s": [start + shift, stop + shift]}
    return origin, coverage


def ingest(source: Path, bindings: Path | None, replay_source: str | None, gripper: str | None):
    bundle = read_episode(source, bindings=bindings)
    return inventory(bundle, replay_source, gripper)


def inventory(bundle, replay_source, gripper):
    result = {
        "episode": bundle.episode,
        "adapter": bundle.adapter,
        "instruction": bundle.task_description,
        "arms": bundle.joints_per_arm,
        "missing": bundle.missing,
        "streams": [
            {
                "name": item.name,
                "kind": item.kind,
                "samples": item.samples,
                "unit": item.unit,
                "clock": item.clock.unit if item.clock else None,
            }
            for item in bundle.streams
        ],
    }
    if replay_source:
        origin, arms = _timelines(bundle, replay_source, gripper)
        result["control"] = {"source": replay_source, "gripper_source": gripper, "arms": arms}
        result["camera_range_s"] = {}
        for view in bundle.sensors:
            t = camera_times(bundle, view.name, origin)
            if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
                raise ValueError(f"invalid original camera clock for {view.name}")
            result["camera_range_s"][view.name] = [float(t[0]), float(t[-1])]
    return result


def sample(args):
    from demo2eval.adapters.datasets import frame
    from demo2eval.domain.recording import sample_index

    bundle = read_episode(args.recording, bindings=args.bindings)
    names = [f"fit/{bundle.episode}/{args.camera}/{i}" for i in args.frames]
    if "/" in args.camera or args.camera not in {s.name for s in bundle.sensors}:
        raise ValueError("select a named camera in this episode")
    sample_index(names, bundle.episode)
    frames = np.stack([frame(bundle, args.camera, i) for i in args.frames])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, images=frames, names=names, prompts=args.prompts)
    return {"episode": bundle.episode, "frames": len(names), "sha256": digest(args.output)}


def add_parsers(sub):
    from demo2eval.cli.initialize_case import add_parser

    add_parser(sub)
    samples = sub.add_parser(
        "sample", help="extract aligned frames for local segmentation or depth"
    )
    samples.add_argument("recording", type=Path)
    samples.add_argument("--bindings", type=Path)
    samples.add_argument("--camera", required=True)
    samples.add_argument("--frames", nargs="+", type=int, default=[0])
    samples.add_argument("--prompts", nargs="+", default=[])
    samples.add_argument("--output", type=Path, required=True)
    inspect = sub.add_parser(
        "ingest", help="check one recording, adapted channels and source clocks"
    )
    inspect.add_argument("recording", type=Path)
    inspect.add_argument("--bindings", type=Path)
    inspect.add_argument("--replay-source", choices=["wire", "action", "state", "controller"])
    inspect.add_argument("--gripper-source", choices=["wire", "action", "state"])
    inspect.add_argument("--output", type=Path)
    stage = sub.add_parser("adapt", help="stage an explicit NPY/MP4 mapping as a validated episode")
    stage.add_argument("mapping", type=Path)
    stage.add_argument("--output", type=Path, required=True)


def dispatch(args):
    try:
        if args.command == "init":
            from demo2eval.cli.initialize_case import initialize

            result = initialize(args)
        elif args.command == "sample":
            result = sample(args)
        elif args.command == "adapt":
            result = adapt(args.mapping, args.output)
        else:
            if args.gripper_source and args.replay_source is None:
                raise ValueError("--gripper-source requires --replay-source")
            result = ingest(args.recording, args.bindings, args.replay_source, args.gripper_source)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(args.output, result)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"demo2eval {args.command}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
