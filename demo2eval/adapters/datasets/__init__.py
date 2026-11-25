"""Select source adapters while preserving each recording's identities and clocks."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from demo2eval.domain.contracts import EvidenceBundle
from demo2eval.domain.recording import HdfBindings
from demo2eval.domain.time import clock_seconds, unix_ns

if TYPE_CHECKING:
    from demo2eval.adapters.datasets.droid_raw import DroidBindings


def content_fingerprint(bundle: EvidenceBundle, *, cameras=None) -> str:
    """Source identity independent of episode labels and machine paths."""
    import hashlib
    import json

    from demo2eval.runtime.provenance import digest

    rows = sorted(
        (
            s.kind,
            s.name,
            digest(s.resource),
            s.dataset_key,
            digest(s.timestamps) if s.timestamps else None,
        )
        for s in bundle.streams
        if cameras is None or s.kind != "rgb" or s.name in cameras
    )
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def read_bindings(source: Path, path: Path):
    """Select the source's small binding contract without opening its data."""
    from demo2eval.domain.contracts import read_contract

    if source.is_dir() and (source / "trajectory.h5").is_file():
        from demo2eval.adapters.datasets.droid_raw import DroidBindings

        return read_contract(path, DroidBindings)
    if source.suffix.lower() in {".h5", ".hdf5"}:
        return read_contract(path, HdfBindings)
    raise ValueError("this recording format has no binding contract")


def read_episode(
    path: Path,
    *,
    bindings: HdfBindings | DroidBindings | Path | None = None,
    check_video: bool = True,
) -> EvidenceBundle:
    is_droid = path.is_dir() and (path / "trajectory.h5").is_file()
    if is_droid:
        from demo2eval.adapters.datasets.droid_raw import DroidBindings, DroidRawAdapter

        binding_path = bindings if isinstance(bindings, Path) else None
        if binding_path is not None:
            bindings = read_bindings(path, binding_path)
        if bindings is not None and not isinstance(bindings, DroidBindings):
            raise ValueError("DROID requires DroidBindings or a binding Path")
        bundle = DroidRawAdapter().read(path, bindings)
        if binding_path is not None:
            bundle = bundle.model_copy(
                update={"source_files": (*bundle.source_files, binding_path.resolve())}
            )
        return bundle
    if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}:
        from demo2eval.adapters.datasets.robodojo_hdf5 import RoboDojoHdf5Adapter

        if isinstance(bindings, Path):
            bindings = read_bindings(path, bindings)
        if bindings is not None and not isinstance(bindings, HdfBindings):
            raise ValueError("RoboDojo requires HdfBindings or a binding Path")
        return RoboDojoHdf5Adapter().read(path, bindings)
    if path.is_dir() and (path / "metadata.json").is_file():
        from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter

        if bindings is not None:
            raise ValueError("HDF5 bindings cannot override a different recording format")
        return NpyMp4Adapter().read(path, check_video=check_video)
    raise ValueError(
        "unsupported recording: provide a schema-v1 NPY/MP4 episode, RoboDojo HDF5, "
        "or DROID raw episode directory"
    )


def frame(bundle: EvidenceBundle, camera: str, index: int) -> np.ndarray:
    if bundle.adapter == "robodojo-hdf5-1":
        from demo2eval.adapters.datasets.robodojo_hdf5 import RoboDojoHdf5Adapter

        return RoboDojoHdf5Adapter().frame(bundle, camera, index)
    if bundle.adapter in {"npy-mp4-v1", "droid-raw-1"}:
        from demo2eval.adapters.datasets.video import decode_frame

        stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
        return decode_frame(stream.resource, index)
    raise ValueError("unregistered recording adapter: " + bundle.adapter)


@contextmanager
def frames(bundle: EvidenceBundle, camera: str):
    if bundle.adapter == "robodojo-hdf5-1":
        from demo2eval.adapters.datasets.robodojo_hdf5 import RoboDojoHdf5Adapter

        with RoboDojoHdf5Adapter().frames(bundle, camera) as images:
            yield images
    elif bundle.adapter in {"npy-mp4-v1", "droid-raw-1"}:
        from demo2eval.adapters.datasets.video import video_frames

        stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
        with video_frames(stream.resource) as images:
            yield images
    else:
        raise ValueError("unregistered recording adapter: " + bundle.adapter)


def camera_times(bundle: EvidenceBundle, camera: str, origin_ns: int = 0) -> np.ndarray:
    stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
    if bundle.adapter == "droid-raw-1":
        from demo2eval.adapters.datasets.droid_raw import DroidRawAdapter

        relative = clock_seconds(DroidRawAdapter.camera_stamps(stream), "unix_ms", origin_ns)
    elif bundle.adapter == "robodojo-hdf5-1":
        from demo2eval.adapters.datasets.robodojo_hdf5 import RoboDojoHdf5Adapter

        if origin_ns != 0:
            raise ValueError("uniform relative HDF5 clocks have no measured Unix epoch")
        relative = RoboDojoHdf5Adapter.times(stream)
    elif bundle.adapter == "npy-mp4-v1":
        relative = clock_seconds(
            np.load(stream.timestamps, allow_pickle=False), stream.clock.unit, origin_ns
        )
    else:
        raise ValueError("unregistered recording adapter: " + bundle.adapter)
    # Apply the declared relation only after subtracting the raw epoch.
    if stream.clock.scale_to_world == 1 and stream.clock.offset_s == 0:
        return relative
    return stream.clock.scale_to_world * relative + stream.clock.offset_s


def command_timeline(
    bundle: EvidenceBundle, arm: str, source: str, gripper_source: str | None = None
):
    if bundle.adapter == "robodojo-hdf5-1":
        from demo2eval.adapters.datasets.robodojo_hdf5 import RoboDojoHdf5Adapter

        return RoboDojoHdf5Adapter().timeline(bundle, arm, source, gripper_source)
    if bundle.adapter == "droid-raw-1":
        from demo2eval.adapters.datasets.droid_raw import DroidRawAdapter

        return DroidRawAdapter().timeline(bundle, arm, source, gripper_source)
    if bundle.adapter == "npy-mp4-v1":
        from demo2eval.adapters.datasets.npy_mp4 import command_timeline as npy_timeline

        return npy_timeline(bundle, arm, source, gripper_source)
    raise ValueError("unregistered recording adapter: " + bundle.adapter)


def recording_origin(bundle: EvidenceBundle, timelines) -> int:
    if bundle.adapter == "droid-raw-1":
        from demo2eval.adapters.datasets.droid_raw import DroidRawAdapter

        timelines = tuple(timelines)
        if any(t.clock_kind != "unix_ns" for t in timelines):
            raise ValueError("DROID origin requires Unix timelines")
        return min(
            [t.origin_ns for t in timelines]
            + [
                unix_ns(DroidRawAdapter.camera_stamps(s)[0], "unix_ms")
                for s in bundle.streams
                if s.kind == "rgb"
            ]
        )
    kinds = {t.clock_kind for t in timelines}
    if kinds == {"relative_s"}:
        return 0
    if kinds != {"unix_ns"}:
        raise ValueError("recording clocks need an explicit shared epoch mapping")
    return min(
        [t.origin_ns for t in timelines]
        + [
            unix_ns(np.load(s.timestamps, allow_pickle=False)[0], s.clock.unit)
            for s in bundle.streams
            if s.kind == "rgb"
        ]
    )


def measured_states(bundle: EvidenceBundle, arm: str, origin: int):
    if bundle.adapter == "droid-raw-1":
        timeline = command_timeline(bundle, arm, "state")
        times = timeline.times_s[:, 0] + (timeline.origin_ns - origin) * 1e-9
        width = len(bundle.joints_per_arm[arm])
        return times, timeline.positions[:, :width], timeline.positions[:, width:]
    if bundle.adapter == "npy-mp4-v1":
        times = (np.load(bundle.root / f"{arm}-feedback-timestamp-ns.npy") - origin).astype(
            float
        ) * 1e-9
        return (
            times,
            np.load(bundle.root / f"{arm}-joint_pos.npy"),
            np.load(bundle.root / f"{arm}-gripper_pos.npy"),
        )
    timeline = command_timeline(bundle, arm, "state")
    if timeline.clock_kind != "relative_s" or origin != 0:
        raise ValueError("measured state clocks require an explicit supported reference")
    width = len(bundle.joints_per_arm[arm])
    return timeline.times_s[:, 0], timeline.positions[:, :width], timeline.positions[:, width:]


def frame_rate(bundle: EvidenceBundle, camera: str) -> float:
    stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
    if bundle.adapter == "droid-raw-1":
        raise ValueError(
            "DROID camera timing is nonuniform; nominal MP4 FPS is not capture frequency"
        )
    if bundle.adapter == "npy-mp4-v1":
        from fractions import Fraction

        from demo2eval.adapters.datasets.video import video_info

        return float(Fraction(video_info(stream.resource)["r_frame_rate"]))
    if stream.clock is None or stream.clock.frequency_hz is None:
        raise ValueError("recording rate is unknown; provide sourced timing before replay")
    return stream.clock.frequency_hz


def presentation_rate(bundle: EvidenceBundle, camera: str, duration_s: float) -> float:
    """A codec cadence is distinct from the source camera's capture clock."""
    if bundle.adapter == "droid-raw-1":
        stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("video presentation requires a positive complete duration")
        return stream.samples / duration_s
    return frame_rate(bundle, camera)


def admitted_views(batch: Path, group: str, names: tuple[str, ...], protocol: Path | None = None):
    import yaml

    from demo2eval.domain.protocol import ViewProtocol
    from demo2eval.runtime.provenance import digest

    held = set()
    split = yaml.safe_load(batch.read_text())["groups"][group]
    if protocol:
        from demo2eval.domain.contracts import read_contract

        access = read_contract(protocol, ViewProtocol)
        if access.batch_sha256 != digest(batch) or access.group != group:
            raise ValueError("view protocol differs from its frozen source split")
        if access.camera_access == "all_declared":
            return names
    held.update(split.get("held_views", []))
    if split.get("held_view"):
        held.add(split["held_view"])
    return tuple(name for name in names if name not in held)
