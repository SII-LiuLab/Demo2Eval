"""DROID raw HDF/MP4 ingestion only; no robot-model or calibration admission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from pydantic import Field, model_validator

from demo2eval.adapters.datasets.video import video_info
from demo2eval.domain.contracts import (
    Claim,
    ClockSpec,
    Contract,
    EvidenceBundle,
    Finite,
    SensorSpec,
    StreamSpec,
)
from demo2eval.domain.time import CommandTimeline, clock_seconds, unix_ns


class DroidBindings(Contract):
    """Case evidence, not inferred from numeric ranges or a stock Panda hand."""

    joints: tuple[str, ...] = ()
    joint_unit: Literal["rad"] | None = None
    gripper_direction: Literal["opening", "closure"] | None = None
    camera_clock: Literal["hdf_estimated_capture_prefix"] | None = None
    camera_offsets_s: dict[str, Finite] = Field(default_factory=dict)
    intrinsics_path: Path | None = None
    provenance: Claim | None = None

    @model_validator(mode="after")
    def sourced(self):
        if self.joints and (
            len(self.joints) != 7 or len(set(self.joints)) != 7 or any(not n for n in self.joints)
        ):
            raise ValueError("DROID Panda bindings require seven distinct nonempty joint names")
        if (
            self.joints
            or self.joint_unit
            or self.gripper_direction
            or self.camera_clock
            or self.camera_offsets_s
        ) and not self.provenance:
            raise ValueError("DROID channel/unit/direction bindings require source provenance")
        return self


def _array(data: h5py.File, key: str, shape: tuple[int, ...]) -> np.ndarray:
    if key not in data:
        raise ValueError(f"DROID missing required dataset: {key}")
    a = data[key][()]
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"DROID {key} must be finite numeric data of shape {shape}")
    return a


def _stamps(a: np.ndarray, name: str) -> np.ndarray:
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError(f"DROID {name} requires nonnegative integer timestamps")
    # Duplicates remain evidence; timelines that need strict ordering reject them later.
    if np.any(a[1:] < a[:-1]):
        raise ValueError(f"DROID {name} clock moves backwards")
    return a


def official_intrinsics(entry: dict, resolution: tuple[int, int]) -> tuple:
    """Official cameraMatrix is [fx,cx,fy,cy], not DEMO2EVAL [fx,fy,cx,cy]."""
    if not isinstance(entry, dict):
        raise ValueError("DROID official camera intrinsics must be a JSON object")
    if (entry.get("width"), entry.get("height")) != resolution:
        raise ValueError("DROID official intrinsics dimensions disagree with native video")
    a = np.asarray(entry.get("cameraMatrix"), dtype=float)
    d = np.asarray(entry.get("distCoeffs", []), dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all() or min(a[[0, 2]]) <= 0:
        raise ValueError("DROID cameraMatrix requires finite [fx,cx,fy,cy] with positive focals")
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("DROID distortion coefficients must be finite")
    return tuple(a[[0, 2, 1, 3]]), tuple(d)


class DroidRawAdapter:
    name = "droid-raw-1"
    arm = "panda"
    state_clock = "observation/timestamp/robot_state/read_end"
    action_clock = "observation/timestamp/control/control_start"

    def read(
        self,
        root: Path,
        bindings: DroidBindings | None = None,
    ) -> EvidenceBundle:
        root = root.resolve(strict=True)
        bindings = bindings or DroidBindings()
        intrinsics_path = bindings.intrinsics_path
        metadata = tuple(root.glob("metadata_*.json"))
        if len(metadata) != 1:
            raise ValueError("DROID requires exactly one original metadata_UUID.json")
        meta_path = metadata[0]
        meta = json.loads(meta_path.read_text())
        if not isinstance(meta, dict):
            raise ValueError("DROID metadata must be a JSON object")
        episode = meta.get("uuid")
        if not isinstance(episode, str) or meta_path.name != f"metadata_{episode}.json":
            raise ValueError("DROID UUID must match original metadata filename")
        if not isinstance(meta.get("current_task"), str):
            raise ValueError("DROID metadata requires current_task text")
        serials = [meta.get(f"{role}_cam_serial") for role in ("wrist", "ext1", "ext2")]
        if (
            any(not isinstance(s, str) or not s.isdecimal() for s in serials)
            or len(set(serials)) != 3
        ):
            raise ValueError("DROID metadata must name three distinct exact camera serial IDs")
        unknown = set(bindings.camera_offsets_s) - set(serials)
        if unknown:
            raise ValueError(
                f"DROID camera_offsets_s has unknown camera serials: {sorted(unknown)}"
            )
        path = root / "trajectory.h5"
        files = [path, meta_path]
        streams, sensors, relations, missing = [], [], {}, []
        names = bindings.joints or tuple(f"panda/column{i}" for i in range(7))
        gripper_unit = (
            f"normalized_{bindings.gripper_direction}"
            if bindings.gripper_direction
            else "normalized_unknown_direction"
        )
        intrinsics = None
        if intrinsics_path is not None:
            intrinsics_path = intrinsics_path.resolve(strict=True)
            official = json.loads(intrinsics_path.read_text())
            if not isinstance(official, dict):
                raise ValueError("DROID official intrinsics must be an episode-keyed JSON object")
            intrinsics = official.get(episode)
            if not isinstance(intrinsics, dict):
                raise ValueError("DROID official intrinsics lack the exact episode UUID")
            files.append(intrinsics_path)
        with h5py.File(path, "r") as data:
            key = "observation/robot_state/joint_positions"
            if key not in data or data[key].ndim != 2 or data[key].shape[1] != 7:
                raise ValueError("DROID observation joint_positions must be Nx7")
            n = len(data[key])
            if n == 0 or meta.get("trajectory_length") != n:
                raise ValueError("DROID trajectory_length must match nonempty measured state")
            for source, prefix, qkey, timekey in (
                ("state", "observation/robot_state", "joint_positions", self.state_clock),
                ("action", "action", "joint_position", self.action_clock),
            ):
                t = _stamps(_array(data, timekey, (n,)), timekey)
                claim = Claim(
                    kind="measured",
                    source=f"{path}#{timekey}",
                    note=(
                        "Host Unix milliseconds (epoch/robot-seconds corroboration); "
                        "read_end is feedback receipt, control_start "
                        "is a control-call boundary, neither is hardware actuation time."
                    ),
                )
                for suffix, field, channels, unit, shape in (
                    (source, qkey, names, bindings.joint_unit or "unknown", (n, 7)),
                    (f"gripper_{source}", "gripper_position", ("gripper0",), gripper_unit, (n,)),
                ):
                    field_key = f"{prefix}/{field}"
                    a = _array(data, field_key, shape)
                    if field == "gripper_position" and (np.any(a < 0) or np.any(a > 1)):
                        raise ValueError("DROID normalized gripper values must lie in [0,1]")
                    stream_name = f"panda/{suffix}"
                    relations[stream_name] = Claim(
                        kind="measured",
                        source=f"{path}#{field_key}",
                        note=(
                            "Measured feedback."
                            if source == "state"
                            else "Recorded reference; next-state and wire-command "
                            "semantics. Execution and servo timing unverified."
                        ),
                    )
                    streams.append(
                        StreamSpec(
                            name=stream_name,
                            kind=source,
                            resource=path,
                            samples=n,
                            channels=channels,
                            unit=unit,
                            dataset_key=field_key,
                            provenance=relations[stream_name],
                            timestamps=path,
                            clock=ClockSpec(name=timekey, unit="unix_ms", provenance=claim),
                        )
                    )
                if bindings.provenance:
                    relations[f"panda/{source}/bindings"] = bindings.provenance
                # Preserve the source clock; do not synthesize a uniform sampling frequency.
                if np.any(np.diff(t) == 0):
                    missing.append(f"strict {source} timestamp ordering")
            skip = "observation/timestamp/skip_action"
            if skip not in data or data[skip].shape != (n,) or data[skip].dtype.kind != "b":
                raise ValueError("DROID requires a boolean skip_action validity stream")

            skipped = int(np.count_nonzero(data[skip][()]))
            if skipped:
                missing.append(
                    f"issued timeline excludes {skipped} skipped rows; raw references preserved"
                )

            def preserve(key: str, ds):
                if not isinstance(ds, h5py.Dataset):
                    return
                if not key.startswith(("observation/timestamp/", "observation/camera_extrinsics/")):
                    return
                pose = key.startswith("observation/camera_extrinsics/")
                if pose:
                    _array(data, key, (n, 6))
                if key.endswith("robot_timestamp_seconds"):
                    unit = "unix_s"
                elif key.endswith("robot_timestamp_nanos"):
                    unit = "ns_component"
                elif key.endswith("skip_action"):
                    unit = "bool"
                elif key.rsplit("/", 1)[-1] in {
                    "read_start",
                    "read_end",
                    "step_start",
                    "step_end",
                    "policy_start",
                    "sleep_start",
                    "control_start",
                } or key.endswith(
                    ("_estimated_capture", "_frame_received", "_read_start", "_read_end")
                ):
                    unit = "unix_ms"
                else:
                    unit = "unknown"
                streams.append(
                    StreamSpec(
                        name=key,
                        kind="other",
                        resource=path,
                        samples=len(ds),
                        dataset_key=key,
                        unit="translation_m+euler_xyz_rad" if pose else unit,
                        provenance=Claim(
                            kind="estimated"
                            if pose or key.endswith("_estimated_capture")
                            else "measured",
                            source=f"{path}#{key}",
                            note=(
                                "Source camera pose/offset estimate, not accepted calibration. "
                                "Wrist gripper_offset is relative to gripper; no static wrist pose."
                                if pose
                                else "Original timestamp/validity field; raw values retained."
                            ),
                        ),
                    )
                )

            data.visititems(preserve)
            for role, serial in zip(("wrist", "ext1", "ext2"), serials, strict=True):
                video = root / f"recordings/MP4/{serial}.mp4"
                stamps = root / f"recordings/MP4/{serial}_timestamps.json"
                info = video_info(video)
                resolution = (int(info["width"]), int(info["height"]))
                count = int(info["nb_frames"])
                if min(resolution) <= 0 or count <= 0:
                    raise ValueError("DROID video needs positive native dimensions and frame count")
                received_key = f"observation/timestamp/cameras/{serial}_frame_received"
                capture_key = f"observation/timestamp/cameras/{serial}_estimated_capture"
                capture = _stamps(_array(data, capture_key, (n,)), capture_key)
                if bindings.camera_clock == "hdf_estimated_capture_prefix":
                    if count > n:
                        raise ValueError("DROID video exceeds available HDF capture timestamps")
                    t = capture[:count]
                    timestamp_resource, clock_key = path, capture_key
                    relations[f"{serial}/frame_alignment"] = bindings.provenance
                    claim = Claim(
                        kind="estimated",
                        source=f"{path}#{capture_key}",
                        note=f"Explicit sourced row-zero video/HDF prefix binding; {n - count} "
                        "unpaired raw rows retained. Estimated capture Unix ms; no hardware sync.",
                    )
                else:
                    if not stamps.is_file():
                        raise ValueError(
                            "DROID missing sidecar; explicit sourced camera_clock required"
                        )
                    t = _stamps(np.asarray(json.loads(stamps.read_text())), str(stamps))
                    received = _stamps(_array(data, received_key, (n,)), received_key)
                    if len(t) > n or not np.array_equal(t, received[: len(t)]):
                        raise ValueError(
                            "DROID sidecar must match frame_received prefix; mapping unsupported"
                        )
                    timestamp_resource, clock_key = stamps, received_key
                    claim = Claim(
                        kind="measured",
                        source=str(stamps),
                        note=f"Unix ms received prefix: {len(t)} timestamps / {count} frames. "
                        "Capture estimates remain separate; no hardware sync or MP4 PTS mapping.",
                    )
                offset = bindings.camera_offsets_s.get(serial, 0)
                clock_claim = claim
                if offset != 0:
                    clock_claim = Claim(
                        kind="estimated",
                        source=bindings.provenance.source,
                        note=f"Declared camera mapping adds {offset} seconds "
                        "after epoch subtraction. "
                        "SDK image time is not measured exposure. Raw timestamps retained. "
                        + claim.note,
                    )
                    relations[f"{serial}/clock_mapping"] = bindings.provenance
                projection, distortion = None, ()
                if intrinsics is not None:
                    if serial not in intrinsics:
                        raise ValueError(f"DROID official intrinsics missing serial {serial}")
                    projection, distortion = official_intrinsics(intrinsics[serial], resolution)
                    relations[f"{serial}/intrinsics"] = Claim(
                        kind="estimated",
                        source=f"{intrinsics_path}#{episode}/{serial}",
                        note="Official source parameters reordered [fx,cx,fy,cy] to [fx,fy,cx,cy]; "
                        "native dimensions checked, no projection/calibration acceptance.",
                    )
                sensors.append(
                    SensorSpec(
                        name=serial,
                        kind="rgb",
                        resolution=resolution,
                        intrinsics=projection,
                        distortion=distortion,
                        model="opencv" if projection else "unknown",
                        provenance=claim,
                    )
                )
                streams.append(
                    StreamSpec(
                        name=serial,
                        kind="rgb",
                        resource=video,
                        samples=count,
                        unit="rgb_uint8",
                        timestamps=timestamp_resource,
                        clock=ClockSpec(
                            name=clock_key,
                            unit="unix_ms",
                            offset_s=offset,
                            provenance=clock_claim,
                        ),
                        provenance=claim,
                    )
                )
                files.append(video)
                if stamps.is_file():
                    files.append(stamps)
                if count != len(t):
                    missing.append(
                        f"{serial}: complete video frame timestamp association ({count}/{len(t)})"
                    )
                pose_key = f"{role}_cam_extrinsics"
                pose = np.asarray(meta.get(pose_key), dtype=float)
                if pose.shape != (6,) or not np.isfinite(pose).all():
                    raise ValueError(f"DROID metadata requires finite 6D {pose_key}")
                relations[f"{serial}/metadata_pose"] = Claim(
                    kind="estimated",
                    source=f"{meta_path}#{pose_key}",
                    note="Translation metres + Euler xyz radians; raw values retained in metadata. "
                    "External camera-to-base estimate; wrist entry is a sampled pose, not a mount. "
                    "No automatic acceptance or replacement with post-hoc GT/Pred annotations.",
                )
        missing.extend(
            (
                "independent hardware camera synchronization",
                "verified camera calibration and wrist mount",
                "hardware actuation timestamps and sampled wire commands",
                "Robotiq physical width mapping",
                "robot model admission",
                "depth",
                "contact forces",
                "measured object physics",
            )
        )
        if not bindings.joints or not bindings.joint_unit or not bindings.gripper_direction:
            missing.append("source-backed joint names/radian units/gripper direction bindings")
        return EvidenceBundle(
            episode=episode,
            root=root,
            task_description=meta["current_task"],
            arms=(self.arm,),
            joints_per_arm={self.arm: names},
            streams=tuple(streams),
            sensors=tuple(sensors),
            source_files=tuple(files),
            missing=tuple(missing),
            adapter=self.name,
            source_relations=relations,
        )

    @staticmethod
    def raw(stream: StreamSpec) -> np.ndarray:
        """Return original numeric fields without unit/direction conversion or source mutation."""
        if stream.dataset_key:
            with h5py.File(stream.resource, "r") as data:
                return data[stream.dataset_key][()]
        raise ValueError("DROID raw() requires an HDF dataset stream")

    @staticmethod
    def camera_stamps(stream: StreamSpec, *, require_complete: bool = True) -> np.ndarray:
        if stream.clock.name.endswith("_estimated_capture"):
            with h5py.File(stream.timestamps, "r") as data:
                t = _stamps(data[stream.clock.name][()], stream.clock.name)[: stream.samples]
        else:
            t = _stamps(
                np.asarray(json.loads(stream.timestamps.read_text())), str(stream.timestamps)
            )
        if require_complete and len(t) != stream.samples:
            raise ValueError(
                "DROID video/timestamp count mismatch; complete camera timing unsupported"
            )
        return t

    def timeline(
        self, bundle: EvidenceBundle, arm: str, source: str, gripper_source: str | None = None
    ) -> CommandTimeline:
        if arm != self.arm or source not in {"state", "action"}:
            raise ValueError(
                "DROID supports panda state/action only, not wire or inferred commands"
            )
        if gripper_source not in {None, source}:
            raise ValueError("DROID mixed feedback/reference gripper timelines are unsupported")
        streams = {s.name: s for s in bundle.streams}
        joint, grip = streams[f"panda/{source}"], streams[f"panda/gripper_{source}"]
        if joint.unit != "rad" or any(n.startswith("panda/column") for n in joint.channels):
            raise ValueError(
                "DROID timeline requires source-backed seven-joint names and radian units"
            )
        if grip.unit not in {"normalized_opening", "normalized_closure"}:
            raise ValueError("DROID timeline requires explicit normalized gripper direction")
        with h5py.File(joint.resource, "r") as data:
            stamps = _stamps(data[joint.clock.name][()], joint.clock.name)
            keep = ~data["observation/timestamp/skip_action"][()] if source == "action" else None
            initial_stamp = int(data[self.state_clock][0])
            initial_q = data["observation/robot_state/joint_positions"][0]
            initial_g = data["observation/robot_state/gripper_position"][0]
            terminal_stamp = max(int(stamps[-1]), int(data[self.state_clock][-1]))
        if np.any(np.diff(stamps) <= 0):
            raise ValueError("DROID timeline timestamps must increase strictly")
        q, g = self.raw(joint), self.raw(grip)
        if grip.unit == "normalized_closure":
            g = 1.0 - g  # Explicit derived opening coordinate; original closure remains read-only.
        values = np.column_stack((q, g))
        if source == "action":
            stamps, values = stamps[keep], values[keep]
            if not len(stamps):
                raise ValueError("DROID recording has no issued action references")
            if len(stamps) and initial_stamp >= stamps[0]:
                raise ValueError(
                    "DROID initial measured state must precede the first issued reference"
                )
            if grip.unit == "normalized_closure":
                initial_g = 1.0 - initial_g
            values = np.vstack((np.r_[initial_q, initial_g], values))
            stamps = np.r_[initial_stamp, stamps]
            if terminal_stamp > stamps[-1]:
                # Preserve the final skipped/feedback interval by holding the last issued
                # target. This is not another command and does not alter the raw actions.
                stamps = np.r_[stamps, terminal_stamp]
                values = np.vstack((values, values[-1]))
            source = "action_with_measured_initial_and_terminal_hold"
        origin = unix_ns(stamps[0], "unix_ms")
        times = np.broadcast_to(
            clock_seconds(stamps, "unix_ms", origin)[:, None], values.shape
        ).copy()
        return CommandTimeline(
            times,
            values,
            (*joint.channels, *grip.channels),
            source,
            origin,
            ("rad",) * 7 + ("normalized_opening",),
        )
