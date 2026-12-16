from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from demo2eval.domain.contracts import Claim, ClockSpec, EvidenceBundle, SensorSpec, StreamSpec
from demo2eval.domain.recording import HdfBindings
from demo2eval.domain.time import CommandTimeline


class MissingTimingError(ValueError):
    pass


def _text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class RoboDojoHdf5Adapter:
    name = "robodojo-hdf5-1"

    def read(self, path: Path, bindings: HdfBindings | None = None) -> EvidenceBundle:
        path = path.resolve()
        bindings = bindings or HdfBindings()
        streams, sensors, joints = [], [], {}
        relations = {}
        extra_files = []
        with h5py.File(path, "r") as data:
            if not {"vision", "state", "action", "instruction"} <= data.keys():
                raise ValueError(
                    "not a RoboDojo recording: vision/state/action/instruction required"
                )
            arms = tuple(
                key.removesuffix("_arm_joint_states")
                for key in data["state"]
                if key.endswith("_arm_joint_states")
            )
            if not arms:
                raise ValueError("recording contains no declared arm state arrays")
            stored_rate = (
                float(data["additional_info/frequency"][()])
                if "additional_info/frequency" in data
                else None
            )
            if stored_rate is not None and (not np.isfinite(stored_rate) or stored_rate <= 0):
                raise ValueError("recorded frequency must be positive and finite")

            def clock(name: str) -> ClockSpec | None:
                estimate = bindings.stream_rates.get(name, bindings.rate_estimate)
                if stored_rate is not None and estimate is not None:
                    raise ValueError(
                        "recorded frequency already exists; a rate estimate cannot replace it"
                    )
                if stored_rate is not None and estimate is None:
                    return ClockSpec(
                        name="declared_uniform_rate",
                        unit="relative_s",
                        frequency_hz=stored_rate,
                        provenance=Claim(
                            kind="derived",
                            source=f"{path}#additional_info/frequency",
                            note=(
                                "Uniform index clock; capture jitter and inter-camera delay "
                                "are unknown."
                            ),
                        ),
                    )
                if estimate is None:
                    return None
                if not estimate.evidence.is_file():
                    raise ValueError("frequency estimate evidence is missing")
                extra_files.append(estimate.evidence.resolve())
                return ClockSpec(
                    name="estimated_uniform_rate",
                    unit="relative_s",
                    frequency_hz=estimate.hz,
                    provenance=estimate.provenance,
                )

            for arm in arms:
                observed = data[f"state/{arm}_arm_joint_states"]
                if observed.ndim != 2 or observed.shape[1] < 1:
                    raise ValueError("joint arrays need an explicit sample and channel dimension")
                width = observed.shape[1]
                names = bindings.joints.get(arm, tuple(f"{arm}/column{i}" for i in range(width)))
                if len(names) != width:
                    raise ValueError("joint binding contradicts the recorded channel count")
                joints[arm] = names
                for source in ("state", "action"):
                    for suffix, label, channels, unit in [
                        ("arm_joint_states", source, names, bindings.joint_unit),
                        ("ee_joint_states", "gripper_" + source, None, bindings.gripper_unit),
                    ]:
                        key = f"{source}/{arm}_{suffix}"
                        if key not in data:
                            raise ValueError("missing explicit control/state stream: " + key)
                        array = data[key]
                        if array.ndim != 2 or array.shape[1] < 1:
                            raise ValueError("state/action arrays must be sample-by-channel")
                        selected_channels = channels or tuple(
                            f"gripper{i}" for i in range(array.shape[1])
                        )
                        if array.shape[1] != len(selected_channels):
                            raise ValueError("state/action channel identities disagree")
                        stream_name = f"{arm}/{label}"
                        relationship = None
                        reference = f"state/{arm}_{suffix}"
                        if source == "action" and reference in data:
                            observed_state = data[reference]
                            if (
                                array.shape == observed_state.shape
                                and len(array) > 1
                                and np.array_equal(array[:-1], observed_state[1:])
                            ):
                                relationship = Claim(
                                    kind="derived",
                                    source=f"{path}#{reference}",
                                    note="Exact stored identity: action[t] == state[t+1] for all "
                                    "nonterminal rows. Independent motor-command origin is "
                                    "not established; preserve as a future-state label.",
                                )
                                relations[stream_name] = relationship
                        streams.append(
                            StreamSpec(
                                name=stream_name,
                                kind=source,
                                resource=path,
                                samples=len(array),
                                channels=selected_channels,
                                unit=unit or "unknown",
                                frame=f"{arm}_base",
                                dataset_key=key,
                                clock=clock(stream_name),
                                provenance=relationship
                                or Claim(
                                    kind="measured",
                                    source=f"{path}#{key}",
                                    note=(
                                        "Recorded values; channel/unit bindings are separate "
                                        "from measurement."
                                    ),
                                ),
                            )
                        )
            if not bindings.encoded_color.keys() <= data["vision"].keys():
                raise ValueError("encoded color binding names an absent camera")
            for camera in data["vision"]:
                key = f"vision/{camera}/colors"
                colors = data[key]
                shape = tuple(int(x) for x in data[f"vision/{camera}/shape"][()])
                if len(shape) != 3 or shape[2] != 3 or min(shape) <= 0:
                    raise ValueError("camera must declare a positive HWC RGB shape")
                claim = Claim(
                    kind="measured",
                    source=f"{path}#{key}",
                    note="Image identity/resolution only; camera calibration is absent.",
                )
                color = bindings.encoded_color.get(camera)
                if color:
                    if colors.ndim == 4 or not color.evidence.is_file():
                        raise ValueError(
                            "encoded color binding needs encoded frames and source evidence"
                        )
                    extra_files.append(color.evidence.resolve())
                sensors.append(
                    SensorSpec(
                        name=camera, kind="rgb", resolution=(shape[1], shape[0]), provenance=claim
                    )
                )
                streams.append(
                    StreamSpec(
                        name=camera,
                        kind="rgb",
                        resource=path,
                        samples=len(colors),
                        unit="rgb_uint8",
                        clock=clock(camera),
                        dataset_key=key,
                        provenance=color.provenance if color else claim,
                        decoded_color_order="BGR" if color and color.order == "BGR" else None,
                    )
                )
            instruction = _text(data["instruction"][()])
        if set(bindings.joints) - set(arms):
            raise ValueError("joint mapping names an arm absent from the recording")
        identity = bindings.episode or "/".join(path.parts[-4:]).removesuffix(path.suffix)
        missing = [
            "camera calibration",
            "shared arm-base transform",
            "independent camera timestamps",
            "depth",
            "contact forces",
            "measured object physics",
            "independent motor command logs",
        ]
        if any(s.clock is None for s in streams):
            missing.append("recording frequency")
        if not bindings.joints:
            missing.append("hardware joint-name mapping")
        if not bindings.joint_unit or not bindings.gripper_unit:
            missing.append("explicit joint/gripper units")
        return EvidenceBundle(
            episode=identity,
            root=path,
            task_description=instruction,
            arms=arms,
            joints_per_arm=joints,
            streams=tuple(streams),
            sensors=tuple(sensors),
            missing=tuple(missing),
            source_files=(path, *dict.fromkeys(extra_files)),
            adapter=self.name,
            source_relations=relations,
        )

    def frame(self, bundle: EvidenceBundle, camera: str, index: int) -> np.ndarray:
        stream = next((s for s in bundle.streams if s.name == camera and s.kind == "rgb"), None)
        if stream is None or not 0 <= index < stream.samples:
            raise ValueError("camera identity or frame index is outside this recording")
        with h5py.File(stream.resource, "r") as data:
            source = data[stream.dataset_key]
            return self._pixels(bundle, stream, source[index], source.attrs.get("color_order"))

    @contextmanager
    def frames(self, bundle: EvidenceBundle, camera: str):
        stream = next(s for s in bundle.streams if s.name == camera and s.kind == "rgb")
        with h5py.File(stream.resource, "r") as data:
            source = data[stream.dataset_key]
            if len(source) != stream.samples:
                raise ValueError("source image count changed after recording admission")
            order = source.attrs.get("color_order")
            yield (self._pixels(bundle, stream, source[i], order) for i in range(len(source)))

    @staticmethod
    def _pixels(bundle: EvidenceBundle, stream: StreamSpec, raw, order) -> np.ndarray:
        if getattr(raw, "ndim", 0) == 3:
            if _text(order).upper() != "RGB" or raw.dtype != np.uint8:
                raise ValueError("uncompressed HDF images require explicit uint8 RGB pixels")
            pixels = np.asarray(raw)
        else:
            with Image.open(io.BytesIO(raw.tobytes())) as image:
                pixels = np.array(image if image.mode == "RGB" else image.convert("RGB"))
            if stream.decoded_color_order == "BGR":
                pixels = np.ascontiguousarray(pixels[..., ::-1])
        sensor = next(s for s in bundle.sensors if s.name == stream.name)
        if pixels.shape != (*sensor.resolution[::-1], 3):
            raise ValueError("decoded image dimensions disagree with source camera metadata")
        return pixels

    @staticmethod
    def times(stream: StreamSpec) -> np.ndarray:
        if stream.clock is None or stream.clock.frequency_hz is None:
            raise MissingTimingError(
                "missing frequency: supply sourced clock evidence before replay"
            )
        return np.arange(stream.samples, dtype=np.float64) / stream.clock.frequency_hz

    def timeline(
        self, bundle: EvidenceBundle, arm: str, source: str, gripper_source: str | None = None
    ) -> CommandTimeline:
        if source not in {"state", "action"}:
            raise ValueError("HDF5 has state/action arrays, not a sampled wire-command stream")
        gripper_source = gripper_source or source
        if gripper_source not in {"state", "action"}:
            raise ValueError("HDF5 gripper source must be explicitly state or action")
        streams = {s.name: s for s in bundle.streams}
        joint = streams[f"{arm}/{source}"]
        gripper = streams[f"{arm}/gripper_{gripper_source}"]
        if joint.unit not in {"rad", "deg"} or gripper.unit not in {
            "normalized_opening",
            "m",
            "mm",
        }:
            raise ValueError("replay requires explicit joint and gripper unit bindings")
        if any("/column" in name for name in joint.channels):
            raise ValueError("replay requires a source-backed hardware joint mapping")
        tq, tg = self.times(joint), self.times(gripper)
        if not np.array_equal(tq, tg):
            raise ValueError("different stream clocks require an explicit causal resampling plan")
        with h5py.File(joint.resource, "r") as data:
            q = data[joint.dataset_key][()].astype(float)
            g = data[gripper.dataset_key][()].astype(float)
        if joint.unit == "deg":
            q = np.deg2rad(q)
        if gripper.unit == "mm":
            g /= 1000
        positions = np.column_stack((q, g))
        if not np.isfinite(positions).all():
            raise ValueError("recording contains non-finite control/state values")
        return CommandTimeline(
            np.broadcast_to(tq[:, None], positions.shape).copy(),
            positions,
            (*joint.channels, *gripper.channels),
            source,
            0,
            ("rad",) * q.shape[1] + (("m" if gripper.unit == "mm" else gripper.unit),) * g.shape[1],
            "relative_s",
        )
