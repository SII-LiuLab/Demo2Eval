"""Episode-local camera handoff and measured overlap between inference and PhysX."""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import get_ident
from time import monotonic_ns

import numpy as np


def install_capture_phases(runtime, sensors, camera_names, phases, rate_hz):
    """Schedule each image stream against its own physical capture phase."""
    if set(phases) - set(camera_names):
        raise ValueError("Camera capture phase references an unknown sensor")
    resolved = {name: float(phases.get(name, 0.0)) for name in camera_names}
    if any(not math.isfinite(p) or not 0 <= p < 1 / rate_hz for p in resolved.values()):
        raise ValueError("Camera capture phases must lie inside one camera period")
    record = sensors.on_vision_snapshot
    sensors.on_vision_snapshot = None
    for native in camera_names.values():

        def extract(observations, native=native):
            selected = {
                index: {"vision": {native: obs["vision"][native]}}
                for index, obs in observations.items()
            }
            if record is not None:
                record(selected)
            return {index: obs["vision"][native]["color"] for index, obs in observations.items()}

        sensors.stream_extractors[f"camera.{native}.rgb"] = extract

    def reset_phase():
        for name, native in camera_names.items():
            runtime.stream_scheduler.register(
                f"camera.{native}.rgb", rate_hz, start_ts=resolved[name]
            )

    runtime.add_reset_handler(reset_phase)
    return resolved


class RequestAudit:
    """Bind native snapshot receipts to the request already prepared by ManiMux."""

    def __init__(self, runtime):
        if not hasattr(runtime, "_snapshot_audit") or not hasattr(
            runtime.adapter, "prepare_request"
        ):
            raise ValueError("Native timing audit needs ManiMux with snapshot and adapter receipts")
        self.requests = {}
        self.first_frames = {}
        prepare = runtime.adapter.prepare_request

        def prepare_with_receipt(request):
            prepared = prepare(request)
            self.requests[prepared.request_seq] = {
                "policy_snapshot_id": len(runtime._snapshot_audit) - 1,
                "request_simulation_s": (runtime._timeline_now_ns - runtime._timeline_origin_ns)
                * 1e-9,
            }
            if prepared.request_seq == 1:
                self.first_frames = {
                    name: np.array(frame.data, copy=True, order="C")
                    for name, frame in prepared.observation.frames.items()
                }
            return prepared

        runtime.adapter.prepare_request = prepare_with_receipt

    def attach(self, result):
        events = result["audit"]["manimux_events"]
        for event in events:
            if event["kind"] == "inference_submitted":
                event.update(self.requests[event["request_seq"]])
        if self.first_frames:
            events.append(
                {
                    "kind": "first_policy_camera_payloads",
                    "request_seq": 1,
                    "frames": {
                        name: {
                            "sha256": sha256(frame).hexdigest(),
                            "shape": list(frame.shape),
                            "dtype": str(frame.dtype),
                        }
                        for name, frame in self.first_frames.items()
                    },
                }
            )


def audit_synchronous(result):
    """Check the physical clock around each committed synchronous response."""
    events = result["audit"]["manimux_events"]
    waits = {e["request_seq"]: e for e in events if e["kind"] == "synchronous_inference_wait"}
    delivered = [e["request_seq"] for e in events if e["kind"] == "virtual_response"]
    valid = sum(
        seq in waits
        and waits[seq]["simulation_before_wait_s"] == waits[seq]["simulation_after_wait_s"]
        and waits[seq]["response_delay_ns"] == 0
        and waits[seq]["measured_delay_ns"] > 0
        for seq in delivered
    )
    return {
        "completed_inferences": len(delivered),
        "frozen_waits": valid,
        "passed": len(delivered) == valid > 0,
    }


class CameraDelivery:
    """The Kit owner renders. Three bounded workers own the RGB packet handoff."""

    def __init__(self, runtime, stream_names):
        self.runtime = runtime
        self._capture = runtime._capture
        self._deliver = runtime._deliver_pending_streams
        self.owner = get_ident()
        self.workers = {
            name: ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
            for name in stream_names
        }
        self.queues = {name: deque() for name in stream_names}
        self.ticks = {name: {} for name in stream_names}
        self.delivered = {name: 0 for name in stream_names}
        self.thread_ids = {name: set() for name in stream_names}
        self.late = {name: 0 for name in stream_names}
        for name in stream_names:
            producer = runtime._producers[name]
            # Two exposure deadlines can land on one physics tick. Reuse that
            # tick's real render fence, while preserving each exposure timestamp.
            runtime._producers[name] = lambda stream, _, producer=producer: producer(
                stream, runtime.clock.now()
            )
        runtime._capture = self.capture
        runtime._deliver_pending_streams = self.deliver
        runtime.add_reset_handler(self.reset)
        runtime.add_close_handler(self.close)

    @staticmethod
    def _frame(packet, copies):
        for pixels in copies.values():
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
                raise ValueError("Each camera must deliver an owned uint8 RGB frame")
        return replace(packet, payload=copies), get_ident()

    def capture(self, name, capture_ts):
        packet = self._capture(name, capture_ts)
        if packet is None or name not in self.workers:
            return packet
        if self.runtime._pending_stream_packets[name].pop() is not packet:
            raise RuntimeError("Native camera pending-packet order changed")
        pending = self.queues[name]
        if len(pending) >= 3:
            raise RuntimeError(f"{name}: bounded camera queue overflow")
        # Copy before the next Kit render can reuse the annotator memory.
        frames = {
            index: np.array(frame, copy=True, order="C") for index, frame in packet.payload.items()
        }
        metadata = replace(packet, payload=None)
        self.ticks[name][packet.seq] = self.runtime.clock.now()
        pending.append((metadata, self.workers[name].submit(self._frame, metadata, frames)))
        return packet

    def deliver(self, now):
        for name, pending in self.queues.items():
            while pending and pending[0][0].available_ts <= now:
                packet, future = pending[0]
                if not future.done():
                    # Leave the last causally available image visible and never
                    # block the physical clock waiting on a camera worker.
                    break
                pending.popleft()
                record, identity = future.result()
                self.thread_ids[name].add(identity)
                self.delivered[name] += 1
                if packet.available_ts < now - self.runtime.physics_dt - 1e-9:
                    self.late[name] += 1
                    record = replace(record, available_ts=now)
                self.runtime._pending_stream_packets[name].append(record)
        return self._deliver(now)

    def reset(self):
        for name, pending in self.queues.items():
            for _, future in pending:
                future.cancel()
            pending.clear()
            self.ticks[name].clear()
            self.delivered[name] = self.late[name] = 0
            self.thread_ids[name].clear()

    def close(self):
        for worker in self.workers.values():
            worker.shutdown(wait=True, cancel_futures=True)

    def proof(self):
        identities = set().union(*self.thread_ids.values())
        independent = (
            len(identities) == len(self.workers)
            and self.owner not in identities
            and all(len(ids) == 1 for ids in self.thread_ids.values())
        )
        return {
            "independent_workers": independent,
            "expected_workers": len(self.workers),
            "delivered_frames": self.delivered.copy(),
            "late_frames": self.late.copy(),
        }


class PhysicalStepIntervals:
    def __init__(self, environment):
        self.environment = environment
        self.rows = []
        self._step = environment.sim_step
        environment.sim_step = self.step

    def step(self, *args, **kwargs):
        before = self.environment.elapsed_s
        start = monotonic_ns()
        result = self._step(*args, **kwargs)
        end = monotonic_ns()
        if self.environment.elapsed_s > before:
            self.rows.append((start, end))
        return result


def audit_continuous(result, clock, delivery, physics_dt_s):
    """Verify the exact RGB observations and native wall-clock steps of scored requests."""
    events = result["audit"]["manimux_events"]
    snapshots = result["audit"]["snapshots"]
    rows = np.asarray(clock.rows, dtype=np.int64).reshape(-1, 2)
    requests = {row["request_seq"]: row for row in events if row["kind"] == "inference_submitted"}
    responses = {row["request_seq"]: row for row in events if row["kind"] == "inference_response"}
    delivered = [row for row in events if row["kind"] == "virtual_response"]
    model_steps = []
    image_skew = []
    source_skew = []
    invalid_inputs = 0
    for decision in delivered:
        seq = decision["request_seq"]
        request, response = requests[seq], responses[seq]
        snapshot = snapshots[request["policy_snapshot_id"]]
        cameras = [p for p in snapshot["selections"] if p["stream"] in delivery.workers]
        captures = [p["capture_ts"] for p in cameras if p["seq"] is not None]
        if (
            len(captures) != len(delivery.workers)
            or any(p["available_ts"] > snapshot["snapshot_ts"] + 1e-9 for p in cameras)
            or abs(snapshot["snapshot_ts"] - request["request_simulation_s"]) > 1e-8
        ):
            invalid_inputs += 1
            continue
        actual = [delivery.ticks[p["stream"]][p["seq"]] for p in cameras]
        if any(
            not 0 <= real - ideal + 1e-9 <= physics_dt_s + 2e-9
            for real, ideal in zip(actual, captures, strict=True)
        ):
            invalid_inputs += 1
        image_skew.append((max(captures) - min(captures)) * 1000)
        source_skew.append((max(actual) - min(actual)) * 1000)
        end = response["finished_time_ns"]
        start = end - round(response["inference_ms"] * 1_000_000)
        if start < request["request_wall_ns"] - 1_000_000 or end <= start:
            raise ValueError("Policy compute interval is outside the shared monotonic clock")
        first = np.searchsorted(rows[:, 1], start, side="right")
        last = np.searchsorted(rows[:, 0], end, side="left")
        model_steps.append(int(max(0, last - first)))

    cameras = delivery.proof()
    waits = sum(row["kind"] == "synchronous_inference_wait" for row in events)
    report = {
        **cameras,
        "completed_inferences": len(delivered),
        "explicit_inference_waits": waits,
        "invalid_policy_inputs": invalid_inputs,
        "inferences_with_native_step_overlap": sum(n > 0 for n in model_steps),
        "min_overlap_steps": min(model_steps, default=0),
        "min_native_camera_skew_ms": min(source_skew, default=0.0),
        "median_camera_skew_ms": float(np.median(image_skew)) if image_skew else None,
        "executed_physics_steps": len(rows),
    }
    report["passed"] = bool(
        cameras["independent_workers"]
        and delivered
        and not waits
        and not invalid_inputs
        and report["min_overlap_steps"] > 0
        and report["min_native_camera_skew_ms"] > 0
        and not any(cameras["late_frames"].values())
    )
    return report
