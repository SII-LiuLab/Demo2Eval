"""Bind an installed DEMO2EVAL scene to the existing AsyncSim/ManiMux evaluator.

Isaac stays on the calling thread. A CPU controller owns inference and the action
timeline; it advances the simulator only to declared control/response events.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from copy import deepcopy
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field, model_serializer, model_validator

from demo2eval.domain.contracts import Contract, SceneSpec
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.process import spawn_process, terminate_process


class AsyncEvaluation(Contract):
    version: Literal["asyncsim-evaluation-1"] = "asyncsim-evaluation-1"
    source: Path
    controller_python: Path
    manimux_source: Path | None = None
    algorithm: Literal["serial", "async", "rtc"] = "serial"
    response_timing: Literal["fixed", "synchronous_wait"] = "fixed"
    response_delay_frames: Literal[0, 1] = 0
    response_delay_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    camera_delay_frames: Literal[0, 1] = 0
    camera_delay_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    camera_capture_phase_s: dict[str, float] = Field(default_factory=dict)
    command_delay_frames: Literal[0, 1] = 0
    command_delay_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    control_hz: float = Field(default=100, gt=0, allow_inf_nan=False)
    chunk_steps: int = Field(default=32, gt=0)
    refill_threshold_s: float = Field(default=0.4, ge=0, allow_inf_nan=False)
    rtc_beta: float = Field(default=10, gt=0, allow_inf_nan=False)
    timeout_s: float = Field(default=900, gt=0, allow_inf_nan=False)
    profile_physics: bool = False
    physics_threads: int | None = Field(default=None, ge=0, le=256)
    gpu_override: Literal[-1, 0, 1] | None = None
    cache_snapshot_payloads: bool = False
    inference_only_vision: bool = False
    preview_interval_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    contact_subjects: tuple[str, ...] = ()
    yam_station_profile: Path | None = None
    audit_native_timing: bool = False
    # Validated by ManiMux's existing configuration loader, which owns executor semantics.
    executor: dict = Field(default_factory=lambda: {"type": "direct"})

    @model_serializer(mode="wrap")
    def serialize_delays(self, handler):
        # Old frozen batch snapshots must remain resumable with zero transport delay.
        values = handler(self)
        for name in ("camera_delay_frames", "command_delay_frames"):
            if not getattr(self, name):
                values.pop(name, None)
        if self.response_delay_s is None:
            values.pop("response_delay_s", None)
        if self.command_delay_s is None:
            values.pop("command_delay_s", None)
        for name in ("yam_station_profile", "camera_delay_s", "manimux_source"):
            if getattr(self, name) is None:
                values.pop(name, None)
        if not self.camera_capture_phase_s:
            values.pop("camera_capture_phase_s", None)
        if self.response_timing == "fixed":
            values.pop("response_timing", None)
        if not self.audit_native_timing:
            values.pop("audit_native_timing", None)
        return values

    @model_validator(mode="after")
    def supported_executor(self):
        if self.response_delay_s is not None and self.response_delay_frames:
            raise ValueError("declare response delay in seconds or frames, never both")
        if self.command_delay_s is not None and self.command_delay_frames:
            raise ValueError("declare command delay in seconds or frames, never both")
        if self.camera_delay_s is not None and self.camera_delay_frames:
            raise ValueError("declare camera delay in seconds or frames, never both")
        if self.executor.get("type", "direct") not in {"direct", "smooth"}:
            raise ValueError("the AsyncSim bridge supports only Direct and Smooth executors")
        if len(set(self.contact_subjects)) != len(self.contact_subjects):
            raise ValueError("contact subjects must be unique body identities")
        if self.uses_native_timing and (
            self.algorithm != "serial" or self.executor.get("type", "direct") != "direct"
        ):
            raise ValueError("Paired native timing uses ManiMux Serial with Direct execution")
        if self.response_timing == "synchronous_wait" and (
            self.response_seconds(1.0)
            or self.camera_seconds(1.0)
            or self.command_seconds(1.0)
            or self.camera_capture_phase_s
        ):
            raise ValueError("Synchronous wait needs zero simulated delay and aligned cameras")
        return self

    @property
    def uses_native_timing(self) -> bool:
        return self.audit_native_timing or self.response_timing == "synchronous_wait"

    def response_seconds(self, policy_hz: float) -> float:
        return (
            self.response_delay_s
            if self.response_delay_s is not None
            else self.response_delay_frames / policy_hz
        )

    def camera_seconds(self, policy_hz: float) -> float:
        return (
            self.camera_delay_s
            if self.camera_delay_s is not None
            else self.camera_delay_frames / policy_hz
        )

    def command_seconds(self, policy_hz: float) -> float:
        # Legacy frames always mean policy frames; seconds can identify a different clock.
        return (
            self.command_delay_s
            if self.command_delay_s is not None
            else self.command_delay_frames / policy_hz
        )


def read_configuration(path: Path) -> AsyncEvaluation:
    return AsyncEvaluation.model_validate(resolve_document(path)[0])


def controller_root(settings: AsyncEvaluation) -> Path:
    return settings.manimux_source or settings.source / "manimux"


def check_sources(settings: AsyncEvaluation) -> None:
    for root, entry, component in (
        (settings.source, "async_server/server.py", "AsyncSim"),
        (controller_root(settings), "manimux/runtime/asyncsim.py", "ManiMux"),
    ):
        if not (root / entry).is_file():
            raise ValueError(
                f"{component} source is missing {entry} under {root}. "
                "Initialize the recorded submodule or set its path in configs/local.yaml."
            )
    python = settings.controller_python
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(
            f"Controller Python is missing or not executable: {settings.controller_python}"
        )


def controller_environment(settings: AsyncEvaluation) -> dict[str, str]:
    libraries = [Path(__file__).resolve().parents[3], controller_root(settings), settings.source]
    pythonpath = [str(path) for path in libraries]
    if extra := os.environ.get("DEMO2EVAL_POLICY_LIBRARIES"):
        pythonpath.append(extra)
    return {**os.environ, "PYTHONPATH": os.pathsep.join(pythonpath)}


def probe_controller(settings: AsyncEvaluation) -> dict:
    """Import the configured sources in the isolated controller environment."""
    check_sources(settings)
    probe = subprocess.run(
        [
            str(settings.controller_python),
            "-c",
            "from async_benchmark.robodojo_runtime import build_robodojo_runtime\n"
            "from async_server.transport import WebSocketTransport\n"
            "from manimux.cli import load_config\n"
            "from manimux.runtime.asyncsim import AsyncSimRuntime",
        ],
        env=controller_environment(settings),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode:
        raise ValueError(f"Controller imports failed:\n{probe.stderr.strip()}")
    return {
        "asyncsim": str(settings.source),
        "manimux": str(controller_root(settings)),
        "controller_python": str(settings.controller_python),
        "imports": "ok",
    }


def source_inputs(settings: AsyncEvaluation) -> tuple[Path, ...]:
    """Freeze imported runtime code and the defaults merged by ManiMux's loader."""
    roots = [
        settings.source / path for path in ("async_runtime", "async_server", "async_benchmark")
    ]
    roots.append(controller_root(settings) / "manimux")
    runtime_files = tuple(
        path
        for directory in roots
        for path in directory.rglob("*")
        if path.suffix in {".py", ".yaml", ".yml"} and "__pycache__" not in path.parts
    )
    if settings.yam_station_profile is None:
        return runtime_files
    return (*runtime_files, settings.yam_station_profile.resolve(strict=True))


def controller_configuration(
    settings, endpoint, server_url, simulator_url, spec, directory, *, groups
):
    """One timing contract; no second interpolation or policy implementation."""
    if endpoint.control_hz is None or endpoint.target_interpolation != "direct":
        raise ValueError("AsyncSim requires an explicit source rate and direct target transport")
    rate = endpoint.control_hz
    layouts = {name: {"arm_dofs": width - 1, "gripper_dofs": 1} for name, width in groups.items()}
    native_cameras = {sensor.name: f"camera_{index}" for index, sensor in enumerate(spec.sensors)}
    inference = {
        "algorithm": settings.algorithm,
        "inference_schedule": "serial" if settings.algorithm == "serial" else "single_inflight",
        "chunk_policy_steps": settings.chunk_steps,
        "max_chunk_policy_steps": None if settings.algorithm == "rtc" else settings.chunk_steps,
        "refill_threshold_s": settings.refill_threshold_s,
        "max_plan_age_s": 2.0,
        "action_start_mode": (
            "first_step_when_ready" if settings.algorithm == "serial" else "drop_infer_latency"
        ),
        "blend_policy_steps": 0,
        "handoff": "blend",
    }
    if settings.algorithm == "rtc":
        inference["rtc"] = {
            "beta": settings.rtc_beta,
            "min_execute_policy_steps": settings.chunk_steps,
            "delay_buffer_size": 10,
            "initial_delay_policy_steps": None,
        }
    prompt = "task_prompt" if settings.uses_native_timing else "task"
    config = {
        "run": {
            prompt: endpoint.instruction,
            "output_dir": str(directory),
            "max_control_steps": int(np.ceil(spec.task.timeout_s * settings.control_hz)) + 1,
            "skip_unplanned_commands": False,
            "simulation_time_timeline": True,
        },
        "robot": {
            "type": "asyncsim",
            "control_hz": settings.control_hz,
            "group_dims": groups,
            "options": {
                "endpoint": simulator_url,
                "state_stream": "proprio.canonical_joint_state",
                "state_keys": {name: name for name in groups},
                "command_ttl_s": 1.0,
                "rpc_timeout_s": 180.0,
                "websocket_compression": None,
                "cache_snapshot_payloads": settings.cache_snapshot_payloads,
                "inference_only_vision": settings.inference_only_vision,
                "simulation_response_delay_s": settings.response_seconds(rate),
            },
        },
        "sensors": [
            {
                "name": "scene_cameras",
                "driver": "asyncsim",
                "options": {
                    "streams": {
                        name: f"camera.{native_cameras[name]}.rgb"
                        for name in endpoint.camera_map.values()
                    },
                },
            }
        ],
        "policy": {
            "worker": "xpolicylab_ws",
            "options": {"server": server_url, "action_format": "joint", "request_timeout_s": 60.0},
            "adapter": {
                "type": "manimux.policy_adapter.joint:JointAdapter",
                "group_layouts": layouts,
                "camera_map": endpoint.camera_map,
            },
            "action_dt_s": 1 / rate,
            "horizon_policy_steps": endpoint.max_chunk_steps,
            "timeout_s": 60.0,
            "startup_timeout_s": 120.0,
        },
        "inference": inference,
        "executor": deepcopy(settings.executor),
    }
    if settings.uses_native_timing:
        config["robot"]["options"].update(
            simulation_response_timing=settings.response_timing,
            simulation_warmup_before_start=True,
            simulation_max_realtime_factor=0.25,
        )
    return config


def stream_profile(settings, spec, native_names, policy_hz):
    from async_benchmark.profile_loader import (
        AsyncProfile,
        ClockProfile,
        CommandProfile,
        StreamProfile,
    )

    def stream(rate, delay_s=0.0):
        return StreamProfile(rate, 1000 * delay_s, 0.0, 0.0, 2, "drop_old")

    return AsyncProfile(
        1,
        "demo2eval-policy-evaluation",
        "independent camera, virtual inference and command delays; wall cost retained",
        ClockProfile("deterministic", 1.0, spec.physics_dt_s),
        CommandProfile(1000 * settings.command_seconds(policy_hz)),
        {
            "proprio.canonical_joint_state": stream(settings.control_hz),
            **{
                f"camera.{name}.rgb": stream(policy_hz, settings.camera_seconds(policy_hz))
                for name in native_names
            },
        },
    )


def _initial_readback(environment, output):
    from demo2eval.domain.contracts import read_contract
    from demo2eval.reconstruction.layout import LayoutCheck, audit_layout_check
    from demo2eval.simulation.audit import (
        asset_collision_boundaries,
        collision_cooking_settings,
        rigid_body_dynamics,
        rigid_ccd_settings,
        solver_settings,
    )

    observation = environment.observation()[0]
    physical = {
        "solver": solver_settings(environment.stage, environment.spec.solver),
        "rigid_ccd": rigid_ccd_settings(environment),
        "collision_cooking": collision_cooking_settings(environment),
        "asset_boundaries": asset_collision_boundaries(environment.stage, environment.spec),
        "rigid_dynamics": rigid_body_dynamics(environment),
    }
    if any(not value["valid"] for value in physical.values()):
        raise ValueError(f"native physical profile differs from its declared inputs: {physical}")
    actuators = environment.drive_contract()
    if any(not value["valid"] for value in actuators.values()):
        raise ValueError(f"native motor drives differ from their declared inputs: {actuators}")
    evidence = {
        "physical_profile": physical,
        "actuator_contract": actuators,
        "initial_body_poses": {
            name: {
                "position_m": body.position.tolist(),
                "quaternion_xyzw": body.quaternion_xyzw.tolist(),
            }
            for name, body in environment.bodies().items()
        },
        "initial_cameras": {
            name: {
                "intrinsic_matrix": view["intrinsic_matrix"].tolist(),
                "camera_to_world_m_xyzw": view["camera_to_world_m_xyzw"].tolist(),
                "resolution": list(view["color"].shape[1::-1]),
            }
            for name, view in observation["vision"].items()
        },
        "layout_check": None,
    }
    if reference := os.environ.get("DEMO2EVAL_LAYOUT_CHECK"):
        check = read_contract(Path(reference), LayoutCheck)
        result = audit_layout_check(environment.spec, check, evidence)
        (output.parent / "layout-check.yaml").write_text(yaml.safe_dump(result))
        if not result["accepted"]:
            raise ValueError("settled native layout failed its frozen projection tolerance")
        evidence["layout_check"] = result
    return evidence


def audit_timing(
    result,
    *,
    duration,
    physics_steps,
    physics_dt,
    policy_hz,
    servo_hz,
    camera_delay_s=0.0,
    command_delay_s=0.0,
    camera_phases=None,
):
    """Check observed cadence and causal packets, separately from task success."""
    metrics = result["asyncsim_metrics"]["runtime"]
    streams = metrics["streams"]
    cameras = {name: row for name, row in streams.items() if name.startswith("camera.")}
    expected_frames = int(np.floor((duration + 1e-9) * policy_hz)) + 1
    counts = {name: row["produced"] for name, row in cameras.items()}
    future_packets = sum(
        selection["capture_ts"] is not None
        and max(selection["capture_ts"], selection["available_ts"]) > snapshot["snapshot_ts"] + 1e-9
        for snapshot in result["audit"]["snapshots"]
        for selection in snapshot["selections"]
    )
    acks = [e for e in result["audit"]["manimux_events"] if e["kind"] == "command_ack"]
    slots = [e["control_slot"] for e in acks]
    missed_slots = sum(max(b - a - 1, 0) for a, b in zip(slots, slots[1:], strict=False))
    phase_error = max(
        (abs(e["issued_sim_ts"] - e["control_slot"] / servo_hz) for e in acks), default=0
    )
    expected_slots = int(np.floor((duration + 1e-9) * servo_hz))
    steps = result["asyncsim_result"]["result"]["evaluation_steps"]
    commands = metrics["commands"]
    ready = [e for e in result["audit"]["manimux_events"] if e["kind"] == "observation_ready"]
    startup_misses = {}
    startup_ready_s = ready[0]["sim_ts"] if ready else 0.0
    camera_delay_valid = True
    camera_phases = camera_phases or {}
    first_arrival = camera_delay_s + max(camera_phases.values(), default=0.0)
    if first_arrival:
        startup_misses = ready[0]["startup_stream_misses"] if len(ready) == 1 else {}
        samples = [
            selection
            for snapshot in result["audit"]["snapshots"]
            for selection in snapshot["selections"]
            if selection.get("stream", "").startswith("camera.")
        ]
        camera_delay_valid = bool(
            len(ready) == 1
            and first_arrival <= startup_ready_s + 1e-9
            and startup_ready_s <= first_arrival + 1 / servo_hz + 2 * physics_dt + 1e-9
            and samples
            and all(
                row["capture_ts"] is not None
                and row["available_ts"] is not None
                and abs(row["available_ts"] - row["capture_ts"] - camera_delay_s) < 1e-8
                and (
                    not camera_phases
                    or abs(
                        row["capture_ts"] - camera_phases[row["stream"]] - row["seq"] / policy_hz
                    )
                    <= 1e-7
                )
                for row in samples
            )
            and all(not n for name, n in startup_misses.items() if name not in cameras)
        )
    latency = commands.get("latency_s", {})
    command_delay_valid = not command_delay_s or bool(
        latency.get("count") == commands["applied"] > 0
        and latency.get("min") is not None
        and latency["min"] >= command_delay_s - 1e-9
        and latency.get("mean") is not None
        and command_delay_s - 1e-9 <= latency["mean"]
        and latency["p50"] >= command_delay_s - 1e-9
        and latency["max"] <= command_delay_s + physics_dt + 1e-8
    )
    pending_limit = int(np.ceil(command_delay_s * servo_hz)) + 1
    first_slot_limit = int(np.ceil(first_arrival * servo_hz)) + 1
    accepted = bool(
        metrics["ticks"] == physics_steps
        and cameras
        and acks
        and not future_packets
        and all(abs(count - expected_frames) <= 1 for count in counts.values())
        and camera_delay_valid
        and command_delay_valid
        and all(
            row["misses"] == startup_misses.get(name, 0) and row["injected_dropped"] == 0
            for name, row in streams.items()
        )
        and steps == int(np.floor((duration + 1e-9) * policy_hz))
        and all(a < b for a, b in zip(slots, slots[1:], strict=False))
        and missed_slots == 0
        and slots[0] <= first_slot_limit
        and (not first_arrival or acks[0]["issued_sim_ts"] >= startup_ready_s - 1e-9)
        and slots[-1] >= expected_slots - 1
        and phase_error < physics_dt + 1e-9
        and commands["expired"] == 0
        and 0 <= commands["submitted"] - commands["applied"] <= pending_limit
        and result["accepted_plans"] > 0
    )
    return {
        "accepted": accepted,
        "camera_frames": counts,
        "future_packets": future_packets,
        "servo_commands": len(acks),
        "missed_servo_slots": missed_slots,
        "first_servo_slot": slots[0] if slots else None,
        "last_servo_slot": slots[-1] if slots else None,
        "servo_phase_max_s": phase_error,
        "evaluation_steps": steps,
        "physics_steps": physics_steps,
        "camera_delay_valid": camera_delay_valid,
        "command_delay_valid": command_delay_valid,
        "observation_ready_s": startup_ready_s,
        "startup_stream_misses": startup_misses,
        "pending_commands": commands["submitted"] - commands["applied"],
    }


def bind_native_targets(environment, binding):
    """Reuse DEMO2EVAL's admitted target/transmission path, once per servo command.

    Repeating RoboDojo's teleoperation MetaControl on every physics tick adds
    state readbacks and a second gripper limiter. The implicit drive already holds
    the target between commands; task checks still run on every physical tick.
    """
    robots = environment.robot_manager.robot_list
    identities = {
        native.arm_name: spec.name
        for native, spec in zip(robots, environment.spec.robots, strict=True)
    }
    mapper = binding.actions.canonical_mapper
    clipping = environment.gripper_command_audit = {
        "stage": "native command delivery after timeline interpolation",
        "groups": {
            name: {
                "commands": 0,
                "clipped": 0,
                "minimum_requested": None,
                "maximum_requested": None,
            }
            for name in identities
        },
    }

    def apply(command):
        # Match the hardware command boundary: interpolate raw model rows first,
        # then saturate the delivered aperture. Never mutate the timeline/queued command.
        groups = {}
        for name, values in command.groups.items():
            requested = float(values[-1])
            opening = float(np.clip(requested, 0, 1))
            groups[name] = (*values[:-1], opening)
            row = clipping["groups"][name]
            row["commands"] += 1
            row["clipped"] += requested != opening
            row["minimum_requested"] = (
                requested
                if row["minimum_requested"] is None
                else min(row["minimum_requested"], requested)
            )
            row["maximum_requested"] = (
                requested
                if row["maximum_requested"] is None
                else max(row["maximum_requested"], requested)
            )
        delivered = replace(command, groups=groups)
        mapper.control_target(delivered)  # Existing canonical bounds/group validation.
        environment.apply_targets(
            {identities[name]: values for name, values in delivered.groups.items()}
        )

    def physics(_sim_ts, dt):
        environment.sim_step(render=False)
        binding.actions.complete_step(dt)

    def state(observations):
        result = {}
        for index in observations:
            actual = environment.policy_state(index)
            result[index] = {
                native.arm_name: [
                    *actual[environment.robot_manager.process_name(native.arm_name)],
                    *actual[environment.robot_manager.process_name(native.gripper_name)],
                ]
                for native in robots
            }
        return result

    binding.runtime.set_command_handlers(mapper.group_dims, apply, lambda: None)
    binding.runtime.set_physics_handler(physics)
    binding.sensors.stream_extractors["proprio.canonical_joint_state"] = state


def bind_preview(environment, binding, path: Path, interval_s: float):
    """Overwrite one diagnostic snapshot using already captured images, with no extra render."""
    original = binding.sensors.on_vision_snapshot
    next_time = 0.0

    def capture(observations):
        nonlocal next_time
        if original is not None:
            original(observations)
        if environment.elapsed_s + 1e-9 < next_time:
            return
        frames = {
            f"rgb_{name}": view["color"]
            for name, view in observations[0].get("vision", {}).items()
            if "color" in view
        }
        if not frames:
            return
        names = environment.spec.task.objects
        bodies = environment.bodies(names)
        poses = [np.r_[bodies[name].position, bodies[name].quaternion_xyzw] for name in names]
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                time_s=environment.elapsed_s,
                object_names=np.asarray(names),
                object_pose_m_xyzw=np.asarray(poses),
                **frames,
            )
        temporary.replace(path)
        next_time = environment.elapsed_s + interval_s

    binding.sensors.on_vision_snapshot = capture


def evaluate(
    app, cfg, runtime: Path, spec: SceneSpec, output: Path, *, settings, station, close_resources
):
    from demo2eval.simulation.audit import PhysicsAudit
    from demo2eval.simulation.policy import LocalPolicyServer, read_policy
    from demo2eval.simulation.policy_timing import (
        CameraDelivery,
        PhysicalStepIntervals,
        audit_continuous,
        audit_synchronous,
        install_capture_phases,
    )

    sys.path.insert(0, str(settings.source))
    from async_benchmark.robodojo_runtime import build_robodojo_runtime
    from async_server.robodojo import create_async_robodojo_env
    from async_server.runtime import SimulatorLoop
    from async_server.server import AsyncSimServer
    from async_server.transport import WebSocketTransport, WebSocketTransportThread

    endpoint = read_policy(Path(os.environ["DEMO2EVAL_POLICY_CONFIG"]))
    configured_hz = float(cfg.eval_cfg.observation.collect_freq)
    if endpoint.control_hz is None or not np.isclose(configured_hz, endpoint.control_hz):
        raise ValueError(
            f"native task clock {configured_hz:g} Hz differs from policy source "
            f"{endpoint.control_hz} Hz; compile/install the matching evaluation timing first"
        )
    if any(group.command_delay_s for robot in spec.robots for group in robot.actuators):
        raise ValueError("native evaluation requires verified zero actuator delay")
    started = time.monotonic()
    record_video = os.environ.get("DEMO2EVAL_RECORD_VIDEO", "1") == "1"
    server = None
    process = None
    network = None
    environment = None
    environment_closed = False
    audit = None
    evidence, times, measured, targets, drive_targets, velocities, efforts = (
        {},
        [],
        [],
        [],
        [],
        [],
        [],
    )
    joint_names, arm_columns = [], []
    object_poses, object_velocities, contact_trace = [], [], []
    contacts = None
    performance = {
        "physics_step_s": 0.0,
        "render_s": 0.0,
        "vision_read_s": 0.0,
        "state_read_s": 0.0,
        "diagnostic_read_s": 0.0,
    }
    physics_steps = 0
    intervals = camera_delivery = None
    audit_async = settings.audit_native_timing and settings.response_timing == "fixed"
    thread_settings = None
    previous_threads = None
    physics_interface = None
    previous_override = None
    profiler = None
    if settings.profile_physics:
        import cProfile

        profiler = cProfile.Profile()
    try:
        server = (
            LocalPolicyServer(runtime, output.parent, endpoint.local_server)
            if endpoint.local_server
            else None
        )
        model_url = server.url if server else endpoint.url
        if settings.gpu_override is not None:
            cfg.sim.gpu_override = settings.gpu_override
        if settings.physics_threads is not None:
            import carb.settings

            thread_settings = carb.settings.get_settings()
            previous_threads = thread_settings.get("/persistent/physics/numThreads")
            thread_settings.set_int("/persistent/physics/numThreads", settings.physics_threads)
        cfg.eval_cfg.update(
            {
                "config_name": "demo2eval",
                "eval_num": 1,
                "policy_name": "asyncsim",
                "eval_batch": False,
            }
        )
        import omni.physx

        physics_interface = omni.physx.get_physx_interface()
        previous_override = physics_interface.get_overwrite_gpu_setting()
        environment = create_async_robodojo_env(cfg, app)
        if station is not None:
            environment.policy_actuation_profile = station
        if settings.gpu_override is not None and (
            physics_interface.get_overwrite_gpu_setting() != settings.gpu_override
        ):
            raise RuntimeError("installed backend ignored the requested physics GPU override")
        environment.step_lim = int(np.ceil(spec.task.timeout_s * endpoint.control_hz))
        original_step = environment.sim_step
        every = round(1 / (settings.control_hz * spec.physics_dt_s))
        if not np.isclose(every * settings.control_hz * spec.physics_dt_s, 1):
            raise ValueError("servo rate must divide the selected physical rate")

        def step(render=True):
            nonlocal physics_steps
            begin = time.monotonic()
            if profiler is not None and audit is not None:
                profiler.runcall(original_step, render=render)
            else:
                original_step(render=render)
            performance["physics_step_s"] += time.monotonic() - begin
            if audit is not None:
                physics_steps += 1
                if physics_steps % every == 0:
                    trace_started = time.monotonic()
                    times.append(physics_steps * spec.physics_dt_s)
                    keys = environment.robot_manager.robot_key
                    measured.append(
                        np.concatenate([key.data.joint_pos[0].cpu().numpy() for key in keys])
                    )
                    targets.append(
                        np.concatenate(
                            [
                                (
                                    environment.commanded_joint_position[robot.name][0]
                                    if robot.gravity_compensation_mode == "drive_bias"
                                    or robot.gripper_limiter
                                    else key.data.joint_pos_target[0]
                                )
                                .cpu()
                                .numpy()
                                for robot, key in zip(spec.robots, keys, strict=True)
                            ]
                        )
                    )
                    drive_targets.append(
                        np.concatenate([key.data.joint_pos_target[0].cpu().numpy() for key in keys])
                    )
                    velocities.append(
                        np.concatenate([key.data.joint_vel[0].cpu().numpy() for key in keys])
                    )
                    efforts.append(
                        np.concatenate([key.data.applied_torque[0].cpu().numpy() for key in keys])
                    )
                    bodies = environment.bodies(spec.task.objects)
                    object_poses.append(
                        [
                            np.r_[bodies[name].position, bodies[name].quaternion_xyzw]
                            for name in spec.task.objects
                        ]
                    )
                    object_velocities.append(
                        [
                            np.r_[bodies[name].linear_velocity, bodies[name].angular_velocity]
                            for name in spec.task.objects
                        ]
                    )
                    if contacts is not None:
                        contact_trace.append(contacts.read(spec.physics_dt_s))
                    performance["diagnostic_read_s"] += time.monotonic() - trace_started

        environment.sim_step = step
        if audit_async:
            intervals = PhysicalStepIntervals(environment)
        original_render = environment.obs_manager.render_for_capture
        original_observation = environment.obs_manager.get_obs

        @wraps(original_render)
        def render(*args, **kwargs):
            begin = time.monotonic()
            try:
                return original_render(*args, **kwargs)
            finally:
                performance["render_s"] += time.monotonic() - begin

        @wraps(original_observation)
        def observation(*args, **kwargs):
            begin = time.monotonic()
            try:
                return original_observation(*args, **kwargs)
            finally:
                key = "vision_read_s" if kwargs.get("include_vision", True) else "state_read_s"
                performance[key] += time.monotonic() - begin

        environment.obs_manager.render_for_capture = render
        environment.obs_manager.get_obs = observation
        native_names = [f"camera_{index}" for index in range(len(spec.sensors))]
        profile = stream_profile(settings, spec, native_names, endpoint.control_hz)
        original_close = environment.close

        def close():
            nonlocal environment_closed
            if environment_closed:
                return
            environment_closed = True
            if audit:
                audit.close()
            original_close()

        environment.close = close
        binding = build_robodojo_runtime(environment, profile)
        bind_native_targets(environment, binding)
        cameras = dict(zip((s.name for s in spec.sensors), native_names, strict=True))
        named_phases = {}
        if settings.camera_capture_phase_s:
            named_phases = install_capture_phases(
                binding.runtime,
                binding.sensors,
                cameras,
                settings.camera_capture_phase_s,
                endpoint.control_hz,
            )
        if audit_async:
            if (
                set(settings.camera_capture_phase_s) != set(cameras)
                or len(set(named_phases.values())) < 2
            ):
                raise ValueError("Audited asynchronous timing needs independent camera phases")
            camera_delivery = CameraDelivery(
                binding.runtime, tuple(f"camera.{name}.rgb" for name in native_names)
            )
        if settings.preview_interval_s:
            bind_preview(
                environment, binding, output.parent / "preview.npz", settings.preview_interval_s
            )

        def reset_evidence():
            nonlocal audit, contacts
            evidence.update(_initial_readback(environment, output))
            if settings.contact_subjects:
                from demo2eval.simulation.contacts import ContactRecorder

                contacts = ContactRecorder(environment, settings.contact_subjects)
            offset = 0
            for robot, key in zip(
                environment.robot_manager.robot_list,
                environment.robot_manager.robot_key,
                strict=True,
            ):
                joint_names.extend(f"{robot.arm_name}/{name}" for name in key.joint_names)
                arm_columns.extend(offset + int(index) for index in robot.arm_joint_indices)
                offset += len(key.joint_names)
            audit = PhysicsAudit(environment)
            for name in performance:
                performance[name] = 0.0

        binding.runtime.add_reset_handler(reset_evidence)
        loop = SimulatorLoop(
            binding.runtime, tick_interval_s=0, command_timeout_s=180, manual_step=True
        )
        network = WebSocketTransportThread(
            WebSocketTransport(
                AsyncSimServer(loop, recording_root=output.parent),
                port=0,
                compression=None,
            )
        )
        controller_path = output.parent / "controller.yaml"

        def start_controller():
            nonlocal process
            network.start()
            config = controller_configuration(
                settings,
                endpoint,
                model_url,
                network.uri,
                spec,
                output.parent,
                groups=binding.actions.canonical_mapper.group_dims,
            )
            controller_path.write_text(yaml.safe_dump(config, sort_keys=False))
            argv = [
                str(settings.controller_python),
                "-u",
                "-m",
                __name__,
                "--controller",
                str(controller_path),
                "--output",
                str(output.parent / "controller.json"),
                "--timeout",
                str(settings.timeout_s),
            ]
            if not record_video:
                argv.append("--no-video")
            if audit_async:
                argv.append("--audit-native-timing")
            if limit := os.environ.get("DEMO2EVAL_POLICY_ACTION_LIMIT"):
                argv.extend(["--steps", limit])
            process = spawn_process(
                argv, env=controller_environment(settings), stdout=log, stderr=log
            )

            def watch():
                try:
                    process.wait(timeout=settings.timeout_s)
                except subprocess.TimeoutExpired:
                    terminate_process(process)
                finally:
                    # Disconnect while the owner loop can still acknowledge safe hold.
                    try:
                        network.close()
                    finally:
                        loop.request_stop()

            threading.Thread(target=watch, name="demo2eval-controller-owner", daemon=True).start()

        with (output.parent / "async-controller.log").open("w") as log:
            loop.run_forever(on_started=start_controller)
        if process.returncode != 0:
            raise RuntimeError(
                f"AsyncSim controller exit {process.returncode}; inspect async-controller.log"
            )
        result = json.loads((output.parent / "controller.json").read_text())
        native = result["asyncsim_result"]
        complete = native["state"] in {"succeeded", "failed", "finished"}
        final = native["result"]
        if record_video and not complete:
            # Preserve a bounded diagnostic without marking the episode completed.
            if getattr(binding, "recorder", None) is None:
                raise ValueError("partial recording requires a runtime with recorder access")
            final["videos"] = binding.recorder.finish(None)
        duration = physics_steps * spec.physics_dt_s
        timing = {
            **audit_timing(
                result,
                duration=duration,
                physics_steps=physics_steps,
                physics_dt=spec.physics_dt_s,
                policy_hz=endpoint.control_hz,
                servo_hz=settings.control_hz,
                camera_delay_s=settings.camera_seconds(endpoint.control_hz),
                command_delay_s=settings.command_seconds(endpoint.control_hz),
                camera_phases={
                    f"camera.{cameras[name]}.rgb": phase for name, phase in named_phases.items()
                },
            ),
            "physics_dt_s": spec.physics_dt_s,
            "physics_steps": physics_steps,
            "camera_hz": endpoint.control_hz,
            "policy_hz": endpoint.control_hz,
            "servo_hz": settings.control_hz,
            "evaluation_steps": final["evaluation_steps"],
            "response_delay_frames": (
                settings.response_delay_frames if settings.response_delay_s is None else None
            ),
            "response_delay_s": settings.response_seconds(endpoint.control_hz),
            "camera_delay_frames": settings.camera_delay_frames,
            "camera_delay_s": settings.camera_seconds(endpoint.control_hz),
            "camera_capture_phase_s": named_phases,
            "response_timing": settings.response_timing,
            "command_delay_frames": (
                settings.command_delay_frames if settings.command_delay_s is None else None
            ),
            "command_delay_s": settings.command_seconds(endpoint.control_hz),
            "delay_scope": (
                "Independent capture-to-available, controlled inference response and "
                "issued-to-applied command delays; wall inference cost separate."
            ),
        }
        files = []
        for index, name in enumerate(native_names):
            matches = [
                Path(path) for path in final.get("videos", ()) if f"_{name}_" in Path(path).name
            ]
            if record_video and complete and len(matches) != 1:
                raise ValueError(f"missing final camera recording: {name}")
            if matches:
                target = output.parent / f"policy_camera_{index}.mp4"
                matches[0].replace(target)
                files.append(str(target))
        np.savez_compressed(
            output.with_suffix(".npz"),
            servo_time_s=np.asarray(times),
            measured_joint_position=np.asarray(measured),
            target_joint_position=np.asarray(targets),
            drive_joint_position=np.asarray(drive_targets),
            measured_joint_velocity=np.asarray(velocities),
            actuator_effort_estimate=np.asarray(efforts),
            joint_names=np.asarray(joint_names),
            arm_columns=np.asarray(arm_columns),
            object_names=np.asarray(spec.task.objects),
            object_pose_m_xyzw=np.asarray(object_poses),
            object_velocity_m_s_rad_s=np.asarray(object_velocities),
            contacts_force_xyz_N_depth_m_count=np.asarray(contact_trace),
            contact_object_names=np.asarray(contacts.names if contacts else (), dtype=str),
            contact_filter_names=np.asarray(contacts.filters if contacts else (), dtype=str),
        )
        arm_error = np.asarray(measured)[:, arm_columns] - np.asarray(targets)[:, arm_columns]
        sensor_report = environment.capture_manager.sensor_report or {}
        performance["gaussian_render_s"] = sensor_report.get("render_s")
        accepted = (
            timing["accepted"] and not audit.writes and audit.binding_report["valid"] is not False
        )
        report = {
            "accepted": bool(complete and accepted),
            "complete": complete,
            "interface_accepted": bool(accepted),
            "scope": "native AsyncSim learned-policy evaluation",
            "strategy": settings.algorithm,
            "native_result": {**final, "videos": files, "eval_time": int(complete)},
            "timing": timing,
            "duration_s": duration,
            "wall_s": time.monotonic() - started,
            "pose_injections_after_reset": len(audit.writes),
            "object_binding_audit": audit.binding_report,
            "gripper_command_audit": environment.gripper_command_audit,
            "contact_diagnostics": {
                "subjects": contacts.names if contacts else [],
                "sample_hz": settings.control_hz if contacts else None,
                "scope": (
                    "Host-only native normal contacts at servo samples; peaks between samples "
                    "may be missed. Never policy input."
                ),
            },
            "policy": endpoint.name,
            "accepted_plans": result["accepted_plans"],
            "rejected_plans": result["rejected_plans"],
            "inference_time_s": result["inference_time_s"],
            "performance": performance,
            "transport": result.get("transport"),
            "physics_threads": settings.physics_threads,
            "physics_execution": {
                "device": str(environment.device),
                "gpu_override": environment.physics_interface.get_overwrite_gpu_setting(),
                "use_fabric": bool(environment.use_fabric),
            },
            "arm_tracking": {
                "rmse_rad": float(np.sqrt(np.mean(arm_error**2))),
                "max_abs_rad": float(np.max(np.abs(arm_error))),
                "effort_scope": "Isaac Lab implicit PD estimate; not measured motor torque",
            },
            "videos": files,
            "video_views": {
                sensor.name: path for sensor, path in zip(spec.sensors, files, strict=False)
            },
            "background": {
                "asset": str(spec.render.neural_background.asset),
                "sha256": spec.render.neural_background.sha256,
            }
            if spec.render and spec.render.neural_background
            else None,
            **evidence,
        }
        if any(robot.gripper_limiter for robot in spec.robots):
            report["gripper_limiter"] = {
                "update_hz": 1 / spec.physics_dt_s,
                "groups": {
                    robot.name: controller.summary()
                    for robot, controller in zip(
                        spec.robots, environment.gripper_limiters, strict=True
                    )
                    if controller is not None
                },
                "trace": "target_joint_position is requested; drive_joint_position is delivered",
            }
        if station is not None:
            if environment.policy_actuation is None:
                raise RuntimeError("Native reset did not activate the YAM station controller")
            actuation = environment.policy_actuation.save(output)
            report["policy_actuation"] = actuation
            report["accepted"] &= actuation["native_verified"] and all(
                arm["updates"] > 0 and arm["skipped_ticks"] == 0
                for arm in actuation["arms"].values()
            )
        if audit_async:
            timing_proof = audit_continuous(result, intervals, camera_delivery, spec.physics_dt_s)
            np.save(
                output.with_name("physics-intervals-ns.npy"),
                np.asarray(intervals.rows, dtype=np.int64).reshape(-1, 2),
            )
            report["continuous_timing"] = timing_proof
            report["accepted"] &= timing_proof["passed"]
        elif settings.response_timing == "synchronous_wait":
            timing_proof = audit_synchronous(result)
            report["synchronous_timing"] = timing_proof
            report["accepted"] &= timing_proof["passed"]
        output.write_text(yaml.safe_dump(report, sort_keys=False))
    finally:
        if profiler is not None and profiler.getstats():
            import io
            import pstats

            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(
                30
            )
            (output.parent / "physics-profile.txt").write_text(stream.getvalue())
        closers = [lambda: terminate_process(process)] if process else []
        if network:
            closers.append(network.close)
        if audit:
            closers.append(audit.close)
        if environment is not None:
            closers.append(environment.close)
        if server:
            closers.append(server.close)
        if thread_settings is not None and previous_threads is not None:
            closers.append(
                lambda: thread_settings.set_int(
                    "/persistent/physics/numThreads", int(previous_threads)
                )
            )
        if physics_interface is not None and previous_override is not None:
            closers.append(lambda: physics_interface.overwrite_gpu_setting(previous_override))
        close_resources(closers, sys.exc_info()[1])


def _controller():
    import argparse

    from manimux.cli import load_config
    from manimux.runtime.asyncsim import AsyncSimRuntime

    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--audit-native-timing", action="store_true")
    args = parser.parse_args()
    config = load_config(args.controller)
    args.controller.write_text(
        yaml.safe_dump(json.loads(json.dumps(config, default=os.fspath)), sort_keys=False)
    )

    def progress(value):
        path = args.output.parent / "progress.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value))
        temporary.replace(path)

    runtime = AsyncSimRuntime(config)
    if args.audit_native_timing:
        from demo2eval.simulation.policy_timing import RequestAudit

        request_audit = RequestAudit(runtime)
    result = runtime.run_policy(
        max_steps=args.steps,
        timeout_s=args.timeout,
        recording_directory=None if args.no_video else args.output.parent,
        on_progress=progress,
    )
    if args.audit_native_timing:
        request_audit.attach(result)
    # Images remain in videos; the compact controller record retains causal timestamps.
    result.pop("packets", None)
    result.pop("command_acks", None)
    result["audit"].pop("actions", None)
    args.output.write_text(json.dumps(result, default=lambda value: value.tolist()))


if __name__ == "__main__":
    _controller()
