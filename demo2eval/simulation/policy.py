"""Native evaluation with an external endpoint or an explicit observation-only fixture."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field, model_validator

from demo2eval.domain.contracts import Contract
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.process import spawn_process, terminate_process


class DiagnosticStop(RuntimeError):
    pass


class LocalServer(Contract):
    tool: str = Field(min_length=1)
    configuration: Path
    startup_timeout_s: float = Field(default=180, gt=0, allow_inf_nan=False)


class PolicyEndpoint(Contract):
    url: str | None = None
    local_server: LocalServer | None = None
    name: str = Field(min_length=1)
    action_semantics: str = "joint_position_rad_and_normalized_gripper_opening"
    action_format: str = "single"
    camera_map: dict[str, str] = Field(default_factory=dict)
    state_map: dict[str, str] = Field(default_factory=dict)
    max_chunk_steps: int = Field(default=64, gt=0, le=1024)
    control_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    execute_chunk_steps: int | None = Field(default=None, gt=0, le=1024)
    instruction: str | None = Field(default=None, min_length=1)
    target_interpolation: Literal["dojo_ramp", "direct"] = "dojo_ramp"

    @model_validator(mode="after")
    def supported(self):
        from urllib.parse import urlparse

        if (self.url is None) == (self.local_server is None):
            raise ValueError("choose one external URL or managed local server")
        if self.url is not None:
            parsed = urlparse(self.url)
            if parsed.scheme not in {"ws", "wss"} or not parsed.hostname or not parsed.port:
                raise ValueError("policy needs a ws/wss URL with an explicit port")
        if self.action_semantics != "joint_position_rad_and_normalized_gripper_opening":
            raise ValueError("this bridge supports joint-position/gripper actions only")
        if self.action_format not in {"single", "chunk"}:
            raise ValueError("action_format must be single or chunk")
        for names in (self.camera_map, self.state_map):
            if any(not k or not v for k, v in names.items()) or len(set(names.values())) != len(
                names
            ):
                raise ValueError("policy name mappings need distinct explicit source identities")
        return self


def read_policy(path: Path) -> PolicyEndpoint:
    data, _ = resolve_document(path)
    return PolicyEndpoint.model_validate(data)


def policy_observation(observation: dict, endpoint: PolicyEndpoint | None) -> dict:
    """Rename declared identities without decoding, resizing or changing RGB/state values."""
    if endpoint is None:
        return observation
    result = dict(observation)
    if endpoint.instruction is not None:
        result["instruction"] = endpoint.instruction
    for field, names in (("vision", endpoint.camera_map), ("state", endpoint.state_map)):
        if names:
            if not set(names.values()) <= observation.get(field, {}).keys():
                raise ValueError(f"policy {field} mapping references missing observations")
            result[field] = {name: observation[field][source] for name, source in names.items()}
    return result


def action_chunk(response, *, chunked: bool, limit: int, state_map: dict) -> list[dict]:
    actions = response if chunked else [response]
    if (
        not isinstance(actions, (list, tuple))
        or not 0 < len(actions) <= limit
        or any(not isinstance(action, dict) or not action for action in actions)
    ):
        raise ValueError("policy must return the declared nonempty bounded action dict/chunk")
    return [{state_map.get(key, key): value for key, value in action.items()} for action in actions]


class HoldPolicy:
    """A transport/integration fixture, never a learned or demonstration-following policy."""

    def __init__(self, *, mode="probe", chunk_steps=1):
        if mode not in {"hold", "probe"} or not 1 <= chunk_steps <= 64:
            raise ValueError("fixture needs hold/probe mode and 1..64 chunk steps")
        self.mode, self.chunk_steps = mode, chunk_steps

    def reset(self):
        self.target, self.observations, self.actions = None, 0, 0
        self.views = {}

    def update_obs(self, observation):
        allowed = {
            "vision",
            "state",
            "instruction",
            "data_format_version",
            "env_idx",
            "additional_info",
        }
        if not isinstance(observation, dict) or set(observation) - allowed:
            raise ValueError("policy received fields outside its observation protocol")
        if "additional_info" in observation:
            info = observation["additional_info"]
            if (
                not isinstance(info, dict)
                or set(info) != {"frequency"}
                or not isinstance(info["frequency"], (int, float))
                or not np.isfinite(info["frequency"])
                or info["frequency"] <= 0
            ):
                raise ValueError("fixture metadata supports only the declared positive frequency")
        state = observation["state"]
        if any(not key.endswith("_joint_state") for key in state):
            raise ValueError("fixture state must contain joint observations only")
        self.observations += 1
        self.views = {
            key: list(value["color"].shape) for key, value in observation.get("vision", {}).items()
        }
        if self.target is None:
            self.target = {key: np.array(value, float).tolist() for key, value in state.items()}
            arm = next(key for key in sorted(self.target) if key.endswith("arm_joint_state"))
            # A small nonzero action distinguishes policy control from an idle/replay stub.
            if self.mode == "probe":
                self.target[arm][0] += 0.025

    def get_action(self):
        if self.target is None:
            raise ValueError("policy needs an allowed observation before acting")
        self.actions += 1
        if self.chunk_steps == 1:
            return self.target
        return [self.target.copy() for _ in range(self.chunk_steps)]

    def get_stats(self):
        return {
            "observations": self.observations,
            "actions": self.actions,
            "views": self.views,
            "state_channels": {key: len(value) for key, value in (self.target or {}).items()},
            "policy": "local hold fixture",
            "uses_demonstration": False,
            "mode": self.mode,
            "chunk_steps": self.chunk_steps,
        }


def prepare_fixture(runtime: Path, *, record_video=True):
    if (
        not record_video
        and "record_video" not in (runtime / "src/eval_client/eval_env.py").read_text()
    ):
        raise ValueError("this legacy runtime lacks recording control; re-export the bundle")
    for name in ("demo2eval_hold", "demo2eval_joint"):
        directory = runtime / "XPolicyLab/policy" / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "deploy.py").write_text(
            '"""DEMO2EVAL native joint-policy driver; fixture or external endpoint."""\n'
            "from demo2eval.simulation.policy import eval_one_episode\n"
        )


def eval_one_episode(TASK_ENV, model_client):
    limit = int(os.environ.get("DEMO2EVAL_POLICY_ACTION_LIMIT", "0"))
    endpoint_path = os.environ.get("DEMO2EVAL_POLICY_CONFIG")
    endpoint = read_policy(Path(endpoint_path)) if endpoint_path else None
    chunked = (
        endpoint.action_format == "chunk"
        if endpoint
        else int(os.environ.get("DEMO2EVAL_FIXTURE_CHUNK", "1")) > 1
    )
    exchange = {
        "observations": 0,
        "actions": 0,
        "model_requests": 0,
        "model_wall_s": 0.0,
        "observation_wall_s": 0.0,
        "views": {},
    }
    TASK_ENV.policy_exchange, TASK_ENV.policy_trace = exchange, []
    TASK_ENV.policy_states, TASK_ENV.policy_actions = [], []
    origin = TASK_ENV.sim.sim.current_time - TASK_ENV.elapsed_s

    def observe():
        started = time.monotonic()
        before = TASK_ENV.sim.sim.current_time
        observation = TASK_ENV.get_obs()
        if TASK_ENV.sim.sim.current_time != before:
            raise RuntimeError("policy observation rendering advanced physical time")
        mapped = policy_observation(observation, endpoint)
        channels = sorted(observation["state"])
        exchange["recorded_state_channels"] = channels
        TASK_ENV.policy_states.append(np.concatenate([observation["state"][k] for k in channels]))
        model_client.call(func_name="update_obs", obs=mapped)
        exchange["observation_wall_s"] += time.monotonic() - started
        exchange["observations"] += 1
        exchange["policy_camera_names"] = list(mapped.get("vision", {}))
        exchange["state_channels"] = {k: len(v) for k, v in mapped.get("state", {}).items()}
        exchange["views"] = {
            name: {
                "shape": list(view["color"].shape),
                "timestamp_s": view["timestamp_s"],
                "intrinsic_matrix": view["intrinsic_matrix"].tolist(),
                "camera_to_world_m_xyzw": view["camera_to_world_m_xyzw"].tolist(),
            }
            for name, view in observation.get("vision", {}).items()
        }

    while not TASK_ENV.is_episode_end():
        observe()
        started = time.monotonic()
        response = model_client.call(func_name="get_action")
        exchange["model_wall_s"] += time.monotonic() - started
        exchange["model_requests"] += 1
        actions = action_chunk(
            response,
            chunked=chunked,
            limit=endpoint.max_chunk_steps if endpoint else 64,
            state_map=endpoint.state_map if endpoint else {},
        )
        if endpoint and endpoint.execute_chunk_steps is not None:
            actions = actions[: endpoint.execute_chunk_steps]
        for index, action in enumerate(actions):
            if index:
                observe()
            start = TASK_ENV.elapsed_s
            native_start = TASK_ENV.sim.sim.current_time - origin
            channels = sorted(action)
            exchange["recorded_action_channels"] = channels
            TASK_ENV.policy_actions.append(np.concatenate([action[k] for k in channels]))
            started = time.monotonic()
            TASK_ENV.take_action(action)
            TASK_ENV.policy_trace.append(
                [
                    start,
                    TASK_ENV.elapsed_s,
                    native_start,
                    TASK_ENV.sim.sim.current_time - origin,
                    time.monotonic() - started,
                    exchange["model_requests"] - 1,
                    index,
                ]
            )
            exchange["actions"] += 1
            if TASK_ENV.is_episode_end():
                break
            if limit and TASK_ENV.take_action_cnt[0] >= limit:
                raise DiagnosticStop("explicit policy-action diagnostic limit")


class LocalPolicyServer:
    def __init__(
        self,
        runtime: Path,
        directory: Path,
        settings: LocalServer | None = None,
        *,
        environment: dict[str, str] | None = None,
    ):
        self.ready = directory / ".policy-endpoint"
        self.ready.unlink(missing_ok=True)
        environment = {**os.environ, **(environment or {})}
        libraries = environment.get("DEMO2EVAL_POLICY_LIBRARIES", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                (
                    libraries,
                    str(runtime),
                    str(runtime / "XPolicyLab"),
                    environment.get("PYTHONPATH"),
                ),
            )
        )
        self.log = (directory / "policy-server.log").open("w")
        argv = [
            environment["DEMO2EVAL_POLICY_PYTHON"],
            "-u",
            "-m",
            "demo2eval.simulation.policy",
            "--serve",
            str(self.ready),
            "--runtime",
            str(runtime),
        ]
        if settings:
            argv.extend(["--model-config", str(settings.configuration)])
        self.process = spawn_process(
            argv,
            env=environment,
            stdout=self.log,
            stderr=self.log,
        )
        try:
            deadline = time.monotonic() + (settings.startup_timeout_s if settings else 20)
            while not self.ready.is_file():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"local policy server failed; inspect {self.log.name}")
                time.sleep(0.05)
            self.url = self.ready.read_text().strip()
            if not self.url.startswith("ws://127.0.0.1:"):
                raise ValueError("managed policy must bind only the local host")
        except BaseException:
            self.close()
            raise

    def close(self):
        terminate_process(self.process)
        self.log.close()
        self.ready.unlink(missing_ok=True)


def create_fixture_environment(config, app, runtime: Path, directory: Path):
    import src.eval_client.eval_env as native_eval

    external = os.environ.get("DEMO2EVAL_POLICY_CONFIG")
    endpoint = read_policy(Path(external)) if external else None
    direct = (endpoint is not None and endpoint.target_interpolation == "direct") or (
        endpoint is None and os.environ.get("DEMO2EVAL_FIXTURE_DIRECT") == "1"
    )
    if endpoint and endpoint.target_interpolation not in getattr(
        native_eval, "TARGET_INTERPOLATION_MODES", ("dojo_ramp",)
    ):
        raise ValueError("installed native runtime lacks the selected control mode; reinstall it")
    if endpoint and endpoint.control_hz is not None:
        if endpoint.control_hz != config.eval_cfg.observation.collect_freq:
            raise ValueError("policy frequency differs from its declared training contract")
    settings = endpoint.local_server if endpoint else None
    server = LocalPolicyServer(runtime, directory, settings) if not endpoint or settings else None
    url = server.url if server else endpoint.url
    driver = "demo2eval_joint" if endpoint else "demo2eval_hold"
    config.eval_cfg.update(
        {
            "config_name": "demo2eval",
            "eval_num": 1,
            "policy_name": driver,
            "eval_batch": False,
            "record_video": os.environ.get("DEMO2EVAL_RECORD_VIDEO", "1") == "1",
            "target_interpolation": "direct" if direct else "dojo_ramp",
        }
    )
    from urllib.parse import urlparse

    config.deploy_cfg.update(
        {
            "host": "127.0.0.1",
            "port": urlparse(url).port,
            "policy_name": driver,
            "policy_server_url": url,
        }
    )
    os.environ["ROBODOJO_RUN_ID"] = os.environ.get("DEMO2EVAL_RUN_ID", "demo2eval-hold")
    try:
        if direct:
            from client_server.ws.model_client import WsModelClient

            from demo2eval.simulation.direct_policy import DirectPolicyEnvironment
            from demo2eval.simulation.task import Demo2EvalTask

            task = Demo2EvalTask(config, app)
            client = WsModelClient(
                url=url,
                evaluation_id=os.environ["ROBODOJO_RUN_ID"],
                trial_id="one-complete-rollout",
                request_timeout_s=60,
                connect_timeout_s=15,
                close_timeout_s=5,
            )
            environment = DirectPolicyEnvironment(task, client, config, directory, eval_one_episode)
        else:
            environment = native_eval.create_eval_env(config, app)
    except BaseException:
        if server:
            server.close()
        raise
    return environment, server


def evaluate(environment, output: Path):
    from demo2eval.simulation.audit import PhysicsAudit

    started = time.monotonic()
    environment.reset(seed=[0])
    initial = environment.observation()[0]
    # Evaluator-only readback after settling; never added to the model observation.
    initial_bodies = {
        name: {
            "position_m": body.position.tolist(),
            "quaternion_xyzw": body.quaternion_xyzw.tolist(),
        }
        for name, body in environment.bodies().items()
    }
    initial_cameras = {
        name: {
            "intrinsic_matrix": view["intrinsic_matrix"].tolist(),
            "camera_to_world_m_xyzw": view["camera_to_world_m_xyzw"].tolist(),
            "resolution": list(view["color"].shape[1::-1]),
        }
        for name, view in initial["vision"].items()
    }
    layout_check = None
    if reference := os.environ.get("DEMO2EVAL_LAYOUT_CHECK"):
        from demo2eval.domain.contracts import read_contract
        from demo2eval.reconstruction.layout import LayoutCheck, audit_native_projection

        check = read_contract(Path(reference), LayoutCheck)
        layout_check = audit_native_projection(
            environment.spec,
            check.masks,
            check.camera,
            {"initial_cameras": initial_cameras, "initial_body_poses": initial_bodies},
        )
        layout_check["accepted"] = bool(layout_check["objects"]) and all(
            max(m["contour_p95_px"], m["centroid_px"]) <= check.tolerance_px
            for m in layout_check["objects"].values()
        )
        (output.parent / "layout-check.yaml").write_text(yaml.safe_dump(layout_check))
        if not layout_check["accepted"]:
            raise ValueError("settled native layout failed its frozen projection tolerance")
    before = {k: np.asarray(v).copy() for k, v in initial["state"].items()}
    complete = True
    audit = PhysicsAudit(environment)
    try:
        try:
            environment.run_eval()
        except DiagnosticStop:
            complete = False
    finally:
        audit.close()
    external = os.environ.get("DEMO2EVAL_POLICY_CONFIG")
    stats = (
        {"policy": read_policy(Path(external)).name, "scope": "external endpoint"}
        if external
        else environment.model_client.call(func_name="get_stats")
    )
    if external and read_policy(Path(external)).local_server:
        stats["scope"] = "managed local policy"
        stats["model"] = yaml.safe_load((output.parent / "policy-model.yaml").read_text())
    if complete and not all(environment.end_flag):
        raise RuntimeError("native evaluation returned before the episode terminated")
    final = environment.observation()[0]["state"]
    arm_names = [k for k in before if k.endswith("arm_joint_state")]
    motion = max(float(np.max(abs(np.asarray(final[k]) - before[k]))) for k in arm_names)
    files = []
    record_video = os.environ.get("DEMO2EVAL_RECORD_VIDEO", "1") == "1"
    if record_video and not complete:
        environment.save_video(0, str(Path(environment.save_dir) / "diagnostic.mp4"), "diagnostic")
    if record_video:
        for index, name in enumerate(environment.camera_manager.camera_names[0]):
            matches = list(Path(environment.save_dir).glob(f"*_{name}_*.mp4"))
            if len(matches) != 1:
                raise ValueError("native evaluation did not retain every camera video")
            target = output.parent / f"policy_camera_{index}.mp4"
            matches[0].replace(target)
            files.append(str(target))
    np.savez_compressed(
        output.with_suffix(".npz"),
        initial_joint=np.concatenate([before[k] for k in arm_names]),
        final_joint=np.concatenate([final[k] for k in arm_names]),
        policy_joint_states=np.asarray(environment.policy_states),
        policy_joint_actions=np.asarray(environment.policy_actions),
        policy_steps=np.asarray(environment.policy_trace, dtype=np.float64).reshape(-1, 7),
        policy_step_columns=np.array(
            [
                "observation_s",
                "action_end_s",
                "native_start_s",
                "native_end_s",
                "action_wall_s",
                "model_request",
                "chunk_index",
            ]
        ),
    )
    timing = timing_readback(environment)
    report = {
        "accepted": bool(
            complete
            and environment.eval_result["eval_time"] == 1
            and (external or os.environ.get("DEMO2EVAL_FIXTURE_MODE") == "hold" or motion > 0.005)
            and not audit.writes
            and audit.binding_report["valid"]
            and timing["accepted"]
        ),
        "complete": complete,
        "interface_accepted": bool(
            timing["accepted"]
            and not audit.writes
            and audit.binding_report["valid"]
            and environment.policy_exchange["actions"] > 0
            and environment.policy_exchange["observations"]
            == environment.policy_exchange["actions"]
        ),
        "scope": (
            "native external-policy evaluation; task result reported separately"
            if external
            else "native loopback policy evaluation; no learned-policy claim"
        ),
        "policy": stats,
        "policy_exchange": environment.policy_exchange,
        "native_result": environment.eval_result,
        "duration_s": float(environment.elapsed_s),
        "action_count": int(environment.take_action_cnt[0]),
        "policy_frequency_hz": float(environment.obs_manager.collect_freq),
        "joint_response_max_rad": motion,
        "videos": files,
        "video_views": {
            sensor.name: path for sensor, path in zip(environment.spec.sensors, files, strict=False)
        },
        "record_video": record_video,
        "target_interpolation": environment.eval_cfg.get("target_interpolation", "dojo_ramp"),
        "recording_timebase": "nominal FPS; exact policy observation/action times in NPZ",
        "timing": timing,
        "wall_s": time.monotonic() - started,
        "pose_injections_after_reset": len(audit.writes),
        "object_binding_audit": audit.binding_report,
        "initial_stability": getattr(environment, "initial_stability_diagnostics", None),
        "initial_body_poses": initial_bodies,
        "initial_cameras": initial_cameras,
        "layout_check": layout_check,
    }
    output.write_text(yaml.safe_dump(report, sort_keys=False))


def timing_readback(environment) -> dict:
    from demo2eval.domain.timing import EvaluationTiming

    dt = float(environment.sim.sim.get_physics_dt())
    frequency = float(environment.obs_manager.collect_freq)
    cameras = [float(c.get_frequency()) for c in environment.camera_manager.cameras[0]]
    quantized = bool(getattr(environment.obs_manager, "quantized_control", False))
    timing = EvaluationTiming(
        physics_hz=1 / dt,
        policy_hz=frequency,
        camera_hz=frequency if quantized else cameras[0],
        render_interval=int(environment.sim.sim.cfg.render_interval),
        cadence="quantized" if quantized else "integral",
    )
    trace = np.asarray(environment.policy_trace, dtype=float).reshape(-1, 7)
    if not len(trace):
        raise ValueError("policy evaluation produced no executed actions")
    boundaries = np.array([timing.boundary(i) * dt for i in range(len(trace) + 1)])
    action_error = float(np.max(abs(trace[:, 1] - trace[:, 0] - np.diff(boundaries))))
    clock_error = float(np.max(abs(trace[:, :2] - trace[:, 2:4])))
    grid_error = float(np.max(abs(trace[:, 0] - boundaries[:-1])))
    lateness = float(np.max(trace[:, 0] - np.arange(len(trace)) / frequency))
    actual_hz = len(trace) / float(trace[-1, 1] - trace[0, 0])
    # The SDK time accumulator can use a float32 step; bound its rate roundoff
    # separately from the strict action/observation grid. An extra physics tick fails.
    native_tolerance = max(1e-6, float(trace[-1, 1]) * float(np.finfo(np.float32).eps))
    camera_ready = (
        all(c < 0 or np.isclose(c, timing.physics_hz / timing.render_interval) for c in cameras)
        if quantized
        else all(c == frequency for c in cameras)
    )
    return {
        "accepted": bool(
            max(action_error, grid_error) < 1e-6
            and clock_error <= native_tolerance
            and camera_ready
            and abs(dt - environment.spec.physics_dt_s) < 1e-12
            and environment.sim.cfg.decimation == 1
        ),
        "physics_dt_s": dt,
        "policy_hz": frequency,
        "sdk_camera_hz": cameras,
        "camera_delivery_hz": frequency,
        "camera_trigger": "render_on_policy_request" if quantized else "periodic",
        "cadence": timing.cadence,
        "render_interval": timing.render_interval,
        "physics_steps_per_action": None if quantized else timing.action_steps,
        "physics_step_pattern": sorted({timing.steps_for_action(i + 1) for i in range(len(trace))}),
        "nominal_deadline_lateness_max_s": lateness,
        "maximum_quantization_s": dt if quantized else 0.0,
        "measured_simulation_hz": actual_hz,
        "action_interval_error_max_s": action_error,
        "native_clock_error_max_s": clock_error,
        "observation_grid_error_max_s": grid_error,
        "native_clock_tolerance_s": native_tolerance,
        "measured_native_hz": len(trace) / float(trace[-1, 3] - trace[0, 2]),
        "scope": "Synchronous simulation-time cadence; wall-clock real-time throughput is separate",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model-config", type=Path)
    args = parser.parse_args()
    if args.model_config is None:
        sys.path[:0] = [str(args.runtime), str(args.runtime / "XPolicyLab")]
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    async def serve():
        if args.model_config:
            import importlib

            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            configuration, _ = resolve_document(args.model_config)
            module = importlib.import_module(
                f"XPolicyLab.policy.{configuration['policy_name']}.model"
            )
            model = module.Model(configuration)
            metadata = (
                model.runtime_metadata()
                if hasattr(model, "runtime_metadata")
                else {
                    "module": module.__name__,
                    "configuration": str(args.model_config),
                }
            )
            (args.serve.parent / "policy-model.yaml").write_text(
                yaml.safe_dump(metadata, sort_keys=False)
            )
        else:
            model = HoldPolicy(
                mode=os.environ.get("DEMO2EVAL_FIXTURE_MODE", "probe"),
                chunk_steps=int(os.environ.get("DEMO2EVAL_FIXTURE_CHUNK", "1")),
            )
        model.reset()
        server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
        await server.start()
        args.serve.write_text(server.url)
        try:
            await asyncio.Event().wait()
        finally:
            await server.stop()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
