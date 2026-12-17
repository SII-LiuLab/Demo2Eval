from __future__ import annotations

import json
import math
import shutil
import sqlite3
import subprocess
from pathlib import Path

import yaml

from demo2eval.adapters.robots import describe, validate_source
from demo2eval.domain.contracts import SceneSpec
from demo2eval.reconstruction.geometry import geometry
from demo2eval.runtime.provenance import digest
from demo2eval.runtime.store import Store


def robot_asset_from_run(ledger: Path, identity: str, scene: SceneSpec | None = None) -> Path:
    """Reuse a recorded native robot bundle only while every dependency still matches."""
    connection = sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT capability,state,result FROM runs WHERE id=?", (identity,)
        ).fetchone()
    finally:
        connection.close()
    if row is None or row[0] != "isaac" or row[1] != "completed" or not row[2]:
        raise ValueError("robot reference needs a completed native run")
    inputs = json.loads(row[2]).get("inputs", {})
    if scene and any(robot.description for robot in scene.robots):
        roots = list({describe(robot).usd.resolve() for robot in scene.robots})
    else:
        roots = [Path(path) for path in inputs if Path(path).name == "yam.usd"]
    if len(roots) != 1 or str(roots[0]) not in inputs:
        raise ValueError("robot reference must identify one recorded native USD matching the scene")
    root = roots[0]
    expected = {
        Path(path): version
        for path, version in inputs.items()
        if Path(path).is_relative_to(root.parent)
        and Path(path).suffix in {".usd", ".usda", ".usdc", ".urdf", ".stl"}
    }
    current = {
        path.resolve()
        for path in root.parent.rglob("*")
        if path.is_file() and path.suffix in {".usd", ".usda", ".usdc", ".urdf", ".stl"}
    }
    if current != set(expected) or any(
        not path.is_file() or digest(path) != version for path, version in expected.items()
    ):
        raise ValueError("recorded robot bundle changed; do not substitute another robot asset")
    return root


def scene_inputs(scene: SceneSpec, robot_asset: Path) -> tuple[Path, ...]:
    from demo2eval.runtime.artifacts import referenced_files

    robot_bundle = (
        p.resolve()
        for p in robot_asset.parent.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    return tuple(dict.fromkeys((*robot_bundle, *referenced_files(scene))))


def runtime_inputs(runtime: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            p.resolve()
            for p in runtime.rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".yaml", ".yml", ".json"}
            and not {"__pycache__", "eval_result", "results"} & set(p.parts)
        )
    )


def source_inputs(source: Path) -> tuple[Path, ...]:
    roots = [source / name for name in ("env", "utils", "src")]
    roots += [source / "XPolicyLab" / name for name in ("client_server", "utils")]
    files = [
        p.resolve()
        for root in roots
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    return tuple(sorted(files + [source / "task/RoboDojo/task_registry.py", source / "LICENSE"]))


def _material_config(path: Path, default_restitution: str) -> None:
    base = "from isaacsim.core.api.materials.physics_material import PhysicsMaterial"
    extended = "from env.scene_manager.objects.physics_material import PhysicsMaterial"
    restitution = (
        f'            restitution=self.physics_config.get("restitution", {default_restitution}),\n'
    )
    config = "            config=self.physics_config,\n"
    text = path.read_text()
    if extended in text and restitution + config in text:
        return
    if text.count(base) != 1 or text.count(restitution) != 1 or config in text:
        raise ValueError(f"RoboDojo material adapter does not match {path.name}")
    path.write_text(text.replace(base, extended).replace(restitution, restitution + config))


def snapshot(source: Path, runtime: Path, ledger: Path, *, policy_adapters: tuple[str, ...] = ()):
    if not (source / "XPolicyLab/client_server").is_dir():
        raise FileNotFoundError(
            f"RoboDojo at {source} needs its recorded XPolicyLab transport sources. "
            "Run git -C <RoboDojo> submodule update --init --checkout XPolicyLab."
        )
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ["env", "utils", "src"]:
        shutil.copytree(
            source / name,
            runtime / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ["client_server", "utils"]:
        shutil.copytree(
            source / "XPolicyLab" / name,
            runtime / "XPolicyLab" / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("__init__.py", "model_template.py", "setup_policy_server.py", "LICENSE"):
        shutil.copyfile(source / "XPolicyLab" / name, runtime / "XPolicyLab" / name)
    for name in policy_adapters:
        if not name.isidentifier():
            raise ValueError("policy adapter must be a registered package identifier")
        original = source / "XPolicyLab/policy" / name
        if not (original / "model.py").is_file() or not (original / "deploy.py").is_file():
            raise ValueError(f"policy adapter lacks its model/deploy entry points: {name}")
        target = runtime / "XPolicyLab/policy" / name
        target.mkdir(parents=True, exist_ok=True)
        for path in original.iterdir():
            if path.is_file() and path.suffix in {".py", ".yml", ".yaml"}:
                shutil.copyfile(path, target / path.name)
    registry = runtime / "task/RoboDojo/task_registry.py"
    registry.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "task/RoboDojo/task_registry.py", registry)
    shutil.copyfile(source / "LICENSE", runtime / "LICENSE")
    templates = runtime / "env_cfg/camera/template.py"
    templates.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "env_cfg/camera/template.py", templates)
    for name in ["robot_class", "robot_config"]:
        path = runtime / f"env/robot_manager/{name}/demo2eval.py"
        symbol = "ConfiguredRobot" if name == "robot_class" else "get_robot_config"
        path.write_text(f"from demo2eval.simulation.registration import {symbol}\n")
    objects = runtime / "env/scene_manager/objects"
    rigid = objects / "rigid.py"
    _material_config(rigid, "0.0")
    _material_config(objects / "geometry.py", "0.5")
    text = rigid.read_text()
    original = 'self.mass = min(self.physics_config.get("mass", 0.5), 0.5)'
    if text.count(original) != 1:
        raise ValueError("RoboDojo mass adapter no longer matches its inspected source")
    text = text.replace(
        original,
        'self.mass = self.physics_config.get("mass", 0.5) '
        'if self.physics_config.get("strict_properties", False) '
        'else min(self.physics_config.get("mass", 0.5), 0.5)',
    )
    rigid.write_text(text)
    task_env = runtime / "env/environment/task_env.py"
    source_import = (
        "from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager"
    )
    text = task_env.read_text()
    if text.count(source_import) != 1:
        raise ValueError("RoboDojo capture adapter source changed")
    task_env.write_text(
        text.replace(
            source_import,
            "from demo2eval.simulation.capture import DirectCapture as TiledCaptureManager",
        )
    )
    layout_manager = runtime / "env/scene_manager/layout_manager.py"
    text = layout_manager.read_text()
    signature = "    def check_layout_stability(self, env, render=False):\n"
    if text.count(signature) != 1:
        raise ValueError("native stability adapter source changed")
    layout_manager.write_text(
        text.replace(
            signature,
            signature + '        if hasattr(env, "initial_stability_check"):\n'
            "            return env.initial_stability_check()\n",
        )
    )
    robot_manager = runtime / "env/robot_manager/robot_manager.py"
    text = robot_manager.read_text()
    factory = "        scene_cfg = self._get_robot_cfg(robot_name=robot_name)\n"
    if text.count(factory) != 1:
        raise ValueError("native per-actor configuration adapter source changed")
    robot_manager.write_text(
        text.replace(
            factory,
            "        from demo2eval.simulation.registration import scene as demo2eval_scene\n"
            "        if robot_name in {r.model for r in demo2eval_scene().robots}:\n"
            "            from demo2eval.simulation.registration import get_robot_config\n"
            "            scene_cfg = get_robot_config(robot_index=idx)\n"
            "        else:\n" + factory.replace("        scene_cfg", "            scene_cfg"),
        )
    )
    evaluator = runtime / "src/eval_client/eval_env.py"
    text = evaluator.read_text()
    replacements = [
        (
            '            self.model_client.call(func_name="reset")\n',
            '            self.model_client.call(func_name="reset")\n'
            '            if hasattr(self, "after_eval_reset"):\n'
            "                self.after_eval_reset()\n",
        ),
        (
            "            self.obs_manager.render_for_capture()\n"
            "            data = self.obs_manager.get_obs(env_idx_list=env_idx_list)\n",
            "            from contextlib import nullcontext\n"
            "            guard = (self.policy_capture_guard()\n"
            '                     if hasattr(self, "policy_capture_guard") else nullcontext())\n'
            "            with guard:\n"
            "                self.obs_manager.render_for_capture()\n"
            "                data = self.obs_manager.get_obs(env_idx_list=env_idx_list)\n",
        ),
        (
            "            return data_list\n",
            '            if hasattr(self, "policy_observations"):\n'
            "                return self.policy_observations(data_list)\n"
            "            return data_list\n",
        ),
    ]
    for before, after in replacements:
        if text.count(before) != 1:
            raise ValueError("native evaluator adapter source changed")
        text = text.replace(before, after)
    evaluator.write_text(text)
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    with Store(ledger) as store:
        store.event(
            "robodojo",
            "source_snapshot",
            {
                "revision": revision,
                "source": str(source),
                "files": {
                    str(p.relative_to(runtime)): digest(p)
                    for p in runtime.rglob("*.py")
                    if "Assets" not in p.parts
                },
            },
        )


def scene_layout(scene: SceneSpec) -> dict:
    """One translation of scene poses and physical parameters for fresh and admitted bundles."""
    asset_index = {a.name: a for a in scene.assets}
    layout = {"Rigid": {}, "Geometry": {}}
    for instance in scene.instances:
        asset = asset_index[instance.asset]
        kind = "Rigid" if asset.dynamic else "Geometry"
        category = f"{scene.task.name}_{asset.name}"
        q = instance.pose.quaternion_xyzw
        static, dynamic, restitution = asset.contact_coefficients
        physics = {
            "type": "rigid" if asset.dynamic else "geometry",
            "strict_properties": True,
            "collision": False,
            "static_friction": static,
            "dynamic_friction": dynamic,
            "restitution": restitution,
        }
        if asset.physics:
            physics["mass"] = asset.physics.mass_kg
            if asset.physics.friction_combine_mode is not None:
                physics["friction_combine_mode"] = asset.physics.friction_combine_mode
            if asset.physics.contact_stiffness_n_m is not None:
                physics["compliant_contact_stiffness"] = asset.physics.contact_stiffness_n_m
                physics["compliant_contact_damping"] = asset.physics.contact_damping_n_s_m
        record = {
            "category": category,
            "category_idx": 0,
            "label": instance.name,
            "default_pos": list(instance.pose.position_m),
            "default_ori": [q[3], *q[:3]],
            "scale": [1, 1, 1],
            "physics": physics,
            "visual": {},
        }
        layout[kind].setdefault(category, []).append(record)
    return layout


def _solver_physx_options(solver) -> dict:
    values = {
        "solver_type": 1 if solver.algorithm == "tgs" else 0,
        "enable_stabilization": solver.stabilization,
        "enable_ccd": solver.ccd,
        "min_position_iteration_count": solver.position_iterations,
        "max_position_iteration_count": solver.position_iterations,
        "min_velocity_iteration_count": solver.velocity_iterations,
        "max_velocity_iteration_count": solver.velocity_iterations,
        "enable_external_forces_every_iteration": solver.external_forces_every_iteration,
    }
    if solver.friction_correlation_distance_m is not None:
        values["friction_correlation_distance"] = solver.friction_correlation_distance_m
    return values


def validate_hardware(scene: SceneSpec, robot_asset: Path, initial_joint_tolerance_rad: float):
    """Shared admission before staging a run or spending a native start."""
    if (
        not math.isfinite(initial_joint_tolerance_rad)
        or not 0 <= initial_joint_tolerance_rad <= 0.02
    ):
        raise ValueError("initial joint tolerance must be finite and within 0.02 rad")
    if not scene.task.name.isidentifier():
        raise ValueError(
            "native task name must be a Python/USD identifier; keep source text separately"
        )
    descriptions = [describe(r, robot_asset) for r in scene.robots]
    if not descriptions or any(d.family != descriptions[0].family for d in descriptions):
        raise ValueError("the native bridge needs one shared robot family")
    parsed = {}
    for robot, hardware in zip(scene.robots, descriptions, strict=True):
        if hardware.urdf != robot_asset.with_suffix(".urdf").resolve():
            raise ValueError("native USD needs its matching URDF alongside it")
        if robot.description not in parsed:
            parsed[robot.description] = validate_source(
                hardware, require_collision=scene.task.kind != "diagnostic"
            )
        for name, q in zip(robot.joints, robot.initial_joint_rad, strict=True):
            joint = parsed[robot.description][name]
            limit = joint.find("limit")
            if joint.get("type") == "continuous":
                continue
            if limit is None:
                raise ValueError(f"{robot.name}/{name}: joint limits are missing")
            lo, hi = float(limit.get("lower")), float(limit.get("upper"))
            if not lo - initial_joint_tolerance_rad <= q <= hi + initial_joint_tolerance_rad:
                raise ValueError(
                    f"{robot.name}/{name}: reset {q:.8g} rad outside URDF "
                    f"[{lo:.8g}, {hi:.8g}]."
                    " Check calibration and measured tolerance."
                )
    if any(r.control != "joint_position" for r in scene.robots):
        raise ValueError(
            "this bridge supports declared position control; register another control adapter"
        )
    if any(
        s.kind != "rgb"
        or s.motion not in {"fixed", "mounted"}
        or s.model not in {"pinhole", "opencv"}
        for s in scene.sensors
    ):
        raise ValueError("this camera bridge needs calibrated fixed/mounted RGB cameras")
    return descriptions[0]


def replay_clock(physics_dt_s: float) -> dict:
    """Choose compatible SDK clocks without resampling recorded actions or exposures."""
    for render_hz, camera_hz in ((50, 25), (60, 30), (30, 30), (25, 25)):
        interval = round(1 / (physics_dt_s * render_hz))
        # Isaac checks the actual rendering frequency with an exact modulus.
        if interval and 1 / (interval * physics_dt_s) == render_hz:
            return dict(observation_hz=camera_hz, camera_hz=camera_hz, render_interval=interval)

    # Request-driven capture avoids Isaac's integer camera-rate check on irregular grids.
    return dict(
        observation_hz=min(25, 1 / physics_dt_s),
        render_interval=max(1, round(1 / (50 * physics_dt_s))),
        quantized_control=True,
    )


def compile_bundle(
    scene: SceneSpec,
    scene_path: Path,
    runtime: Path,
    robot_asset: Path,
    *,
    observation_hz: float = 25,
    camera_hz: float = 25,
    render_interval: int = 10,
    quantized_control: bool = False,
    initial_joint_tolerance_rad: float = 1e-6,
):
    description = validate_hardware(scene, robot_asset, initial_joint_tolerance_rad)
    urdf = description.urdf
    root = runtime / "Assets"
    robots = root / "Robots" / description.family
    robots.mkdir(parents=True, exist_ok=True)
    source_robot = robot_asset.parent
    for source in source_robot.iterdir():
        if source.name == "robot_config.yml":
            continue  # Generated runtime configuration must not overwrite a source symlink.
        target = robots / source.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    names = scene.robots[0].joints
    robot_cfg = {
        "urdf_path": urdf.name,
        "base_link": description.base_link,
        "ee_link": description.tool_link,
        "arm_joints_name": list(names),
        "ee_joints": [f.joint for f in description.fingers],
        "gripper_joints_name": [f.joint for f in description.fingers],
        "gripper_bias": list(description.tool_offset_m),
        "gripper_scale": [description.fingers[0].closed, description.fingers[0].open],
        "gripper_move": {"sign": 1, "mimic": [description.fingers[0].joint, 1, 0]},
        "ee_type": "gripper",
    }
    (robots / "robot_config.yml").write_text(yaml.safe_dump(robot_cfg, sort_keys=False))
    for asset in scene.assets:
        kind = "Rigid" if asset.dynamic else "Geometry"
        category = f"{scene.task.name}_{asset.name}"
        category_dir = root / f"Object/RoboDojo/{kind}/{category}"
        asset_dir = category_dir / "00000"
        asset_dir.mkdir(parents=True, exist_ok=True)
        mesh, _ = geometry(asset)
        low, high = mesh.vertices.min(0), mesh.vertices.max(0)
        metadata = {
            "uuid": f"{scene.version}/{asset.name}",
            "physics": {
                "mass": asset.physics.mass_kg if asset.physics else None,
                "size": list(asset.dimensions_m),
            },
            "geometry": {
                "faces": len(mesh.faces),
                "vertices": len(mesh.vertices),
                "bbox": [*low.tolist(), *high.tolist()],
                "center": ((low + high) / 2).tolist(),
                "radius": float(max(asset.dimensions_m) / 2),
            },
            "active": {"place": {}, "functional": {}},
            "passive": {"functional": {}, "support": {}},
        }
        (asset_dir / "metadata.json").write_text(json.dumps(metadata, separators=(",", ":")))
        (category_dir / "map.json").write_text(
            json.dumps({"0": {"description": asset.name}}, separators=(",", ":"))
        )
    layout = scene_layout(scene)
    layouts = root / "Eval_Layout/RoboDojo/demo2eval/0"
    layouts.mkdir(parents=True, exist_ok=True)
    (layouts / f"{scene.task.name}_0.json").write_text(json.dumps(layout, separators=(",", ":")))
    configs = runtime / "env_cfg"
    for name in ["robot", "camera", "scene", "sim"]:
        (configs / name).mkdir(parents=True, exist_ok=True)
    yml = {
        "config_name": "demo2eval",
        "config": {
            "robot": "demo2eval",
            "scene": scene.task.name,
            "camera": scene.task.name,
            "sim": "demo2eval",
        },
        "observation": {
            "collect_freq": observation_hz,
            "quantized_control": quantized_control,
            "robot": {"joint_states": True, "world_ee_state": False},
            "vision": {"shape": True, "approximate_depth": False, "depth": False},
        },
        "demo2eval_scene": str(scene_path.resolve()),
    }
    (configs / "demo2eval.yml").write_text(yaml.safe_dump(yml, sort_keys=False))
    (configs / "initialization-admission.json").write_text(
        json.dumps(
            {
                "tolerance_rad": initial_joint_tolerance_rad,
                "raw_initialization_changed": False,
                "native_joint_limits_changed": False,
                "urdf_sha256": digest(urdf),
                "scope": "Nominal-limit admission only; native reset readback is authoritative",
            },
            indent=2,
        )
    )
    (configs / "robot/_robot_info.json").write_text(
        json.dumps(
            {
                "demo2eval": {
                    "arm_dim": [len(r.joints) for r in scene.robots],
                    "ee_dim": [len(r.gripper_channels) for r in scene.robots],
                }
            },
            separators=(",", ":"),
        )
    )
    robot_list = []
    for r in scene.robots:
        q = r.pose.quaternion_xyzw
        robot_list.append(
            {
                "robot_type": "arm",
                "robot_name": r.model,
                "coupled": False,
                "need_planner": False,
                "type": "target",
                "default_root_pos": list(r.pose.position_m),
                "default_root_rot": [q[3], *q[:3]],
                "grasp_perfect_direction": "evidence",
            }
        )
    (configs / "robot/demo2eval.yml").write_text(
        yaml.safe_dump({"robots": robot_list}, sort_keys=False)
    )
    camera = {
        "default_frequency": None if quantized_control else camera_hz,
        "annotator": {"common": {"enabled": True, "rgb_capture": {"type": "rgb", "device": "cpu"}}},
        "enable_tiled": True,
    }
    for camera_index, sensor in enumerate(scene.sensors):
        pose = sensor.pose
        q = pose.quaternion_xyzw
        import numpy as np
        from scipy.spatial.transform import Rotation

        usd_rot = Rotation.from_quat(q).as_matrix() @ np.diag([1, -1, -1])
        uq = Rotation.from_matrix(usd_rot).as_quat().tolist()
        entry = {
            "type": f"demo2eval_{sensor.name}",
            "mesh": "pinhole",
            "pos": list(pose.position_m),
            "ori": [uq[3], *uq[:3]],
        }
        if sensor.mount:
            actor, link = sensor.mount.split("/", 1)
            entry["mount_link"] = (
                f"robot{[r.name for r in scene.robots].index(actor)}/root_joint/{link}"
            )
        camera[f"camera_{camera_index}"] = {"camera": entry}
    (configs / f"camera/{scene.task.name}.yml").write_text(yaml.safe_dump(camera, sort_keys=False))
    (configs / f"scene/{scene.task.name}.yml").write_text("{}\n")
    sim = {
        "dt": scene.physics_dt_s,
        "decimation": 1,
        "render_interval": render_interval,
        "device": "cpu",
        "seed": [0],
        "scene": {"num_envs": 1, "env_spacing": 3},
        "physx": _solver_physx_options(scene.solver),
    }
    if scene.render:
        render = scene.render
        sim["render"] = {
            "rendering_mode": "quality",
            "carb_settings": {"/rtx/rendermode": render.renderer},
        }
        if render.tonemap_operator is not None:
            sim["render"]["carb_settings"]["/rtx/post/tonemap/op"] = render.tonemap_operator
        for name, path in (
            ("path_max_bounces", "/rtx/pathtracing/maxBounces"),
            ("path_transmission_bounces", "/rtx/pathtracing/maxSpecularAndTransmissionBounces"),
        ):
            if (value := getattr(render, name)) is not None:
                sim["render"]["carb_settings"][path] = value
        if render.renderer == "PathTracing":
            sim["render"]["antialiasing_mode"] = None
            sim["render"]["carb_settings"].update(
                {
                    "/rtx/pathtracing/spp": render.samples_per_pixel,
                    "/rtx/pathtracing/totalSpp": render.accumulation_samples,
                    "/rtx/pathtracing/optixDenoiser/enabled": True,
                }
            )
        else:
            sim["render"]["samples_per_pixel"] = render.samples_per_pixel
    (configs / "sim/demo2eval.yml").write_text(yaml.safe_dump(sim, sort_keys=False))
    taskdir = runtime / "task/RoboDojo"
    (taskdir / "tasks").mkdir(parents=True, exist_ok=True)
    (taskdir / "config").mkdir(parents=True, exist_ok=True)
    (taskdir / f"tasks/{scene.task.name}.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "from demo2eval.simulation.registration import register\n"
        "os.environ.setdefault('DEMO2EVAL_SCENE',str(Path(__file__).resolve().parents[3]"
        f"/'scenes/{scene.task.name}.yaml'))\n"
        "register()\nfrom demo2eval.simulation.task import Demo2EvalTask\n\n"
        + f"class {scene.task.name}(Demo2EvalTask):\n    pass\n"
    )
    (runtime / "scenes").mkdir(exist_ok=True)
    compiled_scene = runtime / "scenes" / f"{scene.task.name}.yaml"
    if scene_path.resolve() != compiled_scene.resolve():
        shutil.copyfile(scene_path, compiled_scene)
    (taskdir / f"config/{scene.task.name}.yml").write_text("{}\n")
    task_index = taskdir / "config/_task.yml"
    entries = (
        yaml.safe_load(task_index.read_text())
        if task_index.exists()
        else {"common": {"eval_nums": 1}, "tasks": {}}
    )
    entries["tasks"][scene.task.name] = {
        "scene_config": scene.task.name,
        "camera_config": scene.task.name,
        "robot_config": "demo2eval",
        "eval_nums": 1,
    }
    task_index.write_text(yaml.safe_dump(entries, sort_keys=False))
    return layout
