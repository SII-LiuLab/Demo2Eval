import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demo2eval.adapters.backends import (
    compile_bundle,
    replay_clock,
    runtime_inputs,
    scene_inputs,
    snapshot,
)
from demo2eval.runtime.jobs import JobSpec, Runner
from demo2eval.runtime.layout import atomic_json, saved


def _body_hit(query, path, start, direction, distance, meters, nearby):
    matches = []

    def record(hit):
        body = str(hit.get("rigidBody", ""))
        collision = str(hit.get("collision", ""))
        if body or collision:
            nearby.add(body or collision)
        if hit.get("distance", 0) * meters > 1e-5 and (
            body == path or collision.startswith(path + "/")
        ):
            matches.append(hit)
        return True

    query.raycast_all(start, direction, distance, record)
    if not matches:
        hit = query.raycast_closest(start, direction, distance)
        if hit.get("hit"):
            record(hit)
    return min(matches, key=lambda hit: hit["distance"], default=None)


def _surface(query, path, xyz, rotation, lower, upper, meters):
    vertices, normals = [], []
    nearby = set()
    span = 0.03 / meters
    margin = 0.002 / meters
    grid = [
        np.linspace(
            lo - margin,
            hi + margin,
            min(129, int(np.ceil((hi - lo + 2 * margin) * meters / 0.00075)) + 1),
        )
        for lo, hi in zip(lower, upper, strict=True)
    ]
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            direction = sign * np.eye(3)[axis]
            ray = tuple(map(float, rotation.apply(direction)))
            for u in grid[a]:
                for v in grid[b]:
                    origin = np.zeros(3)
                    origin[[a, b]] = (u, v)
                    origin[axis] = lower[axis] - span if sign == 1 else upper[axis] + span
                    start = tuple(map(float, rotation.apply(origin) + xyz))
                    distance = float(upper[axis] - lower[axis] + 2 * span)
                    hit = _body_hit(query, path, start, ray, distance, meters, nearby)
                    if hit is None:
                        continue
                    vertices.append(
                        rotation.inv().apply(np.asarray(tuple(hit["position"])) - xyz) * meters
                    )
                    normals.append(rotation.inv().apply(tuple(hit["normal"])))
    return np.asarray(vertices).reshape(-1, 3), np.asarray(normals).reshape(-1, 3), sorted(nearby)


def _load_rays(query, path, pose, meters, sites):
    rotation = Rotation.from_quat(pose[3:])
    result = []
    for site in sites:
        direction = rotation.apply(site["normal_local"])
        start = (pose[:3] + rotation.apply(site["point_local_m"]) + 0.02 * direction) / meters
        nearby = set()
        hit = _body_hit(
            query,
            path,
            tuple(map(float, start)),
            tuple(map(float, -direction)),
            0.04 / meters,
            meters,
            nearby,
        )
        if hit is None:
            result.append(
                {**site, "status": "no matching ray hit", "observed_ray_bodies": sorted(nearby)}
            )
            continue
        cosine = float(np.dot(direction, tuple(hit["normal"])))
        result.append(
            {
                **site,
                "status": "aligned" if cosine >= 0.7 else "different face",
                "normal_cosine": round(cosine, 5),
                "signed_surface_offset_mm": round(1000 * (0.02 - meters * hit["distance"]), 5),
            }
        )
    return {"matched_points": sum(q["status"] == "aligned" for q in result), "contact_rays": result}


def _sample(environment, output):
    import omni.physx
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    from demo2eval.simulation.interaction import InteractionRecorder

    stage = environment.stage
    query_support = {
        str(prim.GetPath()): PhysxSchema.PhysxSceneAPI(prim).GetEnableSceneQuerySupportAttr().Get()
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Scene)
    }
    for _ in range(3):
        environment.sim_step(render=False)
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    xforms = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    query = omni.physx.get_physx_scene_query_interface()
    assets = {a.name: a for a in environment.spec.assets}
    supports = [
        i
        for i in environment.spec.instances
        if assets[i.asset].shape == "box" and not assets[i.asset].dynamic
    ]
    control = None
    if supports:
        support = max(supports, key=lambda i: np.prod(assets[i.asset].dimensions_m[:2]))
        up = Rotation.from_quat(support.pose.quaternion_xyzw).apply([0, 0, 1])
        origin = (np.asarray(support.pose.position_m) + up) / meters
        hit = query.raycast_closest(tuple(map(float, origin)), tuple(map(float, -up)), 2 / meters)
        control = {"hit": bool(hit.get("hit")), "body": str(hit.get("rigidBody", ""))}
    recorder = InteractionRecorder(environment)
    recorder.read()
    poses = recorder.arrays()["link_pose_m_xyzw"][0]
    # Native contact links can be mimic joints or fixed descendants of the driver.
    queries = saved(output.with_name("pad-queries.json"))
    force_springs = {}
    for spec, key in zip(environment.spec.robots, environment.robot_manager.robot_key, strict=True):
        rows = key.root_physx_view.get_material_properties()[0].cpu().numpy()
        compliant = rows[rows[:, 2] < 0]
        if len(compliant):
            force_springs[spec.name] = np.unique(compliant, axis=0).tolist()
    clouds, report = {}, {}
    for name, actor_path, pose in zip(recorder.names, recorder.paths, poses, strict=True):
        if name not in queries:
            continue
        if queries[name] is not None:
            report[name] = _load_rays(query, str(actor_path), pose, meters, queries[name])
            continue
        actor = stage.GetPrimAtPath(actor_path)
        inverse = np.linalg.inv(np.asarray(xforms.GetLocalToWorldTransform(actor)))
        mesh_points = []
        meshes = set()
        for owner in Usd.PrimRange(actor, Usd.TraverseInstanceProxies()):
            if not owner.HasAPI(UsdPhysics.CollisionAPI) or (
                UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is False
            ):
                continue
            meshes.update(
                prim
                for prim in Usd.PrimRange(owner, Usd.TraverseInstanceProxies())
                if prim.IsA(UsdGeom.Mesh)
            )
        for mesh in sorted(meshes, key=lambda prim: str(prim.GetPath())):
            local = np.asarray(xforms.GetLocalToWorldTransform(mesh)) @ inverse
            vertices = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
            mesh_points.append(vertices @ local[:3, :3] + local[3, :3])
        if mesh_points:
            points = np.concatenate(mesh_points)
            lower, upper = points.min(0), points.max(0)
        else:
            bound = bounds.ComputeUntransformedBound(actor).ComputeAlignedRange()
            if bound.IsEmpty():
                report[name] = {"points": 0, "reason": "no finite shape sampling bounds"}
                continue
            lower, upper = np.array(bound.GetMin()), np.array(bound.GetMax())
        if not np.isfinite([*lower, *upper]).all():
            continue
        hit, normals, nearby = _surface(
            query,
            str(actor_path),
            pose[:3] / meters,
            Rotation.from_quat(pose[3:]),
            lower,
            upper,
            meters,
        )
        key = name.replace("/", "__")
        clouds[key], clouds[key + "__normal"] = hit, normals
        report[name] = {
            "points": len(hit),
            "sampling_bounds_m": (np.array([lower, upper]) * meters).tolist(),
            "bounds_from": "owned collision mesh" if mesh_points else "USD link subtree",
        }
        if not len(hit):
            report[name].update(expected_link=str(actor_path), observed_ray_bodies=nearby[:12])
    np.savez_compressed(output.with_suffix(".npz"), **clouds)
    atomic_json(
        output,
        {
            "physics_ticks_after_reset": 3,
            "scene_query_support": query_support,
            "control_ray": control,
            "pads": report,
            "loaded_articulation_contact_springs": {
                "columns": ["static_friction", "dynamic_friction", "negative_stiffness_n_m"],
                "values": force_springs,
            },
        },
    )


def sample_pads(case, scene, scene_path, directory, workbench, queries):
    runner = Runner(workbench, budget_path=case.budget)
    runtime = directory / "runtime"
    snapshot(case.robodojo, runtime, runner.root / "ledger.sqlite")
    compile_bundle(
        scene,
        scene_path,
        runtime,
        case.robot_asset,
        initial_joint_tolerance_rad=case.initial_joint_tolerance_rad,
        **replay_clock(scene.physics_dt_s),
    )
    output = directory / "pad-surfaces.json"
    query_input = output.with_name("pad-queries.json")
    atomic_json(query_input, queries)
    return runner.run(
        JobSpec(
            capability="isaac-pad-surfaces",
            version="post-step-local-1",
            argv=(
                str(case.isaac_python),
                "-m",
                "demo2eval.refinement.tools.pad_probe",
                "--source",
                str(scene_path),
                "--output",
                str(output),
            ),
            inputs=tuple(
                dict.fromkeys(
                    (
                        Path(__file__).resolve(),
                        scene_path,
                        *scene_inputs(scene, case.robot_asset),
                        *runtime_inputs(runtime),
                        query_input,
                    )
                )
            ),
            outputs=(output, output.with_suffix(".npz")),
            environment={"DEMO2EVAL_RUNTIME_ROOT": str(runtime)},
            gpu=True,
            timeout_s=180,
        )
    )


if __name__ == "__main__":
    from demo2eval.simulation import native, worker

    configure = native.configuration

    def query_configuration(runtime, scene):
        from env.environment.base_env import BaseEnv

        setup = BaseEnv.setup_sim_cfg

        def enable_queries(environment, config):
            setup(environment, config)
            environment.sim_cfg.sim.enable_scene_query_support = True

        BaseEnv.setup_sim_cfg = enable_queries
        return configure(runtime, scene)

    native.configuration = query_configuration
    native.inspect = _sample
    sys.argv.insert(1, "inspect")
    worker.main()
