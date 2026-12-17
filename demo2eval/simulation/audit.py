from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from demo2eval.domain.contracts import SceneSpec


def rigid_body_dynamics(environment) -> dict:
    """Read actual mass/inertia; changing mass must not retain an old box inertia."""
    assets = {a.name: a for a in environment.spec.assets}
    instances = {i.name: i.asset for i in environment.spec.instances}
    bodies = {}
    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values():
        name = obj.instance_config["label"]
        asset = assets[instances[name]]
        mass = float(obj.get_mass())
        inertia = np.asarray(obj._rigid_prim_view._physics_view.get_inertias()[0].tolist()).reshape(
            3, 3
        )
        eigenvalues = np.linalg.eigvalsh(inertia)
        valid = bool(
            np.isfinite(mass)
            and abs(mass - asset.physics.mass_kg) < 1e-6
            and np.isfinite(inertia).all()
            and (eigenvalues > 0).all()
        )
        expected = None
        inertia_field = "expected_box_principal_inertia_kg_m2"
        if asset.shape == "box" and asset.collision == "primitive":
            dimensions = np.asarray(asset.dimensions_m)
            expected = asset.physics.mass_kg * (np.sum(dimensions**2) - dimensions**2) / 12
            valid &= bool(
                np.allclose(np.sort(eigenvalues), np.sort(expected), rtol=0.02, atol=1e-10)
            )
        if asset.collision_cooking and asset.collision_cooking.tetrahedra:
            from demo2eval.reconstruction.geometry import mass_properties

            inertia_field = "expected_principal_inertia_kg_m2"
            expected = mass_properties(asset).inertia_kg_m2
            valid &= bool(
                np.allclose(np.sort(eigenvalues), np.sort(expected), rtol=1e-4, atol=1e-10)
            )
        bodies[name] = {
            "expected_mass_kg": asset.physics.mass_kg,
            "loaded_mass_kg": mass,
            "loaded_inertia_kg_m2": inertia.tolist(),
            inertia_field: (expected.tolist() if expected is not None else None),
            "valid": valid,
        }
        if asset.physics.contact_stiffness_n_m is not None:
            properties = obj._rigid_prim_view._physics_view.get_material_properties()[0]
            if hasattr(properties, "cpu"):
                properties = properties.cpu().numpy()
            stiffness = -np.asarray(properties)[..., 2]
            springs = stiffness > 0
            active = bool(
                np.isfinite(stiffness).all()
                and (stiffness >= 0).all()
                and springs.any()
                and np.allclose(
                    stiffness[springs],
                    asset.physics.contact_stiffness_n_m,
                    rtol=5e-7,
                    atol=0,
                )
            )
            bodies[name]["compliant_contact"] = {
                "expected_stiffness_n_m": asset.physics.contact_stiffness_n_m,
                "loaded_stiffness_n_m": stiffness.tolist(),
                "slot_scope": (
                    "PhysX includes disabled visual/query shapes. Zero slots are not springs; "
                    "every active USD collider binding is checked by asset_collision_boundaries."
                ),
                "valid": active,
            }
            bodies[name]["valid"] &= active
    return {
        "version": "native-rigid-dynamics-1",
        "scope": (
            "Native mass/inertia readback; analytic box expectation assumes uniform density, "
            "not measured material properties."
        ),
        "bodies": bodies,
        "valid": all(row["valid"] for row in bodies.values()),
    }


def require_hard_servo(scene: SceneSpec, source: str, report=None) -> None:
    """Verify the recorded-motion replay profile without modifying the policy plant."""
    if not scene.robots:
        return
    if scene.execution_profile != "replay" or source != "state-trajectory":
        raise ValueError(
            "hard servo requires a replay profile and measured state-trajectory targets"
        )
    for robot in scene.robots:
        if not robot.actuators:
            raise ValueError(f"{robot.name} lacks replay drive bindings")
        for group in robot.actuators:
            arm = bool(set(group.joints) & set(robot.joints))
            floor = 1600 if arm else 5000
            label = f"{robot.name}/{group.name}"
            if (
                group.drive_type != "force"
                or group.stiffness < floor
                or group.damping < 40
                or group.command_delay_s != 0
            ):
                raise ValueError(
                    f"{label}: hard servo requires zero-delay force drives, Kp >= {floor}, Kd >= 40"
                )
            if report is not None:
                target = report["actuator_drive_types"][robot.name]
                actual = target["groups"][group.name]
                if not (
                    report["execution_profile"] == "replay"
                    and target["valid"] is True
                    and target["requested"] == "force"
                    and actual["valid"] is True
                    and report["controller_delay_s"][robot.name][group.name] == 0
                    and all(
                        len(actual["physx_" + k]) == len(group.joints)
                        and np.allclose(
                            actual["physx_" + k], getattr(group, k), rtol=1e-5, atol=1e-6
                        )
                        for k in ("stiffness", "damping")
                    )
                ):
                    raise ValueError(f"{label}: physical drive readback differs from hard servo")


def _analytic_box(prim, actor, dimensions_m, unit):
    from pxr import Gf, Usd, UsdGeom

    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin = transform.Transform(Gf.Vec3d(0))
    size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
    edges = (
        np.array(
            [transform.Transform(Gf.Vec3d(*(np.eye(3)[axis] * size))) - origin for axis in range(3)]
        )
        * unit
    )
    loaded = np.linalg.norm(edges, axis=1)
    axes = edges / loaded[:, None]
    actor_transform = UsdGeom.Xformable(actor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    center_error = float(np.linalg.norm(actor_transform.GetInverse().Transform(origin)) * unit)
    orthogonal = bool(np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0))
    valid = bool(np.allclose(loaded, dimensions_m, atol=1e-6, rtol=1e-6))
    return {
        "path": str(prim.GetPath()),
        "representation": "native-analytic-box",
        "loaded_dimensions_m": loaded.tolist(),
        "source_dimensions_m": list(dimensions_m),
        "center_error_m": center_error,
        "orthogonal": orthogonal,
        "valid": valid and orthogonal and center_error <= 1e-6,
    }


def collision_cooking_settings(environment) -> dict:
    """Compare declared convex parts and analytic boxes with loaded native solids."""
    configured = {
        a.name: a
        for a in environment.spec.assets
        if a.collision_cooking
        or (a.collision == "convex_parts" and a.shape != "curtain")
        or (
            a.shape == "box"
            and a.collision in {"primitive", "convex_parts"}
            and not a.collision_source
            and not a.collision_sources
        )
    }
    scope = (
        "Native hull equality for declared convex collision parts and analytic boxes. "
        "This checks the requested collision model, not visual/source geometry truth, "
        "absence of penetration or unconfigured triangle-mesh approximations."
    )
    if not configured:
        return {"scope": scope, "instances": {}, "valid": True, "replayable": True}
    import omni.physx
    from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
    from scipy.spatial import cKDTree

    from demo2eval.reconstruction.convex import surface_error

    stage = environment.stage
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    assets = {i.name: i.asset for i in environment.spec.instances}
    objects = [*environment.scene_manager._rigid_and_dynamic_objects[0].values()]
    objects += list(environment.scene_manager._geometry_objects[0].values())
    results = {}
    for obj in objects:
        name = obj.instance_config["label"]
        if assets[name] not in configured:
            continue
        asset = configured[assets[name]]
        limit = _replay_surface_limit(asset, environment.spec.task)
        parts = []
        actor = stage.GetPrimAtPath(obj._prim_path)
        for prim in Usd.PrimRange(actor):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            if prim.IsA(UsdGeom.Cube):
                parts.append(
                    _analytic_box(
                        prim,
                        actor,
                        asset.collision_dimensions_m or asset.dimensions_m,
                        unit,
                    )
                )
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

            def world(points, transform=transform):
                return (
                    np.array([transform.Transform(Gf.Vec3d(*map(float, p))) for p in points]) * unit
                )

            source = world(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            cooked, statuses = [], []

            def ready(status, hulls, statuses=statuses, cooked=cooked, world=world):
                statuses.append(str(status))
                cooked.extend(world(hull.vertices) for hull in hulls)

            omni.physx.get_physx_cooking_interface().request_convex_collision_representation(
                stage_id=stage_id,
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
                run_asynchronously=False,
                on_result=ready,
            )
            actual = np.concatenate(cooked) if cooked else np.empty((0, 3))
            error, shape_error = None, None
            if len(actual) and np.isfinite(actual).all() and np.isfinite(source).all():
                error = float(
                    max(
                        cKDTree(actual).query(source)[0].max(),
                        cKDTree(source).query(actual)[0].max(),
                    )
                )
                try:
                    shape_error = surface_error(source, actual)
                except ValueError:
                    pass
            usable = (
                shape_error is not None
                and len(cooked) == 1
                and bool(statuses)
                and all(s.endswith("RESULT_VALID") for s in statuses)
            )
            parts.append(
                {
                    "path": str(prim.GetPath()),
                    "source_vertices": len(source),
                    "cooked_vertices": len(actual),
                    "max_vertex_error_m": error,
                    "convex_surface_error_m": shape_error,
                    "cooked_hull_count": len(cooked),
                    "status": statuses,
                    "valid": usable and shape_error <= 1e-6,
                    "replayable": usable and shape_error <= limit,
                }
            )
        count_ok = True
        if asset.collision_sources or asset.collision_cooking:
            from demo2eval.reconstruction.geometry import geometry
            from demo2eval.simulation.assets import collision_parts

            count_ok = len(parts) == len(collision_parts(asset, geometry(asset)[1]))
        results[name] = {
            "requested": asset.collision_cooking.model_dump(mode="json")
            if asset.collision_cooking
            else {
                "shape": asset.shape,
                "collision": asset.collision,
                "dimensions_m": list(asset.collision_dimensions_m or asset.dimensions_m),
            },
            "parts": parts,
            "valid": count_ok and bool(parts) and all(p["valid"] for p in parts),
            "replay_limit_m": limit,
            "replayable": count_ok
            and bool(parts)
            and all(p.get("replayable", p["valid"]) for p in parts),
        }
    expected = {name for name, asset in assets.items() if asset in configured}
    return {
        "scope": scope,
        "instances": results,
        "valid": set(results) == expected and all(r["valid"] for r in results.values()),
        "replayable": set(results) == expected and all(r["replayable"] for r in results.values()),
    }


def _replay_surface_limit(asset, task) -> float:
    """Bound diagnostic capture only. Acceptance still requires the original 1 µm audit."""
    limit = min(0.001, 0.03 * min(asset.collision_dimensions_m or asset.dimensions_m))
    if task.seating:
        limit = min(limit, task.seating.clearance_m / 4)
    return max(1e-6, limit)


def verify_collision_cooking(environment, output, *, replay=False):
    import json

    result = collision_cooking_settings(environment)
    path = output.parent / "collision-audit.json"
    path.write_text(json.dumps(result, indent=2))
    if not result["valid"] and not (replay and result["replayable"]):
        failed = [
            {
                "instance": name,
                "part": part["path"].rsplit("/", 1)[-1],
                "surface_error_m": part.get("convex_surface_error_m"),
                "status": part.get("status"),
            }
            for name, row in result["instances"].items()
            for part in row["parts"]
            if not part["valid"]
        ]
        raise ValueError(
            f"native collision solids differ; failed parts={failed[:6]}; full audit: {path}"
        )
    return result


def camera_clipping_settings(environment) -> dict:
    from pxr import UsdGeom

    unit = float(UsdGeom.GetStageMetersPerUnit(environment.stage))
    cameras = environment.camera_manager.cameras[0]
    views = {}
    for sensor, camera in zip(environment.spec.sensors, cameras, strict=True):
        loaded = (np.array(camera.get_clipping_range()) * unit).tolist()
        views[sensor.name] = {
            "requested_m": list(sensor.clipping_range_m),
            "loaded_m": loaded,
            "valid": bool(np.allclose(loaded, sensor.clipping_range_m, rtol=1e-6, atol=1e-8)),
        }
    return {
        "stage_meters_per_unit": unit,
        "views": views,
        "valid": (bool(views) and all(v["valid"] for v in views.values()))
        or (not views and environment.spec.task.kind == "diagnostic"),
        "applicable": bool(views),
    }


def rigid_ccd_settings(environment) -> dict:
    """Scene CCD support does not select individual actors for conservative advancement."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    assets = {a.name: a for a in environment.spec.assets}
    expected = {
        i.name: assets[i.asset].enable_ccd
        for i in environment.spec.instances
        if assets[i.asset].dynamic
    }
    actors = {}
    for obj in environment.scene_manager._rigid_and_dynamic_objects[0].values():
        name = obj.instance_config["label"]
        parts = {}
        for prim in Usd.PrimRange(environment.stage.GetPrimAtPath(obj._prim_path)):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False:
                continue
            parts[str(prim.GetPath())] = (
                PhysxSchema.PhysxRigidBodyAPI(prim).GetEnableCCDAttr().Get()
            )
        actors[name] = {
            "requested": expected[name],
            "loaded": parts,
            "valid": bool(parts) and all(value is expected[name] for value in parts.values()),
        }
    return {
        "protocol": "per-actor-1",
        "scope": "Dynamic scene actors; robot articulation CCD is not attested.",
        "scene_enabled": environment.spec.solver.ccd,
        "actors": actors,
        "valid": set(actors) == set(expected) and all(actor["valid"] for actor in actors.values()),
    }


def asset_collision_boundaries(stage, scene: SceneSpec | None = None) -> dict:
    """Detect wrapper-created root collisions and render meshes entering physics."""
    from pxr import Usd, UsdPhysics, UsdShade

    from demo2eval.simulation.assets import BODY_OPTIONS

    def active(prim):
        return prim.HasAPI(UsdPhysics.CollisionAPI) and (
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        )

    expected_assets = (
        {f"{scene.task.name}_{asset.name}": asset for asset in scene.assets}
        if scene is not None
        else {}
    )
    roots = {}
    for root in stage.Traverse():
        if root.GetCustomDataByKey("demo2eval:collisionModel") != "authored-child-meshes-1":
            continue
        visual, declared, unexpected, materials = [], [], [], {}
        asset = expected_assets.get(root.GetParent().GetName())
        expected = (
            asset.contact_coefficients
            if asset is not None
            else root.GetCustomDataByKey("demo2eval:contactCoefficients")
        )
        for prim in Usd.PrimRange(root):
            role = prim.GetCustomDataByKey("demo2eval:geometryRole")
            if role == "visual":
                visual.append(str(prim.GetPath()))
            if active(prim):
                (declared if role == "collision" else unexpected).append(str(prim.GetPath()))
                if role == "collision":
                    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
                    api = UsdPhysics.MaterialAPI(material.GetPrim()) if material else None
                    values = (
                        [
                            api.GetStaticFrictionAttr().Get(),
                            api.GetDynamicFrictionAttr().Get(),
                            api.GetRestitutionAttr().Get(),
                        ]
                        if api
                        else [None, None, None]
                    )
                    materials[str(prim.GetPath())] = {
                        "binding": str(material.GetPath()) if material else None,
                        "coefficients": values,
                        "valid": expected is not None
                        and None not in values
                        and bool(np.allclose(values, expected, atol=1e-6, rtol=0)),
                    }
                    row = materials[str(prim.GetPath())]
                    mode = root.GetCustomDataByKey("demo2eval:frictionCombineMode")
                    if mode is not None:
                        from pxr import PhysxSchema

                        native = (
                            PhysxSchema.PhysxMaterialAPI(material.GetPrim()) if material else None
                        )
                        loaded = native.GetFrictionCombineModeAttr().Get() if native else None
                        row["friction_combine_mode"] = {"requested": mode, "loaded": loaded}
                        row["valid"] &= loaded == mode
                    offset = root.GetCustomDataByKey("demo2eval:contactOffsetM")
                    if offset is not None:
                        from pxr import PhysxSchema

                        native = PhysxSchema.PhysxCollisionAPI(prim)
                        loaded = [
                            native.GetContactOffsetAttr().Get(),
                            native.GetRestOffsetAttr().Get(),
                        ]
                        row["contact_offsets_m"] = {"requested": [offset, 0], "loaded": loaded}
                        row["valid"] &= bool(
                            None not in loaded
                            and np.allclose(
                                loaded,
                                [offset, 0],
                                rtol=5e-7,
                                atol=0,
                            )
                        )
                    requested = root.GetCustomDataByKey("demo2eval:compliantContact")
                    if requested is not None:
                        from pxr import PhysxSchema

                        compliant = (
                            PhysxSchema.PhysxMaterialAPI(material.GetPrim()) if material else None
                        )
                        loaded = (
                            [
                                compliant.GetCompliantContactStiffnessAttr().Get(),
                                compliant.GetCompliantContactDampingAttr().Get(),
                            ]
                            if compliant
                            else [None, None]
                        )
                        force_spring = bool(compliant) and (
                            compliant.GetCompliantContactAccelerationSpringAttr().Get() is False
                        )
                        row = materials[str(prim.GetPath())]
                        row["compliant_contact"] = {
                            "requested_stiffness_damping_SI": list(requested),
                            "loaded_stiffness_damping_SI": loaded,
                            "force_spring": force_spring,
                        }
                        row["valid"] &= bool(
                            force_spring
                            and None not in loaded
                            and np.allclose(
                                loaded,
                                requested,
                                rtol=5e-7,
                                atol=0,
                            )
                        )
        roots[str(root.GetPath())] = {
            "visuals": visual,
            "declared_active_colliders": declared,
            "unexpected_active_colliders": unexpected,
            "expected_contact_coefficients": list(expected) if expected is not None else None,
            "contact_materials": materials,
            "valid": bool(visual)
            and not unexpected
            and all(row["valid"] for row in materials.values()),
        }
        if scene is not None:
            metadata = {
                "friction_combine_mode": "demo2eval:frictionCombineMode",
                "contact_offset_m": "demo2eval:contactOffsetM",
                **{key: value[0] for key, value in BODY_OPTIONS.items()},
            }
            requested = {
                key: getattr(asset.physics, key) if asset and asset.physics else None
                for key in metadata
            }
            authored = {key: root.GetCustomDataByKey(tag) for key, tag in metadata.items()}
            stiffness = asset.physics.contact_stiffness_n_m if asset and asset.physics else None
            requested["compliant_contact"] = (
                [stiffness, asset.physics.contact_damping_n_s_m] if stiffness is not None else None
            )
            law = root.GetCustomDataByKey("demo2eval:compliantContact")
            authored["compliant_contact"] = list(law) if law is not None else None
            matches = bool(asset is not None and requested == authored)
            roots[str(root.GetPath())]["scene_contact_contract"] = {
                "requested": requested,
                "authored": authored,
                "valid": matches,
                "scope": "Independent scene request; recompile stale or disabled asset options.",
            }
            roots[str(root.GetPath())]["valid"] &= matches
        info = roots[str(root.GetPath())]
        for key, (metadata, native) in BODY_OPTIONS.items():
            expected = root.GetCustomDataByKey(metadata)
            if expected is None:
                continue
            attribute = root.GetAttribute("physxRigidBody:" + native)
            loaded = attribute.Get() if attribute else None
            info[key] = {"requested": expected, "loaded": loaded}
            info["valid"] &= bool(
                loaded is not None
                and attribute.HasAuthoredValueOpinion()
                and np.isclose(loaded, expected, rtol=5e-7, atol=0)
            )
    return {
        "version": "authored-child-meshes-1",
        "assets": roots,
        "valid": bool(roots) and all(row["valid"] for row in roots.values()),
        "scope": "Loaded USD collider roles; does not identify mass, friction or contact accuracy.",
    }


def solver_settings(stage, solver) -> dict:
    """Read the effective global solver bounds; requested values alone are insufficient."""
    from pxr import UsdPhysics

    attributes = {
        "algorithm": "solverType",
        "position_min": "minPositionIterationCount",
        "position_max": "maxPositionIterationCount",
        "velocity_min": "minVelocityIterationCount",
        "velocity_max": "maxVelocityIterationCount",
        "external_forces_every_iteration": "enableExternalForcesEveryIteration",
        "ccd": "enableCCD",
        "stabilization": "enableStabilization",
    }
    expected = {
        "algorithm": solver.algorithm,
        "position_min": solver.position_iterations,
        "position_max": solver.position_iterations,
        "velocity_min": solver.velocity_iterations,
        "velocity_max": solver.velocity_iterations,
        "external_forces_every_iteration": solver.external_forces_every_iteration,
        "ccd": solver.ccd,
        "stabilization": solver.stabilization,
    }
    exact = expected.copy()
    distance = solver.friction_correlation_distance_m
    if distance is not None:
        attributes["friction_correlation_distance_m"] = "frictionCorrelationDistance"
        expected["friction_correlation_distance_m"] = distance
    loaded = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            values = {
                key: prim.GetAttribute("physxScene:" + attribute).Get()
                for key, attribute in attributes.items()
            }
            if values["algorithm"] is not None:
                values["algorithm"] = str(values["algorithm"]).lower()
            loaded[str(prim.GetPath())] = values
    return {
        "requested": solver.model_dump(mode="json"),
        "verified_fields": expected,
        "physics_scenes": loaded,
        "valid": bool(loaded)
        and all(
            {key: values[key] for key in exact} == exact
            and (
                distance is None
                or (
                    isinstance(values["friction_correlation_distance_m"], (int, float))
                    and not isinstance(values["friction_correlation_distance_m"], bool)
                    and np.isclose(
                        values["friction_correlation_distance_m"],
                        distance,
                        rtol=5e-7,
                        atol=0,
                    )
                )
            )
            for values in loaded.values()
        ),
    }


@contextmanager
def render_guard(environment):
    time = environment.sim.sim.current_time
    fields = ("position", "quaternion_xyzw", "linear_velocity", "angular_velocity")
    bodies = {
        name: tuple(np.array(getattr(body, field), copy=True) for field in fields)
        for name, body in environment.bodies().items()
    }

    def joint_state():
        result = []
        for key in environment.robot_manager.robot_key:
            view = key.root_physx_view
            for value in (view.get_dof_positions(), view.get_dof_velocities()):
                result.append(np.array(value.cpu() if hasattr(value, "cpu") else value, copy=True))
        return result

    joints = joint_state()
    try:
        yield
    finally:
        if environment.sim.sim.current_time != time:
            raise RuntimeError("rendering changed physics time")
        for name, body in environment.bodies().items():
            for field, before in zip(fields, bodies[name], strict=True):
                if not np.array_equal(before, getattr(body, field)):
                    raise RuntimeError(f"rendering changed rigid-body {field}")
        if any(not np.array_equal(a, b) for a, b in zip(joints, joint_state(), strict=True)):
            raise RuntimeError("rendering changed robot joint state")


class PhysicsAudit:
    def __init__(self, environment):
        self.writes = []
        self.restore = []
        self.binding_report = {"valid": None, "scope": "USD joint graph audit unavailable"}
        self._binding_listener = None
        if stage := getattr(environment, "stage", None):
            from pxr import Tf, Usd, UsdPhysics

            objects = [
                *environment.scene_manager._rigid_and_dynamic_objects[0].values(),
                *getattr(environment.scene_manager, "_geometry_objects", [{}])[0].values(),
            ]
            roots = tuple(obj._prim_path.rstrip("/") for obj in objects)

            def graph():
                return {
                    str(prim.GetPath()): tuple(
                        str(target)
                        for relation in (
                            UsdPhysics.Joint(prim).GetBody0Rel(),
                            UsdPhysics.Joint(prim).GetBody1Rel(),
                        )
                        for target in relation.GetTargets()
                    )
                    for prim in stage.Traverse()
                    if prim.IsA(UsdPhysics.Joint)
                }

            initial = graph()
            intrinsic = {
                path: tuple(row["bodies"])
                for path, row in getattr(environment, "mechanism_readback", {}).items()
                if row["valid"]
            }
            forbidden = set()
            changed = set()

            def inspect():
                current = graph()
                changed.update(
                    path
                    for path in initial.keys() | current.keys()
                    if initial.get(path) != current.get(path)
                )
                forbidden.update(
                    path
                    for path, bodies in current.items()
                    if intrinsic.get(path) != bodies
                    if any(
                        body == root or body.startswith(root + "/")
                        for body in bodies
                        for root in roots
                    )
                )
                self.binding_report = {
                    "valid": not changed and not forbidden,
                    "changed_joints": sorted(changed),
                    "forbidden_object_joints": sorted(forbidden),
                    "declared_intrinsic_joints": sorted(intrinsic),
                    "scope": "USD joint body relationships at reset and observed stage changes; "
                    "object state writes are audited separately",
                }

            def notice_changed(notice, _sender):
                structural = bool(notice.GetResyncedPaths())
                bindings = any(
                    path.name in {"physics:body0", "physics:body1", "physics:jointEnabled"}
                    for path in notice.GetChangedInfoOnlyPaths()
                )
                if structural or bindings:
                    inspect()

            inspect()
            self._inspect_bindings = inspect
            self._binding_callback = notice_changed  # Tf holds a weak callback reference.
            self._binding_listener = Tf.Notice.Register(
                Usd.Notice.ObjectsChanged, self._binding_callback, stage
            )
        for label, obj in environment.scene_manager._rigid_and_dynamic_objects[0].items():
            self.guard(
                obj,
                label,
                [
                    "set_world_pose",
                    "set_local_pose",
                    "set_linear_velocity",
                    "set_angular_velocity",
                    "set_local_scale",
                ],
            )
            self.guard(
                obj._rigid_prim_view,
                label,
                [
                    "set_world_poses",
                    "set_local_poses",
                    "set_linear_velocities",
                    "set_angular_velocities",
                ],
            )
        for i, robot in enumerate(environment.robot_manager.robot_key):
            self.guard(robot, f"robot{i}", ["write_joint_state_to_sim", "write_root_pose_to_sim"])

    def guard(self, obj, label, names):
        for name in names:
            if not hasattr(obj, name):
                continue
            original = getattr(obj, name)
            self.restore.append((obj, name, original))

            def denied(*args, label=label, name=name, **kwargs):
                self.writes.append({"entity": label, "operation": name})
                raise RuntimeError(f"forbidden runtime physical-state write: {label}.{name}")

            setattr(obj, name, denied)

    def close(self):
        if self._binding_listener is not None:
            self._inspect_bindings()
            self._binding_listener.Revoke()
            self._binding_listener = None
            self._binding_callback = None
        for obj, name, original in self.restore:
            setattr(obj, name, original)
