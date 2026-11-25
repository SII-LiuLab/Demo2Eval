"""Native link poses and a reusable inventory of actual interaction colliders."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from demo2eval.simulation.links import body_paths


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class InteractionRecorder:
    def __init__(self, environment):
        self.environment = environment
        self.keys = tuple(environment.robot_manager.robot_key)
        self.names, self.paths = [], []
        for robot, key in zip(environment.spec.robots, self.keys, strict=True):
            links = body_paths(key)
            self.names.extend(f"{robot.name}/{name}" for name in key.body_names)
            self.paths.extend(links[name] for name in key.body_names)
        self.samples = []

    def read(self):
        rows = [_array(key.root_physx_view.get_link_transforms())[0] for key in self.keys]
        value = np.concatenate(rows, axis=0)
        if value.shape != (len(self.names), 7) or not np.isfinite(value).all():
            raise RuntimeError("native link pose readback differs from SDK body identities")
        self.samples.append(value.copy())

    def arrays(self):
        return {
            "link_names": np.asarray(self.names),
            "link_paths": np.asarray(self.paths),
            "link_pose_m_xyzw": np.asarray(self.samples),
            "link_pose_scope": np.asarray(
                "PhysX articulation link readback; not TCP or nominal FK"
            ),
        }

    def inventory(self, output):
        import omni.physx
        from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

        environment = self.environment
        roots = dict(zip(self.paths, self.names, strict=True))
        objects = [
            *environment.scene_manager._rigid_and_dynamic_objects[0].values(),
            *environment.scene_manager._geometry_objects[0].values(),
        ]
        roots.update({obj._prim_path: obj.instance_config["label"] for obj in objects})
        cache, rows, geometry = UsdGeom.XformCache(), [], {}
        for root, name in roots.items():
            prim = environment.stage.GetPrimAtPath(root)
            for collider in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if not collider.HasAPI(UsdPhysics.CollisionAPI) or (
                    UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False
                ):
                    continue
                path = str(collider.GetPath())
                shape = {}
                for attribute in collider.GetAttributes():
                    key = attribute.GetName()
                    if key in {
                        "points",
                        "faceVertexIndices",
                        "faceVertexCounts",
                        "size",
                        "radius",
                        "height",
                        "axis",
                        "extent",
                    }:
                        raw = attribute.Get()
                        if raw is not None:
                            value = np.asarray(raw)
                            if value.dtype.kind in "iuf":
                                geometry[f"shape_{len(rows)}_{key}"] = value
                                shape[key] = {
                                    "shape": list(value.shape),
                                    "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                                }
                            else:
                                shape[key] = str(raw)
                material = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial(
                    materialPurpose="physics"
                )[0]
                properties = {}
                if material:
                    api = UsdPhysics.MaterialAPI(material.GetPrim())
                    properties = {
                        "static_friction": api.GetStaticFrictionAttr().Get(),
                        "dynamic_friction": api.GetDynamicFrictionAttr().Get(),
                        "restitution": api.GetRestitutionAttr().Get(),
                    }
                mesh_api = UsdPhysics.MeshCollisionAPI(collider)
                approximation = mesh_api.GetApproximationAttr().Get() if mesh_api else None
                cooked = {"status": "not-a-convex-mesh", "hulls": []}
                if collider.IsA(UsdGeom.Mesh) and approximation in {
                    "convexHull",
                    "convexDecomposition",
                }:
                    statuses, hulls = [], []

                    def ready(status, values, statuses=statuses, hulls=hulls):
                        statuses.append(str(status))
                        hulls.extend(np.asarray(h.vertices).copy() for h in values)

                    try:
                        omni.physx.get_physx_cooking_interface().request_convex_collision_representation(
                            stage_id=UsdUtils.StageCache.Get().GetId(environment.stage).ToLongInt(),
                            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(collider.GetPath()),
                            run_asynchronously=False,
                            on_result=ready,
                        )
                        keys = []
                        for index, vertices in enumerate(hulls):
                            key = f"cooked_{len(rows)}_{index}"
                            geometry[key] = vertices
                            keys.append(key)
                        cooked = {
                            "status": "native-readback"
                            if hulls and all(s.endswith("RESULT_VALID") for s in statuses)
                            else "unknown",
                            "native_status": statuses,
                            "hulls": keys,
                            "frame": "collider-local stage units; apply the recorded transform",
                        }
                    except (ValueError, RuntimeError) as error:
                        cooked = {"status": "unknown", "error": str(error), "hulls": []}
                rows.append(
                    {
                        "body": name,
                        "body_path": root,
                        "path": path,
                        "type": collider.GetTypeName(),
                        "geometry": shape,
                        "approximation": approximation,
                        "cooked_geometry": cooked,
                        "world_transform_usd_row_vectors": np.asarray(
                            cache.GetLocalToWorldTransform(collider)
                        ).tolist(),
                        "body_transform_usd_row_vectors": np.asarray(
                            cache.GetLocalToWorldTransform(collider)
                            * cache.GetLocalToWorldTransform(prim).GetInverse()
                        ).tolist(),
                        "material": str(material.GetPath()) if material else None,
                        "material_properties": properties,
                    }
                )
        report = {
            "version": "interaction-colliders-1",
            "world_frame": environment.spec.world_frame,
            "stage_meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(environment.stage)),
            "colliders": rows,
            "link_names": self.names,
            "scope": "Loaded active USD collision geometry/materials and transforms. "
            "Authored mesh surfaces are not claimed to equal cooked hulls or source geometry. "
            "Task cooking audit remains separate; dynamic link poses are native PhysX readbacks.",
        }
        output.write_text(json.dumps(report, indent=2, allow_nan=False))
        np.savez_compressed(output.with_suffix(".npz"), **geometry)
        return {"path": str(output), "colliders": len(rows), "links": len(self.names)}
