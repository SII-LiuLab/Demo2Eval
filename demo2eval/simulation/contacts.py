"""Read native contact forces and separation distances, outside policy observations."""

from __future__ import annotations

import json
import os

import numpy as np


def configured_subjects() -> tuple[str, ...] | None:
    if "DEMO2EVAL_CONTACT_SUBJECTS" not in os.environ:
        return None
    subjects = json.loads(os.environ["DEMO2EVAL_CONTACT_SUBJECTS"])
    if not isinstance(subjects, list) or any(not isinstance(name, str) for name in subjects):
        raise ValueError("contact subjects need an explicit list of body identities")
    return tuple(subjects)


class ContactRecorder:
    def __init__(self, environment, subjects: tuple[str, ...] | None = None):
        import carb
        import omni.physics.tensors as tensors
        from pxr import PhysxSchema, Usd, UsdPhysics

        # IsaacLab disables processing until a contact sensor explicitly requests it.
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        self.simulation = tensors.create_simulation_view("numpy")
        self.simulation.set_subspace_roots("/")
        self.views = []
        self.names = []
        actors = list(environment.scene_manager._rigid_and_dynamic_objects[0].values())
        actors += list(environment.scene_manager._geometry_objects[0].values())
        paths = [a._prim_path for a in actors]
        # PhysX filters dynamic bodies by actor path, but static geometry by
        # collider path. Our static asset Xform deliberately has no rigid body.
        # Static compound parts have separate native actor identities; their
        # parent Xform is not a native actor. Aggregate exact parts back to labels.
        filter_paths, self.filter_owners = [], []
        for owner, path in enumerate(paths):
            prim = environment.stage.GetPrimAtPath(path)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                native_paths = [path]
            else:
                native_paths = [
                    str(p.GetPath())
                    for p in Usd.PrimRange(prim)
                    if p.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                ]
            filter_paths.extend(native_paths)
            self.filter_owners.extend([owner] * len(native_paths))
        self.filters = [a.instance_config["label"] for a in actors]
        for index, key in enumerate(environment.robot_manager.robot_key):
            from demo2eval.simulation.links import body_paths

            for body, path in body_paths(key).items():
                self.filter_owners.append(len(paths))
                paths.append(path)
                filter_paths.append(path)
                self.filters.append(f"{environment.spec.robots[index].name}/{body}")
        selected = environment.spec.task.objects if subjects is None else subjects
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(self.filters)
        ):
            raise ValueError("contact subjects must identify unique declared rigid bodies")
        paths_by_name = dict(zip(self.filters, paths, strict=True))
        self.readback = {
            "processing_enabled": not carb.settings.get_settings().get(
                "/physics/disableContactProcessing"
            ),
            "filter_paths": filter_paths,
            "filter_labels": [self.filters[i] for i in self.filter_owners],
            "subjects": {},
        }
        for label in selected:
            prim = environment.stage.GetPrimAtPath(paths_by_name[label])
            self.readback["subjects"][label] = {
                "path": paths_by_name[label],
                "contact_report_api": prim.HasAPI(PhysxSchema.PhysxContactReportAPI),
                "rigid_body_api": prim.HasAPI(UsdPhysics.RigidBodyAPI),
            }
            view = self.simulation.create_rigid_contact_view(
                paths_by_name[label], filter_paths, 4096
            )
            if view.sensor_count != 1 or view.filter_count != len(filter_paths):
                raise RuntimeError(
                    "native contact patterns did not preserve declared pair identities"
                )
            self.views.append(view)
            self.names.append(label)

    def net_forces(self, dt: float):
        """Unfiltered contact total, useful to detect an incomplete pair filter."""
        return np.asarray([view.get_net_contact_forces(dt)[0] for view in self.views])

    def read(self, dt: float):
        rows = []
        for view in self.views:
            forces, _, normals, distances, counts, starts = view.get_contact_data(dt)
            if int(counts.sum()) >= view.max_contact_data_count:
                raise RuntimeError("contact buffer saturated; increase the declared job capacity")
            pairs = np.zeros((len(self.filters), 5))
            for owner, count, start in zip(self.filter_owners, counts[0], starts[0], strict=True):
                n, offset = int(count), int(start)
                if n:
                    force = (forces[offset : offset + n] * normals[offset : offset + n]).sum(0)
                    depth = max(0.0, -float(distances[offset : offset + n].min()))
                else:
                    force, depth = np.zeros(3), 0.0
                pairs[owner, :3] += force
                pairs[owner, 3] = max(pairs[owner, 3], depth)
                pairs[owner, 4] += n
            rows.append(pairs)
        return np.asarray(rows, dtype=np.float32)

    def impulses(self, dt: float):
        """Contact-point impulses for one physical step, outside policy observations.

        Normal columns: subject, filter, point_xyz_m, impulse_xyz_Ns, separation_m.
        Friction columns omit separation. The backend returns forces scaled by dt;
        multiplying here retains the actual impulse, rather than a servo-rate sample.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("contact impulses need a positive physical timestep")
        normal, friction = [], []
        for subject, view in enumerate(self.views):
            force, points, normals, distances, counts, starts = view.get_contact_data(dt)
            tangent, tangent_points, tangent_counts, tangent_starts = view.get_friction_data(dt)
            if max(int(counts.sum()), int(tangent_counts.sum())) >= view.max_contact_data_count:
                raise RuntimeError("contact buffer saturated; impulse diagnostic is incomplete")
            for pair, (count, start) in enumerate(zip(counts[0], starts[0], strict=True)):
                for index in range(int(start), int(start + count)):
                    impulse = np.asarray(force[index]).reshape(-1)[0] * normals[index] * dt
                    normal.append(
                        [
                            subject,
                            self.filter_owners[pair],
                            *points[index],
                            *impulse,
                            float(np.asarray(distances[index]).reshape(-1)[0]),
                        ]
                    )
            for pair, (count, start) in enumerate(
                zip(tangent_counts[0], tangent_starts[0], strict=True)
            ):
                for index in range(int(start), int(start + count)):
                    friction.append(
                        [
                            subject,
                            self.filter_owners[pair],
                            *tangent_points[index],
                            *(tangent[index] * dt),
                        ]
                    )
        return {
            "normal": np.asarray(normal, dtype=np.float64).reshape(-1, 9),
            "friction": np.asarray(friction, dtype=np.float64).reshape(-1, 8),
        }
