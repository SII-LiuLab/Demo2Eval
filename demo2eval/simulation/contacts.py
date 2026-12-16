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

        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        self.simulation = tensors.create_simulation_view("numpy")
        self.simulation.set_subspace_roots("/")
        self.views = []
        self.names = []
        actors = list(environment.scene_manager._rigid_and_dynamic_objects[0].values())
        actors += list(environment.scene_manager._geometry_objects[0].values())
        paths = [a._prim_path for a in actors]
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
        return np.asarray([view.get_net_contact_forces(dt)[0] for view in self.views])

    def read(self, dt: float):
        rows = np.zeros((len(self.views), len(self.filters), 5))
        for pairs, view in zip(rows, self.views, strict=True):
            forces, _, normals, distances, counts, starts = view.get_contact_data(dt)
            if counts.shape != starts.shape or counts.shape != (1, len(self.filter_owners)):
                raise ValueError("contact pairs do not match the configured filters")
            if int(counts.sum()) >= view.max_contact_data_count:
                raise RuntimeError("contact buffer saturated; increase the declared job capacity")
            for j in np.flatnonzero(counts[0]):
                n, offset = int(counts[0, j]), int(starts[0, j])
                hit = slice(offset, offset + n)
                pair = pairs[self.filter_owners[j]]
                pair[:3] += (forces[hit].reshape(n, 1) * normals[hit]).sum(0)
                pair[3] = max(pair[3], -float(distances[hit].min()))
                pair[4] += n
        return rows.astype(np.float32)

    def impulses(self, dt: float):
        """Contact-point impulses for one physical step, outside policy observations.

        Normal columns: subject, filter, point_xyz_m, impulse_xyz_Ns, separation_m.
        Friction columns omit separation. The backend returns forces scaled by dt;
        multiplying here retains the actual impulse, rather than a servo-rate sample.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("contact impulses need a positive physical timestep")

        def rows(subject, view, data):
            force, points, *extra, counts, starts = data
            counts = counts[0].astype(np.int64)
            total = int(counts.sum())
            if total >= view.max_contact_data_count:
                raise RuntimeError("contact buffer saturated; impulse diagnostic is incomplete")
            offsets = starts[0].astype(np.int64) - (np.cumsum(counts) - counts)
            index = np.repeat(offsets, counts) + np.arange(total)
            columns = [
                np.full(total, subject),
                np.repeat(self.filter_owners, counts),
                points[index],
            ]
            if extra:
                normals, distances = extra
                impulse = force[index].reshape(-1, 1) * normals[index] * dt
                columns.extend((impulse, distances[index]))
            else:
                columns.append(force[index] * dt)
            return np.column_stack(columns)

        normal, friction = [], []
        for subject, view in enumerate(self.views):
            normal.append(rows(subject, view, view.get_contact_data(dt)))
            friction.append(rows(subject, view, view.get_friction_data(dt)))
        return {"normal": np.concatenate(normal), "friction": np.concatenate(friction)}
