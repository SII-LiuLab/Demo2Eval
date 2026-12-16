import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from demo2eval.reconstruction.geometry import geometry


def stack_interface(lower, upper, *, released_stack=False):
    gap = upper[:, 2].min() - lower[:, 2].max()
    if not -0.001 <= gap <= 0.002:
        return False
    overlap = np.minimum(lower[:, :2].max(0), upper[:, :2].max(0)) - np.maximum(
        lower[:, :2].min(0), upper[:, :2].min(0)
    )
    area = np.prod(np.maximum(overlap, 0))
    if released_stack:
        return area > 0
    return area >= 0.5 * min(np.prod(np.ptp(p[:, :2], axis=0)) for p in (lower, upper))


def cover_volume(parts, opening):
    vertices = np.vstack([part.vertices for part in parts])
    outer = ConvexHull(vertices).equations
    inner = []
    for part in parts:
        planes = ConvexHull(part.vertices).equations
        plane = planes[np.argmax(planes[:, 3])]
        if plane[3] <= 0:
            raise ValueError("cover collision parts must surround a clear local origin")
        inner.append(plane)
    inner = np.asarray(inner)
    axial = vertices @ opening
    toward_mouth = inner[:, :3] @ opening
    if np.any(axial.max() * toward_mouth + inner[:, 3] <= 0) or not np.any(
        axial.min() * toward_mouth + inner[:, 3] <= 0
    ):
        raise ValueError("cover collision parts must leave the mouth open and the rear closed")
    return np.vstack((outer, -inner))


class RelationSequence:
    def __init__(self, task, assets):
        self.task = task
        self.phases = task.sequence.phases
        self.relations = task.sequence.relations
        subjects = set(task.objects)
        self.supports = set()
        self.covers = {}
        self.cover_targets = tuple(
            sorted(
                {
                    target
                    for relation in self.relations.values()
                    if relation.kind == "cover"
                    for target in relation.targets
                }
            )
        )
        needed = set()
        collision = {}
        for name, relation in self.relations.items():
            if relation.kind == "support":
                self.supports.add(name)
                dynamic = subjects.intersection(relation.targets)
                if dynamic:
                    needed.update(dynamic | {relation.subject})
            else:
                axis = relation.opening_axis
                opening = np.eye(3)["XYZ".index(axis[-1])] * (-1 if axis.startswith("-") else 1)
                volumes = {}
                for target in relation.targets:
                    if target not in collision:
                        collision[target] = geometry(assets[target])[1]
                    volumes[target] = cover_volume(collision[target], opening)
                self.covers[name] = opening, volumes
                needed.add(relation.subject)
        self.vertices = {
            name: np.unique(np.vstack([p.vertices for p in geometry(assets[name])[1]]), axis=0)
            for name in needed
        }
        self.required = [set(phase.present) for phase in self.phases]
        self.forbidden = [set(phase.absent) for phase in self.phases]
        self.guards = [
            (set(), self.forbidden[0]),
            *[
                (a & b, c & d)
                for a, b, c, d in zip(
                    self.required[:-1],
                    self.required[1:],
                    self.forbidden[:-1],
                    self.forbidden[1:],
                    strict=True,
                )
            ],
        ]
        self.reset()

    def reset(self):
        self.phase = 0
        self.since = None
        self.completed = []
        self.violation = None

    def step(self, time_s, bodies, still, released, contacts):
        if contacts is None:
            raise ValueError("ordered relations require named native contacts")
        subjects, filters, forces = contacts
        subject_index = {name: i for i, name in enumerate(subjects)}
        filter_index = {name: i for i, name in enumerate(filters)}
        if (
            not set(self.task.objects) <= subject_index.keys()
            or len(subject_index) != len(subjects)
            or len(filter_index) != len(filters)
            or forces.shape != (len(subjects), len(filters), 5)
            or not np.isfinite(forces).all()
            or any(
                target not in filter_index
                for name in self.supports
                for target in self.relations[name].targets
            )
        ):
            raise ValueError("ordered relations lack complete native contact channels")
        rotations = {
            name: Rotation.from_quat(body.quaternion_xyzw) for name, body in bodies.items()
        }
        points = {
            name: rotations[name].apply(vertices) + bodies[name].position
            for name, vertices in self.vertices.items()
        }
        observed = {}
        for key, relation in self.relations.items():
            subject = relation.subject
            matched = []
            if relation.kind == "support":
                for target in relation.targets:
                    force = forces[subject_index[subject], filter_index[target]]
                    if (
                        force[4] > 0
                        and force[2] >= self.task.contact_force_min_n
                        and (
                            target not in bodies or stack_interface(points[target], points[subject])
                        )
                    ):
                        matched.append(target)
            else:
                axis, volumes = self.covers[key]
                for target, planes in volumes.items():
                    frame = rotations[target]
                    if frame.apply(axis)[2] > -np.cos(np.deg2rad(10)):
                        continue
                    local = frame.inv().apply(points[subject] - bodies[target].position)
                    if np.all(
                        local @ planes[:, :3].T + planes[:, 3] <= 8 * np.finfo(np.float32).eps
                    ):
                        matched.append(target)
            observed[key] = matched
        present = {key for key, targets in observed.items() if targets}
        current = min(self.phase, len(self.phases) - 1)
        final = current == len(self.phases) - 1
        missing = self.required[current] - present
        unexpected = self.forbidden[current] & present
        must_keep, must_stay_absent = self.guards[current]
        guard = sorted((must_keep - present) | (must_stay_absent & present))
        robot_columns = [i for i, name in enumerate(filters) if "/" in name]
        if not robot_columns:
            raise ValueError("ordered relations lack native robot contact filters")
        touching = np.linalg.norm(forces[:, robot_columns, :3], axis=-1).sum(axis=1)
        free = bool(np.all(touching < self.task.contact_force_min_n))
        separate_covers = True
        if self.task.sequence.distinct_covers:
            covered = [observed[name] for name in self.covers if observed[name]]
            if covered:
                matches = np.array(
                    [[name in options for name in self.cover_targets] for options in covered]
                )
                rows, cols = linear_sum_assignment(matches, maximize=True)
                separate_covers = len(rows) == len(covered) and bool(matches[rows, cols].all())
        valid = (
            not missing
            and not unexpected
            and separate_covers
            and still
            and free
            and (released or not final)
        )
        if self.violation is None and (guard or (self.phase == len(self.phases) and not valid)):
            self.violation = {
                "phase": self.phases[current].name,
                "time_s": time_s,
                "relations": guard,
            }
        if not valid or self.violation:
            self.since = None
        elif self.since is None:
            self.since = time_s
        dwell = time_s - self.since if self.since is not None else 0.0
        if self.phase < len(self.phases) and self.since is not None and dwell >= self.task.stable_s:
            self.completed.append(
                {"phase": self.phases[current].name, "begin_s": self.since, "end_s": time_s}
            )
            self.phase += 1
            if not final:
                self.since = None
        done = self.phase == len(self.phases) and self.violation is None and valid
        timeout = time_s >= self.task.timeout_s and not done
        reason = (
            "success" if done else "phase_order" if self.violation else self.phases[current].name
        )
        return (
            {
                "terminated": bool(done),
                "truncated": bool(timeout),
                "success": bool(done),
                "reason": reason,
            },
            {
                "phase": self.phases[current].name,
                "completed": list(self.completed),
                "violation": self.violation,
                "relation_matches": observed,
                "missing": sorted(missing),
                "unexpected": sorted(unexpected),
                "still": bool(still),
                "hands_clear": free,
                "distinct_covers": separate_covers,
                "released": bool(released),
                "dwell_s": dwell,
                "required_s": self.task.stable_s,
            },
        )


def verify_trace(scene, report, trace):
    """Re-evaluate the ordered relations directly from the signed native arrays."""
    from demo2eval.adapters.robots.description import describe
    from demo2eval.adapters.robots.gripper import gripper_adapter
    from demo2eval.simulation.predicates import BodyState, TaskEvaluator

    times = trace["time_s"]
    names = tuple(trace["object_names"])
    poses, velocities = trace["objects_pose"], trace["objects_velocity"]
    subject_names = tuple(trace["contact_object_names"])
    filters = tuple(trace["contact_filter_names"])
    forces = trace["contacts_force_xyz_N_depth_m_count"]
    fingers = trace["gripper_position_si"]
    if (
        names != scene.task.objects
        or set(subject_names) != set(names)
        or tuple(trace["robot_names"]) != tuple(robot.name for robot in scene.robots)
        or times.shape != (report["physical_steps"],)
        or not len(times)
        or not np.allclose(
            times, scene.physics_dt_s * np.arange(1, len(times) + 1), rtol=0, atol=1e-8
        )
        or poses.shape != (len(times), len(names), 7)
        or velocities.shape != (len(times), len(names), 6)
        or forces.shape != (len(times), len(subject_names), len(filters), 5)
        or not all(np.isfinite(a).all() for a in (poses, velocities, forces, fingers))
    ):
        raise ValueError("ordered task trace has mismatched bodies, time or native contacts")
    adapters = tuple(gripper_adapter(describe(robot)) for robot in scene.robots)
    joint_names = trace["gripper_joint_names"].tolist()
    evaluator = TaskEvaluator(scene)
    for time_s, p, v, load, fingers_at_time in zip(
        times, poses, velocities, forces, fingers, strict=True
    ):
        bodies = {
            name: BodyState(pose[:3], pose[3:], velocity[:3], velocity[3:])
            for name, pose, velocity in zip(names, p, v, strict=True)
        }
        released = all(
            adapter.predicate(joints, position) >= 0.8
            for adapter, joints, position in zip(
                adapters, joint_names, fingers_at_time, strict=True
            )
        )
        outcome = evaluator.step(
            time_s, bodies, released, object_contacts=(subject_names, filters, load)
        )
    if (
        outcome != report["task_outcome"]
        or evaluator.protocol["sequence"] != report["predicate_protocol"]["sequence"]
    ):
        raise ValueError("ordered native task outcome disagrees with its body and contact traces")
