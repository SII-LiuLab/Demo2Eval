"""YAM contact-calibration adapter; validation always restarts full native dynamics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from demo2eval.adapters.datasets.npy_mp4 import NpyMp4Adapter, command_timeline
from demo2eval.adapters.robots.model import transform, vector
from demo2eval.adapters.robots.yam import RobotModel
from demo2eval.domain.contracts import (
    Claim,
    Contract,
    Finite,
    Pose,
    SceneSpec,
    Vec3,
    read_contract,
    write_contract,
)
from demo2eval.domain.time import MeasuredTrajectory
from demo2eval.reconstruction.geometry import geometry, read_stl
from demo2eval.runtime.provenance import digest
from demo2eval.simulation.audit import validate_reference_protocol


class ContactFit(Contract):
    scene: Path
    backend: Literal["trimesh", "warp"] = "trimesh"
    episode: Path
    models: Path
    reference: Path
    reference_scene: Path
    object_name: str
    holder: str
    receiver: str
    holder_links: tuple[str, ...]
    holder_frame: str
    receiver_links: tuple[str, ...]
    time_s: Finite = Field(ge=0)
    anchor_time_s: Finite = Field(ge=0)
    translation_bounds_m: Vec3
    rotation_bounds_rad: Vec3
    surface_samples: int = Field(default=256, ge=64, le=2048)
    max_evaluations: int = Field(default=240, ge=20, le=2000)
    search_iterations: int = Field(default=4, ge=0, le=64)
    population: int = Field(default=4, ge=4, le=32)


def matrix(pose: Pose) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
    result[:3, 3] = pose.position_m
    return result


def fit(request: ContactFit, output: Path) -> dict:
    import trimesh

    scene = read_contract(request.scene, SceneSpec)
    previous = read_contract(request.reference_scene, SceneSpec)
    reference_report = yaml.safe_load((request.reference / "replay.yaml").read_text())
    validate_reference_protocol(scene, reference_report, (request.holder, request.receiver))
    if reference_report.get("scene_sha256") != digest(request.reference_scene):
        raise ValueError("contact anchor scene failed its recorded hash check")
    if (
        scene.case != previous.case
        or request.episode.name != scene.case
        or request.holder == request.receiver
    ):
        raise ValueError("contact calibration needs one episode and two distinct robot identities")
    robots = {r.name: r for r in scene.robots}
    if not {request.holder, request.receiver} <= robots.keys() or any(
        r.model != "yam" for r in robots.values()
    ):
        raise ValueError("this tool requires explicitly selected YAM nominal-FK adapters")
    if any(v < 0 for v in (*request.translation_bounds_m, *request.rotation_bounds_rad)):
        raise ValueError("contact search bounds must be nonnegative SI magnitudes")
    asset = next(
        a
        for a in scene.assets
        if a.name == next(i.asset for i in scene.instances if i.name == request.object_name)
    )
    old_asset = next(
        a
        for a in previous.assets
        if a.name == next(i.asset for i in previous.instances if i.name == request.object_name)
    )
    if (
        asset.shape != old_asset.shape
        or asset.dimensions_m != old_asset.dimensions_m
        or asset.parameters != old_asset.parameters
    ):
        raise ValueError("reference contact anchor has different object geometry")
    model = RobotModel.i2rt(request.models)
    bundle = NpyMp4Adapter().read(request.episode)
    trace = np.load(request.reference / "replay.npz", allow_pickle=False)
    if not 0 <= request.anchor_time_s <= request.time_s <= trace["time_s"][-1]:
        raise ValueError("contact and anchor times must lie inside the physical recording")
    index = int(np.argmin(abs(trace["time_s"] - request.time_s)))
    anchor_index = int(np.argmin(abs(trace["time_s"] - request.anchor_time_s)))
    epoch = int(trace["origin_unix_ns"]) + round(float(trace["time_s"][index]) * 1e9)
    states = {}
    for name in (request.holder, request.receiver):
        timeline = MeasuredTrajectory(command_timeline(bundle, name, "state"))
        states[name] = timeline.sample(
            (epoch - timeline.origin_ns) * 1e-9,
            initial=np.r_[robots[name].initial_joint_rad, robots[name].initial_gripper],
        )
    holder = robots[request.holder]
    order = [r.name for r in previous.robots]
    hindex = order.index(request.holder)
    offset = sum(len(r.joints) for r in previous.robots[:hindex])
    qsim = trace["joint_rad"][anchor_index, offset : offset + len(holder.joints)]
    if "gripper_limits_m" in trace:
        limits = trace["gripper_limits_m"][hindex]
    else:
        # Legacy traces use the explicitly selected source tool's prismatic ranges.
        limits = np.array(
            [vector(j.get("range"), ()) for j in model.joints if j.get("type") == "slide"]
        )
    gsim = float(
        (
            (trace["gripper_position_m"][anchor_index, hindex] - limits[:, 0])
            / (limits[:, 1] - limits[:, 0])
        ).mean()
    )
    poses_sim, _ = model.fk(model.state_map(holder.joints, qsim, gsim))
    poses_raw, _ = model.fk(
        model.state_map(holder.joints, states[holder.name][:-1], float(states[holder.name][-1]))
    )
    object_index = list(trace["object_names"]).index(request.object_name)
    recorded = trace["objects_pose"][anchor_index, object_index]
    # This is a model-derived calibration anchor, never a pose applied during replay.
    coin_pose = matrix(Pose(position_m=tuple(recorded[:3]), quaternion_xyzw=tuple(recorded[3:])))
    world_holder = matrix(holder.pose)
    anchor = (
        world_holder
        @ poses_raw[request.holder_frame]
        @ np.linalg.inv(matrix(previous.robots[hindex].pose) @ poses_sim[request.holder_frame])
        @ coin_pose
    )
    mesh, _ = geometry(asset)
    object_mesh = trimesh.Trimesh(
        mesh.vertices @ anchor[:3, :3].T + anchor[:3, 3], mesh.faces, process=False
    )
    object_points, object_faces = trimesh.sample.sample_surface(object_mesh, 512, seed=0)
    object_normals = object_mesh.face_normals[object_faces]

    def tools(name, links):
        robot = robots[name]
        values = states[name]
        poses, _ = model.fk(model.state_map(robot.joints, values[:-1], float(values[-1])))
        result, velocities = [], []
        for link in links:
            body = next(b for b in model.bodies if b.attrib["name"] == link)
            joint = body.find("joint")
            if joint is None or joint.get("type") != "slide":
                raise ValueError("this contact method needs declared prismatic closing links")
            low, high = vector(joint.get("range"), ())
            direction = (
                matrix(robot.pose)[:3, :3]
                @ poses[link][:3, :3]
                @ vector(joint.get("axis"), (0, 0, 1))
            )
            direction = direction / np.linalg.norm(direction)
            for geom in body.findall("geom"):
                if geom.get("contype") == "0":
                    continue
                source = read_stl(model.meshes[geom.attrib["mesh"]])
                world = matrix(robot.pose) @ poses[link] @ transform(geom)
                part = trimesh.Trimesh(
                    source.vertices @ world[:3, :3].T + world[:3, 3], source.faces, process=False
                )
                if not part.is_watertight or not part.is_winding_consistent:
                    raise ValueError(
                        "contact inference needs closed, consistently oriented source meshes"
                    )
                result.append(part)
                velocities.append(direction * (high - low))
        if not result:
            raise ValueError("contact inference found no declared tool meshes")
        return result, velocities

    left, _ = tools(request.holder, request.holder_links)
    right, opening_velocity = tools(request.receiver, request.receiver_links)
    from demo2eval.adapters.geometry import make_query

    lqueries = [make_query(m, request.backend) for m in left]
    rqueries = [make_query(m, request.backend) for m in right]
    lpoints = np.concatenate(
        [trimesh.sample.sample_surface(m, request.surface_samples, seed=0)[0] for m in left]
    )
    rpoint_sets = [
        trimesh.sample.sample_surface(m, request.surface_samples, seed=0)[0] for m in right
    ]
    receiver_opening = float(states[request.receiver][-1])
    receiver = robots[request.receiver]
    original = matrix(receiver.pose)
    span = np.r_[request.translation_bounds_m, request.rotation_bounds_rad]
    tolerances = np.maximum(span / 2, 1e-8)

    def candidate(values):
        rotation = original[:3, :3] @ Rotation.from_rotvec(values[3:]).as_matrix()
        position = original[:3, 3] + values[:3]
        delta = rotation @ original[:3, :3].T
        return delta, position - delta @ original[:3, 3], rotation, position

    def evaluate(values, details=False):
        delta, shift, _, _ = candidate(values)
        local_object = (object_points - shift) @ delta
        gaps, costs, normal_cosines, face_cosines, blockage, penetrations = [], [], [], [], [], []
        for part, query, velocity, samples in zip(
            right, rqueries, opening_velocity, rpoint_sets, strict=True
        ):
            signed = query.signed_distance(local_object)
            _, distances, triangle = query.on_surface(local_object)
            unit = velocity / np.linalg.norm(velocity)
            normal = part.face_normals[triangle] @ (-unit)
            face = object_normals @ (delta @ unit)
            # Opposing inner faces must grip the object; touching an exterior edge
            # while the fingers can close completely is not a capture hypothesis.
            energy = (
                (distances / 0.0005) ** 2
                + 25 * np.maximum(0.8 - normal, 0) ** 2
                + 25 * np.maximum(0.8 - face, 0) ** 2
            )
            best_point = int(energy.argmin())
            gaps.append(float(distances[best_point]))
            costs.append(float(energy[best_point]))
            normal_cosines.append(float(normal[best_point]))
            face_cosines.append(float(face[best_point]))
            closed = query.signed_distance(local_object + receiver_opening * velocity)
            blockage.append(max(0.0, float(closed.max())))
            penetrations.append(max(0.0, float(signed.max())))
            for opening in (1.0, 0.5, 0.1, receiver_opening):
                offset = (opening - receiver_opening) * velocity
                distances = query.signed_distance((lpoints - shift) @ delta - offset)
                penetrations.append(max(0.0, float(distances.max())))
                points = (samples + offset) @ delta.T + shift
                for left_query in lqueries:
                    distances = left_query.signed_distance(points)
                    penetrations.append(max(0.0, float(distances.max())))
        penetration = np.asarray(penetrations)
        minimum_blockage = min(asset.dimensions_m) * 0.2
        cost = float(
            sum(costs)
            + 10 * np.sum((np.maximum(penetration - 0.0001, 0) / 0.0005) ** 2)
            + np.sum((np.maximum(minimum_blockage - np.array(blockage), 0) / 0.0001) ** 2)
            + 0.02 * np.sum((values / tolerances) ** 2)
        )
        if details:
            return {
                "loss": cost,
                "receiver_contact_gap_m": gaps,
                "inner_face_cosine": normal_cosines,
                "object_face_cosine": face_cosines,
                "closed_pose_blockage_m": blockage,
                "sampled_penetration_max_m": float(penetration.max()),
                "delta_translation_m": values[:3].tolist(),
                "delta_rotation_vector_rad": values[3:].tolist(),
            }
        return cost

    initial = evaluate(np.zeros(6), True)
    print("DEMO2EVAL contact objective", initial, flush=True)
    bounds = [(-float(v), float(v)) for v in span]
    search = differential_evolution(
        evaluate,
        bounds,
        seed=0,
        maxiter=request.search_iterations,
        popsize=request.population,
        polish=False,
        x0=np.zeros(6),
    )
    result = minimize(
        evaluate,
        search.x,
        method="Powell",
        bounds=bounds,
        options={"maxfev": request.max_evaluations, "maxiter": 15, "xtol": 1e-5, "ftol": 1e-4},
    )
    best = result.x if result.fun < search.fun else search.x
    if evaluate(best) >= initial["loss"]:
        best = np.zeros(6)
    _, _, rotation, position = candidate(best)
    fitted = receiver.model_copy(
        update={
            "pose": Pose(
                position_m=tuple(position),
                quaternion_xyzw=tuple(Rotation.from_matrix(rotation).as_quat()),
            ),
            "provenance": Claim(
                kind="estimated",
                source=f"{request.reference}/{digest(request.reference / 'replay.npz')}",
                note="Contact calibration from nominal FK and a model-derived anchor; "
                "independent visual and full-dynamics validation required.",
            ),
        }
    )
    updated = SceneSpec.model_validate(
        scene.model_copy(
            update={
                "robots": tuple(fitted if r.name == receiver.name else r for r in scene.robots),
                "version": "contact-calibration-proposal-1",
            }
        ).model_dump()
    )
    write_contract(output, updated)
    report = {
        "initial": initial,
        "proposal": evaluate(best, True),
        "sample_time_s": float(trace["time_s"][index]),
        "anchor_kind": "model_derived",
        "scope": "sampled static contact proposal; not a successful dynamic replay",
        "native_validation_required": True,
        "reference_sha256": digest(request.reference / "replay.npz"),
    }
    output.with_suffix(".fit.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(fit(read_contract(args.request, ContactFit), args.output), flush=True)


if __name__ == "__main__":
    main()
