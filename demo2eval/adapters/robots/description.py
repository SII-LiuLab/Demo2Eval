"""Resolve explicit embodiment descriptions; legacy YAM remains a named adapter."""

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from demo2eval.adapters.robots import COLLISION_TAG, EXCLUSION_TAG, normalize_urdf_extensions
from demo2eval.domain.contracts import RobotSpec, read_contract
from demo2eval.domain.embodiment import Embodiment


def describe(spec: RobotSpec, asset: Path | None = None) -> Embodiment:
    if spec.description is None:
        if spec.model != "yam":
            raise ValueError(f"{spec.model}: supply an explicit embodiment description")
        from demo2eval.adapters.robots.yam import native_description

        result = native_description(asset or Path("yam.usd"))
    else:
        source = spec.description.resolve()
        result = read_contract(source, Embodiment)
        result = result.model_copy(
            update={
                key: (source.parent / getattr(result, key)).resolve() for key in ("urdf", "usd")
            }
        )
        if asset is not None and result.usd != asset.resolve():
            raise ValueError("selected native robot differs from its embodiment description")
    if result.family != spec.model or result.arm_joints != spec.joints:
        raise ValueError("robot model/channel declaration disagrees with its embodiment")
    if len(spec.gripper_channels) != 1:
        raise ValueError("this native adapter supports one declared parallel-gripper channel")
    return result


def geometry_models(scene, asset: Path, models: Path, cache: Path):
    """Resolve nominal geometry through the declared embodiment, never a guessed family."""
    from demo2eval.adapters.robots.urdf import URDFModel

    result = {}
    for robot in scene.robots:
        if robot.description is None and robot.model == "yam":
            from demo2eval.adapters.robots.yam import RobotModel

            result[robot.name] = RobotModel.i2rt(models)
        else:
            description = describe(robot, asset)
            result[robot.name] = URDFModel(
                description.urdf,
                cache_dir=cache / robot.name,
                family=description.family,
                finger_coordinates={f.joint: f for f in description.fingers},
            )
    return result


def validate_source(description: Embodiment, *, require_collision: bool = True) -> dict:
    if not description.urdf.is_file() or not description.usd.is_file():
        raise ValueError("embodiment needs both the matching URDF and native USD")
    model = ET.parse(description.urdf).getroot()
    joints = {j.attrib["name"]: j for j in model.findall("joint")}
    checked, visiting = {}, set()

    def travel(name):
        if name in checked:
            return checked[name]
        if name not in joints or name in visiting:
            raise ValueError("mimic mechanism has an absent driver or cycle")
        visiting.add(name)
        joint = joints[name]
        limits = joint.find("limit")
        bounds = (float(limits.get("lower")), float(limits.get("upper")))
        mimic = joint.find("mimic")
        if mimic is not None:
            driver = mimic.get("joint")
            low, high = travel(driver)
            if joints[driver].get("type") != joint.get("type"):
                raise ValueError("mimic mechanism mixes angular and linear coordinates")
            scale, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))
            mapped = tuple(sorted((low * scale + offset, high * scale + offset)))
            if mapped[0] < bounds[0] - 1e-8 or mapped[1] > bounds[1] + 1e-8:
                raise ValueError(f"{name}: source limits block the declared mimic travel")
            bounds = mapped
        visiting.remove(name)
        checked[name] = bounds
        return bounds

    for name, joint in joints.items():
        if joint.find("mimic") is not None:
            travel(name)
    links = {link.attrib["name"] for link in model.findall("link")}
    if not {description.base_link, description.tool_link} <= links:
        raise ValueError("embodiment base/tool frame is absent from its URDF")
    if not set(description.non_colliding_links) <= links:
        raise ValueError("non-colliding body declaration references an unknown source link")
    for name in description.arm_joints:
        if name not in joints or joints[name].get("type") not in {"revolute", "continuous"}:
            raise ValueError("declared arm channels must identify URDF rotational joints")
    for finger in description.fingers:
        joint = joints.get(finger.joint)
        kind = "prismatic" if finger.unit == "m" else "revolute"
        if joint is None or joint.get("type") != kind:
            raise ValueError("gripper transmission units disagree with its source joint type")
        limits = joint.find("limit").attrib
        if (
            min(finger.closed, finger.open) < float(limits["lower"]) - 1e-8
            or max(finger.closed, finger.open) > float(limits["upper"]) + 1e-8
        ):
            raise ValueError("gripper transmission exceeds its unchanged source URDF limits")
    if require_collision:
        relevant = {description.base_link, description.tool_link}
        relevant.update(
            joints[name].find("child").attrib["link"]
            for name in (*description.arm_joints, *(f.joint for f in description.fingers))
        )
        missing = [
            link.attrib["name"]
            for link in model.findall("link")
            if link.attrib["name"] in relevant
            and link.attrib["name"] not in description.non_colliding_links
            and link.find("visual") is not None
            and link.find("collision/geometry") is None
        ]
        if missing:
            raise ValueError(
                "physical replay requires declared source colliders on visual robot bodies: "
                + ", ".join(missing)
                + "; a visual-only URDF may be inspected only under model admission"
            )
        physical = {link.attrib["name"]: link for link in model.findall("link")}
        missing_inertia = [
            joints[name].find("child").attrib["link"]
            for name in (*description.arm_joints, *(f.joint for f in description.fingers))
            if physical[joints[name].find("child").attrib["link"]].find("inertial/mass") is None
        ]
        if missing_inertia:
            raise ValueError(
                "movable robot bodies lack declared inertia; importer defaults are not physical "
                "evidence: " + ", ".join(missing_inertia)
            )
    return joints


def compile_virtual_gripper(source: Path, output: Path, *, driver: str, primary: str) -> dict:
    """Eliminate an explicitly selected empty mimic driver, preserving physical coordinates.

    The upstream arm model is read-only. An empty leaf is a generalized coordinate,
    not a one-kilogram payload. Re-express its affine mimic chain through one physical
    finger; leave every actual body's pose, inertia, geometry and joint limits intact.
    This handles a reviewed static URDF pattern, not arbitrary Xacro or transmissions.
    """
    source, output = source.resolve(strict=True), output.absolute()
    if output.exists() or output.is_symlink() or output.resolve() == source:
        raise ValueError("compile into a new owned file; never replace source assets")
    data = source.read_bytes()
    root = ET.fromstring(data)
    normalize_urdf_extensions(root)
    if root.tag != "robot" or any(
        node.tag not in {"link", "joint", "material", COLLISION_TAG, EXCLUSION_TAG}
        for node in root
    ):
        raise ValueError("virtual-gripper compilation requires a reviewed static URDF")
    joints = {j.attrib["name"]: j for j in root.findall("joint")}
    links = {link.attrib["name"]: link for link in root.findall("link")}
    if driver not in joints or joints[driver].get("type") != "prismatic":
        raise ValueError("select an explicit prismatic virtual driver")
    if any(
        node.tag not in {"parent", "child", "origin", "axis", "limit"} for node in joints[driver]
    ):
        raise ValueError("virtual driver must be independent and have no passive dynamics")
    child = joints[driver].find("child").attrib["link"]
    if (
        child not in links
        or len(links[child])
        or any(j.find("parent").attrib["link"] == child for j in joints.values())
    ):
        raise ValueError("virtual driver must end at a completely empty leaf link")
    followers = {
        name: joint
        for name, joint in joints.items()
        if joint.find("mimic") is not None and joint.find("mimic").get("joint") == driver
    }
    if primary not in followers or len(followers) < 2:
        raise ValueError("select a physical primary from at least two direct mimic followers")
    coefficients = {}
    for name, joint in followers.items():
        if joint.get("type") != "prismatic":
            raise ValueError("gripper mimic coordinates must share metre units")
        node = joint.find("mimic")
        coefficients[name] = (float(node.get("multiplier", "1")), float(node.get("offset", "0")))
        if not all(math.isfinite(v) for v in coefficients[name]) or coefficients[name][0] == 0:
            raise ValueError("virtual gripper needs finite nonzero affine transmissions")
    scale, offset = coefficients[primary]
    driver_bounds = joints[driver].find("limit").attrib
    primary_bounds = joints[primary].find("limit").attrib
    mapped = sorted(scale * float(driver_bounds[k]) + offset for k in ("lower", "upper"))
    if any(
        not math.isclose(mapped[i], float(primary_bounds[k]), abs_tol=1e-12, rel_tol=0)
        for i, k in enumerate(("lower", "upper"))
    ):
        raise ValueError("virtual driver limits must map exactly to physical primary limits")
    for name, joint in followers.items():
        node = joint.find("mimic")
        if name == primary:
            joint.remove(node)
        else:
            multiplier, bias = coefficients[name]
            ratio, translation = multiplier / scale, bias - multiplier / scale * offset
            if not math.isfinite(ratio) or not math.isfinite(translation):
                raise ValueError("re-expressed mimic coordinates are not finite")
            node.attrib.clear()
            node.attrib.update(
                joint=primary,
                multiplier=repr(ratio),
                offset=repr(translation),
            )
    root.remove(joints[driver])
    root.remove(links[child])
    # A derived URDF can live elsewhere; explicit local resource relocation is the
    # only additional transformation, and the native packager subsequently pins it.
    for mesh in root.iter("mesh"):
        filename = mesh.attrib["filename"]
        if "://" in filename:
            raise ValueError("resolve package URIs before compiling a native gripper")
        mesh.set("filename", str((source.parent / filename).resolve(strict=True)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        ET.ElementTree(root).write(stream, encoding="utf-8", xml_declaration=True)
    return {
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "compiled_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "removed_empty_link": child,
        "removed_driver": driver,
        "primary": primary,
        "driver_to_primary": {"multiplier": scale, "offset": offset},
        "source_follower_transmissions": coefficients,
        "scope": "nominal kinematic equivalence; physical actuation still requires validation",
    }
