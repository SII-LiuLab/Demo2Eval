import xml.etree.ElementTree as ET
from pathlib import Path

from demo2eval.domain.contracts import RobotSpec
from demo2eval.domain.embodiment import Embodiment

COLLISION_TAG = "demo2eval_collision"
EXCLUSION_TAG = "demo2eval_contact_exclusion"


def normalize_urdf_extensions(robot: ET.Element) -> None:
    """Read historical robot assets without altering their bytes."""
    legacy = {"arise_collision": COLLISION_TAG, "arise_contact_exclusion": EXCLUSION_TAG}
    for element in robot:
        element.tag = legacy.get(element.tag, element.tag)


def load_hardware(path: Path) -> Embodiment:
    from demo2eval.runtime.config import resolve_document

    robot = Embodiment.model_validate(resolve_document(path)[0])
    return robot.model_copy(
        update={k: (path.parent / getattr(robot, k)).resolve() for k in ("urdf", "usd")}
    )


def describe(spec: RobotSpec, asset: Path | None = None) -> Embodiment:
    if spec.description is None:
        if spec.model != "yam":
            raise ValueError(f"{spec.model}: supply an explicit embodiment description")
        from demo2eval.adapters.robots.yam import native_description

        result = native_description(asset or Path("yam.usd"))
    else:
        result = load_hardware(spec.description.resolve())
        if asset is not None and result.usd != asset.resolve():
            raise ValueError("selected native robot differs from its embodiment description")
    if result.family != spec.model or result.arm_joints != spec.joints:
        raise ValueError("robot model/channel declaration disagrees with its embodiment")
    if len(spec.gripper_channels) != 1:
        raise ValueError("this native adapter supports one declared parallel-gripper channel")
    return result


def geometry_models(scene, asset: Path, models: Path, cache: Path):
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
    pads = set(description.contact_links or ())
    if not pads <= links - set(description.non_colliding_links):
        raise ValueError("contact_links must identify colliding links in the URDF")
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
        relevant = {description.base_link, description.tool_link, *pads}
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
