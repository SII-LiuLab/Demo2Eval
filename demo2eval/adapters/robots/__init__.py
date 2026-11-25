"""Robot input format conventions."""

from xml.etree.ElementTree import Element

COLLISION_TAG = "demo2eval_collision"
EXCLUSION_TAG = "demo2eval_contact_exclusion"


def normalize_urdf_extensions(robot: Element) -> None:
    """Read historical robot assets without altering their bytes."""
    legacy = {"arise_collision": COLLISION_TAG, "arise_contact_exclusion": EXCLUSION_TAG}
    for element in robot:
        element.tag = legacy.get(element.tag, element.tag)
