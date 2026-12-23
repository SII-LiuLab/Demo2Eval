from __future__ import annotations

from collections.abc import Mapping


def resolve(evidence: dict) -> list[dict[str, str]]:
    result = []
    for robot in evidence["robots"]:
        names, paths = robot["bodies"], robot["body_paths"]
        if not names or len(set(names)) != len(names) or len(paths) != len(names):
            raise ValueError("SDK body identities and paths disagree")
        if any(not p.startswith("/") or not p for p in paths):
            raise ValueError("SDK reported an invalid link path")
        result.append(dict(zip(names, paths, strict=True)))
    return result


def body_paths(key) -> dict[str, str]:
    evidence = {
        "robots": [
            {
                "root": key.root_physx_view.prim_paths[0],
                "bodies": key.body_names,
                "body_paths": key.root_physx_view.link_paths[0],
            }
        ]
    }
    return resolve(evidence)[0]


def resolve_mounted_cameras(
    stage, init_config, *, env_prefix: str = "/World/envs/env_0/"
) -> dict[str, str]:
    """Resolve camera ``mount_link`` paths against the loaded USD robot hierarchy."""
    from pxr import Usd, UsdGeom, UsdPhysics

    prefix = env_prefix.rstrip("/") + "/"

    def can_mount(prim, path: str) -> bool:
        # RoboDojo authors a Camera_N child here. USD instances are read-only below the root.
        if prim.IsInstance() or prim.IsInstanceProxy() or not prim.IsActive():
            return False
        if {"visuals", "collisions"}.intersection(path.split("/")):
            return False
        return bool(UsdGeom.Xformable(prim)) and (
            prim.HasAPI(UsdPhysics.RigidBodyAPI) or not prim.IsA(UsdGeom.Gprim)
        )

    def resolve_link(key: str, link: str) -> str:
        parts = link.split("/")
        if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
            raise ValueError(f"mounted camera {key} link must include robot and link name: {link}")

        exact = stage.GetPrimAtPath(prefix + link)
        if exact and exact.IsValid():
            if not can_mount(exact, link):
                raise ValueError(f"mounted camera {key} cannot create a camera under {link}")
            return link

        # A missing path may reflect a different robot hierarchy. Only a unique
        # eligible frame can substitute for it, regardless of depth or body type.
        robot = stage.GetPrimAtPath(prefix + parts[0])
        matches = []
        if robot and robot.IsValid():
            for candidate in Usd.PrimRange(robot):
                if candidate.GetName() != parts[-1]:
                    continue
                relative = str(candidate.GetPath()).removeprefix(prefix)
                if relative != parts[0] and can_mount(candidate, relative):
                    matches.append(relative)
        if not matches:
            raise ValueError(f"mounted camera {key} link not found on stage: {link}")
        if len(matches) > 1:
            raise ValueError(
                f"mounted camera {key} link is ambiguous: {link} ({', '.join(matches)})"
            )
        return matches[0]

    resolved = {}
    for key, entry in init_config.items():
        cam = entry.get("camera") if isinstance(entry, Mapping) else None
        if isinstance(cam, Mapping) and cam.get("mount_link"):
            resolved[key] = resolve_link(key, str(cam["mount_link"]).strip("/"))
    for key, link in resolved.items():
        init_config[key]["camera"]["mount_link"] = link
    return resolved
