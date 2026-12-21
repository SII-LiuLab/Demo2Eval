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

    def is_valid(prim) -> bool:
        return bool(prim and prim.IsValid())

    def is_rigid_body(prim) -> bool:
        return is_valid(prim) and bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))

    def is_mount_xform(prim, rel_path: str) -> bool:
        if not is_valid(prim) or prim.IsA(UsdGeom.Gprim):
            return False
        parts = rel_path.split("/")
        if "visuals" in parts or "collisions" in parts:
            return False
        return bool(UsdGeom.Xformable(prim))

    resolved: dict[str, str] = {}
    for key in list(init_config.keys()):
        entry = init_config[key]
        if not isinstance(entry, Mapping) or "camera" not in entry:
            continue
        cam = entry["camera"]
        if not isinstance(cam, Mapping):
            continue
        raw_link = cam.get("mount_link")
        if not raw_link:
            continue
        mount_link = str(raw_link).strip("/")
        parts = [part for part in mount_link.split("/") if part]
        if len(parts) < 2:
            raise ValueError(
                f"mounted camera {key} link must include robot and link name: {raw_link}"
            )
        robot_token, link_name = parts[0], parts[-1]
        direct = f"{robot_token}/{link_name}"

        exact_prim = stage.GetPrimAtPath(prefix + mount_link)
        if is_rigid_body(exact_prim):
            cam["mount_link"] = mount_link
            resolved[key] = mount_link
            continue

        direct_prim = stage.GetPrimAtPath(prefix + direct)
        if is_rigid_body(direct_prim):
            cam["mount_link"] = direct
            resolved[key] = direct
            continue

        robot_prim = stage.GetPrimAtPath(prefix + robot_token)
        rigid_matches: list[str] = []
        xform_matches: list[str] = []
        if is_valid(robot_prim):
            for candidate in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
                if candidate.GetName() != link_name:
                    continue
                path_str = str(candidate.GetPath())
                if not path_str.startswith(prefix):
                    continue
                rel = path_str[len(prefix) :]
                if is_rigid_body(candidate):
                    rigid_matches.append(rel)
                elif is_mount_xform(candidate, rel):
                    xform_matches.append(rel)

        if len(rigid_matches) == 1:
            chosen = rigid_matches[0]
        elif len(rigid_matches) > 1:
            raise ValueError(
                f"mounted camera {key} link is ambiguous under {robot_token}: "
                f"{raw_link} ({', '.join(rigid_matches)})"
            )
        elif is_mount_xform(exact_prim, mount_link):
            chosen = mount_link
        elif is_mount_xform(direct_prim, direct):
            chosen = direct
        elif len(xform_matches) == 1:
            chosen = xform_matches[0]
        elif len(xform_matches) > 1:
            raise ValueError(
                f"mounted camera {key} link is ambiguous under {robot_token}: "
                f"{raw_link} ({', '.join(xform_matches)})"
            )
        else:
            raise ValueError(f"mounted camera {key} link not found on stage: {raw_link}")

        cam["mount_link"] = chosen
        resolved[key] = chosen
    return resolved
