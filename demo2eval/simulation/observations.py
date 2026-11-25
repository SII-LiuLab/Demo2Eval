from __future__ import annotations


def camera_records(vision: dict, native_names, sensors) -> dict:
    """Restore source sensor identities from the backend's ordered USD aliases."""
    names = tuple(s.name for s in sensors)
    if len(native_names) != len(names) or set(vision) != set(native_names):
        raise ValueError("native camera inventory differs from the declared source sensors")
    return {name: vision[native] for name, native in zip(names, native_names, strict=True)}


def policy_records(observations, protocol: tuple[str, ...]) -> list[dict]:
    """Normalize native indexed mappings/lists and discard non-protocol bookkeeping."""
    pairs = observations.items() if isinstance(observations, dict) else enumerate(observations)
    allowed = {"data_format_version"}
    if set(protocol) & {"rgb", "depth"}:
        allowed.add("vision")
    if "instruction" in protocol:
        allowed.add("instruction")
    result = []
    for index, item in pairs:
        if not isinstance(index, int) or not isinstance(item, dict):
            raise ValueError("native observations need integer environment IDs and record mappings")
        data = {key: value for key, value in item.items() if key in allowed}
        data["env_idx"] = int(item.get("env_idx", index))
        if set(protocol) & {"joint_state", "gripper_state"}:
            # The native adapter fills this from live sensors, never previous command targets.
            data["state"] = {}
        result.append(data)
    return result
