"""M0 preserves the host's current source-grounded scene and legal reset."""

import os
import shutil
from pathlib import Path


def prepare(data):
    """Copy admitted inputs to owned output; native validation remains host-owned."""
    source, state = Path(data["scene"]), Path(data["initial_state"])
    if not source.is_absolute() or not state.is_absolute():
        raise ValueError("M0 inputs require explicit absolute scene and legal-reset paths")
    root = Path(os.environ["ARISE_METHOD_OUTPUT_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    scene_output, state_output = root / "scene.yaml", root / "initial-state.yaml"
    shutil.copyfile(source, scene_output)
    shutil.copyfile(state, state_output)
    from .diagnostics import inspect_scene

    diagnostics = inspect_scene(scene_output)
    return {
        "scene": str(scene_output),
        "initial_state": str(state_output),
        "diagnostics": diagnostics,
    }
