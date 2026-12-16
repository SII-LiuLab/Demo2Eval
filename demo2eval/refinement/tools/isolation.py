"""Linux worker boundary for explicitly isolated, file-based scene operations."""

import os
import shutil
import sys
from pathlib import Path

from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.runtime.artifacts import referenced_files
from demo2eval.runtime.layout import atomic_json, package_root


def isolate(argv, action, scene, case, output, rollout, *, blender=None):
    """Start with an empty filesystem. Only this attempt's output persists."""
    from .catalog import OPERATIONS, Toolbox

    binary = shutil.which("bwrap")
    if not binary:
        raise RuntimeError("isolated operations require bubblewrap")
    spec = output / "action.json"
    atomic_json(spec, Toolbox(actions=(action,), blender=blender).model_dump(mode="json"))
    root = package_root()
    resources = {scene, case, *action.inputs(), *referenced_files(read_contract(scene, SceneSpec))}
    if rollout:
        resources.update(rollout / f for f in OPERATIONS[action.operation].required)
    command = [
        binary,
        "--unshare-all",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PYTHONPATH",
        str(root.parent),
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    runtime = {root, Path(sys.prefix), Path(sys.base_prefix)}
    if blender:
        runtime.add(blender)
        runtime.update(blender.parent.glob("[0-9]*.[0-9]*"))
        if (blender.parent / "lib").is_dir():
            runtime.add(blender.parent / "lib")
    executable = Path(sys.executable)
    if executable.is_symlink():
        alias = (executable.parent / executable.readlink()).parent.parent
        if alias.resolve() == Path(sys.base_prefix).resolve():
            runtime.add(alias)
    runtime.update(
        Path(p) for p in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache") if os.path.exists(p)
    )
    for path in sorted(runtime | resources):
        if path in resources and not path.is_file():
            raise ValueError(f"isolated input must be a file: {path.name}")
        command.extend(("--ro-bind", str(path.resolve(strict=True)), str(path.absolute())))
    return [
        *command,
        "--bind",
        str(output),
        str(output),
        "--chdir",
        str(output),
        *argv,
        "--action-file",
        str(spec),
    ]
