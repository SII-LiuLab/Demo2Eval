"""Materialize an independently runnable native bundle from a validated runtime."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from arise.runtime.layout import package_root
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def export_native(runtime: Path, destination: Path, task: str, ledger: Path):
    if destination.exists():
        raise ValueError("publish a new bundle directory instead of overwriting a formal version")
    shutil.copytree(
        runtime,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log"),
    )
    package = package_root()
    shutil.copytree(package, destination / "arise", ignore=shutil.ignore_patterns("__pycache__"))
    launcher = destination / "launch.py"
    launcher.write_text(
        "from pathlib import Path\nimport sys\n"
        "root=Path(__file__).resolve().parent\nsys.path.insert(0,str(root))\n"
        "import os\nos.environ['ARISE_SCORING_PATH']=str(root/'configs/protocols/scoring.yaml')\n"
        "os.environ['ARISE_RUNTIME_ROOT']=str(root)\n"
        "sys.path.insert(0,str(root/'XPolicyLab'))\n"
        f"sys.argv=[sys.argv[0],'native','--source',str(root/'scenes/{task}.yaml'),'--output',str(root/'results/native.yaml')]\n"
        "(root/'results').mkdir(exist_ok=True)\nfrom arise.simulation.worker import main\nmain()\n"
    )
    source = destination / "scenes" / f"{task}.yaml"
    if not source.is_file():
        raise ValueError("bundle has no frozen scene contract")
    rules = destination / "configs/protocols"
    rules.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(package.parent / "configs/protocols/scoring.yaml", rules / "scoring.yaml")
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in destination.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(destination))
    with Store(ledger) as s:
        s.event(
            task,
            "native_bundle",
            {
                "path": str(archive),
                "sha256": digest(archive),
                "scene_sha256": digest(source),
                "size_bytes": archive.stat().st_size,
            },
        )
    return archive
