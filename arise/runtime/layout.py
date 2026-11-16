"""Locate the package and its enclosing source or frozen job project."""

from pathlib import Path


def atomic_json(path, value):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def snapshot_runtime(root, repository, paths):
    """Freeze required checkout resources, including untracked implementation files."""
    import shutil
    import tarfile
    import time

    import yaml

    from arise.runtime.provenance import digest

    inventory = []
    for name in ("arise", "configs", "skills"):
        for path in source_files(repository / name):
            relative = path.relative_to(repository)
            target = root / "runtime" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            inventory.append((path, relative))
    for name in ("pyproject.toml", "uv.lock", "AGENTS.md", "README.md"):
        path = repository / name
        if path.exists():
            shutil.copy2(path, root / "runtime" / name)
            inventory.append((path, Path(name)))
    (root / "runtime/configs/local.yaml").write_text(yaml.safe_dump({"paths": paths}))
    (root / "M0/machine-paths.yaml").write_text(yaml.safe_dump({"paths": paths}))
    archive = root / "M0/motherplate.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path, relative in inventory:
            tar.add(path, arcname=str(relative), recursive=False)
    atomic_json(
        root / "M0/receipt.json",
        {
            "archive_sha256": digest(archive),
            "created": time.time(),
            "files": {str(relative): digest(path) for path, relative in inventory},
            "execution_local_bindings_sha256": digest(root / "runtime/configs/local.yaml"),
            "scope": "Current implementation/configuration only; "
            "no historical layout or solved scene",
        },
    )


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return package_root().parent


def guidance_files(project: Path) -> tuple[Path, ...]:
    """Version repository guidance read by both scene and development sessions."""
    paths = (project / "AGENTS.md", *sorted((project / "skills/arise-rsi").rglob("*.md")))
    return tuple(path.resolve() for path in paths if path.is_file())


def source_files(package: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            p
            for p in package.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
        )
    )
