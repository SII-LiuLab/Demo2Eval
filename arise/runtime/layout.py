"""Locate the package and its enclosing source or frozen job project."""

from pathlib import Path


def atomic_json(path, value):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return package_root().parent


def source_files(package: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            p
            for p in package.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
        )
    )
