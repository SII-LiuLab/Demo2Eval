"""Locate the package and its enclosing source or frozen job project."""

from pathlib import Path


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
