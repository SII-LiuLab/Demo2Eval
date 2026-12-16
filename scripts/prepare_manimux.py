"""Prepare the pinned ManiMux checkout for Demo2Eval policy evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory


def apply_patch(patch: Path, directory: Path, *, check_applied: bool = False) -> None:
    # Treat the generated directory as a standalone tree, even under our checkout.
    flags = ["--reverse", "--check"] if check_applied else ["--whitespace=error"]
    subprocess.run(
        ["git", "apply", *flags, str(patch)],
        cwd=directory,
        env={**os.environ, "GIT_CEILING_DIRECTORIES": str(directory.parent)},
        check=True,
    )


def prepare(project: Path, output: Path) -> None:
    upstream = project / "ManiMux"
    if not (upstream / ".git").exists():
        raise ValueError("Run git submodule update --init --checkout ManiMux first.")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD:ManiMux"],
        cwd=project,
        text=True,
    ).strip()
    checked_out = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=upstream,
        text=True,
    ).strip()
    if checked_out != revision:
        raise ValueError("ManiMux differs from the recorded revision. Check out its submodule pin.")

    patch = project / "patches/manimux-paired-clocks.patch"
    receipt = {
        "source_revision": revision,
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
    }
    receipt_name = ".demo2eval-manimux.json"
    if output.exists():
        previous = output / receipt_name
        if not previous.is_file() or json.loads(previous.read_text()) != receipt:
            raise ValueError(f"{output} belongs to another setup. Move it or select --output.")
        apply_patch(patch, output, check_applied=True)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        archive = Path(work) / "source.tar"
        prepared = Path(work) / "source"
        prepared.mkdir()
        subprocess.run(
            ["git", "archive", "--output", str(archive), revision],
            cwd=upstream,
            check=True,
        )
        with tarfile.open(archive) as contents:
            contents.extractall(prepared, filter="data")
        apply_patch(patch, prepared)
        (prepared / receipt_name).write_text(json.dumps(receipt, indent=2) + "\n")
        prepared.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("workbench/dependencies/manimux"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = (project / args.output).resolve()
    try:
        prepare(project, output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
