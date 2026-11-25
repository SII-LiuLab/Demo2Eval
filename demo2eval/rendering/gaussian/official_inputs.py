"""Frozen host recipe and fitting-only data admission for the official backend."""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from PIL import Image
from pydantic import Field, StrictBool, model_validator

from demo2eval.domain.contracts import Contract
from demo2eval.domain.protocol import ImageFitPlan
from demo2eval.rendering.gaussian.ply import inspect_ply
from demo2eval.rendering.gaussian.reference import (
    UPSTREAM_COMMIT,
    _array_hash,
    initialization_overrides,
)
from demo2eval.runtime.provenance import digest


class FitRecipe(Contract):
    version: Literal["official-3dgut-fit-1"] = "official-3dgut-fit-1"
    case: str = Field(min_length=1)
    upstream_commit: Literal[UPSTREAM_COMMIT]
    source: Path
    toolkit: Path
    environment_adapter: Path
    environment_inputs: tuple[Path, ...] = Field(min_length=1)
    reference_dataset: Path
    iterations: int = Field(gt=0, strict=True)
    renderer: Literal["3dgut", "3dgrt"] = "3dgut"
    initial_step: int = Field(default=0, ge=0, strict=True)
    resume_checkpoint: Path | None = None
    retain_optimizer: StrictBool = False
    timeout_s: float = Field(gt=0, allow_inf_nan=False)
    memory_gib: float = Field(gt=0, allow_inf_nan=False)
    gpu_memory_gib: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def training_interval(self):
        if self.initial_step >= self.iterations:
            raise ValueError("warm start must precede the final training step")
        if self.resume_checkpoint is not None and self.initial_step:
            raise ValueError("choose checkpoint recovery or an initial PLY step, not both")
        return self


def read_recipe(path: Path) -> FitRecipe:
    data = yaml.safe_load(path.read_text())
    for key in ("source", "toolkit", "environment_adapter", "reference_dataset"):
        data[key] = (path.parent / data[key]).resolve()
    data["environment_inputs"] = [(path.parent / p).resolve() for p in data["environment_inputs"]]
    if data.get("resume_checkpoint") is not None:
        data["resume_checkpoint"] = (path.parent / data["resume_checkpoint"]).resolve()
    return FitRecipe.model_validate(data)


def _invalid_constant(value):
    raise ValueError("non-finite fitting manifest: " + value)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate fitting manifest key: " + key)
        obj[key] = value
    return obj


def inspect_dataset(
    root: Path,
    *,
    strict_tree=False,
    workspace: Path | None = None,
    admitted_root: Path | None = None,
) -> tuple[dict, tuple[Path, ...], int | None]:
    """Read only the fixed fitting inventory, never arbitrary manifest-supplied paths."""
    manifest_path = root / "manifest.json"
    if workspace is not None and not manifest_path.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("dataset manifest must be owned by the workspace")
    m = json.loads(
        manifest_path.read_text(),
        parse_constant=_invalid_constant,
        object_pairs_hook=_unique_object,
    )
    required = {
        "version",
        "upstream_commit",
        "upstream_config",
        "world_frame",
        "units",
        "gauge_provenance",
        "static_support_provenance",
        "camera_convention",
        "plan",
        "declared_ids",
        "pixel_transform",
        "pixel_scope",
        "mask_encoding",
        "diagnostic_scope",
        "initialization",
        "recommended_overrides",
        "observations",
        "cameras",
        "file_sha256",
    }
    if not required <= m.keys() or m.keys() - required - {"parent_reference"}:
        raise ValueError("unsupported fitting manifest fields; code/resume/overrides are forbidden")
    if (
        m["version"] not in {"demo2eval-3dgut-colmap-1", "arise-3dgut-colmap-1"}
        or m["upstream_commit"] != UPSTREAM_COMMIT
        or m["upstream_config"] != "apps/colmap_3dgut"
        or m["units"] != "metres"
    ):
        raise ValueError("fitting dataset must use the pinned official metric interface")
    plan = ImageFitPlan.model_validate(m["plan"])
    plan.rows(tuple(m["declared_ids"]), "fitting")
    if [row["id"] for row in m["observations"]] != list(plan.fitting):
        raise ValueError("dataset must contain exactly the ordered fitting IDs; no held RGB")
    expected_files = {"sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"}
    for index, row in enumerate(m["observations"], 1):
        rgb, mask = f"images/{index:08d}.png", f"images/{index:08d}_mask.png"
        if row["rgb"] != rgb or row["mask"] != mask:
            raise ValueError("fitting image paths must use the fixed dataset layout")
        expected_files.update((rgb, mask))
    init = m["initialization"]
    degree = None
    if init["kind"] in {"exact trained Gaussian PLY", "GaussianCloud estimate"}:
        expected_files.add("initialization.ply")
        degree = init["sh_degree"]
        if type(degree) is not int or degree not in range(4):
            raise ValueError("unsupported initialization SH degree")
    elif init["kind"] != "metric point estimates; no triangulation tracks":
        raise ValueError("unknown official initialization kind")
    if set(m["file_sha256"]) != expected_files:
        raise ValueError(
            "fitting file inventory differs; extra/resume/held resources are forbidden"
        )
    files = tuple(root / name for name in sorted(expected_files))
    masks = {row["mask"] for row in m["observations"]}
    for path in files:
        relative = path.relative_to(root)
        if (
            workspace is not None
            and not path.resolve().is_relative_to(workspace.resolve())
            and (
                admitted_root is None
                or relative.as_posix() in masks
                or path.resolve() != (admitted_root / relative).resolve()
            )
        ):
            raise ValueError("dataset files must be owned or exact admitted reference inputs")
    candidate_iterations = m["recommended_overrides"].get("n_iterations")
    if type(candidate_iterations) is not int or candidate_iterations < 1:
        raise ValueError("invalid preparation iterations")
    fixed = initialization_overrides(root, candidate_iterations, degree)
    # Older support-refit exports retain their parent's disabled-validation interval.
    frequency = m["recommended_overrides"].get("val_frequency")
    if type(frequency) is not int or frequency <= candidate_iterations:
        raise ValueError("fitting validation interval must exclude training iterations")
    fixed["val_frequency"] = frequency
    if m["recommended_overrides"] != fixed:
        raise ValueError("arbitrary overrides or initialization paths are forbidden")
    if any(digest(p) != m["file_sha256"][p.relative_to(root).as_posix()] for p in files):
        raise ValueError("fitting dataset bytes changed")
    if degree is not None:
        actual = inspect_ply((root / "initialization.ply").read_bytes())
        if degree != actual["sh_degree"] or (
            "gaussians" in init and init["gaussians"] != actual["gaussians"]
        ):
            raise ValueError("initialization SH degree/count differs from the exact PLY")
        if (
            init.get("ply_sha256", m["file_sha256"]["initialization.ply"])
            != m["file_sha256"]["initialization.ply"]
        ):
            raise ValueError("initialization identity differs from the exact PLY")
    for row in m["observations"]:
        with Image.open(root / row["rgb"]) as image:
            rgb = np.asarray(image)
        with Image.open(root / row["mask"]) as image:
            values = np.asarray(image.convert("L"))
        shape = (row["height"], row["width"])
        if (
            rgb.dtype != np.uint8
            or rgb.shape != (*shape, 3)
            or _array_hash(rgb) != row["array_sha256"]["rgb"]
        ):
            raise ValueError("source fitting RGB identity differs")
        support = values == 255
        if (
            values.shape != shape
            or not np.isin(values, [0, 255]).all()
            or not support.any()
            or _array_hash(support) != row["array_sha256"]["fitting_support"]
        ):
            raise ValueError("invalid revised fitting masks")
    if strict_tree:
        present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if present != expected_files | {"manifest.json"}:
            raise ValueError("effective dataset contains unadmitted files")
    return m, (manifest_path, *files), degree


_DERIVED = {".git", "__pycache__", "cache", ".cache", "build", "dist", ".pytest_cache"}
_SOURCE_SUFFIXES = {
    ".py",
    ".so",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".cpp",
    ".c",
    ".cc",
    ".slang",
    ".slangh",
    ".inl",
    ".inc",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".cmake",
    ".txt",
}


def _stable_files(root: Path, *, sources_only=False) -> tuple[Path, ...]:
    if root.name in _DERIVED:
        raise ValueError("derived build/cache directories are not authored environment inputs")
    if root.is_file():
        return (root,)
    if not root.is_dir():
        raise ValueError("missing declared official source/environment input: " + str(root))
    files = []
    visited = set()
    for directory, dirs, names in os.walk(root, followlinks=True):
        resolved = Path(directory).resolve()
        if resolved in visited:
            dirs[:] = []
            continue
        visited.add(resolved)
        dirs[:] = sorted(d for d in dirs if d not in _DERIVED)
        for name in sorted(names):
            p = Path(directory) / name
            if p.suffix not in {".pyc", ".pyo"} and (
                not sources_only or p.suffix in _SOURCE_SUFFIXES
            ):
                files.append(p)
    return tuple(files)


def recipe_inputs(path: Path) -> tuple[Path, ...]:
    """Freeze authored sources, configuration and environment, excluding JIT/build outputs."""
    recipe = read_recipe(path)
    _, reference_files, _ = inspect_dataset(recipe.reference_dataset)
    files = [path, recipe.environment_adapter, *reference_files]
    if recipe.resume_checkpoint is not None:
        files += [recipe.resume_checkpoint, recipe.resume_checkpoint.parent / "report.json"]
    files += _stable_files(recipe.source, sources_only=True)
    for resource in recipe.environment_inputs:
        files += _stable_files(resource)
    if not (recipe.source / "configs/apps/colmap_3dgut.yaml").is_file():
        raise ValueError("missing pinned official apps/colmap_3dgut config")
    return tuple(dict.fromkeys(p.resolve() for p in files))


def prepare_dataset(
    recipe: FitRecipe, dataset: Path, output: Path, workspace: Path
) -> tuple[Path, ...]:
    """Construct the consumed dataset from admitted identities and revised masks only."""
    reference, reference_files, _ = inspect_dataset(recipe.reference_dataset)
    candidate, files, degree = inspect_dataset(
        dataset, workspace=workspace, admitted_root=recipe.reference_dataset
    )
    masks = {row["mask"] for row in reference["observations"]}
    comparable = copy.deepcopy(candidate)
    for key in ("static_support_provenance", "parent_reference", "recommended_overrides"):
        comparable.pop(key, None)
    truth = copy.deepcopy(reference)
    for key in ("static_support_provenance", "parent_reference", "recommended_overrides"):
        truth.pop(key, None)
    for m in (comparable, truth):
        for name in masks:
            m["file_sha256"].pop(name, None)
        for row in m["observations"]:
            row["array_sha256"].pop("fitting_support", None)
    if comparable != truth:
        raise ValueError(
            "dataset RGB/camera/plan/initialization identity differs from admitted reference"
        )
    output.mkdir(parents=True, exist_ok=False)
    for path in files[1:]:
        target = output / path.relative_to(dataset)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    effective = copy.deepcopy(reference)
    effective.pop("parent_reference", None)
    effective["static_support_provenance"] = candidate["static_support_provenance"]
    effective["file_sha256"] = candidate["file_sha256"]
    for row, new in zip(effective["observations"], candidate["observations"], strict=True):
        row["array_sha256"]["fitting_support"] = new["array_sha256"]["fitting_support"]
    effective["recommended_overrides"] = initialization_overrides(output, recipe.iterations, degree)
    (output / "manifest.json").write_text(json.dumps(effective, allow_nan=False))
    inspect_dataset(output, strict_tree=True)
    return tuple(
        dict.fromkeys(
            (*reference_files, *files, *(p for p in sorted(output.rglob("*")) if p.is_file()))
        )
    )
