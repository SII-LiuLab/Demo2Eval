"""Maintained adapter to official 3DGRUT e6f4552; no trainer implementation here.

GPU/upstream/USD dependencies are imported only by fit() and export helpers. Paths,
environment adapter and resource limits are host-selected, never dataset overrides.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Literal

from demo2eval.rendering.gaussian.official_inputs import inspect_dataset
from demo2eval.rendering.gaussian.reference import UPSTREAM_COMMIT, initialization_overrides


def verify_upstream(source: Path):
    def git(*arguments):
        result = subprocess.run(
            ["git", "-C", str(source), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return result.stdout.strip()

    if git("rev-parse", "--show-toplevel") != str(source.resolve()):
        raise ValueError("official source must be its own pinned checkout")
    if git("rev-parse", "HEAD") != UPSTREAM_COMMIT or git("status", "--porcelain", "-uno"):
        raise ValueError("official source must be clean at the exact pinned upstream commit")


def configure_environment(source: Path, toolkit: Path, adapter: Path):
    spec = importlib.util.spec_from_file_location("_demo2eval_official_environment", adapter)
    if spec is None or spec.loader is None:
        raise ValueError("environment adapter must be an explicit Python module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.configure(source, toolkit)


def isolated_runtime(source: Path, toolkit: Path, directory: Path):
    """Keep upstream-generated Slang headers and JIT files out of borrowed inputs."""
    if directory.resolve().is_relative_to(source.resolve()):
        raise ValueError("official runtime scratch must be outside the borrowed source")
    directory.mkdir(parents=True, exist_ok=False)
    local_source = directory / "source"
    shutil.copytree(
        source,
        local_source,
        ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "build", ".cache", "*.pyc", "*.so", "threedgutSlang.cuh"
        ),
    )
    files = {}
    for path in sorted(local_source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(local_source)
        expected = hashlib.sha256((source / relative).read_bytes()).hexdigest()
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("official source changed while preparing isolated runtime")
        files[str(relative)] = expected
    local_toolkit = directory / "tools/3dgrut"
    local_toolkit.mkdir(parents=True)
    for name in ("site", "slang"):
        (local_toolkit / name).symlink_to((toolkit / name).resolve(), target_is_directory=True)
    cuda = directory / "tools/gsplat"
    cuda.mkdir()
    (cuda / "cuda").symlink_to((toolkit.parent / "gsplat/cuda").resolve(), target_is_directory=True)
    receipt = directory / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "version": "official-runtime-isolation-1",
                "borrowed_source": str(source),
                "borrowed_toolkit": str(toolkit),
                "runtime_source": str(local_source),
                "runtime_toolkit": str(local_toolkit),
                "source_files": files,
                "excluded_generated_header": "threedgut_tracer/include/threedgutSlang.cuh",
                "scope": "Byte-identical source copy; generated header, lib and JIT cache "
                "are job-owned. Installed dependencies are reused read-only; no acquisition.",
            },
            indent=2,
        )
    )
    return local_source, local_toolkit, receipt


def serialized_bounds(payload: bytes):
    """Four-sigma world-axis support after official FP16 serialization."""
    import msgpack
    import numpy as np
    from scipy.spatial.transform import Rotation

    state = msgpack.unpackb(gzip.decompress(payload))["nre_data"]["state_dict"]

    def decoded(name):
        key = ".gaussians_nodes.gaussians." + name
        values = np.frombuffer(state[key], np.float16).reshape(state[key + ".shape"])
        if not np.isfinite(values).all():
            raise ValueError("non-finite official serialized Gaussian attributes")
        return values.astype(np.float64)

    positions, scales, quats = decoded("positions"), np.exp(decoded("scales")), decoded("rotations")
    if (
        positions.ndim != 2
        or positions.shape[1:] != (3,)
        or not len(positions)
        or scales.shape != positions.shape
        or quats.shape != (len(positions), 4)
        or not np.isfinite(scales).all()
        or (scales <= 0).any()
        or (np.linalg.norm(quats, axis=1) == 0).any()
    ):
        raise ValueError("invalid official serialized Gaussian covariance")
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rot = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    std = np.sqrt(np.einsum("nij,nj,nij->ni", rot, scales**2, rot))
    return (positions - 4 * std).min(0), (positions + 4 * std).max(0)


def correct_nurec_bounds(original: Path, output: Path) -> str:
    """Expand authored bounds only, verify every non-layer byte, then retire raw USDZ."""
    if original.resolve() == output.resolve():
        raise ValueError("corrected NuRec archive must have a separate output path")
    import numpy as np
    from pxr import Gf, Sdf, Usd
    from threedgrut.export.usd.stage_utils import _write_usdz_entry

    with zipfile.ZipFile(original) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("duplicate official USDZ entries")
        entries = {name: archive.read(name) for name in archive.namelist()}
    payloads = [name for name in entries if name.endswith(".nurec")]
    if len(payloads) != 1 or "gauss.usda" not in entries:
        raise ValueError("expected one official NuRec payload and gauss.usda layer")
    payload = entries[payloads[0]]
    lower, upper = serialized_bounds(payload)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    if not layer.ImportFromString(entries["gauss.usda"].decode()):
        raise ValueError("cannot read official NuRec layer")
    stage = Usd.Stage.Open(layer)
    volume = stage.GetPrimAtPath("/World/gauss")
    extent = volume.GetAttribute("extent").Get()
    if extent is not None:
        lower, upper = np.minimum(lower, extent[0]), np.maximum(upper, extent[1])
    for name, bound, combine in [
        ("minBounds", lower, np.minimum),
        ("maxBounds", upper, np.maximum),
    ]:
        previous = volume.GetAttribute("omni:nurec:crop:" + name).Get()
        if previous is not None:
            bound[:] = combine(bound, previous)
    # Round outwards so float32 authored bounds still contain decoded FP16 support.
    lower = np.nextafter(lower.astype(np.float32), np.float32(-np.inf))
    upper = np.nextafter(upper.astype(np.float32), np.float32(np.inf))
    for name, value in [
        ("extent", [Gf.Vec3f(*map(float, lower)), Gf.Vec3f(*map(float, upper))]),
        ("omni:nurec:crop:minBounds", Gf.Vec3f(*map(float, lower))),
        ("omni:nurec:crop:maxBounds", Gf.Vec3f(*map(float, upper))),
    ]:
        if not volume.GetAttribute(name).Set(value):
            raise ValueError("cannot author official volume bound: " + name)
    entries["gauss.usda"] = layer.ExportToString().encode()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in entries.items():
            _write_usdz_entry(archive, name, data)
    with zipfile.ZipFile(output) as archive:
        if set(archive.namelist()) != set(entries) or any(
            archive.read(name) != data for name, data in entries.items()
        ):
            raise ValueError("corrected USDZ changed the official payload or archive entries")
    original.unlink()
    return hashlib.sha256(payload).hexdigest()


def fit(
    *,
    source: Path,
    toolkit: Path,
    dataset: Path,
    output: Path,
    environment_adapter: Path,
    iterations: int,
    export_only: bool = False,
    renderer: Literal["3dgut", "3dgrt"] = "3dgut",
    initial_step: int = 0,
    resume_checkpoint: Path | None = None,
    resume_report: Path | None = None,
    retain_optimizer: bool = False,
) -> dict:
    if any(not p.is_absolute() for p in (source, toolkit, dataset, output, environment_adapter)):
        raise ValueError("official fitting requires explicit absolute paths")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("official iterations must be a positive integer")
    if renderer not in {"3dgut", "3dgrt"} or type(initial_step) is not int:
        raise ValueError("select one official renderer and an integer initialization step")
    if not 0 <= initial_step < iterations:
        raise ValueError("initialization step must precede the final training step")
    if resume_checkpoint is not None and (
        not resume_checkpoint.is_absolute() or not resume_checkpoint.is_file() or initial_step
    ):
        raise ValueError("select one explicit host-owned checkpoint or PLY initialization step")
    if resume_checkpoint is not None:
        if resume_report is None or not resume_report.is_absolute():
            raise ValueError("checkpoint recovery requires its explicit host-bound parent report")
        parent = json.loads(resume_report.read_text())
        if (
            parent.get("upstream_commit") != UPSTREAM_COMMIT
            or not parent.get("optimizer_checkpoint")
            or parent.get("renderer") != renderer
        ):
            raise ValueError("checkpoint must have a matching official parent export report")
    manifest, _, degree = inspect_dataset(dataset, strict_tree=True)
    verify_upstream(source)
    output.mkdir(parents=True, exist_ok=False)
    runtime_source, runtime_toolkit, isolation_receipt = isolated_runtime(
        source, toolkit, output / ".official-runtime"
    )
    configure_environment(runtime_source, runtime_toolkit, environment_adapter)

    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from threedgrut.export import NuRecExporter, PLYExporter
    from threedgrut.export.accessor import GaussianExportAccessor
    from threedgrut.trainer import Trainer3DGRUT

    from demo2eval.rendering.gaussian.field import GaussianCloud

    OmegaConf.register_new_resolver("int_list", lambda x: list(map(int, x)), replace=True)
    overrides = initialization_overrides(dataset, iterations, degree)
    if initial_step and degree is None:
        raise ValueError("a warm start step requires an explicit trained PLY")
    overrides["render.method"] = renderer
    if degree is not None:
        overrides["import_ply.init_global_step"] = initial_step
    if resume_checkpoint is not None:
        overrides["resume"] = str(resume_checkpoint)
    overrides.update(
        out_dir=str(output),
        experiment_name="reference",
        num_workers=0,
        log_frequency=500,
        enable_writer=False,
        use_wandb=False,
        compute_extra_metrics=False,
        **{
            "checkpoint.iterations": [],
            "export_usd.enabled": False,
            "export_ply.enabled": False,
        },
    )
    arguments = [f"{k}={json.dumps(v, separators=(',', ':'))}" for k, v in overrides.items()]
    with initialize_config_dir(config_dir=str(runtime_source / "configs"), version_base=None):
        conf = compose(config_name="apps/colmap_3dgut", overrides=arguments)
    (output / "resolved.yaml").write_text(OmegaConf.to_yaml(conf, resolve=True))
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer = Trainer3DGRUT(conf)
    initial_step = int(trainer.global_step)
    if resume_checkpoint is not None and initial_step != parent["iterations"]:
        raise ValueError("checkpoint step differs from the host-bound parent report")
    if initial_step >= iterations:
        raise ValueError("checkpoint has already reached the requested final training step")
    initialized = time.monotonic()
    if not export_only:
        trainer.run_training()
    trained = time.monotonic()
    model = trainer.model
    # Retain one requested recovery state; exported fields remain self-contained.
    optimizer_bytes = 0
    retained_checkpoint = None
    if export_only and retain_optimizer:
        if resume_checkpoint is None:
            raise ValueError("export-only optimizer retention requires a trusted recovery state")
        retained_checkpoint = output / "optimizer.pt"
        os.link(resume_checkpoint, retained_checkpoint)
    for path in output.rglob("ckpt*.pt"):
        if retain_optimizer and path.name == "ckpt_last.pt":
            retained_checkpoint = output / "optimizer.pt"
            path.rename(retained_checkpoint)
            continue
        optimizer_bytes += path.stat().st_size
        path.unlink()
    for path in sorted(output.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    PLYExporter().export(model, output / "background.ply", conf=conf)
    raw = output / "background-original-bounds.usdz"
    NuRecExporter(export_cameras=False, export_post_processing=False).export(model, raw, conf=conf)
    attrs = GaussianExportAccessor(model, conf).get_attributes(preactivation=False)
    count = len(attrs.positions)
    dc = np.asarray(attrs.albedo, np.float32)
    rest = np.asarray(attrs.specular, np.float32).reshape(count, -1, 3)
    q = np.asarray(attrs.rotations, np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    GaussianCloud(
        means_m=np.asarray(attrs.positions, np.float32),
        quaternions_wxyz=q.astype(np.float32),
        scales_m=np.asarray(attrs.scales, np.float32),
        opacity=np.asarray(attrs.densities, np.float32).reshape(-1),
        colors_srgb=np.clip(0.5 + 0.28209479177387814 * dc, 0, 1),
        world_frame=manifest["world_frame"],
        sh_dc=dc,
        sh_rest=rest,
    ).save(output / "background.npz")
    payload_sha = correct_nurec_bounds(raw, output / "background.usdz")
    record = dict(
        version="official-3dgut-fit-1",
        scope="fitting-only appearance estimate; no acceptance",
        upstream_commit=UPSTREAM_COMMIT,
        recipe="apps/colmap_3dgut",
        iterations=int(trainer.global_step),
        initial_step=initial_step,
        optimization_steps=int(trainer.global_step) - initial_step,
        renderer=renderer,
        density_kernel_degree=int(conf.render.particle_kernel_degree),
        initialization_s=initialized - start,
        training_s=trained - initialized,
        total_s=time.monotonic() - start,
        gaussians=count,
        fit_views=len(manifest["observations"]),
        world_frame=manifest["world_frame"],
        torch_allocator_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        algorithm_modified=False,
        held_rgb_used=False,
        export_only=export_only,
        retired_optimizer_bytes=optimizer_bytes,
        optimizer_checkpoint=str(retained_checkpoint) if retained_checkpoint else None,
        resumed_optimizer=resume_checkpoint is not None,
        nurec_payload_sha256=payload_sha,
        runtime_isolation=str(isolation_receipt),
        interface_adapters=[
            "full-FOV metric COLMAP",
            "explicit environment adapter",
            "serialized covariance bounds; unchanged NuRec particle/SH payload",
        ],
    )
    (output / "report.json").write_text(json.dumps(record, allow_nan=False, indent=2))
    return record


MIN_DEPTH_ALPHA = 0.05


def camera_z_depth(integrated_distance, alpha, normalized_cv_rays):
    """Pinned referenceOptix.cu writes sum(T*alpha*hitT), without opacity division.

    gaussianParticles.cuh hitT is length(scale * canonical projection), in world
    units; datasets/utils.py pinhole_camera_rays uses pixel centres and unit rays.
    The 3DGUT Slang canonicalRayIntersection/integrateHit use the same convention.
    """
    import numpy as np

    distance, alpha, rays = map(np.asarray, (integrated_distance, alpha, normalized_cv_rays))
    if (
        distance.shape != alpha.shape
        or rays.shape != (*alpha.shape, 3)
        or not np.isfinite(distance).all()
        or (distance < 0).any()
        or not np.isfinite(alpha).all()
        or ((alpha < 0) | (alpha > 1)).any()
        or not np.isfinite(rays).all()
        or (rays[..., 2] <= 0).any()
        or not np.allclose(np.linalg.norm(rays, axis=-1), 1, atol=1e-5)
    ):
        raise ValueError("invalid official distance/opacity or normalized CV rays")
    depth = np.full(alpha.shape, np.inf, np.float32)
    np.divide(distance * rays[..., 2], alpha, out=depth, where=alpha >= MIN_DEPTH_ALPHA)
    return depth


class OfficialRenderer:
    """One immutable official field/model and acceleration structure per process."""

    def __init__(
        self, *, source, toolkit, environment_adapter, ply, renderer, runtime_directory=None
    ):
        from demo2eval.rendering.gaussian.ply import inspect_ply

        if renderer not in {"3dgut", "3dgrt"} or any(
            not p.is_absolute() for p in (source, toolkit, environment_adapter, ply)
        ):
            raise ValueError("official rendering requires absolute paths and a named branch")
        metadata = inspect_ply(ply.read_bytes())
        verify_upstream(source)
        self._runtime_temporary = None
        if runtime_directory is None:
            self._runtime_temporary = tempfile.TemporaryDirectory(
                prefix="demo2eval-official-render-"
            )
            runtime_directory = Path(self._runtime_temporary.name) / "runtime"
        runtime_source, runtime_toolkit, self.runtime_isolation_receipt = isolated_runtime(
            source, toolkit, runtime_directory
        )
        configure_environment(runtime_source, runtime_toolkit, environment_adapter)
        import torch
        from hydra import compose, initialize_config_dir
        from ncore.data import OpenCVPinholeCameraModelParameters, ShutterType
        from omegaconf import OmegaConf
        from threedgrut.datasets.protocols import Batch
        from threedgrut.datasets.utils import pinhole_camera_rays
        from threedgrut.model.model import MixtureOfGaussians
        from threedgrut.utils.render import apply_background

        OmegaConf.register_new_resolver("int_list", lambda x: list(map(int, x)), replace=True)
        degree = metadata["sh_degree"]
        overrides = {
            "render.method": renderer,
            "model.progressive_training.max_n_features": degree,
            "model.progressive_training.init_n_features": degree,
            "render.particle_radiance_sph_degree": degree,
        }
        with initialize_config_dir(config_dir=str(runtime_source / "configs"), version_base=None):
            conf = compose(
                config_name="apps/colmap_3dgut",
                overrides=[f"{k}={json.dumps(v)}" for k, v in overrides.items()],
            )
        torch.set_num_threads(4)
        model = MixtureOfGaussians(conf)
        model.init_from_ply(str(ply), init_model=False)
        model.build_acc()
        self.model, self.torch = model, torch
        self.Batch, self.Params = Batch, OpenCVPinholeCameraModelParameters
        self.ShutterType, self.rays = ShutterType, pinhole_camera_rays
        self.apply_background = apply_background
        self.renderer = renderer

    def render(self, pose, k, size, *, display=False):
        import numpy as np

        from demo2eval.rendering.gaussian.field import camera_arrays

        camera_arrays(pose, k)
        width, height = map(int, size)
        if width < 1 or height < 1:
            raise ValueError("camera resolution must be positive")
        torch = self.torch
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        origin, direction = self.rays(
            x.ravel(), y.ravel(), k[0, 0], k[1, 1], width, height, cx=k[0, 2], cy=k[1, 2]
        )
        params = self.Params(
            resolution=np.asarray(size, np.uint64),
            shutter_type=self.ShutterType.GLOBAL,
            principal_point=np.array([k[0, 2], k[1, 2]], np.float32),
            focal_length=np.array([k[0, 0], k[1, 1]], np.float32),
            radial_coeffs=np.zeros(6, np.float32),
            tangential_coeffs=np.zeros(2, np.float32),
            thin_prism_coeffs=np.zeros(4, np.float32),
        )
        batch = self.Batch(
            rays_ori=torch.as_tensor(
                origin.reshape(1, height, width, 3), dtype=torch.float32, device="cuda"
            ),
            rays_dir=torch.as_tensor(
                direction.reshape(1, height, width, 3), dtype=torch.float32, device="cuda"
            ),
            T_to_world=torch.as_tensor(
                np.linalg.inv(pose)[None], dtype=torch.float32, device="cuda"
            ),
            intrinsics_OpenCVPinholeCameraModelParameters=params.to_dict(),
        )
        with torch.inference_mode():
            raw = self.model(batch, train=False)
            rgb = raw["pred_features"][0].cpu().numpy().astype(np.float32).copy()
            alpha = raw["pred_opacity"][0].cpu().numpy().reshape(height, width).astype(np.float32)
            distance = raw["pred_dist"][0].cpu().numpy().reshape(height, width)
            depth = camera_z_depth(distance, alpha, direction.reshape(height, width, 3))
            values = {"rgb": rgb, "alpha": alpha, "depth_z_m": depth}
            if display:
                result = self.apply_background(self.model.background, raw, batch)
                values["display_rgb"] = np.uint8(
                    np.rint(result["pred_features"][0].clamp(0, 1).cpu().numpy() * 255)
                )
        return values


def render_field(*, source, toolkit, environment_adapter, ply, views, output, renderer):
    """Backward-compatible bulk RGB/alpha export through one reusable official model."""
    import numpy as np

    from demo2eval.rendering.gaussian.field import camera_arrays

    if not views.is_absolute() or not output.is_absolute() or output.exists():
        raise ValueError("official render views/output require absolute paths and fresh output")
    with np.load(views, allow_pickle=False) as packet:
        names = packet["names"].copy()
        poses, cameras = packet["world_to_camera"].copy(), packet["intrinsics"].copy()
        sizes = packet["resolution_wh"].copy()
    count = len(names)
    if (
        names.shape != (count,)
        or len(set(map(str, names))) != count
        or not count
        or poses.shape != (count, 4, 4)
        or cameras.shape != (count, 3, 3)
        or sizes.shape != (count, 2)
        or sizes.dtype.kind not in "iu"
        or (sizes < 1).any()
    ):
        raise ValueError("render views require unique identities and explicit pixel dimensions")
    for pose, k in zip(poses, cameras, strict=True):
        camera_arrays(pose, k)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = OfficialRenderer(
        source=source,
        toolkit=toolkit,
        environment_adapter=environment_adapter,
        ply=ply,
        renderer=renderer,
        runtime_directory=output.parent / (output.name + ".official-runtime"),
    )
    values = {"names": names, "renderer": np.asarray(renderer), "resolution_wh": sizes}
    for i, (pose, k, size) in enumerate(zip(poses, cameras, sizes, strict=True)):
        result = model.render(pose, k, size, display=True)
        values[f"rgb_{i}"] = result["display_rgb"]
        values[f"alpha_{i}"] = result["alpha"][..., None]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("official render output must be fresh")
    np.savez_compressed(output, **values)
    return {"views": count, "renderer": renderer, "scope": "official field render; no acceptance"}


def main():
    if sys.argv[1:2] == ["render"]:
        parser = argparse.ArgumentParser(description=render_field.__doc__)
        for name in ("source", "toolkit", "environment-adapter", "ply", "views", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--renderer", choices=("3dgut", "3dgrt"), required=True)
        print(json.dumps(render_field(**vars(parser.parse_args(sys.argv[2:])))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "toolkit", "dataset", "output", "environment-adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--renderer", choices=("3dgut", "3dgrt"), default="3dgut")
    parser.add_argument("--initial-step", type=int, default=0)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--resume-report", type=Path)
    parser.add_argument("--retain-optimizer", action="store_true")
    print(json.dumps(fit(**vars(parser.parse_args())), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
