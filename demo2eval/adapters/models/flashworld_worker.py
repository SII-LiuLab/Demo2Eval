"""Run the pinned author model locally from an explicit checkpoint and HF cache."""

import argparse
import importlib.util
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from demo2eval.adapters.models.flashworld import SOURCE_COMMIT
from demo2eval.refinement.background import read_profile
from demo2eval.rendering.gaussian.field import configure_toolkit
from demo2eval.runtime.layout import atomic_json
from demo2eval.runtime.provenance import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "image", "cameras", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    profile = read_profile(args.profile)
    commit = subprocess.check_output(
        ["git", "-C", str(profile.source), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        commit != SOURCE_COMMIT
        or subprocess.check_output(
            ["git", "-C", str(profile.source), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
    ):
        raise ValueError("FlashWorld needs the clean pinned upstream checkout")
    checkpoint_sha256 = digest(profile.checkpoint)
    if checkpoint_sha256 != profile.checkpoint_sha256:
        raise ValueError("FlashWorld checkpoint differs from the declared official checksum")
    wan = profile.hf_home / "hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers"
    if (wan / "refs/main").read_text().strip() != profile.wan_revision:
        raise ValueError("FlashWorld requires the pinned local Wan snapshot as the main cache ref")

    configure_toolkit(profile.cuda_toolkit)
    os.environ.update(
        HF_HOME=str(profile.hf_home),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_EXTENSIONS_DIR=str(profile.renderer_cache),
        TOKENIZERS_PARALLELISM="false",
    )
    sys.path.insert(0, str(profile.source))
    import torch
    from gsplat.cuda._backend import _C

    if _C is None or not hasattr(_C, "CameraModelType"):
        raise RuntimeError("FlashWorld needs the pinned gsplat CUDA extension")
    with Image.open(args.image) as source:
        rgb = np.asarray(source.convert("RGB"))
    cameras = np.load(args.cameras, allow_pickle=False)
    if rgb.shape != (480, 704, 3) or cameras.shape != (24, 11):
        raise ValueError("expected 704x480 conditioning RGB and 24 calibrated query cameras")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    spec = importlib.util.spec_from_file_location("flashworld_upstream", profile.source / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GenerationSystem(
        ckpt_path=str(profile.checkpoint),
        offload_t5=True,
        offload_transformer_during_vae=True,
        offload_vae=profile.offload_vae,
    )
    image = torch.from_numpy(rgb.copy()).float().permute(2, 0, 1) / 127.5 - 1
    scene, reference, extent = model.generate(
        torch.from_numpy(cameras.astype(np.float32)),
        n_frame=24,
        image=image,
        text=args.prompt,
        image_index=0,
        image_height=480,
        image_width=704,
        video_path=None,
    )
    np.savez_compressed(
        args.output / "raw-field.npz",
        scene_params=scene.detach().float().cpu().numpy(),
        ref_w2c=reference.cpu().numpy().reshape(4, 4),
        T_norm=extent.cpu().numpy().reshape(()),
    )
    atomic_json(
        args.output / "generation.json",
        {
            "source_commit": commit,
            "checkpoint_sha256": checkpoint_sha256,
            "condition_sha256": digest(args.image),
            "query_sha256": digest(args.cameras),
        },
    )


if __name__ == "__main__":
    main()
