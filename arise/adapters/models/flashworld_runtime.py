"""Pinned official FlashWorld inference through an admitted local environment adapter.

The environment adapter owns weight loading and memory limits. This worker owns a
camera-count-independent request and calls the unchanged author generate method.
Generated fields are initialization priors, never measured geometry or acceptance.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import types
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field

from arise.adapters.models.flashworld import SOURCE_COMMIT, decode_scene
from arise.domain.contracts import Contract, Finite


class PriorRequest(Contract):
    version: Literal["flashworld-prior-1"] = "flashworld-prior-1"
    role: Literal["generated_initialization_prior"] = "generated_initialization_prior"
    image: Path
    camera_path: Path
    prompt: str = Field(min_length=1)
    world_frame: str = Field(min_length=1)
    conditioning_provenance: str = Field(min_length=1)
    source_fitting_ids: tuple[str, ...] = Field(min_length=1)
    seed: int = Field(ge=0, lt=2**32, strict=True)
    text_cache: Path | None = None
    text_receipt: Path | None = None
    conditioning_intrinsics: tuple[Finite, Finite, Finite, Finite] | None = None


def validate_conditioning(image_shape, query, intrinsics=None):
    """The first query is the conditioning view, in the prepared raster's pixel gauge."""
    if (
        image_shape != (480, 704, 3)
        or query.shape != (24, 11)
        or not np.isfinite(query).all()
        or not np.allclose(np.linalg.norm(query[:, :4], axis=1), 1, atol=1e-5)
        or np.any(query[:, 7:9] <= 0)
    ):
        raise ValueError("official prior needs explicit 704x480 RGB and 24 valid camera rows")
    if intrinsics is not None:
        expected = np.asarray(intrinsics, dtype=float)
        if (
            not np.isfinite(expected).all()
            or np.any(expected[:2] <= 0)
            or not np.allclose(query[0, 7:] * [704, 480, 704, 480], expected, rtol=1e-5, atol=1e-5)
        ):
            raise ValueError("conditioning intrinsics differ from the prepared raster/first query")


def run(environment: Path, request: Path, output: Path, phase: str):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    settings = json.loads(environment.read_text())
    spec = PriorRequest.model_validate(json.loads(request.read_text()))
    proposal = json.loads(Path(settings["proposal"]).read_text())
    if proposal["source_pin"] != SOURCE_COMMIT:
        raise ValueError("FlashWorld request requires the admitted official source pin")
    from arise.rendering.gaussian.field import configure_toolkit

    configure_toolkit(Path(settings["cuda_toolkit"]))
    os.environ["TORCH_EXTENSIONS_DIR"] = str(Path(settings["renderer_cache"]))
    loader_path = Path(settings["loader"])
    imported = importlib.util.spec_from_file_location("flashworld_environment", loader_path)
    loader = importlib.util.module_from_spec(imported)
    imported.loader.exec_module(loader)
    namespace = loader.source_namespace(proposal)
    if phase == "field":
        from gsplat.cuda._backend import _C

        if _C is None or not hasattr(_C, "CameraModelType"):
            raise RuntimeError(
                "admitted FlashWorld CUDA renderer is unavailable before model loading"
            )
    torch = loader.torch
    output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.backends.cuda.enable_flash_sdp(True)
    with loader.Guard(output, proposal["limits"]):
        if phase == "text":
            loader.text_worker(namespace, proposal, {"prompt": spec.prompt}, output)
            record = {
                "phase": "text",
                "text_cache_sha256": loader.digest(output / "text-cache.npz"),
                "cache_metadata_sha256": loader.digest(output / "text-cache.json"),
            }
        else:
            image = np.asarray(Image.open(spec.image).convert("RGB"))
            with np.load(spec.camera_path, allow_pickle=False) as packet:
                query = packet["query_rows"].copy()
            validate_conditioning(image.shape, query, spec.conditioning_intrinsics)
            if spec.text_cache is None or spec.text_receipt is None:
                raise ValueError("field generation needs a completed, matching local text cache")
            receipt = json.loads(spec.text_receipt.read_text())
            if (
                receipt.get("phase") != "text"
                or receipt["text_cache_sha256"] != loader.digest(spec.text_cache)
                or receipt["cache_metadata_sha256"]
                != loader.digest(spec.text_cache.with_suffix(".json"))
            ):
                raise ValueError("text cache differs from its completed worker receipt")
            _, tokens = loader.tokenize(namespace, proposal, spec.prompt)
            embeddings = loader.validate_cache(
                spec.text_cache,
                loader.cache_identity(proposal, spec.prompt),
                tokens.input_ids.numpy(),
                tokens.attention_mask.numpy(),
            )
            model = loader.build_field(namespace, proposal)
            cached = torch.from_numpy(embeddings).to(model.device)

            def encode_text(self, texts):
                if texts != ["[Static] " + spec.prompt]:
                    raise ValueError("conditioning text differs from the admitted text cache")
                return cached

            model.encode_text = types.MethodType(encode_text, model)
            if model.generate.__func__ is not namespace["GenerationSystem"].generate:
                raise ValueError("official single-image forward was replaced")
            rgb = torch.from_numpy(image.copy()).float().permute(2, 0, 1) / 255 * 2 - 1
            random.seed(spec.seed)
            np.random.seed(spec.seed)
            torch.manual_seed(spec.seed)
            torch.cuda.manual_seed_all(spec.seed)
            scene, reference, extent = model.generate(
                torch.from_numpy(query.astype(np.float32)),
                n_frame=24,
                image=rgb,
                text=spec.prompt,
                image_index=0,
                image_height=480,
                image_width=704,
                video_path=None,
            )
            attributes = scene.detach().float().cpu().numpy()
            reference = reference.cpu().numpy().reshape(4, 4)
            extent = extent.cpu().numpy().reshape(())
            decode_scene(
                attributes,
                ref_world_to_camera=reference,
                trajectory_extent_m=extent,
                world_frame=spec.world_frame,
            ).save(output / "field.npz")
            record = {
                "phase": "field",
                "particles": len(attributes),
                "reference_world_to_camera": reference.tolist(),
                "trajectory_extent_m": float(extent),
                "official_forward_modified": False,
                "extra_rgb_conditions": False,
            }
    record.update(
        source_commit=SOURCE_COMMIT,
        request=spec.model_dump(mode="json"),
        scope="Generated fitting prior only; no geometry, visual, physics or policy acceptance",
    )
    (output / "completed.json").write_text(json.dumps(record, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["text", "field"], required=True)
    args = parser.parse_args()
    run(args.environment, args.request, args.output, args.phase)


if __name__ == "__main__":
    main()
