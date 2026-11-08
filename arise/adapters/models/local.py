"""Lazy installed-model adapters; outputs are priors with explicit source identities."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from arise.runtime.jobs import JobSpec


def infer(host, args, workspace, output):
    if not args.source.resolve().is_relative_to(workspace.resolve()) or not args.source.is_file():
        raise ValueError("local models consume owned, permitted fitting inputs")
    capability = host.registry.capabilities[args.capability]
    if not capability.probe()["available"]:
        raise ValueError("local model dependencies are unavailable; choose another route")
    tool = capability.describe()
    output.mkdir(parents=True, exist_ok=False)
    source = args.source
    if args.capability not in {"hunyuan-omni", "sam3d-objects"}:
        with np.load(source, allow_pickle=False) as packet:
            count = len(packet["images"])
            indices = args.indices or tuple(range(count))
            if not indices or len(indices) > 8 or min(indices) < 0 or max(indices) >= count:
                raise ValueError("select at most eight declared fitting image rows per model job")
            if len(set(indices)) != len(indices) or len(packet["names"]) != count:
                raise ValueError("model image identities must be distinct and aligned")
            arrays = {
                key: packet[key][list(indices)]
                if packet[key].ndim and len(packet[key]) == count
                else packet[key]
                for key in packet.files
            }
        source = output / "input.npz"
        np.savez_compressed(source, **arrays)
    elif source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("shape generation needs an owned source image/crop")
    mask = getattr(args, "mask", None)
    if args.capability == "sam3d-objects":
        if (
            mask is None
            or not mask.is_file()
            or not mask.resolve().is_relative_to(workspace.resolve())
        ):
            raise ValueError("SAM 3D Objects needs an owned explicit object mask")
    artifact = output / (
        "asset.glb" if args.capability in {"hunyuan-omni", "sam3d-objects"} else "prior.npz"
    )
    model = tool.resources[0]
    if args.capability.startswith("da3"):
        model = model.parent
    elif args.capability == "hunyuan-omni":
        model = model.parent.parent
    result = capability.run(
        host.runner,
        JobSpec(
            capability=tool.name,
            version=tool.version,
            argv=(
                str(tool.executable),
                "-m",
                "arise.adapters.models.local",
                "--capability",
                tool.name,
                "--source",
                str(source),
                "--model",
                str(model),
                "--output",
                str(artifact),
                "--seed",
                str(args.seed),
                *(("--mask", str(mask)) if mask else ()),
            ),
            inputs=tuple(
                dict.fromkeys(
                    (args.source, source, *((mask,) if mask else ()), *host.registry.inputs)
                )
            ),
            outputs=(artifact, output / "receipt.json"),
            gpu=True,
            timeout_s=600,
            gpu_reservation_gib=30
            if args.capability == "sam3d-objects"
            else 16
            if args.capability == "hunyuan-omni"
            else 10
            if args.capability in {"vggt-omega", "da3-giant"}
            else 6,
        ),
    )
    return {
        **result,
        "artifact": str(artifact) if result["state"] == "completed" else None,
        "scope": "local model prior; metric scale/contact quality unverified",
    }


def omega(source, model_path, output):
    import torch
    from vggt_omega.models.vggt_omega import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    with np.load(source, allow_pickle=False) as packet:
        names, images = packet["names"].copy(), packet["images"].copy()
    files = []
    for index, rgb in enumerate(images):
        path = output.parent / f"input-{index:02d}.png"
        Image.fromarray(rgb).save(path)
        files.append(str(path))
    tensor = load_and_preprocess_images(files, image_resolution=512).cuda()
    state = torch.load(model_path, map_location="cpu", mmap=True, weights_only=True)
    model = VGGTOmega()
    model.load_state_dict(state.get("model", state.get("state_dict", state)), strict=True)
    model = model.eval().cuda()
    with torch.inference_mode():
        prediction = model(tensor)
        extrinsics, intrinsics = encoding_to_camera(prediction["pose_enc"], tensor.shape[-2:])
    np.savez_compressed(
        output,
        names=names,
        network_depth=prediction["depth"][0].cpu().numpy(),
        confidence=prediction["depth_conf"][0].cpu().numpy(),
        world_to_camera=extrinsics[0].cpu().numpy(),
        intrinsics=intrinsics[0].cpu().numpy(),
        intrinsics_space="processed image pixels",
        camera_convention="OpenCV world-to-camera; model gauge",
        evidence_kind="estimated",
        scale="network gauge; metric registration required",
        processed_images=tensor.cpu().numpy(),
        source_rgb_shape=images.shape[1:3],
    )


def hunyuan(source, model_root, output, seed):
    import torch
    from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline

    if not (model_root / "image_encoder/model.safetensors").is_file():
        raise ValueError("shape generation needs an explicit local image encoder")
    # Only the small path configuration is derived; installed weights stay read-only.
    local = output.parent / "model-config"
    local.mkdir()
    for path in model_root.iterdir():
        if path.name != "cond_encoder":
            (local / path.name).symlink_to(path, target_is_directory=path.is_dir())
    (local / "cond_encoder").mkdir()
    for path in (model_root / "cond_encoder").iterdir():
        if path.name != "config.json":
            (local / "cond_encoder" / path.name).symlink_to(path)
    config = json.loads((model_root / "cond_encoder/config.json").read_text())
    config["params"]["image_encoder"]["params"]["version"] = str(model_root / "image_encoder")
    (local / "cond_encoder/config.json").write_text(json.dumps(config))
    pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
        str(local), device="cuda", dtype=torch.float16
    )
    prediction = pipeline(
        image=[str(source)],
        num_inference_steps=32,
        octree_resolution=256,
        num_chunks=8000,
        generator=torch.Generator("cuda").manual_seed(seed),
    )
    prediction["shapes"][0][0].export(output)


def sam3d(source, mask, config, output, seed):
    from inference import Inference

    from arise.adapters.geometry.visual import load_visual

    engine = Inference(str(config), compile=False)
    image = np.asarray(Image.open(source).convert("RGB"))
    selected = np.asarray(Image.open(mask).convert("L")) > 127
    if selected.shape != image.shape[:2] or not selected.any():
        raise ValueError("object mask must be nonempty and match source pixels")
    prediction = engine._pipeline.run(
        engine.merge_mask_to_rgba(image, selected),
        None,
        seed,
        stage1_only=False,
        with_mesh_postprocess=True,
        with_texture_baking=True,
        with_layout_postprocess=False,
        use_vertex_color=False,
    )
    if prediction.get("glb") is None:
        raise ValueError("SAM 3D Objects returned no mesh; a GS-only result is not an asset")
    prediction["glb"].export(str(output))
    visual = load_visual(output)
    pieces = list(visual.pieces())
    if not pieces or not all(
        getattr(p.visual, "uv", None) is not None
        and getattr(p.visual.material, "baseColorTexture", None) is not None
        for _, p in pieces
    ):
        raise ValueError("SAM 3D mesh lacks its requested baked UV/color texture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capability", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [p for p in os.environ.get("ARISE_TOOL_LIBRARIES", "").split(":") if p]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.capability.startswith("da3"):
        from arise.reconstruction.depth import infer as depth

        with np.load(args.source, allow_pickle=False) as packet:
            episodes = {str(n).split("/")[1] for n in packet["names"]}
        if len(episodes) != 1:
            raise ValueError("one local prior job consumes one designated demonstration")
        depth(
            args.source,
            args.model,
            args.output,
            episodes.pop(),
            frame=None,
            expect_cameras=args.capability != "da3-metric",
        )
    elif args.capability == "vggt-omega":
        omega(args.source, args.model, args.output)
    elif args.capability == "hunyuan-omni":
        hunyuan(args.source, args.model, args.output, args.seed)
    elif args.capability == "sam3d-objects":
        sam3d(args.source, args.mask, args.model, args.output, args.seed)
    else:
        raise ValueError("unsupported installed model adapter")
    (args.output.parent / "receipt.json").write_text(
        json.dumps(
            {
                "capability": args.capability,
                "seed": args.seed,
                "source": str(args.source),
                "artifact": str(args.output),
                "evidence_kind": "estimated",
                "scope": "installed local model inference; no metric geometry, contact "
                "or policy acceptance",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
