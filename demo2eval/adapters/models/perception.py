"""Local segmentation and relative depth, with source-coordinate receipts."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("mask", "depth"))
    parser.add_argument("samples", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confidence", type=float, default=0.4)
    args = parser.parse_args()
    import torch

    with np.load(args.samples, allow_pickle=False) as src, torch.inference_mode():
        rgb, names = src["images"], src["names"]
        if len(names) != len(rgb) or len(set(names)) != len(names) or rgb.dtype != np.uint8:
            raise ValueError("expected unique, aligned RGB samples")
        out = dict(names=names, sizes=np.array([im.shape[:2] for im in rgb]))
        if args.kind == "depth":
            from depth_anything_3.api import DepthAnything3

            for filename in ("model.safetensors", "config.json"):
                if not (args.weights / filename).is_file():
                    raise FileNotFoundError(filename)
            model = DepthAnything3.from_pretrained(str(args.weights)).eval().cuda()
            prediction = model.inference(
                list(rgb), process_res=504, export_dir=None, ref_view_strategy="first"
            )
            depth = np.asarray(prediction.depth)
            if depth.ndim != 3 or len(depth) != len(names):
                raise ValueError("depth output does not match source")
            out.update(
                network_depth=depth,
                valid=np.isfinite(depth) & (depth > 0),
                scale="uncalibrated prior",
            )
        else:
            from PIL import Image
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            model = build_sam3_image_model(
                checkpoint_path=str(args.weights), load_from_HF=False, device="cuda", eval_mode=True
            )
            processor = Sam3Processor(model, confidence_threshold=args.confidence)
            out["prompts"] = src["prompts"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i, image in enumerate(rgb):
                    state = processor.set_image(Image.fromarray(image))
                    for j, prompt in enumerate(out["prompts"]):
                        processor.reset_all_prompts(state)
                        result = processor.set_text_prompt(str(prompt), state)
                        masks = result["masks"].cpu().numpy().astype(bool)
                        if masks.shape != (len(masks), 1, *image.shape[:2]):
                            raise ValueError("mask shape differs from source pixels")
                        out[f"m_{i}_{j}"] = masks
                        out[f"s_{i}_{j}"] = result["scores"].float().cpu().numpy()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    main()
