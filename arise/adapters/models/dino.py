"""Local normalized DINOv2 CLS retrieval, following AffordCraft's visual encoder."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


def rgb_over_white(image: Image.Image) -> Image.Image:
    """Keep masked query backgrounds consistent with the retrieval previews."""
    background = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")


def retrieve(catalog: Path, query: Path, model: Path, output: Path, limit: int = 20) -> dict:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    if limit < 1:
        raise ValueError("retrieval limit must be positive")
    rows = [r for r in json.loads(catalog.read_text())["records"] if r["state"] == "rendered"]
    if not rows or len({r["candidate_id"] for r in rows}) != len(rows):
        raise ValueError("retrieval needs nonempty, distinct rendered candidate identities")
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "dinov2":
        raise ValueError("select a local DINOv2 checkpoint")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    started = time.monotonic()
    processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
    encoder = AutoModel.from_pretrained(model, local_files_only=True, torch_dtype=dtype)
    encoder = encoder.to(device).eval()

    def encode(image):
        inputs = processor(images=rgb_over_white(image), return_tensors="pt")
        inputs = {k: v.to(device, dtype=dtype) for k, v in inputs.items()}
        with torch.inference_mode():
            value = encoder(**inputs).last_hidden_state[:, 0].float()[0].cpu().numpy()
        norm = np.linalg.norm(value)
        if not np.isfinite(value).all() or norm <= 0:
            raise RuntimeError("DINOv2 returned an invalid embedding")
        return value / norm

    with Image.open(query) as image:
        reference = encode(image)
    vectors = []
    for row in rows:
        with Image.open(row["preview"]) as image:
            if image.width % 2:
                raise ValueError("retrieval previews must contain two equal horizontal views")
            width = image.width // 2
            vectors.append(
                np.stack(
                    [
                        encode(image.crop((j * width, 0, (j + 1) * width, image.height)))
                        for j in range(2)
                    ]
                )
            )
    vectors = np.asarray(vectors)
    similarities = vectors @ reference
    scores = similarities.max(axis=1)
    order = np.argsort(-scores, kind="stable")[:limit]
    result = {
        "version": "dinov2-cls-retrieval-1",
        "model": str(model),
        "device": device,
        "query": str(query),
        "catalog": str(catalog),
        "indexed": len(rows),
        "elapsed_s": time.monotonic() - started,
        "method": "normalized CLS cosine, maximum over two material-preserving previews",
        "scope": "visual shortlist only; semantic, metric and physical checks remain required",
        "candidates": [
            {
                **rows[i],
                "dino_cosine": float(scores[i]),
                "preferred_preview_view": int(np.argmax(similarities[i])),
            }
            for i in order
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output.with_suffix(".npz"),
        candidate=np.array([r["candidate_id"] for r in rows]),
        features=vectors,
        query=reference,
        scores=scores,
    )
    output.write_text(json.dumps(result, indent=2))
    return result
