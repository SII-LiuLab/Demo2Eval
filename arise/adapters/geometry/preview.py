"""Material-preserving EGL previews for retrieval, separate from native acceptance."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from arise.adapters.geometry.visual import load_visual


def render_preview(source: Path, output: Path, *, up_axis=None) -> dict:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    import trimesh

    visual = load_visual(source, up_axis=up_axis)
    parts = [mesh for _, mesh in visual.pieces()]
    scene = trimesh.Scene(parts)
    extent, center = scene.extents, scene.bounds.mean(0)
    axis = int(np.argmax(extent))
    if extent[axis] <= 0:
        raise ValueError("preview needs a nonempty three-dimensional asset")
    transform = trimesh.geometry.align_vectors(np.eye(3)[axis], [0, 0, 1])
    transform[:3, 3] = -transform[:3, :3] @ center
    transform[:3] *= 0.2 / extent[axis]
    for part in parts:
        part.apply_transform(transform)
        if part.visual.kind == "texture":
            for field in (
                "baseColorTexture",
                "normalTexture",
                "metallicRoughnessTexture",
                "emissiveTexture",
            ):
                image = getattr(part.visual.material, field, None)
                if isinstance(image, np.ndarray):
                    image = Image.fromarray(image)
                    setattr(part.visual.material, field, image)
                if image is not None and image.mode == "LA":
                    setattr(part.visual.material, field, image.convert("RGBA"))

    def look_at(eye):
        eye = np.asarray(eye, float)
        z = eye / np.linalg.norm(eye)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
        pose[:3, 3] = eye
        return pose

    canvas = Image.new("RGB", (512, 384), "white")
    renderer = pyrender.OffscreenRenderer(256, 384)
    try:
        for index, angle in enumerate((-0.5, np.pi - 0.5)):
            scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.4] * 3)
            for part in parts:
                scene.add(pyrender.Mesh.from_trimesh(part, smooth=True))
            pose = look_at([0.4 * np.cos(angle), 0.4 * np.sin(angle), 0.07])
            scene.add(pyrender.OrthographicCamera(xmag=0.08, ymag=0.12), pose=pose)
            scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.8), pose=pose)
            scene.add(
                pyrender.DirectionalLight(color=np.ones(3), intensity=1),
                pose=look_at([-0.2, -0.3, 0.5]),
            )
            rgba, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            # EGL clear color is not reliable; composite the delivered alpha over white.
            alpha = rgba[:, :, 3:4].astype(float) / 255
            rgb = np.uint8(np.rint(rgba[:, :, :3] * alpha + 255 * (1 - alpha)))
            canvas.paste(Image.fromarray(rgb), (index * 256, 0))
    finally:
        renderer.delete()
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    report = {
        "version": "asset-preview-1",
        "source": str(source),
        "output": str(output),
        "dimensions_source": extent.tolist(),
        "source_to_preview": transform.tolist(),
        "views": 2,
        "renderer": "pyrender-0.1.45/EGL",
        "scope": "retrieval only; longest-axis orientation and front direction are ambiguous; "
        "no native optics, metric registration, or physics acceptance",
        "unsupported": visual.unsupported,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report
