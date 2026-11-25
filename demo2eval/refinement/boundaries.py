"""Source-annotated visible fixture edges for paired review."""

from pathlib import Path

import numpy as np
from pydantic import Field
from scipy.ndimage import binary_erosion, distance_transform_edt

from demo2eval.domain.contracts import Contract, Finite, read_contract
from demo2eval.runtime.provenance import digest


class VisibleEdge(Contract):
    label: str
    camera: str
    frame: int = Field(ge=0)
    asset_class: str
    endpoints_xy: tuple[tuple[Finite, Finite], tuple[Finite, Finite]]


class VisibleEdges(Contract):
    episode: str
    observations: tuple[VisibleEdge, ...] = Field(min_length=1, max_length=32)


def measure_boundaries(paths: tuple[Path, ...], episode: str, semantics: Path) -> dict | None:
    """Measure distance to the native visible class outline, for diagnosis only."""
    source = next((path for path in paths if path.name.endswith(".review-edges.yaml")), None)
    if source is None:
        return None
    spec = read_contract(source, VisibleEdges)
    if spec.episode != episode:
        raise ValueError("edge annotations belong to another recording")
    results = {}
    with np.load(semantics, allow_pickle=False) as trace:
        classes = list(trace["classes"])
        for edge in spec.observations:
            if edge.label in results:
                raise ValueError("duplicate edge annotation label")
            out = {
                "camera": edge.camera,
                "frame": edge.frame,
                "class": edge.asset_class,
                "median_px": None,
                "p90_px": None,
                "samples": 0,
            }
            results[edge.label] = out
            indices = trace.get(f"indices_{edge.camera}")
            if indices is None or edge.frame not in indices or edge.asset_class not in classes:
                out["reason"] = "no exact native semantic frame or class"
                continue
            i = int(np.flatnonzero(indices == edge.frame)[0])
            mask = trace[f"labels_{edge.camera}"][i] == classes.index(edge.asset_class) + 1
            boundary = mask & ~binary_erosion(mask, border_value=1)
            if not boundary.any():
                out["reason"] = "class outline not visible in the native frame"
                continue
            start, end = np.array(edge.endpoints_xy)
            samples = np.rint(
                np.linspace(start, end, max(2, int(np.linalg.norm(end - start))))
            ).astype(int)
            x, y = samples.T
            inside = (0 <= x) & (x < mask.shape[1]) & (0 <= y) & (y < mask.shape[0])
            if not inside.all():
                raise ValueError("edge annotations must be inside the native capture resolution")
            distances = distance_transform_edt(~boundary)[y, x]
            out.update(
                median_px=float(np.median(distances)),
                p90_px=float(np.percentile(distances, 90)),
                samples=int(len(distances)),
            )
    return {
        "source": str(source),
        "source_sha256": digest(source),
        "scope": "Distance from manually annotated source edges to native visible outlines.",
        "observations": results,
    }
