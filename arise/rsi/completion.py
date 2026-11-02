"""Optional local clean plates through the registered LaMa worker, never acceptance."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from arise.runtime.jobs import JobSpec
from arise.runtime.provenance import digest


def local_model(host):
    tool = host.registry.capabilities.get("lama")
    if tool is None:
        raise ValueError("perception.complete requires registered local lama")
    checkpoints = [p for p in tool.describe().resources if p.suffix == ".pt" and p.is_file()]
    if len(checkpoints) != 1:
        raise ValueError("lama requires exactly one existing registered local .pt checkpoint")
    return tool, checkpoints[0]


def available(host):
    try:
        tool, _ = local_model(host)
        return bool(tool.probe()["available"])
    except (ValueError, OSError):
        return False


def complete(host, source: Path, support: Path, workspace: Path, output: Path):
    for path in (source, support):
        if not path.resolve().is_relative_to(workspace.resolve()) or not path.is_file():
            raise ValueError("completion source/support must be owned files")
    if (
        output.exists()
        or output.resolve() == workspace.resolve()
        or not output.resolve().is_relative_to(workspace.resolve())
    ):
        raise ValueError("completion requires a fresh owned output directory")
    with Image.open(source) as image:
        if image.mode != "RGB":
            raise ValueError("completion source must be RGB")
        rgb = np.asarray(image).copy()
    with np.load(support, allow_pickle=False) as packet:
        observed = packet["observed"]
        if observed.dtype != bool or observed.shape != rgb.shape[:2] or not observed.any():
            raise ValueError("observed support must be a nonempty native-size boolean mask")
    tool, checkpoint = local_model(host)
    description = tool.describe()
    destination = output / "completed.png"
    result = tool.run(
        host.runner,
        JobSpec(
            capability=description.name,
            version=description.version,
            inputs=(source, support, checkpoint),
            outputs=(destination,),
            argv=(
                str(description.executable),
                "-m",
                "arise.reconstruction.vision",
                "inpaint",
                "--source",
                str(source),
                "--support",
                str(support),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(destination),
            ),
            timeout_s=180,
            gpu=False,
        ),
    )
    valid = result["state"] == "completed"
    if valid:
        with Image.open(destination) as image:
            completed = np.asarray(image)
        if completed.shape != rgb.shape or not np.array_equal(completed[observed], rgb[observed]):
            raise ValueError("completion changed original observed pixels")
    report = {
        "valid": valid,
        "state": result["state"],
        "run": result["id"],
        "runs": [result["id"]],
        "output": str(destination) if valid else None,
        "support": str(support),
        "error": result.get("error"),
        "provenance": {
            "kind": "estimated",
            "source": str(source),
            "source_sha256": digest(source),
            "support_sha256": digest(support),
            "checkpoint_sha256": digest(checkpoint),
            "observed_pixels": int(observed.sum()),
            "estimated_pixels": int((~observed).sum()),
        },
        "scope": "local clean-plate proposal; original observed support preserved; no acceptance",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report
