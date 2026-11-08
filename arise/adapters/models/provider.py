"""Finite file-based bridge for explicitly configured optional generation providers."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from arise.domain.contracts import Contract, read_contract
from arise.runtime.jobs import JobSpec


class ProviderRequest(Contract):
    version: Literal["provider-request-1"] = "provider-request-1"
    kind: Literal["image", "mesh", "geometry"]
    prompt: str = Field(min_length=8, max_length=16000)
    images: tuple[Path, ...] = Field(default=(), max_length=10)
    basis: str = Field(min_length=8)


def generate(host, provider, request: Path, workspace: Path, output: Path):
    capability = host.registry.capabilities[provider]
    description = capability.describe()
    if (
        description.protocol not in {"request-bridge-1", "codex-imagegen-1"}
        or not capability.probe()["available"]
    ):
        raise ValueError(
            "provider needs a ready request-bridge-1 executable; choose an alternative"
        )
    if not request.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("provider requests must be owned fitting files")
    spec = read_contract(request, ProviderRequest)
    for path in spec.images:
        if not path.is_absolute() or not path.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("provider images must be explicit owned fitting files")
        if not path.is_file() or path.stat().st_size > 20 * 1024**2:
            raise ValueError("provider image is missing or exceeds 20 MiB")
    config = getattr(host.benchmark, "config", None)
    if (
        description.remote
        and spec.images
        and provider not in getattr(config, "remote_source_uploads", ())
    ):
        raise ValueError(
            "source-image upload to this remote provider is not authorized; use a local route"
        )
    output.mkdir(parents=True, exist_ok=False)
    asset = (
        output / {"image": "image.png", "mesh": "asset.glb", "geometry": "geometry.npz"}[spec.kind]
    )
    receipt, progress = output / "response.json", output / "progress.json"
    result = capability.run(
        host.runner,
        JobSpec(
            capability=provider,
            version=description.version,
            argv=(
                str(description.executable),
                *(
                    ("-m", "arise.adapters.models.imagegen")
                    if description.protocol == "codex-imagegen-1"
                    else ()
                ),
                "--request",
                str(request),
                "--asset",
                str(asset),
                "--receipt",
                str(receipt),
                "--progress",
                str(progress),
            ),
            inputs=(description.executable, request, *spec.images, *host.registry.inputs),
            outputs=(asset, receipt),
            environment={
                "ARISE_IMAGEGEN_CODEX": str(description.resources[0]),
                "ARISE_LEDGER": str(host.runner.root / "ledger.sqlite"),
            }
            if description.protocol == "codex-imagegen-1"
            else {},
            gpu=description.gpu,
            gpu_reservation_gib=description.gpu_reservation_gib,
            timeout_s=900,
            startup_timeout_s=90,
            stall_timeout_s=600 if description.protocol == "codex-imagegen-1" else 180,
            progress_file=progress,
        ),
    )
    if result["state"] == "completed":
        if spec.kind == "image":
            from PIL import Image

            with Image.open(asset) as image:
                image.verify()
        elif spec.kind == "mesh" and asset.read_bytes()[:4] != b"glTF":
            raise ValueError("provider returned a malformed GLB asset")
        report = json.loads(receipt.read_text())
        if report.get("provider") != provider or report.get("version") != description.version:
            raise ValueError("provider response does not bind the configured provider/version")
        result.update(
            asset=str(asset),
            provenance=report,
            scope="generated/retrieved prior; quality unverified",
        )
    return result
