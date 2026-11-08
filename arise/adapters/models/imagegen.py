"""Native coding-plan image generation through an isolated, fully recorded CLI session."""

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from arise.adapters.models.provider import ProviderRequest
from arise.domain.contracts import read_contract
from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
from arise.runtime.provenance import digest


def native_calls(session, sessions):
    """Extract public tool calls only; never export private reasoning or image payloads."""
    paths = list(sessions.glob(f"**/*{session}.jsonl"))
    if len(paths) != 1:
        raise ValueError("native imagegen session transcript is unavailable or ambiguous")
    calls = {}
    responses = {}
    for line in paths[0].open():
        item = json.loads(line)
        if item.get("type") != "response_item":
            continue
        value = item.get("payload", {})
        kind = value.get("type")
        name = value.get("name", "")
        if kind in {"custom_tool_call", "function_call"}:
            code = value.get("input", value.get("arguments", ""))
            if name in {"image_gen", "image_gen__imagegen"} or re.search(
                r"tools\.image_gen__imagegen\s*\(", code
            ):
                calls[value["call_id"]] = {"call_id": value["call_id"], "tool": name, "input": code}
        elif kind in {"custom_tool_call_output", "function_call_output"}:
            responses[value["call_id"]] = hashlib.sha256(
                str(value.get("output", "")).encode()
            ).hexdigest()
    return [{**v, "response_sha256": responses[k]} for k, v in calls.items() if k in responses]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "asset", "receipt", "progress"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    request = read_contract(args.request, ProviderRequest)
    if request.kind != "image":
        raise ValueError("native image generation returns raster images only")
    root = Path(os.environ["ARISE_LEDGER"]).parent
    name = "imagegen-" + os.environ["ARISE_RUN_ID"]
    workspace = root / "agents" / name
    workspace.mkdir(parents=True, exist_ok=False)
    images = stage_review_images(request.images, workspace)
    image = workspace / "completed.png"
    config = CodexConfig(
        executable=Path(os.environ["ARISE_IMAGEGEN_CODEX"]),
        timeout_s=600,
        idle_timeout_s=600,
        max_turns=1,
        max_input_tokens=1000000,
        max_output_tokens=8000,
    )
    prompt = (
        "Use the built-in image_gen tool for exactly one raster image edit/generation. "
        "The human authorized these selected images for GPT Image Gen background completion. "
        "Do not use shell/Python/Blender to fabricate image content, call an API, inspect other "
        "sources, or upload anything else. Use the attached images and this request only. "
        "If the built-in tool is absent, report that failure immediately. Copy the actual native "
        f"output image to {image}; copying/resizing the actual output is allowed. "
        "Return a short status, without claiming physical or policy validity.\n" + request.prompt
    )
    args.progress.write_text(json.dumps({"step": 0, "phase": "image_request_submitted"}))
    result = CodexSession(root, config).run(
        name,
        workspace,
        prompt,
        (args.request, *images),
        images=images,
        deadline_unix_s=time.time() + 620,
    )
    if not result["completed"] or not image.is_file():
        raise RuntimeError(
            "native image generation unavailable or no output: " + str(result.get("error"))
        )
    config_root = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    calls = native_calls(result["session"], config_root / "sessions")
    if not calls:
        raise RuntimeError("no recorded native image generation call; output is not accepted")
    call_file = args.asset.parent / "native-calls.json"
    call_file.write_text(json.dumps(calls, indent=2))
    from PIL import Image

    with Image.open(image) as bitmap:
        bitmap.convert("RGB").save(args.asset)
    receipt = {
        "provider": "imagegen",
        "version": "codex-imagegen-1",
        "scope": "generated prior; source pixels and geometry require separate binding",
        **{
            k: result.get(k)
            for k in (
                "session",
                "model",
                "effort",
                "cli_version",
                "elapsed_s",
                "usage",
                "events_file",
            )
        },
        "request_sha256": digest(args.request),
        "asset_sha256": digest(args.asset),
        "native_calls_sha256": digest(call_file),
        "native_calls": str(call_file),
        "image_model": None,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2))
    shutil.copy2(args.request, args.asset.parent / "request-used.json")
    args.progress.write_text(json.dumps({"step": 1, "phase": "image_generated"}))
    from arise.runtime.store import Store

    with Store(root / "ledger.sqlite") as store:
        store.event(os.environ["ARISE_RUN_ID"], "native_imagegen_receipt", receipt)


if __name__ == "__main__":
    main()
