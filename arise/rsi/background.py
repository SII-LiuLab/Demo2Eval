"""Case-admitted official background fitting; runtime chooses only a prepared dataset."""

from __future__ import annotations

import json
from pathlib import Path

from arise.rendering.gaussian.official_inputs import prepare_dataset, read_recipe
from arise.runtime.jobs import JobSpec

RESOURCE = "recipe_3dgut_fit"


def static_support_mask(polygons, width: int, height: int):
    """Accept annotated source regions and legacy coordinate-only polygons."""
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.new("1", (width, height), 0)
    for region in polygons:
        points = region.get("polygon_xy", ()) if isinstance(region, dict) else region
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            continue
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("static support needs at least three image coordinate pairs")
        if not np.isfinite(points).all():
            raise ValueError("static support coordinates must be finite")
        # Polygon vertices may lie on the image boundary (unlike pixel centres).
        if (points < 0).any() or (points[:, 0] > width).any() or (points[:, 1] > height).any():
            raise ValueError("static support coordinates lie outside their source image")
        ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def generation_inputs(environment: Path) -> tuple[Path, ...]:
    """Freeze the admitted loader/source recipe; weights belong to the tool registry."""
    settings = json.loads(environment.read_text())
    proposal_path = Path(settings["proposal"])
    proposal = json.loads(proposal_path.read_text())
    return tuple(
        dict.fromkeys(
            (
                environment,
                proposal_path,
                Path(settings["loader"]),
                *(Path(p) for p in proposal["source_files"]),
            )
        )
    )


def generation_available(host) -> bool:
    resources = getattr(getattr(host.benchmark, "config", None), "resources", {})
    tool = host.registry.capabilities.get("flashworld")
    return bool(resources.get("recipe_flashworld") and tool and tool.probe()["available"])


def generate(host, request: Path, workspace: Path, output: Path) -> dict:
    from arise.adapters.models.flashworld_runtime import PriorRequest
    from arise.domain.contracts import read_contract

    if not generation_available(host):
        raise ValueError("background.generate requires a frozen FlashWorld environment")
    environment = host.benchmark.config.resources["recipe_flashworld"]
    host.benchmark.frozen.assert_frozen()
    spec = read_contract(request, PriorRequest)
    for path in (request, spec.image, spec.camera_path):
        if not path.is_file() or not path.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("FlashWorld conditioning and query files must be owned")
    if output.exists() or not output.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("generation requires a fresh owned output directory")
    scene = host.benchmark.template
    allowed = {f"{scene.case}/{s.name}" for s in scene.sensors}
    if (
        spec.world_frame != scene.world_frame
        or not set(spec.source_fitting_ids) <= allowed
        or spec.text_cache is not None
        or spec.text_receipt is not None
    ):
        raise ValueError("generation must bind the admitted fitting rig and fresh local cache")
    output.mkdir(parents=True)
    tool = host.registry.capabilities["flashworld"]
    description = tool.describe()
    inputs = (request, spec.image, spec.camera_path, *generation_inputs(environment))
    runs = []
    for phase in ("text", "field"):
        active = output / f"{phase}-request.json"
        spec_data = spec.model_dump(mode="json")
        if phase == "field":
            spec_data.update(
                text_cache=str(output / "text/text-cache.npz"),
                text_receipt=str(output / "text/completed.json"),
            )
        active.write_text(json.dumps(spec_data))
        folder = output / phase
        outputs = (
            folder / "completed.json",
            folder / ("field.npz" if phase == "field" else "text-cache.npz"),
        )
        if phase == "text":
            outputs += (folder / "text-cache.json",)
        extra = (
            ()
            if phase == "text"
            else tuple(
                output / "text" / n for n in ("text-cache.npz", "text-cache.json", "completed.json")
            )
        )
        result = tool.run(
            host.runner,
            JobSpec(
                capability=description.name,
                version=description.version,
                argv=(
                    str(description.executable),
                    "-m",
                    "arise.adapters.models.flashworld_runtime",
                    "--environment",
                    str(environment),
                    "--request",
                    str(active),
                    "--output",
                    str(folder),
                    "--phase",
                    phase,
                ),
                inputs=(*inputs, active, *extra),
                outputs=outputs,
                gpu=True,
                timeout_s=900,
                memory_gib=48,
                gpu_memory_gib=28,
                parameters={
                    "phase": phase,
                    "source_case": scene.case,
                    "source_fitting_ids": list(spec.source_fitting_ids),
                },
            ),
        )
        runs.append({"id": result["id"], "state": result["state"], "phase": phase})
        if result["state"] != "completed":
            return {
                "state": result["state"],
                "runs": runs,
                "field": None,
                "scope": "generation failed; no candidate acceptance",
            }
    return {
        "state": "completed",
        "runs": runs,
        "field": str(output / "field/field.npz"),
        "scope": "generated initialization only; unchanged official single-image forward",
    }


def admitted_recipe(benchmark):
    resources = getattr(getattr(benchmark, "config", None), "resources", {})
    if RESOURCE not in resources:
        raise ValueError("background.fit requires a frozen per-case recipe_3dgut_fit")
    frozen = benchmark.frozen
    path = resources[RESOURCE].resolve()
    inputs = getattr(frozen, "background_fit_inputs", ())
    versions = getattr(frozen, "frozen", {})
    if path not in inputs or any(str(p) not in versions for p in inputs):
        raise ValueError("background fitting recipe and dependencies were not frozen")
    frozen.assert_frozen()
    recipe = read_recipe(path)
    if recipe.case != getattr(getattr(benchmark, "template", None), "case", None):
        raise ValueError("background fitting recipe belongs to another case")
    return path, recipe, inputs


def _sam_checkpoint(host):
    tool = host.registry.capabilities.get("sam3")
    if tool is None:
        raise ValueError("perception.segment requires registered SAM3")
    checkpoints = [p for p in tool.describe().resources if p.suffix == ".pt"]
    if len(checkpoints) != 1:
        raise ValueError("SAM3 requires exactly one registered .pt checkpoint")
    return tool, checkpoints[0]


def preparation_available(host, name):
    try:
        if name == "perception.segment":
            tool, _ = _sam_checkpoint(host)
        else:
            admitted_recipe(host.benchmark)
            tool = host.registry.capabilities.get("python")
        if name == "background.prepare":
            from importlib.util import find_spec

            if find_spec("cv2") is None:
                return False
        return tool is not None and bool(tool.probe()["available"])
    except (ValueError, OSError):
        return False


def _owned_npz(path, workspace):
    if (
        not path.is_absolute()
        or not path.resolve().is_relative_to(workspace.resolve())
        or path.suffix != ".npz"
        or not path.is_file()
    ):
        raise ValueError("source/masks must be owned NPZ files")


def _reference_rows(recipe):
    return json.loads((recipe.reference_dataset / "manifest.json").read_text())


def prepare_tool(host, name, args, workspace, output):
    if output.exists() or output.resolve() == workspace.resolve():
        raise ValueError("preparation requires a fresh owned output directory")
    report = output / "report.json"
    if name == "perception.segment":
        import numpy as np

        _owned_npz(args.source, workspace)
        tool, checkpoint = _sam_checkpoint(host)
        with np.load(args.source, allow_pickle=False) as packet:
            images, names = packet["images"], packet["names"]
            if (
                images.dtype != np.uint8
                or images.ndim != 4
                or images.shape[-1] != 3
                or not len(images)
                or names.shape != (len(images),)
                or len(set(map(str, names))) != len(names)
            ):
                raise ValueError("segmentation needs unique names and uint8 NHW3 source images")
        masks = output / "masks.npz"
        argv = (
            "-m",
            "arise.reconstruction.vision",
            "segment",
            "--source",
            str(args.source),
            "--output",
            str(masks),
            "--checkpoint",
            str(checkpoint),
            *(("--box-prompts",) if args.box_prompts else ()),
            *(("--crop-boxes",) if args.crop_boxes else ()),
            "--confidence",
            str(args.confidence),
            "--prompts",
            *args.prompts,
        )
        inputs, outputs = (args.source,), (masks,)
        gpu, timeout, ram = True, 600, 8
    else:
        _, recipe, frozen_inputs = admitted_recipe(host.benchmark)
        tool = host.registry.capabilities.get("python")
        manifest = _reference_rows(recipe)
        request = {"reference": str(recipe.reference_dataset), "iterations": recipe.iterations}
        inputs = frozen_inputs
        outputs = (report,)
        if name == "background.prepare":
            for path in args.masks:
                _owned_npz(path, workspace)
            inputs += args.masks
            request.update(args.model_dump(mode="json"))
            outputs += (output / "dataset/manifest.json",)
            outputs += tuple(output / "dataset" / row["mask"] for row in manifest["observations"])
        else:
            sizes = {(r["width"], r["height"]) for r in manifest["observations"]}
            outputs += tuple(output / f"observations-{w}x{h}.npz" for w, h in sorted(sizes))
        output.mkdir(parents=True, exist_ok=False)
        request_path = output / "request.json"
        request_path.write_text(json.dumps(request))
        inputs += (request_path,)
        argv = (
            "-m",
            "arise.rsi.background",
            name,
            "--request",
            str(request_path),
            "--output",
            str(output),
        )
        gpu, timeout, ram = False, 180, 4
    if tool is None or not tool.probe()["available"]:
        raise ValueError("preparation requires the registered executable and resources")
    output.mkdir(parents=True, exist_ok=True)
    description = tool.describe()
    result = tool.run(
        host.runner,
        JobSpec(
            capability=description.name,
            version=description.version,
            argv=(str(description.executable), *argv),
            inputs=tuple(dict.fromkeys((*inputs, *host.registry.inputs))),
            outputs=outputs,
            gpu=gpu,
            timeout_s=timeout,
            memory_gib=ram,
            gpu_memory_gib=16,
        ),
    )
    if name == "perception.segment":
        summary = {}
        if result["state"] == "completed":
            with np.load(masks, allow_pickle=False) as packet:
                for j, prompt in enumerate(packet["prompts"]):
                    empty = [
                        str(n)
                        for i, n in enumerate(packet["names"])
                        if not packet[f"m_{i}_{j}"].any()
                    ]
                    summary[str(prompt)] = {
                        "detected_rows": len(packet["names"]) - len(empty),
                        "empty_ids": empty,
                    }
        report.write_text(
            json.dumps(
                {
                    "scope": "segmentation estimates; no acceptance",
                    "source": str(args.source),
                    "run": result["id"],
                    "state": result["state"],
                    "masks": str(masks),
                    "fitting_coverage": summary,
                }
            )
        )
    else:
        host.benchmark.frozen.assert_frozen()
    returned = {
        key: result[key] for key in ("id", "state", "error", "outputs", "log") if key in result
    }
    returned["report"] = str(report)
    if name == "perception.segment":
        returned["masks"] = str(masks)
        returned["fitting_coverage"] = summary
    elif result["state"] == "completed":
        returned.update(json.loads(report.read_text()))
    return returned


def prepare_observations(request, output):
    import numpy as np
    from PIL import Image

    reference = Path(request["reference"])
    manifest = json.loads((reference / "manifest.json").read_text())
    groups = {}
    for row in manifest["observations"]:
        groups.setdefault((row["width"], row["height"]), []).append(row)
    packets = []
    for (width, height), rows in sorted(groups.items()):
        images = []
        for row in rows:
            with Image.open(reference / row["rgb"]) as image:
                images.append(np.asarray(image))
        path = output / f"observations-{width}x{height}.npz"
        np.savez_compressed(
            path,
            images=np.stack(images),
            names=np.array([r["id"] for r in rows]),
            K=np.array([r["K"] for r in rows]),
            E=np.array([r["cv_world_to_camera"] for r in rows]),
        )
        packets.append({"path": str(path), "width": width, "height": height, "count": len(rows)})
    return {"scope": "canonical fitting observations only", "packets": packets}


def prepare_masks(request, output):
    import numpy as np
    from PIL import Image

    from arise.domain.protocol import ImageFitPlan
    from arise.rendering.gaussian.context import static_support
    from arise.rendering.gaussian.reference import refit_support

    reference = Path(request["reference"])
    manifest = json.loads((reference / "manifest.json").read_text())
    plan = ImageFitPlan.model_validate(manifest["plan"])
    rows = {r["id"]: r for r in manifest["observations"]}
    support = {}
    for path in request["masks"]:
        with np.load(path, allow_pickle=False) as masks:
            names, prompts = masks["names"], masks["prompts"]
            if names.ndim != 1 or prompts.ndim != 1 or not len(names):
                raise ValueError("masks need nonempty one-dimensional fitting IDs/prompts")
            for i, value in enumerate(names):
                name = str(value)
                if name not in rows or name in support:
                    raise ValueError(
                        "masks must cover fitting IDs exactly once; no held/duplicate IDs"
                    )
                row = rows[name]
                selected = {"names": np.array([name]), "prompts": prompts}
                for j in range(len(prompts)):
                    key = f"m_{i}_{j}"
                    if key not in masks:
                        raise ValueError("missing required SAM mask array: " + key)
                    array = masks[key]
                    if (
                        array.dtype != bool
                        or array.ndim != 4
                        or array.shape[1:] != (1, row["height"], row["width"])
                    ):
                        raise ValueError("SAM masks must match exact reference pixel dimensions")
                    selected[f"m_0_{j}"] = array
                with Image.open(reference / row["rgb"]) as image:
                    samples = {"names": np.array([name]), "images": np.asarray(image)[None]}
                value, _ = static_support(
                    samples,
                    selected,
                    plan=plan,
                    exclude_prompts=request["exclude_prompts"],
                    required_groups=request["required_groups"],
                    dilation_px=request["dilation_px"],
                )
                support[name] = value[0]
    if set(support) != set(plan.fitting):
        raise ValueError("masks must cover every fitting ID exactly once")
    dataset = output / "dataset"
    prepared = refit_support(
        reference,
        dataset,
        allowed_root=output,
        support=support,
        provenance="explicit SAM exclusion masks; estimated fitting support, not geometry",
        n_iterations=request["iterations"],
    )
    prepared["recommended_overrides"]["val_frequency"] = request["iterations"] + 1
    (dataset / "manifest.json").write_text(json.dumps(prepared))
    return {
        "scope": "estimated static fitting masks; no geometry truth or generated RGB",
        "dataset": str(dataset),
        "fitting_ids": list(plan.fitting),
        "inventory": sorted(
            p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file()
        ),
    }


def available(host) -> bool:
    tool = host.registry.capabilities.get("3dgut")
    if tool is None:
        return False
    try:
        admitted_recipe(host.benchmark)
        return bool(tool.probe()["available"])
    except (ValueError, OSError):
        return False


def fit(host, dataset: Path, workspace: Path, output: Path) -> dict:
    path, recipe, frozen_inputs = admitted_recipe(host.benchmark)
    tool = host.registry.capabilities.get("3dgut")
    if tool is None or not tool.probe()["available"]:
        raise ValueError("background.fit requires the configured 3dgut capability")
    if (
        not dataset.is_absolute()
        or not dataset.resolve().is_relative_to(workspace.resolve())
        or not dataset.is_dir()
    ):
        raise ValueError("background.fit requires an owned prepared dataset directory")
    # All output ancestors must stay owned, including before they exist.
    if (
        not output.is_absolute()
        or not output.resolve().is_relative_to(workspace.resolve())
        or output.resolve() == workspace.resolve()
        or output.exists()
    ):
        raise ValueError("background.fit requires a fresh owned output directory")
    output.mkdir(parents=True, exist_ok=False)
    effective = output / "dataset"
    data_inputs = prepare_dataset(recipe, dataset, effective, workspace)
    field = output / "field"
    description = tool.describe()
    outputs = tuple(
        field / name
        for name in (
            "background.ply",
            "background.npz",
            "background.usdz",
            "resolved.yaml",
            "report.json",
        )
    )
    if recipe.retain_optimizer:
        outputs += (field / "optimizer.pt",)
    result = tool.run(
        host.runner,
        JobSpec(
            capability=description.name,
            version=description.version,
            argv=(
                str(description.executable),
                "-m",
                "arise.rendering.gaussian.official",
                "--source",
                str(recipe.source),
                "--toolkit",
                str(recipe.toolkit),
                "--environment-adapter",
                str(recipe.environment_adapter),
                "--dataset",
                str(effective),
                "--output",
                str(field),
                "--iterations",
                str(recipe.iterations),
                *(
                    ("--renderer", recipe.renderer, "--initial-step", str(recipe.initial_step))
                    if recipe.renderer != "3dgut" or recipe.initial_step
                    else ()
                ),
                *(
                    (
                        "--resume-checkpoint",
                        str(recipe.resume_checkpoint),
                        "--resume-report",
                        str(recipe.resume_checkpoint.parent / "report.json"),
                    )
                    if recipe.resume_checkpoint is not None
                    else ()
                ),
                *(("--retain-optimizer",) if recipe.retain_optimizer else ()),
            ),
            inputs=tuple(dict.fromkeys((*frozen_inputs, *data_inputs, *host.registry.inputs))),
            outputs=outputs,
            parameters={
                "recipe": str(path),
                "case": recipe.case,
                "upstream_commit": recipe.upstream_commit,
                "dataset": str(dataset),
            },
            gpu=True,
            timeout_s=recipe.timeout_s,
            memory_gib=recipe.memory_gib,
            gpu_memory_gib=recipe.gpu_memory_gib,
        ),
    )
    host.benchmark.frozen.assert_frozen()
    return {
        **{
            key: result[key]
            for key in ("id", "state", "error", "outputs", "elapsed_s", "log")
            if key in result
        },
        "field": str(field / "background.usdz"),
        "cloud": str(field / "background.npz"),
        "ply": str(field / "background.ply"),
        "report": str(field / "report.json"),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("background.observations", "background.prepare"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    request = json.loads(options.request.read_text())
    worker = (
        prepare_observations if options.operation == "background.observations" else prepare_masks
    )
    summary = worker(request, options.output)
    (options.output / "report.json").write_text(json.dumps(summary))
