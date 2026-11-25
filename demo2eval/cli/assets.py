"""Small foreground asset CLI, shared by direct users and fixed host workers."""

from __future__ import annotations

import json
from pathlib import Path


def add_parser(sub):
    asset = sub.add_parser("asset", help="local material-preserving foreground assets")
    operations = asset.add_subparsers(dest="asset_operation", required=True)
    background = operations.add_parser(
        "background-import", help="bind a locally delivered metric Gaussian artifact"
    )
    for name in ("scene", "artifact", "output"):
        background.add_argument(f"--{name}", type=Path, required=True)
    background.add_argument("--probe-dir", type=Path, help="prewarm and render one fixed camera")
    step = operations.add_parser("step", help="convert STEP geometry to metre-scale surfaces")
    step.add_argument("--source", type=Path, required=True)
    step.add_argument("--output", type=Path, required=True)
    step.add_argument("--edge-m", type=float, default=0.001)
    step.add_argument("--tools", type=Path, default=Path("configs/tools.yaml"))
    search = operations.add_parser("search")
    for flag in ("index", "root"):
        search.add_argument(f"--{flag}", type=Path, required=True)
    search.add_argument("--manifest", type=Path)
    search.add_argument("--category", required=True)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--library")
    search.add_argument("--output", type=Path)
    resolve = operations.add_parser("resolve", help="extract only the requested local asset")
    for flag in ("index", "root"):
        resolve.add_argument(f"--{flag}", type=Path, required=True)
    resolve.add_argument("--manifest", type=Path)
    resolve.add_argument("--candidate", required=True)
    resolve.add_argument("--output", type=Path)
    resolve.add_argument("--cache", type=Path)
    for operation in ("inspect", "prepare"):
        command = operations.add_parser(operation)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--up-axis", choices=("y", "z"))
        if operation == "prepare":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--dimensions-m", nargs=3, type=float, required=True)

    edit = operations.add_parser("edit-material")
    for flag in ("source", "output"):
        edit.add_argument(f"--{flag}", type=Path, required=True)
    edit.add_argument("--material", required=True)
    color = edit.add_mutually_exclusive_group()
    color.add_argument("--color-srgb", type=int, nargs=3)
    color.add_argument("--texture", type=Path)
    edit.add_argument("--roughness-factor", type=float)
    edit.add_argument("--metallic-factor", type=float)
    compare = operations.add_parser("compare")
    compare.add_argument("--source", type=Path, required=True)
    compare.add_argument("--reference", type=Path, required=True)
    patch = operations.add_parser("surface-patch", help="rectify an observed face interior")
    patch.add_argument("--source", type=Path, required=True)
    patch.add_argument("--output", type=Path, required=True)
    patch.add_argument("--corners", type=float, nargs=8, required=True)
    patch.add_argument("--resolution", type=int, default=256)


def dispatch(args):
    if args.asset_operation == "background-import":
        from demo2eval.domain.contracts import SceneSpec, read_contract, write_contract
        from demo2eval.refinement.tools import bind_background

        scene = bind_background(read_contract(args.scene, SceneSpec), args.artifact)
        write_contract(args.output, scene)
        result = {"scene": str(args.output), "artifact": str(args.artifact)}
        if args.probe_dir:
            from demo2eval.rendering.gaussian.raster_sensor import read_recipe, render_inputs
            from demo2eval.runtime.jobs import JobSpec, Runner
            from demo2eval.runtime.layout import atomic_json

            background = scene.render.neural_background
            recipe = read_recipe(background.render_recipe)
            directory = args.probe_dir.resolve()
            directory.mkdir(parents=True, exist_ok=True)
            proof = Runner(args.workbench).run(
                JobSpec(
                    capability="gsplat-warmup",
                    version="bounded-raster-2",
                    argv=(
                        str(recipe.executable),
                        "-u",
                        "-m",
                        "demo2eval.rendering.gaussian.raster_sensor",
                        "--recipe",
                        str(background.render_recipe),
                        "--probe-scene",
                        str(args.output.resolve()),
                        "--probe-output",
                        str(directory),
                    ),
                    inputs=(
                        args.output.resolve(),
                        args.artifact.resolve(),
                        *render_inputs(background.render_recipe, background),
                    ),
                    outputs=(directory / "frame.png", directory / "probe.json"),
                    gpu=True,
                    timeout_s=540,
                    memory_gib=8,
                )
            )
            atomic_json(directory / "job.json", proof)
            if proof["state"] != "completed":
                raise RuntimeError(
                    f"Gaussian probe failed: {proof.get('error') or proof.get('log')}"
                )
            result["probe"] = str(directory / "probe.json")
        return result
    if args.asset_operation == "step":
        from demo2eval.runtime.capabilities import Registry
        from demo2eval.runtime.jobs import JobSpec, Runner

        registry = Registry.load(args.tools)
        capability = registry.capabilities["step-cad"]
        descriptor = capability.describe()
        output = args.output.resolve()
        job = JobSpec(
            capability=descriptor.name,
            version=descriptor.version,
            argv=(
                str(descriptor.executable),
                "-m",
                "demo2eval.adapters.geometry.cad",
                "--source",
                str(args.source.resolve()),
                "--output",
                str(output),
                "--edge-m",
                str(args.edge_m),
            ),
            inputs=(args.source.resolve(), *registry.inputs),
            outputs=tuple(
                output / name for name in ("report.json", "mesh.npz", "mesh.stl", "source.step")
            ),
            gpu=False,
            timeout_s=180,
            cacheable=False,
        )
        result = capability.run(Runner(getattr(args, "workbench", Path("workbench"))), job)
        if result["state"] != "completed":
            raise RuntimeError(f"STEP import failed; see {result['log']}")
        return {"run": result["id"], "report": str(output / "report.json")}

    from demo2eval.adapters.assets import AffordCraftLibrary
    from demo2eval.adapters.geometry.visual import load_visual, prepare

    if args.asset_operation == "surface-patch":
        from demo2eval.reconstruction.texturing import surface_patch

        corners = list(zip(args.corners[::2], args.corners[1::2], strict=True))
        return surface_patch(args.source, args.output, corners, args.resolution)
    if args.asset_operation == "compare":
        from demo2eval.adapters.geometry.materials import compare

        return compare(args.source, args.reference)
    if args.asset_operation == "edit-material":
        from demo2eval.adapters.geometry.materials import MaterialEdit, edit_material

        return edit_material(
            args.source,
            args.output,
            MaterialEdit(
                material_name=args.material,
                base_color_srgb=args.color_srgb,
                base_color_texture=args.texture,
                roughness_factor=args.roughness_factor,
                metallic_factor=args.metallic_factor,
            ),
        )
    if args.asset_operation in {"search", "resolve"}:
        output = args.output
        cache = (
            getattr(args, "cache", None)
            or (output.parent if output else getattr(args, "workbench", Path("workbench")))
            / "asset-cache"
        )
        library = AffordCraftLibrary(args.index, args.root, args.manifest, cache=cache)
        result = (
            {"candidates": library.search(args.category, args.limit, args.library)}
            if args.asset_operation == "search"
            else library.resolve(args.candidate)
        )
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2))
        return result
    if args.asset_operation == "prepare":
        return prepare(args.source, args.output, args.dimensions_m, up_axis=args.up_axis)
    return load_visual(args.source, up_axis=args.up_axis).report()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    add_parser(sub)
    print(json.dumps(dispatch(parser.parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
