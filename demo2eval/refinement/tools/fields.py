from __future__ import annotations

from pathlib import Path

from demo2eval.domain.contracts import (
    NeuralBackgroundSpec,
    RenderSpec,
    SceneSpec,
    read_contract,
    write_contract,
)
from demo2eval.runtime.config import resolve_document
from demo2eval.runtime.provenance import digest


def bind_background(scene: SceneSpec, artifact: Path) -> SceneSpec:
    from demo2eval.rendering.gaussian.field import GaussianCloud
    from demo2eval.rendering.gaussian.raster_sensor import read_recipe, render_inputs

    field = read_contract(artifact, NeuralBackgroundSpec)
    if field.backend != "isolated-gsplat" or field.world_frame != scene.world_frame:
        raise ValueError(
            "background import requires a converted metric raster field in scene frame"
        )
    if digest(field.asset) != field.sha256:
        raise ValueError("background asset failed SHA256 verification")
    GaussianCloud.load(field.asset, expected_frame=scene.world_frame)
    recipe = read_recipe(field.render_recipe)
    if recipe.world_frame != scene.world_frame:
        raise ValueError("raster recipe world frame differs from scene")
    render_inputs(field.render_recipe, field)
    data = scene.model_dump(mode="python")
    data["render"] = (scene.render or RenderSpec(renderer="RayTracedLighting")).model_dump()
    data["render"]["neural_background"] = field
    return SceneSpec.model_validate(data)


def bind_raster(scene, profile, field, classes, directory):
    from demo2eval.rendering.gaussian.raster_sensor import RasterRecipe

    if not profile.raster_profile:
        raise ValueError("Gaussian preparation needs a local raster profile")
    template, _ = resolve_document(profile.raster_profile)
    recipe_path = directory / "raster.yaml"
    write_contract(
        recipe_path,
        RasterRecipe.model_validate(
            {
                **template,
                "field": field,
                "world_frame": scene.world_frame,
                "startup_timeout_s": 55,
            }
        ),
    )
    manifest = directory / "background.yaml"
    write_contract(
        manifest,
        NeuralBackgroundSpec(
            asset=field,
            sha256=digest(field),
            world_frame=scene.world_frame,
            backend="isolated-gsplat",
            render_recipe=recipe_path,
            background_classes=classes,
        ),
    )
    return bind_background(scene, manifest), manifest
