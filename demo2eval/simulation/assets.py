"""Author native visual meshes and separate metric collision parts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from demo2eval.domain.contracts import AssetSpec, MaterialSpec, SceneSpec
from demo2eval.reconstruction.geometry import (
    Mesh,
    geometry,
    mass_properties,
    material_surfaces,
    textured_mesh,
)


def _material(
    stage, path: Path, name: str, color, settings: MaterialSpec | None, *, namespace: str
):
    from pxr import Gf, Sdf, UsdShade

    material_path = "/Asset/Material" if name == "body" else f"/Asset/Materials/{name}"
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    scale = settings.albedo_scale if settings else 1
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(scale * np.asarray(color)))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        settings.roughness if settings else 0.45
    )
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
        settings.metallic if settings else 0
    )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # RTX can alias textures with equal basenames across referenced assets.
    # Keep each authored image's identity scoped to the asset, without content hashes.
    image_prefix = f"{namespace}_{name}"
    texture_file = None
    if settings and settings.texture:
        import shutil

        texture_file = path.parent / f"{image_prefix}_albedo.png"
        shutil.copyfile(settings.texture, texture_file)
        texture = UsdShade.Shader.Define(stage, f"{material_path}/Albedo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_file.name))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*([settings.albedo_scale] * 3), 1)
        )
        reader = UsdShade.Shader.Define(stage, f"{material_path}/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
    if settings:
        native = UsdShade.Shader.Define(stage, f"{material_path}/Native")
        glass = settings.transmission > 0
        module = "OmniSurface" if glass else "OmniPBR"
        native.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        import isaacsim

        mdl = Path(isaacsim.__file__).parent / "kit/mdl/core/Base" / (module + ".mdl")
        if not mdl.is_file():
            raise ValueError(
                "native material library is unavailable in the registered Isaac runtime"
            )
        native.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
        native.SetSourceAssetSubIdentifier(module, "mdl")
        native.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(native.ConnectableAPI(), "out")
        if glass:
            native.CreateInput("enable_specular_transmission", Sdf.ValueTypeNames.Bool).Set(True)
            if settings.texture and settings.albedo_scale != 1:
                raise ValueError("native glass texture scaling needs another material adapter")
            native.CreateInput("diffuse_reflection_weight", Sdf.ValueTypeNames.Float).Set(
                1 - settings.transmission
            )
            native.CreateInput("metalness", Sdf.ValueTypeNames.Float).Set(settings.metallic)
            native.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*(scale * np.asarray(color)))
            )
            native.CreateInput("specular_transmission_weight", Sdf.ValueTypeNames.Float).Set(
                settings.transmission
            )
            native.CreateInput("specular_reflection_roughness", Sdf.ValueTypeNames.Float).Set(
                settings.roughness
            )
            native.CreateInput("specular_reflection_ior", Sdf.ValueTypeNames.Float).Set(
                settings.ior
            )
            native.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(settings.thin_walled)
            if settings.transmission_texture:
                from PIL import Image

                # OmniSurface's image replaces its scalar, whereas glTF multiplies it.
                # Bake that scalar into a linear mask to keep both adapters consistent.
                weight = np.asarray(Image.open(settings.transmission_texture).convert("RGB"))[
                    :, :, 0
                ]
                weight = np.uint8(np.rint(weight.astype(float) * settings.transmission))
                weight_file = path.parent / f"{image_prefix}_transmission.png"
                Image.fromarray(weight).save(weight_file)
                image = native.CreateInput(
                    "specular_transmission_weight_image", Sdf.ValueTypeNames.Asset
                )
                image.Set(Sdf.AssetPath(str(weight_file.resolve())))
                image.GetAttr().SetColorSpace("raw")
                # The MDL default reads image alpha, which is one in a grayscale PNG.
                native.CreateInput(
                    "specular_transmission_weight_image_alpha_mode", Sdf.ValueTypeNames.Int
                ).Set(1)
                reflection_file = path.parent / f"{image_prefix}_reflection.png"
                Image.fromarray(255 - weight).save(reflection_file)
                reflection = native.CreateInput(
                    "diffuse_reflection_weight_image", Sdf.ValueTypeNames.Asset
                )
                reflection.Set(Sdf.AssetPath(str(reflection_file.resolve())))
                reflection.GetAttr().SetColorSpace("raw")
                native.CreateInput(
                    "diffuse_reflection_weight_image_alpha_mode", Sdf.ValueTypeNames.Int
                ).Set(1)
            if texture_file:
                native.CreateInput("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(str(texture_file.resolve()))
                )
        else:
            native.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                settings.roughness
            )
            native.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(settings.metallic)
            native.CreateInput("albedo_brightness", Sdf.ValueTypeNames.Float).Set(
                settings.albedo_scale
            )
            native.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(1, 1, 1) if texture_file else Gf.Vec3f(*color)
            )
            if texture_file:
                native.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(str(texture_file.resolve()))
                )
    return material


def apply_contact_properties(material_prim, physics):
    """Author opt-in PhysX material properties without changing legacy defaults."""
    from pxr import PhysxSchema

    native = PhysxSchema.PhysxMaterialAPI.Apply(material_prim)
    if physics.friction_combine_mode is not None:
        native.CreateFrictionCombineModeAttr(physics.friction_combine_mode)
    if physics.contact_stiffness_n_m is not None:
        native.CreateCompliantContactStiffnessAttr(physics.contact_stiffness_n_m)
        native.CreateCompliantContactDampingAttr(physics.contact_damping_n_s_m)
        native.CreateCompliantContactAccelerationSpringAttr(False)


def collision_parts(asset: AssetSpec, parts: list[Mesh]) -> list[Mesh]:
    """Keep convex solids exact before the backend reduces oversized native hulls."""
    if asset.collision != "convex_parts":
        return parts
    from demo2eval.reconstruction.geometry import bounded_convex_parts

    return [part for source in parts for part in bounded_convex_parts(source)]


def write_asset(asset: AssetSpec, path: Path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("demo2eval:collisionModel", "authored-child-meshes-1")
    coefficients = asset.contact_coefficients
    root.GetPrim().SetCustomDataByKey("demo2eval:contactCoefficients", Gf.Vec3d(*coefficients))
    contact = UsdShade.Material.Define(stage, "/Asset/ContactMaterial")
    physical_material = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physical_material.CreateStaticFrictionAttr(coefficients[0])
    physical_material.CreateDynamicFrictionAttr(coefficients[1])
    physical_material.CreateRestitutionAttr(coefficients[2])
    if asset.physics and asset.physics.friction_combine_mode is not None:
        root.GetPrim().SetCustomDataByKey(
            "demo2eval:frictionCombineMode", asset.physics.friction_combine_mode
        )
    if asset.physics and (
        asset.physics.contact_stiffness_n_m is not None
        or asset.physics.friction_combine_mode is not None
    ):
        apply_contact_properties(contact.GetPrim(), asset.physics)
    if asset.physics and asset.physics.contact_stiffness_n_m is not None:
        stiffness = asset.physics.contact_stiffness_n_m
        damping = asset.physics.contact_damping_n_s_m
        root.GetPrim().SetCustomDataByKey(
            "demo2eval:compliantContact", Gf.Vec2d(stiffness, damping)
        )
    visual, collisions = geometry(asset)
    collisions = collision_parts(asset, collisions)

    def mesh(name, part):
        result = UsdGeom.Mesh.Define(stage, f"/Asset/{name}")
        result.CreatePointsAttr(part.vertices.astype(np.float32).tolist())
        result.CreateFaceVertexCountsAttr([3] * len(part.faces))
        result.CreateFaceVertexIndicesAttr(part.faces.reshape(-1).tolist())
        result.CreateSubdivisionSchemeAttr("none")
        result.CreateDoubleSidedAttr(True)
        result.CreateExtentAttr([part.vertices.min(0).tolist(), part.vertices.max(0).tolist()])
        if name.startswith("visual"):
            result.GetPrim().SetCustomDataByKey("demo2eval:geometryRole", "visual")
            UsdPhysics.CollisionAPI.Apply(result.GetPrim()).CreateCollisionEnabledAttr(False)
        return result

    if asset.visual_asset:
        from pxr import Sdf

        from demo2eval.adapters.geometry.visual import load_visual, override_base, usd_material

        imported = load_visual(asset.visual_asset, overrides=asset.visual_materials)
        for i, (part_name, part) in enumerate(imported.pieces()):
            name = f"imported_{i}"
            appearance = mesh(f"visual_{name}", part)
            appearance.GetPrim().SetDisplayName(part_name)
            appearance.CreateNormalsAttr(part.vertex_normals.astype(np.float32).tolist())
            appearance.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            if part.visual.kind == "texture":
                if part.visual.uv is not None:
                    UsdGeom.PrimvarsAPI(appearance).CreatePrimvar(
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                    ).Set(part.visual.uv.astype(np.float32).tolist())
                material = part.visual.material
                appearance.CreateDoubleSidedAttr(bool(material.doubleSided))
            else:
                from trimesh.visual.material import PBRMaterial

                material = PBRMaterial(baseColorFactor=part.visual.main_color)
            settings = asset.visual_materials.get(material.name)
            if settings is None:
                binding = usd_material(
                    stage,
                    path,
                    name,
                    material,
                    namespace=asset.name,
                    samplers=imported.samplers.get(material.name, {}),
                )
            else:
                from PIL import Image

                color, image = override_base(material, settings)
                if image is not None:
                    # MDL image inputs replace constants: bake the common base-color factor.
                    pixels = np.asarray(image.convert("RGBA"), dtype=float) / 255
                    rgb = pixels[:, :, :3]
                    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                    linear *= color[:3]
                    pixels[:, :, :3] = np.where(
                        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
                    )
                    pixels[:, :, 3] *= color[3]
                    pixels = np.uint8(np.rint(np.clip(pixels, 0, 1) * 255))
                    local = path.parent / f"{asset.name}_{name}_source.png"
                    Image.fromarray(pixels).save(local)
                    settings = settings.model_copy(update={"texture": local, "albedo_scale": 1})
                    color = np.ones(4)
                else:
                    settings = settings.model_copy(update={"albedo_scale": 1})
                binding = _material(stage, path, name, color[:3], settings, namespace=asset.name)
            UsdShade.MaterialBindingAPI.Apply(appearance.GetPrim()).Bind(binding)
    else:
        for name, part, color, settings in material_surfaces(asset, visual):
            uv = None
            if settings and (settings.texture or settings.transmission_texture):
                part, uv = textured_mesh(part, settings)
            appearance = mesh("visual" if name == "body" else f"visual_{name}", part)
            if uv is not None:
                from pxr import Sdf

                UsdGeom.PrimvarsAPI(appearance).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                ).Set(uv.astype(np.float32).tolist())
            material = _material(stage, path, name, color, settings, namespace=asset.name)
            UsdShade.MaterialBindingAPI.Apply(appearance.GetPrim()).Bind(material)
    for i, part in enumerate(collisions if asset.shape != "curtain" else []):
        if asset.collision == "primitive":
            collider = UsdGeom.Cube.Define(stage, f"/Asset/collision_{i}")
            collider.CreateSizeAttr(1)
            collider.AddTranslateOp().Set(Gf.Vec3d(*part.vertices.mean(0)))
            collider.AddScaleOp().Set(Gf.Vec3f(*np.ptp(part.vertices, axis=0)))
        else:
            scale = (
                asset.collision_cooking.coordinate_scale
                if asset.collision_cooking
                else 1000
                if asset.collision == "convex_parts"
                else 1
            )
            # Convex cooking has absolute local tolerances. Condition its input while
            # preserving the exact metric solid through an inverse local transform.
            # Use millimetre local coordinates by default; explicit recipes stay exact.
            collider = mesh(f"collision_{i}", Mesh(part.vertices * scale, part.faces))
            if scale != 1:
                collider.AddScaleOp().Set(Gf.Vec3f(*([1 / scale] * 3)))
            UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(
                "none" if asset.collision == "triangle_mesh" else "convexHull"
            )
            if asset.collision == "convex_parts":
                from pxr import PhysxSchema

                # The native fallback limit is below several explicit source hulls.
                PhysxSchema.PhysxConvexHullCollisionAPI.Apply(
                    collider.GetPrim()
                ).CreateHullVertexLimitAttr(128)
        collider.CreatePurposeAttr("guide")
        collider.CreateVisibilityAttr("invisible")
        collider.GetPrim().SetCustomDataByKey("demo2eval:geometryRole", "collision")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
        if asset.physics and asset.physics.contact_offset_m is not None:
            from pxr import PhysxSchema

            root.GetPrim().SetCustomDataByKey(
                "demo2eval:contactOffsetM", asset.physics.contact_offset_m
            )
            native = PhysxSchema.PhysxCollisionAPI.Apply(collider.GetPrim())
            native.CreateContactOffsetAttr(asset.physics.contact_offset_m)
            native.CreateRestOffsetAttr(0)
        UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
            contact, UsdShade.Tokens.weakerThanDescendants, "physics"
        )
    if asset.dynamic:
        rigid = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        rigid.CreateRigidBodyEnabledAttr(True)
        if asset.kinematic:
            rigid.CreateKinematicEnabledAttr(True)
        mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass.CreateMassAttr(asset.physics.mass_kg)
        properties = mass_properties(asset)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*properties.inertia_kg_m2))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*properties.center_m))
        qx, qy, qz, qw = properties.principal_axes_xyzw
        mass.CreatePrincipalAxesAttr(Gf.Quatf(float(qw), Gf.Vec3f(float(qx), float(qy), float(qz))))
        root.GetPrim().SetCustomDataByKey("demo2eval:massDistribution", properties.distribution)
        from pxr import PhysxSchema

        PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
        body.CreateSleepThresholdAttr(0)
        body.CreateEnableCCDAttr(asset.enable_ccd)
        if asset.physics.max_depenetration_velocity_m_s is not None:
            speed = asset.physics.max_depenetration_velocity_m_s
            root.GetPrim().SetCustomDataByKey("demo2eval:maxDepenetrationVelocityMps", speed)
            body.CreateMaxDepenetrationVelocityAttr(speed)
    stage.GetRootLayer().Save()


def write_all(scene: SceneSpec, runtime: Path):
    for asset in scene.assets:
        kind = "Rigid" if asset.dynamic else "Geometry"
        category = f"{scene.task.name}_{asset.name}"
        path = runtime / f"Assets/Object/RoboDojo/{kind}/{category}/00000/object.usd"
        write_asset(asset, path)
