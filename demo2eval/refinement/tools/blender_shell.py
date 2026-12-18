"""Export a metric GLB from a local recipe or texture."""

import json
import sys


def surface(bpy, name, rgb):
    material = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    return material


def filaments(bpy, spec):
    import bmesh
    from mathutils import Matrix

    nx, nz = spec["counts"]
    w, depth, h = spec["size_m"]
    x, y, z = spec["center_m"]
    if min(nx, nz, w, depth, h) <= 0 or nx * nz > 4096:
        raise ValueError("invalid filament patch")
    bpy.ops.wm.stl_import(filepath=spec["backing"])
    base = surface(bpy, "Backing", spec["color"])
    bpy.context.object.data.materials.append(base)
    bundle = spec.get("strands_per_tuft", 1)
    if bundle < 1 or nx % bundle:
        raise ValueError("columns must contain complete tufts")
    grid = bmesh.new()
    radius = min(w / nx, h / nz) * 0.40
    rotation = Matrix.Rotation(-1.57079632679, 4, "X")
    for i in range(nx):
        for j in range(nz):
            # Gather each tuft at its roots while retaining the measured tip span.
            offset = (i % bundle - (bundle - 1) / 2) * w / nx
            at = (x + w * ((i + 0.5) / nx - 0.5), y, z + h * ((j + 0.5) / nz - 0.5))
            cone = bmesh.ops.create_cone(
                grid,
                cap_ends=True,
                segments=6,
                radius1=radius,
                radius2=radius * 0.8,
                depth=depth,
                matrix=Matrix.Translation(at) @ rotation,
            )
            for v in cone["verts"]:
                if v.co.y < y:
                    v.co.x -= 0.18 * offset
    mesh = bpy.data.meshes.new("Filaments")
    grid.to_mesh(mesh)
    grid.free()
    fibers = surface(bpy, "Fibers", spec["fiber_rgb"])
    mesh.materials.append(fibers)
    bpy.context.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))


def open_form(bpy, spec, dims):
    w, d, h = dims
    if spec["form"] == "filaments":
        return filaments(bpy, spec)
    if spec["form"] == "finish":
        # Keep the measured mesh in its object frame. Only the display mesh is bevelled.
        bpy.ops.wm.stl_import(filepath=spec["backing"])
        part = bpy.context.object
        finish = surface(bpy, "Surface", spec["color"])
        shader = finish.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = spec["roughness"]
        part.data.materials.append(finish)
        bevel = part.modifiers.new("Edge finish", "BEVEL")
        bevel.width, bevel.segments = spec["bevel_m"], 3
        bevel.limit_method = "ANGLE"
        bpy.ops.object.modifier_apply(modifier=bevel.name)
        return
    wall = spec["wall_m"]
    if not 0 < wall < min(dims) / 3:
        raise ValueError("invalid wall or bottom thickness")
    ops = bpy.ops

    def block(size, at):
        ops.mesh.primitive_cube_add(size=1, location=at)
        part = bpy.context.object
        part.dimensions = size
        ops.object.transform_apply(location=False, rotation=False, scale=True)
        return part

    if spec["form"] == "rack":
        radius = spec["bore_m"] / 2
        slots = spec["slots_xy_m"]
        if not 1 <= len(slots) <= 128 or not 0 < radius < min(w, d) / 2:
            raise ValueError("invalid slot dimensions")
        block((w, d, wall), (0, 0, (wall - h) / 2))
        for side in (-1, 1):
            block((wall, d, h - 2 * wall), (side * (w - wall) / 2, 0, 0))
        part = block((w, d, wall), (0, 0, (h - wall) / 2))
        for x, y in slots:
            if abs(x) + radius > w / 2 or abs(y) + radius > d / 2:
                raise ValueError("slot outside rack")
            ops.mesh.primitive_cylinder_add(
                vertices=48, radius=radius, depth=3 * wall, location=(x, y, (h - wall) / 2)
            )
            cutter = bpy.context.object
            cut = part.modifiers.new("Bore", "BOOLEAN")
            cut.object = cutter
            cut.operation = "DIFFERENCE"
            bpy.context.view_layer.objects.active = part
            ops.object.modifier_apply(modifier=cut.name)
            bpy.data.objects.remove(cutter, do_unlink=True)
    elif spec["form"] == "vessel":
        if abs(w - d) > 1e-6:
            raise ValueError("vessel requires a circular rim")
        floor = spec["base_radius_m"]
        if not wall < floor <= w / 2:
            raise ValueError("inconsistent base radius")
        ops.mesh.primitive_cone_add(vertices=96, radius1=floor, radius2=w / 2, depth=h)
        part = bpy.context.object
        ops.mesh.primitive_cone_add(
            vertices=96, radius1=floor - wall, radius2=w / 2 - wall, depth=h, location=(0, 0, wall)
        )
        cutter = bpy.context.object
        cut = part.modifiers.new("Open cavity", "BOOLEAN")
        cut.operation = "DIFFERENCE"
        cut.object = cutter
        bpy.context.view_layer.objects.active = part
        ops.object.modifier_apply(modifier=cut.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
        bevel = part.modifiers.new("Rounded lip", "BEVEL")
        bevel.width = wall * 0.35
        bevel.segments = 4
        ops.object.modifier_apply(modifier=bevel.name)
        bpy.context.view_layer.update()
        part.dimensions = dims
        ops.object.transform_apply(location=False, rotation=False, scale=True)
    else:
        raise ValueError("unknown form")
    material = surface(bpy, "Surface", spec["color"])
    for obj in bpy.context.scene.objects:
        obj.data.materials.append(material)


def main():
    import bpy

    output, texture, *dims = sys.argv[sys.argv.index("--") + 1 :]
    width, depth, height = map(float, dims[:3])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    if texture == "--form":
        open_form(bpy, json.loads(dims.pop()), (width, depth, height))
        bpy.ops.export_scene.gltf(
            filepath=output, export_format="GLB", export_yup=True, export_apply=True
        )
        return
    bpy.ops.mesh.primitive_cube_add(size=1)
    case = bpy.context.object
    case.name = "housing"
    case.dimensions = width, depth, height
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel = case.modifiers.new("Molded corner radius", "BEVEL")
    bevel.width, bevel.segments = min(0.003, height / 6), 5
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    shell = surface(bpy, "Shell", (0.70, 0.76, 0.84))
    case.data.materials.append(shell)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.002, height / 2 + 0.00015))
    roof = bpy.context.object
    roof.name = "top_panel"
    roof.scale = (0.88 * width, 0.78 * depth, 1.0)
    material = bpy.data.materials.new("Top surface")
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    nodes = material.node_tree.nodes
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(texture)
    tex.image.pack()
    bsdf = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    material.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.58
    roof.data.materials.append(material)
    bpy.ops.export_scene.gltf(filepath=output, export_format="GLB", export_yup=True)


if __name__ == "__main__":
    main()
