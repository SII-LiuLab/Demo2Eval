"""Visual shell generator. Blender exports a metric GLB with embedded roof texture."""

import os
import sys


def main():
    import bpy

    output, texture, *dims = sys.argv[sys.argv.index("--") + 1 :]
    width, depth, height = map(float, dims)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=1)
    case = bpy.context.object
    case.name = "visual_timer_shell"
    case.dimensions = width, depth, height
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel = case.modifiers.new("Molded corner radius", "BEVEL")
    bevel.width, bevel.segments = min(0.003, height / 6), 5
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    shell = bpy.data.materials.new("Shell")
    shell.diffuse_color = (0.70, 0.76, 0.84, 1.0)
    case.data.materials.append(shell)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.002, height / 2 + 0.00015))
    roof = bpy.context.object
    roof.name = "visual_lcd_and_roof"
    roof.scale = (0.88 * width, 0.78 * depth, 1.0)
    material = bpy.data.materials.new("LCD face")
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
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
