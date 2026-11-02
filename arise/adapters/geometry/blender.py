"""Blender-only preview simplification; native collision and simulation assets stay untouched."""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--ratio", type=float, default=0.2)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(args.input))
worst = 0.0
for obj in list(bpy.data.objects):
    if obj.type != "MESH" or not any(s in obj.name for s in ["left", "right"]):
        continue
    before = np.asarray([v.co[:] for v in obj.data.vertices])
    modifier = obj.modifiers.new("Preview LOD", "DECIMATE")
    modifier.ratio = args.ratio
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    after = np.asarray([v.co[:] for v in obj.data.vertices])
    error = max(
        np.abs(after.min(0) - before.min(0)).max(), np.abs(after.max(0) - before.max(0)).max()
    )
    worst = max(worst, float(error))
if worst > 0.001:
    raise RuntimeError(f"preview metric bounds changed by {worst} m")
args.output.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(args.output), export_format="GLB", export_yup=True)
raw = args.input.read_bytes()
length, _ = struct.unpack_from("<II", raw, 12)
original = json.loads(raw[20 : 20 + length])
raw = args.output.read_bytes()
length, _ = struct.unpack_from("<II", raw, 12)
document = json.loads(raw[20 : 20 + length])
document["asset"]["extras"] = original["asset"]["extras"]
document["asset"]["extras"]["arise"]["preview_lod"] = {"ratio": args.ratio, "bounds_error_m": worst}
metadata = json.dumps(document, separators=(",", ":")).encode()
metadata += b" " * ((-len(metadata)) % 4)
binary_chunk = raw[20 + length :]
with args.output.open("wb") as fp:
    fp.write(struct.pack("<III", 0x46546C67, 2, 20 + len(metadata) + len(binary_chunk)))
    fp.write(struct.pack("<II", len(metadata), 0x4E4F534A))
    fp.write(metadata)
    fp.write(binary_chunk)
print("ARISE preview bounds error m", worst)
sys.stdout.flush()
# Headless audio shutdown can block in the sandbox; all exports are already closed and verified.
os._exit(0)
