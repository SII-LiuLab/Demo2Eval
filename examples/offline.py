"""Create a metric preview and a small synthetic input for the first-run guide."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import yaml

from demo2eval.domain.contracts import (
    AssetSpec,
    Claim,
    InstanceSpec,
    PhysicsSpec,
    Pose,
    SceneSpec,
    TaskSpec,
    write_contract,
)
from demo2eval.rendering.export import glb


def example_scene() -> SceneSpec:
    claim = Claim(kind="estimated", source="synthetic offline example; no measured data")
    asset = AssetSpec(
        name="block",
        shape="box",
        dimensions_m=(0.02, 0.02, 0.02),
        color_rgb=(0.5, 0.3, 0.15),
        dynamic=True,
        physics=PhysicsSpec(
            mass_kg=0.005,
            friction_static=0.6,
            friction_dynamic=0.5,
            restitution=0,
            provenance=claim,
        ),
        provenance=claim,
    )
    return SceneSpec(
        version="offline-example-1",
        case="synthetic",
        world_frame="world",
        robots=(),
        sensors=(),
        assets=(asset,),
        instances=(
            InstanceSpec(name="lower", asset="block", pose=Pose(position_m=(0, 0, 0.01))),
            InstanceSpec(name="upper", asset="block", pose=Pose(position_m=(0, 0, 0.03))),
        ),
        task=TaskSpec(name="example", kind="stack", objects=("lower", "upper"), timeout_s=5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = example_scene()
    write_contract(output / "scene.yaml", scene)
    glb(scene, None, output / "preview.glb")
    source = output / "raw"
    source.mkdir(exist_ok=True)
    frames = 24
    start_ns = 1_700_000_000_000_000_000
    offsets_ns = np.rint(np.arange(frames) * 1e9 / 12).astype(np.int64)
    np.save(source / "positions.npy", np.linspace(0, 10, frames, dtype=float)[:, None])
    np.save(source / "opening.npy", np.ones(frames, dtype=float))
    np.save(source / "robot_ns.npy", start_ns + offsets_ns)
    np.save(source / "camera_ms.npy", start_ns // 1_000_000 + offsets_ns // 1_000_000)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=12",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            str(source / "camera.mp4"),
        ],
        check=True,
    )
    mapping = {
        "episode": "synthetic",
        "instruction": "Example stack",
        "provenance": "Programmatically generated clock, action and video fixture",
        "state": {
            "arm": {
                "positions": "raw/positions.npy",
                "gripper": "raw/opening.npy",
                "timestamps_ns": "raw/robot_ns.npy",
                "joint_unit": "deg",
            }
        },
        "cameras": {"top": {"rgb": "raw/camera.mp4", "timestamps_ms": "raw/camera_ms.npy"}},
    }
    (output / "mapping.yaml").write_text(yaml.safe_dump(mapping, sort_keys=False))
    print(f"Metric preview and synthetic recording inputs: {output}")


if __name__ == "__main__":
    main()
