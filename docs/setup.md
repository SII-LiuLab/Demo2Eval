# Environment setup

[简体中文](setup.zh-CN.md) · [Downloads and model weights](#downloads-and-model-weights) ·
[User guide](guide.md) · [Replay gallery](../README.md)

Keep the Python host, the simulator, and optional reconstruction models in
separate environments. Each tool needs a compatible version of its dependencies
and an explicit local executable in the case or tool profile.

| Goal | What to install or obtain |
| --- | --- |
| Intake, CPU preview, and reading a saved replay | Project `.venv` with Python 3.11, FFmpeg and ffprobe. No model weights. |
| Native replay and task audits | Project host plus the separate RoboDojo/Isaac Sim Python and a matching robot bundle |
| Render a prepared Gaussian background | A scene-specific field, a gsplat environment with CUDA for NPZ fields, or the matching Isaac/NuRec runtime for native USDZ |
| Generate a new Gaussian background locally | [FlashWorld and its weights](#flashworld-and-the-rasterizer) plus a registered gsplat renderer |
| Prepare masks, depth or camera priors | Choose an offline model only if you need to produce new inputs. Existing evidence can be reused through the same file contracts. |
| Import or generate with Atlas | SPZ decoder, local plan, and registered renderer for import. A new provider job requires API access and credits. |
| Evaluate a learned policy | Native runtime, a compatible policy service and its task checkpoint. Add the separate AsyncSim controller for asynchronous evaluation. |

## Install the project host

The commands below are for Ubuntu 22.04 or 24.04. Run them at the project root.
If `uv` is already available, start with `uv sync`.

```sh
sudo apt-get update
sudo apt-get install git ffmpeg pipx
pipx install uv==0.12.23
pipx ensurepath
```

Start a new shell after updating PATH, then install the locked Python environment.

```sh
uv sync --python 3.11 --locked --extra vision
uv run --no-sync demo2eval doctor
```

The `vision` extra supplies OpenCV for RGB scores and depth image I/O. The host
uses the NumPy, SciPy, Pydantic, Pillow, PyYAML, h5py, trimesh and pycollada
versions in the lockfile. `doctor` prints entries for `ffmpeg` and `ffprobe`.
Use the [CPU example](guide.md#run-the-cpu-example) once the host is ready.
[Other uv install options](https://docs.astral.sh/uv/getting-started/installation/)

## Native runtime

The validated native path uses Python 3.11 and Isaac Sim 5.1.0 on Ubuntu with RTX
graphics. NVIDIA lists the supported operating systems and driver minimums for
that release. Plan for at least 32 GB RAM and 16 GB VRAM, with space for
simulator caches and captures. Use `nvidia-smi` to read the GPU and driver details.
The reference run used an RTX 5090 and driver 580.178.04. Isaac Sim is available
through NVIDIA under its software terms. [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

1. Obtain the [RoboDojo fork](https://github.com/Melatonin-Amos/RoboDojo) at
   `f19887ead70a12349bd11121c498dbc61cb3965f` with its XPolicyLab submodule at
   `34d6135d609d46a10ccb81da24d5ddad0b4c1f7a`. The baseline uses the native fork
   contracts for reset, state reads, per-actor devices and policy clocks. Use its
   `scripts/install.sh` for the Python 3.11 RoboDojo environment, Isaac Sim,
   Isaac Lab and CUDA dependencies. The benchmark's code is MIT licensed.
   Obtain its robot/benchmark assets independently where their use is permitted.
   [RoboDojo upstream](https://github.com/RoboDojo-Benchmark/RoboDojo)
2. Install demo2eval into the separate runtime Python. Set `RUNTIME_PYTHON` to
   the absolute path of the RoboDojo environment's Python. Use the NumPy 1.26
   series for the native runtime.
3. In `configs/local.yaml` set `isaac_python`, `robodojo` and `robot_asset` to the
   real local paths. Bind the actual robot bundle. For YAM use the vendor's
   [i2rt models](https://github.com/i2rt-robotics/i2rt) from the hardware revision
   used by the recording, and compile/inspect through
   `demo2eval robot-source` and the native asset tool. Treat meshes and drivers
   under their upstream terms. DROID or other robots need a matching URDF/USD
   description and calibrated transmission. Exported USD references must resolve.
4. Run `demo2eval doctor --tools configs/tools.yaml` for dependency readiness and
   `refine --check` for data and exact case configuration. A completed actual
   replay with the native report verifies initialization and physics. The host
   prepares its own RoboDojo snapshot and reads the supplied installation.

Use the following commands to get the validated source revision. Run the fork's
installer from its directory, then return to the project.

```sh
mkdir -p workbench/tools
git clone https://github.com/Melatonin-Amos/RoboDojo.git workbench/tools/RoboDojo
git -C workbench/tools/RoboDojo checkout f19887ead70a12349bd11121c498dbc61cb3965f
git -C workbench/tools/RoboDojo submodule update --init --recursive
(cd workbench/tools/RoboDojo && bash scripts/install.sh)
```

Use the runtime interpreter installed at the previous step.

```sh
RUNTIME_PYTHON=/path/to/robodojo-environment/bin/python
"$RUNTIME_PYTHON" -m pip install -e .
cp -n configs/local.example.yaml configs/local.yaml
```

Fill in the three native aliases in `configs/local.yaml`. Paths in a checkout
can use `${project}` for its root. The robot file and any USD references need to
resolve on the runtime machine.

```yaml
paths:
  python: ${project}/.venv/bin/python
  isaac_python: /path/to/robodojo-environment/bin/python
  robodojo: ${project}/workbench/tools/RoboDojo
  robot_asset: /path/to/robot-bundle/robot.usd
```

Retain existing aliases for other capabilities. The probe
`uv run --no-sync demo2eval doctor --tools configs/tools.yaml` lists which
declared capabilities are available. Configure the optional aliases needed
for your case. Use the case preflight in the [user guide](guide.md#check-the-bindings-and-replay-the-seed)
to verify bindings for a particular recording.

To author a fresh YAM robot bundle, set `YAM_MODELS` to the original i2rt model
directory. Compile the URDF and validate the resulting USD with the native case.

```sh
uv run --no-sync demo2eval robot-source "$YAM_MODELS" workbench/example/robot/yam.urdf
"$RUNTIME_PYTHON" -m demo2eval.simulation.worker robot --source workbench/example/robot/yam.urdf --output workbench/example/robot/yam.usd
```

## FlashWorld and the rasterizer

Use the [FlashWorld upstream commit](https://github.com/imlixinyang/FlashWorld/tree/424db4487de308a39e5137afbe85e7568a96193f)
`424db4487de308a39e5137afbe85e7568a96193f` and its requirements. Install in a
dedicated Python environment, with a PyTorch/CUDA combination that supports the
host GPU. Use CUDA 12.8 or compatible for RTX 5090. The observed local loader
used PyTorch 2.10.0 and CUDA 12.8. For the standard author loader allow at least
64 GB of host RAM and 30 GB of GPU headroom for offloaded inference. Actual
memory depends on the loader and resolution. Use the model environment for
`flashworld_python` and use either the same environment or another compatible
one for `perception_python`. Install the main project's dependencies in the
tool environment and provide Ninja and a CUDA toolkit with `bin/nvcc`.

- Install [gsplat](https://github.com/nerfstudio-project/gsplat/tree/32f2a54d21c7ecb135320bb02b136b7407ae5712)
  at `32f2a54d21c7ecb135320bb02b136b7407ae5712`. It rasterizes the static
  Gaussian field. Set `gsplat_source` to the source checkout, `gsplat_toolkit`
  to the CUDA toolkit, and `gsplat_cache` to a writable local extension cache.
  gsplat uses Apache-2.0. A matched native image or `background audit` verifies
  the installed renderer. Allow extra time for the first kernel build.
The FlashWorld loader reads the Wan 2.2 TI2V-5B Diffusers transformer,
text encoder, tokenizer, VAE and scheduler before applying the FlashWorld
checkpoint. Download both for local generation. Rendering a prepared field
uses its registered renderer. The FlashWorld code and Wan snapshot use
Apache-2.0. The FlashWorld checkpoint uses CC BY-NC-SA 4.0.
[FlashWorld weights](https://huggingface.co/imlixinyang/FlashWorld) ·
[Wan snapshot](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) ·
[Pinned loader](https://github.com/imlixinyang/FlashWorld/blob/424db4487de308a39e5137afbe85e7568a96193f/app.py#L139-L170)

Install the Hugging Face CLI if needed and download the pinned resources.
Plan for tens of GB on disk.

```sh
uv tool install huggingface_hub
export HF_HOME="$PWD/workbench/tools/huggingface"
hf download imlixinyang/FlashWorld model.ckpt --revision 6a8e88c6f88678ac098e4c82675f0aee555d6e5d --local-dir workbench/tools/flashworld-weights
wan_revision=b8fff7315c768468a5333511427288870b2e9635
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --revision "$wan_revision"
wan_ref="$HF_HOME/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers/refs"
mkdir -p "$wan_ref"
printf '%s' "$wan_revision" > "$wan_ref/main"
sha256sum workbench/tools/flashworld-weights/model.ckpt
```

Set `flashworld_source`, `flashworld_checkpoint`, `flashworld_hf_home`,
`flashworld_cache` and the Python paths in your ignored local config. The example
profile records the expected checkpoint hash. `background flashworld` verifies
the checkout and checkpoint, generates with the local cache and writes a
generation receipt. Verify metric registration and held views as described in
the [background workflow](guide.md#try-a-background).

## Downloads and model weights

Keep checkpoints, model caches and generated inputs under ignored `workbench/`
or another local path. Copy the relevant aliases into `configs/local.yaml`.
Record the code revision, the checkpoint revision or SHA256, and the configuration
used to produce each model output. Run offline model prep in the upstream
environment. For Hugging Face downloads, install the CLI with
`uv tool install huggingface_hub`. For gated weights, request access on the model
page and run `hf auth login` locally. [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

### Reconstruction and evaluation weights

| Model and use | Files, version and access | Where it plugs in and what to check |
| --- | --- | --- |
| **FlashWorld**, local Gaussian generation | Download `model.ckpt` (CC BY-NC-SA 4.0) and its pinned Wan 2.2 TI2V-5B Diffusers base (Apache-2.0) together. | [FlashWorld setup](#flashworld-and-the-rasterizer) gives the versions, paths and verification steps for both. |
| **SAM 3**, offline foreground, table and object masks | Original Meta SAM 3 with `facebook/sam3` → `sam3.pt` (~3.45 GB). Request access, accept the SAM License and sign in to download. The upstream setup uses Python 3.12+, PyTorch 2.7+ and CUDA 12.6+. [Setup](https://github.com/facebookresearch/sam3#installation) · [Weights](https://huggingface.co/facebook/sam3/tree/main) · [License](https://huggingface.co/facebook/sam3/blob/main/LICENSE) | Run SAM in its own environment and export reviewed masks at the source resolution. Set `visual_evidence.masks` and `regions` for regional scores. For a room packet, derive a static keep mask from the reviewed masks and inspect boundaries and occlusions. [Export format](#use-offline-masks-and-geometry) |
| **Depth Anything 3 (DA3) Large**, offline pose-conditioned depth and joint camera/depth priors | The archived bottle input used `depth-anything/DA3-LARGE`, revision `c54c26b16ec0`. Fetch `model.safetensors` and `config.json` (~1.64 GB). The code uses Apache-2.0 and these weights use CC BY-NC 4.0. [Setup](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Pinned weights](https://huggingface.co/depth-anything/DA3-LARGE/tree/c54c26b16ec04d218e8d584ecf4bce082a9fcc20) | Export registered camera-Z depth and set `fit_views[].depth_npy` and `depth_basis`. Preserve input poses, confidence and scale provenance. Inspect `background depth`, then `background audit` on displaced source views. |
| **VGGT-Ω 1B/512**, offline multiview camera and depth candidate | Meta source at `39a0cb8af885` and `vggt_omega_1b_512.pt` (~4.58 GB) at `f4fe2040e400`. The weights are gated under the FAIR Noncommercial Research License. [Pinned source](https://github.com/facebookresearch/vggt-omega/tree/39a0cb8af88554f15ddcb5354cd52bde588fa014) · [Weights and access](https://huggingface.co/facebook/VGGT-Omega/tree/main) · [License](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) | Export poses, intrinsics, depths and confidence from the upstream runner. Align them to the scene's metric frame and pass only registered exports to the same camera/depth interface. Check held-view reprojection and depth before replay. |
| **LPIPS AlexNet v0.1**, optional perceptual scoring | Download both torchvision `alexnet-owt-7be5be79.pth` (ImageNet `IMAGENET1K_V1`) and the official LPIPS v0.1 linear `alex.pth`. Follow the respective publisher terms. [AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) · [LPIPS linear weights](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/weights/v0.1/alex.pth) · [LPIPS license](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) | Set `visual_evidence.executable` to an environment with compatible `torch`, `torchvision` and `lpips`. Set `lpips_weights: [ALEXNET_PATH, LPIPS_ALEX_PATH]` in that order. Check `visual.yaml` for the weight paths under `perceptual` and numeric per-view LPIPS. |

### Use offline masks and geometry

Use the commands below when you need to prepare new masks, depth or camera
priors with an upstream model. Run the download for the model you choose
after any required access is granted. Demo2Eval can also use existing masks,
depth and camera calibration files.

```sh
hf download facebook/sam3 sam3.pt --local-dir workbench/models/sam3
hf download depth-anything/DA3-LARGE model.safetensors config.json \
  --revision c54c26b16ec04d218e8d584ecf4bce082a9fcc20 \
  --local-dir workbench/models/da3-large
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt \
  --revision f4fe2040e400351980060e5391e12f00a6c037b2 \
  --local-dir workbench/models/vggt-omega-512
```

- **Masks.** The regional scoring NPZ uses string lists `names` and `prompts`.
  A name has the form `source/EPISODE/CAMERA/FRAME`, with the original
  zero-based frame index. Store the detections for image index `i` and prompt
  index `j` in a boolean `m_i_j` array of shape `[N, H, W]`. Map prompts to
  native labels with `visual_evidence.regions`. Verify that `visual.yaml` reports
  the expected per-view region and frame counts. A mask remains an estimate.
- **Depth and poses.** Use the original RGB grid. Save each registered depth
  as a float NPY in camera-Z metres with NaN outside trusted static support.
  Include at least two translated, calibrated fitting views and declare the
  metric scale source. Hold out separate source views for diagnostic checks.
  Bind camera intrinsics and world poses consistently to the same scene.
  [Background packet and verification](guide.md#try-a-background)
- **Background inpainting.** Prefer ImageGen when filling holes in a room
  plate. For offline preparation, you can run LaMa with the `big-lama.zip`
  weights and use the completed RGB as the room plate. Keep the original
  pixels outside the hole mask and record filled regions as estimates.
  [LaMa setup and weights](https://github.com/advimman/lama#prediction)

### Geometry, rendering and hosted services

| Tool and use | Installation and access | Binding and verification |
| --- | --- | --- |
| **Blender**, optional procedural shells and GLB material preparation | Blender **5.2.2 LTS** is the reference release. Install the Linux build or use a compatible 5.2 LTS patch. GNU GPL, software only. [Blender 5.2 downloads](https://www.blender.org/releases/5-2/) · [License](https://www.blender.org/about/license/) | Set `blender` in the tool profile to the binary, or bind `paths.blender` and reference that alias. Use `operation: blender-shell` with a declared box asset and local texture. Check `blender.log`, the exported GLB material and the output mesh in metres. |
| **Gmsh**, STEP conversion | Install `gmsh==4.14.1` and NumPy in the CAD Python environment. GPL-2.0-or-later with upstream exceptions. [Gmsh downloads and licensing](https://gmsh.info/) | `step-cad` in [the tool catalog](../configs/tools.native.yaml) expects `tool_root/cad/.venv/bin/python`. Check the capability with `doctor --tools`, then inspect the metric bounds produced by `asset step`. |
| **OpenUSD**, USD dependency discovery and mesh export | Use compatible `pxr` bindings. The tested mesh adapter used Isaac-compatible `usd-libs-1.0.1-69cbf6ad`. Follow the OpenUSD software terms. [OpenUSD](https://openusd.org/) | Bind `usd_libraries` and `python_library` for `usd-mesh`. Check the probe, inspect export units and use `bundle check` for packaged dependencies. A reviewed explicit dependency list also works for a bundle. [Export setup](guide.md#export-a-scene-bundle) |
| **NVIDIA Warp**, optional GPU geometry queries | Install matching `warp-lang` (archived geometry profiles used 1.11.0) into the selected CUDA-compatible environment. Apache-2.0, software only. [Installation](https://github.com/NVIDIA/warp/blob/main/docs/user_guide/installation.rst) | Use `backend: warp` in a contact experiment or `--rasterizer warp` for camera-fit diagnostics. Verify the resulting mesh-distance or held-view report. The default geometry query uses the CPU. |
| **gsplat**, registered Gaussian rendering | Use commit `32f2a54d21c7` (Apache-2.0) with compatible PyTorch, CUDA toolkit/NVCC and Ninja. [Pinned checkout](https://github.com/nerfstudio-project/gsplat/tree/32f2a54d21c7ecb135320bb02b136b7407ae5712) | Bind `perception_python`, `gsplat_source`, `gsplat_toolkit` and `gsplat_cache`. First use builds the CUDA extension. Confirm `background audit` renders the expected views. |
| **3DGRUT / 3DGUT and Isaac NuRec**, scene-specific Gaussian fitting and native USDZ playback | The optional offline fitter uses 3DGRUT at `e6f4552b408a` (Apache-2.0). A native replay takes a scene-specific fitted USDZ and the Isaac 5.1 NuRec runtime. [Pinned fitter](https://github.com/nv-tlabs/3dgrut/tree/e6f4552b408af020a96de09ab5757f9b57430aaa) · [Isaac NuRec](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/assets/usd_assets_nurec.html) | Retain the fitting manifest and metric registration. Bind the USDZ hash and world frame in `render.neural_background`. For the isolated official renderer use its registered PLY recipe. Check native rendering, camera layout and the replay audit. |
| **World Labs Atlas and Niantic SPZ**, import of prepared fields | Use SPZ v3.0.0 Python bindings at `5bf2945de1a0` (MIT) and your saved SPZ and plan. [SPZ v3.0.0](https://github.com/nianticlabs/spz/tree/v3.0.0) | Use `--spz-site` for the decoder. Confirm plan, imported field and displaced-view audit. [Local Atlas import](guide.md#import-an-existing-atlas-field) |
| **Codex CLI and ImageGen**, optional hosted review and texture generation | Install Codex CLI and sign in with an account that provides the chosen model and tools. The reference role profile used CLI 0.170.0 and `gpt-6.2-sol`. Hosted services supply the model weights. [Codex CLI](https://developers.openai.com/codex/cli/) | Set `agents.executable` and `agents.model`. For `imagegen-surface`, authorize the selected source crop. Inspect the structured review or tool receipt and texture checksum. The default case uses manual review. |

To install SPZ into a local import directory, obtain the pinned tag and use the
same Python version as the project. A native build needs a C++ toolchain and CMake.
| Policy clients and checkpoints | Use `evaluate` for an explicit policy endpoint or the local fixture, and `--async-config` for the supported AsyncSim/ManiMux transport. Install `--extra policy-client` where needed. The optional YAM pi0.5 entry requires a compatible OpenPI/JAX, XPolicyLab and authorized YAM checkpoint, normalizer and tokenizer. Set `pi05_python`, `pi05_checkpoint`, `pi05_norm_stats`, `pi05_tokenizer` and the capability's runtime paths. `doctor --tools` probes imports and files. A native evaluation separately measures success. [OpenPI](https://github.com/Physical-Intelligence/openpi) |

```sh
git clone --branch v3.0.0 --depth 1 https://github.com/nianticlabs/spz.git workbench/tools/spz
uv pip install --python .venv/bin/python --target workbench/tools/spz-site workbench/tools/spz
```

### Policy weights and transports

| Path | Download or access | Configuration and verification |
| --- | --- | --- |
| **Local policy fixture** | The `policy-client` extra and the WebSocket runtime listed in the [tool catalog](../configs/tools.native.yaml). The fixture is a deterministic action source. | Bind the `policy-server` environment and verify the native interface report. |
| **π0.5 on YAM** | Obtain the task-trained checkpoint directory, normalization statistics, tokenizer and `SHA256SUMS` for the same snapshot. The reference transport uses ManiMux/XPolicyLab `9146663` with compatible OpenPI/JAX. Public base and DROID checkpoints are listed by [OpenPI](https://github.com/Physical-Intelligence/openpi#model-checkpoints). Obtain the YAM checkpoint and usage terms from its provider. | Bind `pi05_python`, `pi05_yam_runtime`, `yam_pi05_inputs`, `pi05_checkpoint`, `pi05_norm_stats` and `pi05_tokenizer`. Confirm the `pi05-yam` dependency probe and the policy report's transport and timing audit. |
| **XR1 and OpenWAM study policies** | Obtain the revision, task-specific checkpoint and preprocessing bundle for the recorded evaluation from the respective provider. OpenWAM publishes its RoboDojo checkpoints separately. [OpenWAM model releases](https://github.com/OpenWAM-Official/OpenWAM) | Connect a compatible XPolicyLab endpoint and set the camera map, instruction and action rates. Use the local endpoint template and retain the actual checkpoint identity in the evaluation record. [Closed-loop guide](guide.md#run-a-closed-loop-policy) |
| **AsyncSim / ManiMux** | Obtain the matching controller checkout and its submodules separately. The controller has its own Python environment and uses the policy server's weights. [Controller setup](#optional-asyncsim-controller) | Set `source` and `controller_python` in the local AsyncSim profile. Check `interface_accepted` and the timing audit in the evaluation report. |

## Optional AsyncSim controller

Closed-loop asynchronous evaluation runs Isaac in the native Python, ManiMux
in a separate controller Python, and the model in an existing XPolicyLab
compatible service. Obtain the AsyncSim checkout and its pinned submodules
from the runtime maintainers. Access to each repository and permission to use
your policy checkpoint are separate requirements. The bridge expects
`async_runtime`, `async_server`, `async_benchmark` and the `manimux/manimux`
package tree. Use the controller environment and submodule revisions supplied
with that checkout. Record their full commits for each study. The manuscript's
exact runtime snapshot and model assets are separate from this release.

From an authorized AsyncSim checkout that contains the upstream controller
setup script, point the installer to your native interpreter and choose an
independent target environment.

```sh
ASYNC_SOURCE=/path/to/AsyncSim
export ROBODOJO_PYTHON=/path/to/robodojo-environment/bin/python
export RUNNER_VENV=/path/to/asyncsim-controller
git -C "$ASYNC_SOURCE" submodule update --init --recursive
(cd "$ASYNC_SOURCE" && bash scripts/setup_pi05_eval_env.sh)
```

Set `source` to that checkout and `controller_python` to
`$RUNNER_VENV/bin/python` in the local copy of the AsyncSim example. The
installer sets up the controller and protocol dependencies. Provision the
model service in its own environment with the checkpoint and preprocessing
required by your policy. Install the `policy-client` extra for the relevant
standalone policy clients. For an import failure, compare the controller
Python and the submodule status with the provided runtime revision. For a
connection error, check the explicit WebSocket port, service logs, and the
policy's observation names and action schema. The first full evaluation
reports the transport and timing audits.
[Run a closed-loop policy](guide.md#run-a-closed-loop-policy)

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing FFmpeg, OpenCV or Python packages | Run `doctor` and use the configured project environment. Install the `vision` extra for color metrics. |
| Missing named machine path or unresolved robot USD | Use an ignored `configs/local.yaml`. Keep the USD bundle's referenced assets together and check `refine --check`. |
| GPU remains queued | Check `nvidia-smi`, GPU budget, other jobs and host RAM. Allow at least 5 GiB of host reserve while jobs run. |
| Native watchdog or audit failure | Open `progress.json`, the native log and report. Diagnose hardware, collider and command bindings before proposing visual edits. Preserve the failed replay record. |
| FlashWorld worker exceeds RAM | Wait for competing jobs, use an offloaded environment or an audited lower-memory loader. Resume completed generation from its original output so the camera audit can reuse the raw result. |
| Atlas service pauses or denies a request | Check project key scopes, credit balance and project spend limit. For an uncertain response resume the original plan and operation. |
| Poor coverage or displaced-view depth | Inspect the camera axes, units, static masks, depth clock and measured scale. Use the matched native playback to see where the disagreement matters. |
