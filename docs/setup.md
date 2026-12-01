# Environment setup

[简体中文](setup.zh-CN.md) · [User guide](guide.md) · [Downloads and model weights](#downloads-and-model-weights)

Run the commands from the Demo2Eval checkout root. Pick the workflow first so each Python environment has only the dependencies it uses.

| I want to… | I need… |
| --- | --- |
| Run intake, preview, or the CPU example | Demo2Eval, Python 3.11, `uv`, FFmpeg and ffprobe. |
| Replay a recording or inspect physics | The project host, RoboDojo with Isaac Sim and Isaac Lab, and the matching robot description and scene assets. |
| Compare synchronous and asynchronous policy rollouts | The native environment, AsyncSim and ManiMux, and a running compatible policy endpoint. |
| Render or generate a Gaussian background | A registered field and its renderer, or the [optional tools and weights](#downloads-and-model-weights) needed to produce the field. |

## Install the project host

Install Git, FFmpeg and [uv](https://docs.astral.sh/uv/getting-started/installation/). On Ubuntu, the `ffmpeg` package supplies both `ffmpeg` and `ffprobe`. If you already have a checkout, start at `uv sync`.

```sh
git clone https://github.com/SII-LiuLab/Demo2Eval.git
cd Demo2Eval
uv sync --python 3.11 --locked --extra vision
uv run --no-sync demo2eval doctor
```

`vision` adds OpenCV for RGB scores and depth-image I/O. Add `--extra dev` for tests. [The CPU example](guide.md#run-the-cpu-example) creates its own inputs and works without GPU, accounts, weights, or submodules. `pyproject.toml` declares host packages and `uv.lock` resolves them.

## Source repositories and versions

| Component | Role in Demo2Eval | Source of the version |
| --- | --- | --- |
| [RoboDojo fork](https://github.com/Melatonin-Amos/RoboDojo) | Native task environment, robot state and PhysX. Demo2Eval uses its reset, observation timing and device interfaces. | The root `RoboDojo` Git link. This maintenance fork carries interfaces used by Demo2Eval. [Benchmark upstream](https://github.com/RoboDojo-Benchmark/RoboDojo) |
| [AsyncSim](https://github.com/SII-LiuLab/AsyncSim) | Simulation clock, sensor streams and command transport. | The root `AsyncSim` Git link to a revision on `yiyang`. Demo2Eval uses its own top-level RoboDojo and ManiMux pins. |
| [ManiMux fork](https://github.com/Melatonin-Amos/manimux) | Inference scheduling, action chunks and the Direct executor. | The root `ManiMux` Git link to a revision on `asyncsim-yiyang`. Demo2Eval adds the paired clock support when it prepares the controller. [ManiMux upstream](https://github.com/SII-LiuLab/manimux) |
| [Isaac Lab fork](https://github.com/yuechen0614/IsaacLab) and [CuRobo fork](https://github.com/yuechen0614/curobo) | Native RoboDojo environment and robot/planner support. | `RoboDojo/third_party` Git links and the native installer. |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | RoboDojo imports its transport code at native startup. Running a model server adds the corresponding model environment and weights. | The native path uses `RoboDojo/XPolicyLab`. ManiMux records a separate model-serving checkout. See [policy services](#policy-servers-and-checkpoints). |

Git records exact source revisions for each Demo2Eval checkout. Run `git submodule status --recursive` for the revisions in use. Initialize the documented paths with `--checkout`. `--remote` follows moving branches and changes the experiment. Access to a private source repository must be granted by its maintainer before Git can fetch it. Package versions and third-party licenses come from each project's own files.

## Native runtime

The validated stack uses Ubuntu, Python 3.11, Isaac Sim 5.1.0 and NumPy 1.26. The RoboDojo installer pins the PyTorch 2.7 CUDA 12.8 family and installs the checked-out Isaac Lab and CuRobo. Use an RTX GPU and check NVIDIA's driver, memory and OS requirements before setup. [Isaac Sim 5.1 requirements and terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

Install CMake and a C++ toolchain (`cmake` and `build-essential` on Ubuntu). The following uses an existing Conda installation. Run `conda create` once and reuse the environment on later runs. Install the recorded native submodules before invoking the `isaacsim` stage. The full RoboDojo installer has a submodule-update stage that follows remote heads.

```sh
git submodule update --init --checkout RoboDojo
git -C RoboDojo submodule update --init --checkout third_party/IsaacLab third_party/curobo XPolicyLab
conda create --name RoboDojo python=3.11 pip
conda run -n RoboDojo python -m pip install -r RoboDojo/scripts/requirements.txt
(cd RoboDojo && bash scripts/install.sh --from isaacsim)
RUNTIME_PYTHON="$(conda run -n RoboDojo python -c 'import sys; print(sys.executable)')"
"$RUNTIME_PYTHON" -m pip install -e '.[policy-client]'
cp -n configs/local.example.yaml configs/local.yaml
```

This checks out XPolicyLab's transport sources for use by the native runtime. Model-specific submodules and checkpoints are needed only for the policy service you choose. In `configs/local.yaml`, set `isaac_python` to the resolved interpreter and `robot_asset` to the actual robot USD. The template points `robodojo` at the checkout via `${project}`. `configs/local.yaml` is ignored by Git. RoboDojo benchmark assets, robot meshes and recordings have their own terms and paths. Follow the [native case preflight](guide.md#check-the-bindings-and-replay-the-seed) before starting a replay.

For YAM, obtain the matching [i2rt robot model](https://github.com/i2rt-robotics/i2rt). Set `YAM_MODELS` to its model directory, compile the URDF and verify the USD and sidecars. Simulated YAM control comes from Demo2Eval's [station profile](../configs/robots/yam_station_source_load.yaml).

```sh
mkdir -p workbench/example/robot
uv run --no-sync demo2eval robot-source "$YAM_MODELS" workbench/example/robot/yam.urdf
"$RUNTIME_PYTHON" -m demo2eval.simulation.worker robot \
  --source workbench/example/robot/yam.urdf --output workbench/example/robot/yam.usd
```

## Optional AsyncSim controller

Both paired conditions use AsyncSim and the same ManiMux controller. The AsyncSim checkout requires repository access. Fetch the two top-level pins, then prepare a local ManiMux copy with Demo2Eval's [clock compatibility patch](../patches/manimux-paired-clocks.patch). The patch adds synchronous waiting and timing receipts to the existing runtime. The preparation script writes its output under the ignored `workbench/` directory. See the [closed-loop walkthrough](guide.md#run-a-closed-loop-policy) for the paired configs and timing checks.

```sh
git submodule update --init --checkout AsyncSim ManiMux
uv run --no-sync python scripts/prepare_manimux.py
uv sync --project workbench/dependencies/manimux --python 3.11 --locked --extra xpolicylab
cp -n configs/local.example.yaml configs/local.yaml
```

Enable `asyncsim_source`, `manimux_source` and `controller_python` in `configs/local.yaml`. Point `manimux_source` and `controller_python` at the prepared copy and its Python. After updating the source pin or patch, prepare a fresh directory. You can set the same aliases to an existing compatible controller for archived experiments. Model servers manage their own source and weights. The controller's `xpolicylab` extra supplies the WebSocket codec.

```sh
uv run --no-sync demo2eval doctor --async-config configs/yam-policy-sync.example.yaml
```

`doctor` checks imports in the selected controller Python. For a complete check, run one trial per mode and read the timing reports. The native Python owns Isaac and serves AsyncSim, the controller Python runs ManiMux, and the endpoint loads weights in its own environment. The `policy-client` extra supports the `websockets` 12.x version used by RoboDojo's native installer. ManiMux uses the transport version in its own lockfile. Keep the controller environment isolated from Isaac.

The prepared controller includes CPU tests for transport, scheduling and the synchronous wait. They use a local WebSocket and synthetic inputs.

```sh
uv run --project workbench/dependencies/manimux --no-sync python -m pytest -q \
  workbench/dependencies/manimux/tests/unit/test_asyncsim_runtime.py
```

## Policy servers and checkpoints

| Route | Get and verify |
| --- | --- |
| Compatible joint endpoint | Run a service that speaks the XPolicyLab WebSocket protocol and returns chunks of absolute joint angles and normalized gripper openings. Configure its URL, action rate, camera aliases and instruction in the [endpoint template](../configs/policy-endpoint.example.yaml). |
| YAM π0.5 or XR1 benchmark | Obtain the specific task checkpoint, model-server revision, camera preprocessing and normalization from the experiment provider. For π0.5, use the matching tokenizer and OpenPI/JAX environment. The [public OpenPI checkpoints](https://github.com/Physical-Intelligence/openpi#model-checkpoints) include separate base and DROID models. [ManiMux model recipes](https://github.com/SII-LiuLab/manimux#feature-matrix) |
| RoboDojo / OpenWAM | Follow the matching model-server recipe. Model code, checkpoint and trial inputs have independent versions. [OpenWAM releases](https://github.com/OpenWAM-Official/OpenWAM) |

RoboDojo's `XPolicyLab` Git link follows its [upstream project](https://github.com/XPolicyLab/XPolicyLab). The ManiMux integration records the [batch-serving fork](https://github.com/2306nian/XPolicyLab) for its recipes. [StarVLA](https://github.com/GuHaomingcs/starVLA) and [PRM-as-a-Judge](https://github.com/YuyangLiu2003/PRM-as-a-Judge) are other ManiMux submodules for their own workflows. Initialize the model submodule your service uses. If using the optional `pi05-yam` tool, bind the runtime, checkpoint, normalizer and tokenizer listed in the [native tool catalog](../configs/tools.native.yaml).

To repeat the reported YAM trials, obtain the scene and its Gaussian, foreground and robot assets, task predicate, reset and layout inputs, checkpoint and measured delays. The CPU example and native smoke fixture exercise the software independently of those study inputs.

## FlashWorld and the rasterizer

Generation uses [FlashWorld](https://github.com/imlixinyang/FlashWorld), its checkpoint and the Wan 2.2 TI2V-5B Diffusers snapshot. Source and weight revisions are in [the reference manifest](../demo2eval/runtime/reference-sources.toml). Set up FlashWorld in its own Python environment with the upstream requirements and a GPU-compatible PyTorch/CUDA stack. The recorded run used PyTorch 2.10 and CUDA 12.8. Allow about 64 GB RAM and 30 GB GPU headroom for the reference offloaded loader. The source and Wan model use Apache-2.0. The FlashWorld checkpoint uses CC BY-NC-SA 4.0.

Install [gsplat](https://github.com/nerfstudio-project/gsplat) at the version in [the renderer recipe](../configs/rendering/gsplat.yaml), with compatible PyTorch, CUDA Toolkit including NVCC, and Ninja. Use `perception_python`, `gsplat_source`, `gsplat_toolkit` and a writable `gsplat_cache`. A prepared field needs its registered renderer and scene bindings.

Install the Hugging Face CLI if needed. Keep the snapshots in the local workbench. The `ref` helper reads the release data used by the application.

```sh
uv tool install huggingface_hub
ref() {
  uv run --no-sync python -c 'import sys; from demo2eval.runtime.config import REFERENCE_SOURCES as refs; print(refs[sys.argv[1]][sys.argv[2]])' "$@"
}
export HF_HOME="$PWD/workbench/tools/huggingface"
hf download "$(ref flashworld repository)" model.ckpt \
  --revision "$(ref flashworld revision)" --local-dir workbench/tools/flashworld-weights
wan_revision="$(ref wan revision)"
wan_repo="$(ref wan repository)"
hf download "$wan_repo" --revision "$wan_revision"
wan_ref="$HF_HOME/hub/models--${wan_repo//\//--}/refs"
mkdir -p "$wan_ref"
printf '%s\n' "$wan_revision" > "$wan_ref/main"
```

For the shell block use Bash. Check out the manifest's `flashworld.source_revision`. Bind the source, Python interpreter, checkpoint and cache using the [FlashWorld profile](../configs/reconstruction/flashworld.example.yaml). Compare generated fields on held-out views with the [background workflow](guide.md#try-a-background).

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
| **Depth Anything 3 (DA3) Large**, offline pose-conditioned depth and joint camera/depth priors | The archived bottle input used `depth-anything/DA3-LARGE` at the revision in the [reference manifest](../demo2eval/runtime/reference-sources.toml). Fetch `model.safetensors` and `config.json` (~1.64 GB). The code uses Apache-2.0 and these weights use CC BY-NC 4.0. [Setup](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Weight repository](https://huggingface.co/depth-anything/DA3-LARGE) | Export registered camera-Z depth and set `fit_views[].depth_npy` and `depth_basis`. Preserve input poses, confidence and scale provenance. Inspect `background depth`, then `background audit` on displaced source views. |
| **VGGT-Ω 1B/512**, offline multiview camera and depth candidate | Meta code and `vggt_omega_1b_512.pt` (~4.58 GB), at the revisions listed in the [reference manifest](../demo2eval/runtime/reference-sources.toml). The weights are gated under the FAIR Noncommercial Research License. [Pinned source](https://github.com/facebookresearch/vggt-omega) · [Weights and access](https://huggingface.co/facebook/VGGT-Omega/tree/main) · [License](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) | Export poses, intrinsics, depths and confidence from the upstream runner. Align them to the scene's metric frame and pass only registered exports to the same camera/depth interface. Check held-view reprojection and depth before replay. |
| **LPIPS AlexNet v0.1**, optional perceptual scoring | Download both torchvision `alexnet-owt-7be5be79.pth` (ImageNet `IMAGENET1K_V1`) and the official LPIPS v0.1 linear `alex.pth`. Follow the respective publisher terms. [AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) · [LPIPS linear weights](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/weights/v0.1/alex.pth) · [LPIPS license](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) | Set `visual_evidence.executable` to an environment with compatible `torch`, `torchvision` and `lpips`. Set `lpips_weights: [ALEXNET_PATH, LPIPS_ALEX_PATH]` in that order. Check `visual.yaml` for the weight paths under `perceptual` and numeric per-view LPIPS. |

### Use offline masks and geometry

Use the commands below when you need to prepare new masks, depth or camera
priors with an upstream model. Run the download for the model you choose
after any required access is granted. Demo2Eval can also use existing masks,
depth and camera calibration files.

```sh
hf download facebook/sam3 sam3.pt --local-dir workbench/models/sam3
hf download "$(ref da3 repository)" model.safetensors config.json \
  --revision "$(ref da3 revision)" \
  --local-dir workbench/models/da3-large
hf download "$(ref vggt_omega repository)" vggt_omega_1b_512.pt \
  --revision "$(ref vggt_omega revision)" \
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
| **OpenUSD**, USD dependency discovery and mesh export | Use compatible `pxr` bindings. With Isaac, use its matching USD libraries. Follow the OpenUSD software terms. [OpenUSD](https://openusd.org/) | Bind `usd_libraries` and `python_library` for `usd-mesh`. Check the probe, inspect export units and use `bundle check` for packaged dependencies. A reviewed explicit dependency list also works for a bundle. [Export setup](guide.md#export-a-scene-bundle) |
| **NVIDIA Warp**, optional GPU geometry queries | Install matching `warp-lang` (archived geometry profiles used 1.11.0) into the selected CUDA-compatible environment. Apache-2.0, software only. [Installation](https://github.com/NVIDIA/warp/blob/main/docs/user_guide/installation.rst) | Use `backend: warp` in a contact experiment or `--rasterizer warp` for camera-fit diagnostics. Verify the resulting mesh-distance or held-view report. The default geometry query uses the CPU. |
| **gsplat**, registered Gaussian rendering | Use the [renderer recipe](../configs/rendering/gsplat.yaml) version (Apache-2.0) with compatible PyTorch, CUDA toolkit/NVCC and Ninja. [Source](https://github.com/nerfstudio-project/gsplat) | Bind `perception_python`, `gsplat_source`, `gsplat_toolkit` and `gsplat_cache`. First use builds the CUDA extension. Confirm `background audit` renders the expected views. |
| **3DGRUT / 3DGUT and Isaac NuRec**, scene-specific Gaussian fitting and native USDZ playback | The offline fitter uses [the reference manifest](../demo2eval/runtime/reference-sources.toml) version of 3DGRUT (Apache-2.0). A native replay takes a scene-specific fitted USDZ and the Isaac 5.1 NuRec runtime. [Fitter source](https://github.com/nv-tlabs/3dgrut) · [Isaac NuRec](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/assets/usd_assets_nurec.html) | Retain the fitting manifest and metric registration. Bind the USDZ hash and world frame in `render.neural_background`. For the isolated official renderer use its registered PLY recipe. Check native rendering, camera layout and the replay audit. |
| **World Labs Atlas and Niantic SPZ**, import of prepared fields | Use SPZ v3.0.0 Python bindings (MIT) and your saved SPZ and plan. [SPZ v3.0.0](https://github.com/nianticlabs/spz/tree/v3.0.0) | Use `--spz-site` for the decoder. Confirm plan, imported field and displaced-view audit. [Local Atlas import](guide.md#import-an-existing-atlas-field) |
| **Codex CLI and ImageGen**, optional hosted review and texture generation | Install Codex CLI and sign in with an account that provides the chosen model and tools. The reference role profile used CLI 0.170.0 and `gpt-6.2-sol`. Hosted services supply the model weights. [Codex CLI](https://developers.openai.com/codex/cli/) | Set `agents.executable` and `agents.model`. For `imagegen-surface`, authorize the selected source crop. Inspect the structured review or tool receipt and texture checksum. The default case uses manual review. |

To install SPZ into a local import directory, obtain the pinned tag and use the
same Python version as the project. A native build needs a C++ toolchain and CMake.

```sh
git clone --branch v3.0.0 --depth 1 https://github.com/nianticlabs/spz.git workbench/tools/spz
uv pip install --python .venv/bin/python --target workbench/tools/spz-site workbench/tools/spz
```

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
