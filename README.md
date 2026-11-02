# ARISE

ARISE reconstructs physically interactive simulation scenes from robot demonstrations.
A scene agent chooses hypotheses and tools; the host executes bounded jobs and evaluates
candidates. A method agent can propose reusable improvements, which the host compares
independently before publication and use in later scenes.

This source distribution contains the runtime, portable configuration and agent operating
skills. It excludes internal reports, development scripts, tests, experiment history,
recordings, solved scenes, model weights and machine-specific paths.

## Install and run

Linux and Python 3.11+ are required. Install [uv](https://docs.astral.sh/uv/), then:

```sh
uv sync --locked --extra vision --extra policy-client
uv run --locked arise --help
uv run --locked arise doctor
cp configs/local.example.yaml configs/local.yaml
```

Edit `configs/local.yaml` to point to your Codex CLI and the optional runtimes you use.
The portable `configs/tools.yaml` registry needs no model weights. Optional integrations
are in `configs/tools.research.yaml`; their environments must be installed separately.
Run the following after binding those resources:

```sh
uv run --locked arise doctor --tools configs/tools.research.yaml --probe
arise rsi --config CASE_HARNESS --group GROUP --experiment NAME
arise develop --config METHOD_CONFIG --experiment NAME
arise study check --config STUDY_CONFIG
arise study run --config STUDY_CONFIG --experiment NAME
```

`CASE_HARNESS`, `METHOD_CONFIG` and `STUDY_CONFIG` are placeholders for your source-bound
configurations. No ready-made real-robot case or accepted method archive is bundled.
The agent uses an explicitly launched Codex CLI with a saved ChatGPT login. Defaults are
in `configs/agent.yaml` and `configs/rsi.yaml`: a scene has a 200-minute wall-clock limit,
including a 20-minute final-capture reserve; one CLI call has a 10-minute limit. These
are execution limits, not a reconstruction-time guarantee. GPU work defaults to zero
allowance; set an explicit budget before starting model inference or native simulation.

## Which downloads are required?

There is no mandatory pretrained model for the portable core. For a workflow using
GPT Image Gen clean plates, observed-view Gaussian fitting and existing CAD/mesh assets,
download weights only for the enabled steps:

| Enabled step | Required local weights |
| --- | --- |
| Portable CPU core, 3DGUT/gsplat fitting/rendering, CAD/mesh processing | None; install the corresponding software and supply source data/assets |
| GPT Image Gen clean-plate editing | None; use an available host image-editing service |
| Automatic SAM 3 masks | `sam3.pt`; omit this download when supplying reviewed masks yourself |
| LPIPS visual evaluation | `alexnet-owt-7be5be79.pth` and LPIPS `alex-v0.1.pth` |
| Local LaMa fallback through `perception.complete` | TorchScript `big-lama.pt` |
| FlashWorld, VGGT-Ω, DA3, DINOv2, Hunyuan or LoFTR | Only the weights for the selected optional route, listed below |

For automatic masking and LPIPS evaluation, start with SAM 3 and the two evaluation
weight files. LaMa and the optional reconstruction/generation models can wait until
the selected case needs them.

## Preferred clean-plate workflow

When observed images leave a background hole, prefer **GPT Image Gen** for preparing
a clean-plate candidate. Keep **LaMa as an optional local fallback**. This is the
project's workflow preference, not a measured quality ranking between the two models.
See the [OpenAI image-editing documentation](https://developers.openai.com/api/docs/guides/image-generation).

1. Select authorized fitting images and identify the region to remove or complete.
   Keep source geometry, camera calibration and observed-pixel support separate.
2. Have the host prepare the candidate with its available GPT Image Gen tool. Save the
   result, prompt, source identities and generated-region mask in the owned workspace.
3. Restore original pixels outside the admitted edit region and review the boundary.
   GPT Image masks guide editing; they do not guarantee exact pixel preservation.
4. Admit the reviewed image as a generated fitting prior or material candidate for the
   selected background/asset route. Keep original evaluation images unchanged; generated
   content does not establish hidden geometry, metric scale or material properties.

**Current integration:** the built-in `perception.complete` operation calls local LaMa.
GPT Image Gen is not yet registered as a harness tool. The preferred GPT step therefore
runs as explicit host preprocessing; the standalone scene agent does not automatically
call it through `perception.complete`. This distribution adds no image API client or
implicit image uploads. Use only fitting images authorized for the chosen service.

## Background tools and weights

For observed static context, ARISE fits a Gaussian field with the pinned official
[3DGUT implementation](https://github.com/nv-tlabs/3dgrut), then renders it through the
admitted native/official renderer or [gsplat](https://github.com/nerfstudio-project/gsplat).
These tools do **not** require a generic pretrained reconstruction checkpoint: fitted
fields and optimizer checkpoints belong to each scene. The runtime renderer must be
installed separately and verified in the target simulator.

When a selected case needs a generated background prior or estimated geometry, acquire
only the corresponding optional weights:

| Tool | Weight source and required files | Local path under `workbench/resources/models/` |
| --- | --- | --- |
| FlashWorld background generation | [FlashWorld](https://huggingface.co/imlixinyang/FlashWorld) `model.ckpt`; [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) `text_encoder/`, `tokenizer/`, `vae/` with their configs and index files | `flashworld/model.ckpt`; `flashworld-wan-components/{text_encoder,tokenizer,vae}/` |
| VGGT-Ω camera/depth prior | [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega), `vggt_omega_1b_512.pt`; accept the upstream access conditions first | `vggt-omega-512/vggt_omega_1b_512.pt`; keep acquisition metadata in `acquisition.json` |
| DA3 metric monocular depth | [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE), `model.safetensors` and `config.json` | `da3_metric/` |
| DA3 multiview alternatives | [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1) or [DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE), each with `model.safetensors` and `config.json` | `da3_giant_1_1/` or `da3-large/` |

The local FlashWorld worker loads its trained checkpoint directly; the listed Wan
components supply its text encoder, tokenizer and VAE. The upstream FlashWorld app also
initializes a Wan transformer, so follow that app's own setup if running it outside ARISE.
Generated pixels and predicted depth remain priors and require independent checks.

## Foreground tools and weights

Foreground assets use explicit meshes, materials and collision geometry. CAD conversion,
Blender, trimesh and Warp-based geometry/contact operations need software and source assets,
but no neural weights. Asset selection, scale, support surfaces and collision cavities
still require source evidence and native verification.

| Tool | Weight source and required files | Local path under `workbench/resources/models/` |
| --- | --- | --- |
| SAM 3 segmentation | [facebook/sam3](https://huggingface.co/facebook/sam3), `sam3.pt`; accept the model's access conditions first | `sam3/sam3.pt` |
| LaMa local clean-plate fallback | [LaMa](https://github.com/advimman/lama) Big-LaMa weights, exported as a compatible **TorchScript** `big-lama.pt` | `lama/big-lama.pt` |
| DINOv2 asset retrieval | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large), `model.safetensors`, `config.json`, `preprocessor_config.json` | `dinov2-large/` |
| Hunyuan3D-Omni optional shape prior | [tencent/Hunyuan3D-Omni](https://huggingface.co/tencent/Hunyuan3D-Omni), full snapshot with `model/`, `vae/`, `cond_encoder/`, `image_processor/`, `scheduler/` | `hunyuan3d_omni/`; registry checks `model/pytorch_model.bin` |

LaMa's original training checkpoint cannot be made TorchScript-compatible by renaming it.
Hunyuan is an optional registered shape backend, not a mandatory foreground stage or an
automatic texture/material pipeline. Install its upstream environment before admission.

Optional diagnostics also use LoFTR's outdoor checkpoint (`workbench/tools/matching/loftr-outdoor.ckpt`),
from [LoFTR](https://github.com/zju3dv/LoFTR), and two perceptual-metric weights:
[AlexNet](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) at
`torch_evaluation/hub/checkpoints/alexnet-owt-7be5be79.pth`, and
[LPIPS Alex v0.1](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/weights/v0.1/alex.pth)
at `torch_evaluation/lpips/alex-v0.1.pth`. These metric paths are relative to the same models root.

The tables describe the current mainline tool routes, with portable path aliases retained
in this distribution. Tools are selected by the case, rather than run in a fixed sequence.
Check `configs/tools.research.yaml` for the exact interpreter, resource list and version.
Keep perception/generation environments separate from Isaac Sim/RoboDojo. Dependency
probes do not establish successful inference, scene quality or physical agreement.

## Download layout

The example local config sets `data_project` to `workbench/resources`, `model_root` to
its `models/` directory and `tool_root` to `workbench/tools`. For example, after obtaining
any required upstream access and installing the Hugging Face CLI:

```sh
hf download facebook/sam3 sam3.pt --local-dir workbench/resources/models/sam3
hf download depth-anything/DA3METRIC-LARGE model.safetensors config.json \
  --local-dir workbench/resources/models/da3_metric
hf download imlixinyang/FlashWorld model.ckpt \
  --local-dir workbench/resources/models/flashworld
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --include 'text_encoder/*' 'tokenizer/*' 'vae/*' \
  --local-dir workbench/resources/models/flashworld-wan-components
```

These commands are optional downloads, not part of installation. Preserve upstream
config/tokenizer files, record the downloaded revision and hashes, and keep acquired
resources outside Git. Runtime jobs disable implicit Hugging Face/Transformers downloads.

## Data and licensing

The main source-code license is pending owner approval.
External code, weights, recordings and assets retain their own terms. FlashWorld weights
are listed as CC BY-NC-SA 4.0; DA3-LARGE / DA3-GIANT-1.1 as CC BY-NC 4.0; VGGT-Ω uses
Meta's noncommercial research terms; SAM 3 and Hunyuan use their own access/license terms.
Refer to the linked model cards before acquisition or use. No third-party weights,
private policy checkpoint, demonstration or solved scene is redistributed here.

The root allowlist in `.gitignore` keeps internal reports, tests, development scripts,
local config, environments and run artifacts out of this publication. Runtime skill
files and `AGENTS.md` are retained because the host loads them during agent execution.
