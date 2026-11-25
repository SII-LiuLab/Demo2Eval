# 环境配置

[English](setup.md) · [下载清单与模型权重](#下载清单与模型权重) ·
[使用指南](guide.zh-CN.md) · [项目展示](../README.zh-CN.md)

在项目根目录执行以下命令。主项目、仿真器和可选重建工具各用兼容的 Python 环境。

| 要做的事 | 需要准备什么 |
| --- | --- |
| 接入录制、跑 CPU 示例、查看已有回放 | Python 3.11 项目环境、FFmpeg 和 ffprobe。无需模型权重。 |
| 原生重放与物理审计 | 项目环境、独立的 RoboDojo/Isaac Sim 和匹配的机器人资产。 |
| 渲染已有高斯背景 | 对应场景的高斯文件。NPZ 用 gsplat，原生 USDZ 用匹配的 Isaac/NuRec。 |
| 本地生成新背景 | [FlashWorld 环境与权重](#flashworld-与光栅化)及已注册的 gsplat。 |
| 生成新掩膜、深度或相机先验 | 按需求选用离线模型。已有文件可直接接入。 |
| 导入 Atlas 或发起新任务 | 导入需要本地场文件、计划、SPZ 解码和渲染器。提交新任务需要 API 权限和额度。 |
| 评测学习策略 | 原生环境、兼容策略服务及任务权重。异步评测再安装独立的 AsyncSim 控制端。 |

## 基础 Python 环境

推荐 Ubuntu 22.04 或 24.04。若已有 FFmpeg、ffprobe 和 `uv`，从 `uv sync` 开始。
第一次装完 `uv` 后，重新打开终端，让 PATH 生效，再在项目根目录执行其余命令。

```sh
sudo apt-get update
sudo apt-get install git ffmpeg pipx
pipx install uv==0.12.23
pipx ensurepath
```

```sh
uv sync --python 3.11 --locked --extra vision
uv run --no-sync demo2eval doctor
```

`uv sync` 创建项目内的 `.venv`。`vision` 提供 RGB 评分和深度图像 I/O 所需的 OpenCV。
NumPy、SciPy、Pydantic、Pillow、PyYAML、h5py、trimesh、pycollada 和 OpenCV 均由锁文件固定。
确认 `doctor` 列出 `ffmpeg` 与 `ffprobe` 的路径后，可继续跑[首个 CPU 示例](guide.zh-CN.md#先在-cpu-上走一遍)。

## 原生环境

使用 Ubuntu、Python 3.11 和 RTX GPU。按 Isaac Sim 5.1 的要求准备至少 32 GB 内存、
16 GB 显存以及足够的缓存与录像空间。用 `nvidia-smi` 核对驱动。原生回放的参考环境为
RTX 5090 和驱动 580.178.04。Isaac Sim 采用 NVIDIA 软件条款。
[Isaac Sim 5.1 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

从项目根目录取得 RoboDojo 参考 fork，检出固定提交并安装 Isaac Sim 5.1.0、Isaac Lab
及 CUDA 依赖。对应 XPolicyLab 子模块提交为 `34d6135d609d46a10ccb81da24d5ddad0b4c1f7a`。
RoboDojo 源码为 MIT，机器人和基准资产按各自的上游条款获取。
[RoboDojo 上游](https://github.com/RoboDojo-Benchmark/RoboDojo)

```sh
mkdir -p workbench/tools
git clone https://github.com/Melatonin-Amos/RoboDojo.git workbench/tools/RoboDojo
git -C workbench/tools/RoboDojo checkout f19887ead70a12349bd11121c498dbc61cb3965f
git -C workbench/tools/RoboDojo submodule update --init --recursive
(cd workbench/tools/RoboDojo && bash scripts/install.sh)
```

将 `RUNTIME_PYTHON` 换成上一步安装的解释器绝对路径。原生环境使用 NumPy 1.26 系列。

```sh
RUNTIME_PYTHON=/path/to/robodojo-environment/bin/python
"$RUNTIME_PYTHON" -m pip install -e .
cp -n configs/local.example.yaml configs/local.yaml
```

把下面的键合并到 `configs/local.yaml`，`robot_asset` 指向和真实硬件匹配的 USD，并保留它
引用的网格与材质。

```yaml
paths:
  python: ${project}/.venv/bin/python
  isaac_python: /path/to/robodojo-environment/bin/python
  robodojo: ${project}/workbench/tools/RoboDojo
  robot_asset: /path/to/robot-bundle/robot.usd
```

若需要新建 YAM 机器人包，把 `YAM_MODELS` 设为对应硬件版本的 i2rt 模型目录，再从 URDF
生成 USD。DROID 和其他机器人需要匹配的 URDF、USD 与夹爪传动标定。
[i2rt 模型](https://github.com/i2rt-robotics/i2rt)

```sh
uv run --no-sync demo2eval robot-source "$YAM_MODELS" workbench/example/robot/yam.urdf
"$RUNTIME_PYTHON" -m demo2eval.simulation.worker robot --source workbench/example/robot/yam.urdf --output workbench/example/robot/yam.usd
```

用 `uv run --no-sync demo2eval doctor --tools configs/tools.yaml` 查看工具可用情况。
再按回放指南做预检，核对实际录制、资产与 case 的绑定。
[原生预检与首轮回放](guide.zh-CN.md#预检并重放第一轮)

## FlashWorld 与光栅化

在本地生成新背景时，给 FlashWorld 准备独立的 Python 环境。安装固定提交
`424db4487de308a39e5137afbe85e7568a96193f` 的源码及其依赖，同时安装 Demo2Eval 的依赖。
参考加载环境使用 PyTorch 2.10.0 与 CUDA 12.8。标准上游加载器建议准备 64 GB 内存与
30 GB 可用显存，实际开销取决于加载器和分辨率。
[FlashWorld 固定源码](https://github.com/imlixinyang/FlashWorld/tree/424db4487de308a39e5137afbe85e7568a96193f)

安装 gsplat 的固定提交 `32f2a54d21c7ecb135320bb02b136b7407ae5712`，准备带
`bin/nvcc` 的 CUDA Toolkit、Ninja 和可写的扩展缓存。已有 NPZ 高斯场可以直接用
gsplat 渲染。[gsplat 固定源码](https://github.com/nerfstudio-project/gsplat/tree/32f2a54d21c7ecb135320bb02b136b7407ae5712)

当前 FlashWorld 加载器会先读 Wan 2.2 TI2V-5B Diffusers 的 Transformer、文本编码器、
tokenizer、VAE 和调度配置，再加载 FlashWorld 检查点。本地生成需要这两份下载。
FlashWorld 源码和 Wan 快照使用 Apache-2.0，FlashWorld 权重使用 CC BY-NC-SA 4.0。
[FlashWorld 权重](https://huggingface.co/imlixinyang/FlashWorld) ·
[Wan 快照](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) ·
[固定版本的加载代码](https://github.com/imlixinyang/FlashWorld/blob/424db4487de308a39e5137afbe85e7568a96193f/app.py#L139-L170)

按需安装 Hugging Face CLI，并下载固定权重。预留数十 GB 磁盘空间。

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

在 `configs/local.yaml` 填 `flashworld_python`、`flashworld_source`、
`flashworld_checkpoint`、`flashworld_hf_home`、`flashworld_cache`、
`perception_python`、`gsplat_source`、`gsplat_toolkit` 和 `gsplat_cache`。
两种工具可共用兼容的解释器。核对示例配置中的 checkpoint SHA256，再检查
`background flashworld` 的生成回执、独立视角与原生重放。
[生成和验证步骤](guide.zh-CN.md#换一版背景)

## 下载清单与模型权重

基础接入和常规几何重放无需模型权重。权重、下载缓存和生成物建议放在受忽略的
`workbench/`，路径填进 `configs/local.yaml`。每次生成准备文件时记录代码提交、
权重版本或 SHA256，以及预处理和推理配置。用 `uv tool install huggingface_hub`
安装 `hf`。受限权重先在模型页申请访问，再在本机执行 `hf auth login`。
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

### 重建与评分权重

| 模型与用途 | 下载文件、版本与许可 | 配置与核验 |
| --- | --- | --- |
| **FlashWorld**，本地生成高斯背景 | 启用生成时下载 FlashWorld `model.ckpt`（CC BY-NC-SA 4.0）和配套的 Wan 2.2 TI2V-5B Diffusers 快照（Apache-2.0）。 | [安装步骤](#flashworld-与光栅化)列出固定版本、配置路径与核验方法。 |
| **SAM 3**，离线分割机器人、桌面和物体 | Meta 原版 `facebook/sam3` 的 `sam3.pt`（约 3.45 GB）。按 SAM License 申请并登录下载。上游环境要求 Python 3.12+、PyTorch 2.7+、CUDA 12.6+。[安装](https://github.com/facebookresearch/sam3#installation) · [权重](https://huggingface.co/facebook/sam3/tree/main) · [许可](https://huggingface.co/facebook/sam3/blob/main/LICENSE) | 单独运行 SAM，按原始机位、源帧号和分辨率导出审阅过的掩膜。区域评分填 `visual_evidence.masks` 和 `regions`。准备房间背景时从掩膜获得静态区域，再复核边沿与遮挡。[掩膜格式](#离线掩膜深度和相机怎么接入) |
| **Depth Anything 3（DA3）Large**，离线深度与相机先验 | 存档瓶子用 `depth-anything/DA3-LARGE` 的 `c54c26b16ec0` 版本，下载 `model.safetensors` 与 `config.json`（约 1.64 GB）。源码 Apache-2.0，此版权重 CC BY-NC 4.0。[安装](https://github.com/ByteDance-Seed/Depth-Anything-3) · [固定权重](https://huggingface.co/depth-anything/DA3-LARGE/tree/c54c26b16ec04d218e8d584ecf4bce082a9fcc20) | 记录输入相机位姿、深度置信度和尺度来源，导出米制 camera-Z 深度后填 `fit_views[].depth_npy` 与 `depth_basis`。用 `background depth` 融合，再以 `background audit` 核对独立机位。 |
| **VGGT-Ω 1B/512**，离线多视角相机与深度候选 | Meta 代码 `39a0cb8af885`，`vggt_omega_1b_512.pt`（约 4.58 GB）权重版本 `f4fe2040e400`。FAIR 非商业研究许可，需申请访问。[固定源码](https://github.com/facebookresearch/vggt-omega/tree/39a0cb8af88554f15ddcb5354cd52bde588fa014) · [权重与访问申请](https://huggingface.co/facebook/VGGT-Omega/tree/main) · [许可](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) | 由上游程序输出内外参、深度和置信度。先用独立尺度证据对齐到场景米制坐标，再接入同一相机与深度接口。复核留出视角的重投影与深度后再重放。 |
| **LPIPS AlexNet v0.1**，可选感知评分 | 两份都需要。下载 torchvision 的 `alexnet-owt-7be5be79.pth`（ImageNet `IMAGENET1K_V1`）和 LPIPS v0.1 的线性层 `alex.pth`，分别遵守发布方条款。[AlexNet 权重](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) · [LPIPS 线性层](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/weights/v0.1/alex.pth) · [LPIPS 许可](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) | `visual_evidence.executable` 指向含兼容 `torch`、`torchvision`、`lpips` 的 Python。`lpips_weights` 按 AlexNet、LPIPS 线性层顺序填绝对路径。查看 `visual.yaml` 里的 `perceptual` 和每路 LPIPS 数值。 |

### 离线掩膜、深度和相机怎么接入

SAM 3、DA3 和 VGGT-Ω 在各自的上游环境生成输入，Demo2Eval 读取导出的本地文件。
按用途执行对应下载命令，并记录上游版本与文件哈希。

```sh
hf download facebook/sam3 sam3.pt --local-dir workbench/models/sam3
hf download depth-anything/DA3-LARGE model.safetensors config.json \
  --revision c54c26b16ec04d218e8d584ecf4bce082a9fcc20 \
  --local-dir workbench/models/da3-large
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt \
  --revision f4fe2040e400351980060e5391e12f00a6c037b2 \
  --local-dir workbench/models/vggt-omega-512
```

- **掩膜。** 区域评分读取 NPZ 中的字符串数组 `names`、`prompts`。每个源图的名称
  写作 `source/EPISODE/CAMERA/FRAME`，帧号从 0 开始。第 `i` 张图、第 `j` 个
  提示词对应的实例掩膜存入布尔数组 `m_i_j`，形状为 `[N, H, W]`。
  用 `visual_evidence.regions` 把提示词映射到仿真类别。在 `visual.yaml` 核对
  各机位的区域及匹配帧数。
- **深度和相机。** 深度 NPY 使用原始 RGB 像素网格、浮点 camera-Z 米值，静态有效区域外填
  NaN。拟合使用至少两个有相对位移的已标定相机。记录真实尺度来源并保存独立原片视角用于
  检查。相机内参、外参、深度和场景使用同一米制坐标约定。[数据模板与核验步骤](guide.zh-CN.md#换一版背景)
- **背景补洞。** 优先用 ImageGen。需要离线处理时，可用 LaMa 的
  `big-lama.zip` 权重补洞，再把输出的 RGB 用作房间底图。保留补洞掩膜外的原片像素，
  把补洞区域标为估计。[LaMa 安装与权重](https://github.com/advimman/lama#prediction)

### 几何、渲染与在线服务

| 工具与用途 | 下载、版本与许可 | 配置与核验 |
| --- | --- | --- |
| **Blender**，可选外壳建模和 GLB 材质 | 参考版本 **5.2.2 LTS**，下载 Linux 构建或同系列兼容补丁。GNU GPL，无需模型权重。[下载](https://www.blender.org/releases/5-2/) · [许可](https://www.blender.org/about/license/) | 工具配置的 `blender` 填可执行文件路径，也可在本地 `paths.blender` 配别名。给盒形资产与本地纹理启用 `operation: blender-shell`。核对 `blender.log`、GLB 材质和米制网格尺寸。 |
| **Gmsh**，STEP 转三角网格 | 在 CAD Python 环境安装 `gmsh==4.14.1` 和 NumPy。GPL-2.0-or-later 及上游例外。[下载和许可](https://gmsh.info/) | [工具配置](../configs/tools.native.yaml)的 `step-cad` 使用 `tool_root/cad/.venv/bin/python`。通过 `doctor --tools` 检查，再查看 `asset step` 输出的米制包围盒。 |
| **OpenUSD**，USD 依赖检查与网格导出 | 使用兼容的 `pxr`。参考导出环境是与 Isaac 匹配的 `usd-libs-1.0.1-69cbf6ad`。遵循 OpenUSD 条款。[OpenUSD](https://openusd.org/) | `usd-mesh` 绑定 `usd_libraries`、`python_library`。核对导出单位和路径，用 `bundle check` 检查场景包。也可以在包配置中声明依赖文件清单。[场景包导出](guide.zh-CN.md#导出场景包) |
| **NVIDIA Warp**，可选 GPU 几何查询 | 安装与 CUDA 环境匹配的 `warp-lang`，存档几何任务使用 1.11.0。Apache-2.0，无需模型权重。[安装](https://github.com/NVIDIA/warp/blob/main/docs/user_guide/installation.rst) | 接触实验填 `backend: warp`，相机拟合诊断可用 `--rasterizer warp`。核对点到网格距离或留出视角误差。默认几何查询使用 CPU。 |
| **gsplat**，高斯光栅化 | 代码固定 `32f2a54d21c7`（Apache-2.0），需匹配的 PyTorch、CUDA Toolkit（含 NVCC）和 Ninja。[固定源码](https://github.com/nerfstudio-project/gsplat/tree/32f2a54d21c7ecb135320bb02b136b7407ae5712) | 填 `perception_python`、`gsplat_source`、`gsplat_toolkit`、`gsplat_cache`。首次构建扩展后，用 `background audit` 查看预期视角。 |
| **3DGRUT / 3DGUT、Isaac NuRec**，可选逐场景拟合和原生 USDZ 回放 | 拟合固定 `e6f4552b408a`（Apache-2.0）。原生回放使用 Isaac 5.1 的 NuRec 渲染环境和该场景的高斯 USDZ。[固定源码](https://github.com/nv-tlabs/3dgrut/tree/e6f4552b408af020a96de09ab5757f9b57430aaa) · [Isaac NuRec](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/assets/usd_assets_nurec.html) | 保存拟合清单和度量配准。将 USDZ 哈希与世界坐标绑定在 `render.neural_background`，独立渲染路径使用已注册的 PLY 配方。查看原生画面、相机布局及回放审计。 |
| **World Labs Atlas、Niantic SPZ**，导入已准备的高斯场 | 使用已有 SPZ、原计划和 MIT 许可的 SPZ v3.0.0 Python 绑定 `5bf2945de1a0`。[SPZ 版本](https://github.com/nianticlabs/spz/tree/v3.0.0) | 用 `--spz-site` 指向解码器，核对计划、导入场和移位视角。[Atlas 本地导入](guide.zh-CN.md#导入已有的-atlas-背景) |
| **Codex CLI、ImageGen**，可选在线评审与源片纹理生成 | 参考角色配置使用 Codex CLI 0.170.0 和 `gpt-6.2-sol`。安装后登录具备相应模型与工具的账户，权重由服务提供。[Codex CLI](https://developers.openai.com/codex/cli/) | 填 `agents.executable`、`agents.model`。启用 `imagegen-surface` 前授权来源裁剪，再查看结构化回执及纹理哈希。默认用人工评审。 |

在本地安装 SPZ Python 绑定后，用 `--spz-site workbench/tools/spz-site` 指向它。构建需要
同版本 Python、C++ 工具链和 CMake。

```sh
git clone --branch v3.0.0 --depth 1 https://github.com/nianticlabs/spz.git workbench/tools/spz
uv pip install --python .venv/bin/python --target workbench/tools/spz-site workbench/tools/spz
```

### 策略权重与通信

| 路径 | 下载与访问 | 配置与核验 |
| --- | --- | --- |
| **本地策略夹具** | 安装 `policy-client` 和[工具配置](../configs/tools.native.yaml)的 WebSocket 运行时。夹具提供确定性的动作，无需学习权重。 | 绑定 `policy-server`，查看原生接口报告。 |
| **YAM π0.5** | 取得同一快照的任务检查点目录、归一化统计、tokenizer 与 `SHA256SUMS`。参考传输用 ManiMux/XPolicyLab `9146663` 及兼容的 OpenPI/JAX。YAM 任务权重及使用条款向提供方取得。[OpenPI 公共基础与 DROID 权重](https://github.com/Physical-Intelligence/openpi#model-checkpoints) | 填 `pi05_python`、`pi05_yam_runtime`、`yam_pi05_inputs`、`pi05_checkpoint`、`pi05_norm_stats`、`pi05_tokenizer`。检查 `pi05-yam` 依赖探测、收发和时序审计。 |
| **论文中的 XR1、OpenWAM** | 向各自提供方取得对应任务、版本、检查点与预处理规则。OpenWAM 的 RoboDojo 权重可从其发布页取得。[OpenWAM 权重发布](https://github.com/OpenWAM-Official/OpenWAM) | 使用兼容 XPolicyLab 策略端点，填写相机映射、任务指令和动作频率。记录评估实际使用的检查点身份。[闭环评估指南](guide.zh-CN.md#运行闭环策略) |
| **AsyncSim / ManiMux** | 单独取得兼容的控制端与子模块。策略权重在模型服务所在环境加载。[控制端配置](#可选的-asyncsim-控制端) | 本地配置填 `source`、`controller_python`。核对评估报告的 `interface_accepted` 和时序审计。 |

## 可选的 AsyncSim 控制端

异步闭环有三个环境。原生 Python 运行 Isaac，独立 Python 运行 ManiMux，已有的
XPolicyLab 兼容服务加载模型。向维护者取得配套 AsyncSim 和子模块提交。策略权重与访问
条件由对应模型提供方给出。适配器读取 `async_runtime`、`async_server`、
`async_benchmark` 和 `manimux/manimux`。记录各仓库的提交，供评测复核。

把下面的路径换成已取得的 AsyncSim 检出、RoboDojo 解释器和控制端目标环境，再运行
随检出提供的安装脚本。

```sh
ASYNC_SOURCE=/path/to/AsyncSim
export ROBODOJO_PYTHON=/path/to/robodojo-environment/bin/python
export RUNNER_VENV=/path/to/asyncsim-controller
git -C "$ASYNC_SOURCE" submodule update --init --recursive
(cd "$ASYNC_SOURCE" && bash scripts/setup_pi05_eval_env.sh)
```

本地 AsyncSim 配置的 `source` 指向该检出，`controller_python` 指向
`$RUNNER_VENV/bin/python`。配置模型服务的权重、预处理和端点，再检查评估报告中的
`interface_accepted` 和时序审计。[闭环运行步骤](guide.zh-CN.md#运行闭环策略)

## 常见故障

| 现象 | 检查 |
| --- | --- |
| 找不到 FFmpeg、OpenCV 或 Python 依赖 | 运行 `doctor`。用带 `vision` 的项目环境处理 RGB 评分。 |
| 找不到路径或 USD 引用 | 检查 `configs/local.yaml`、机器人包内的相对资源及 `refine --check` 的输出。 |
| GPU 排队或原生重放停顿 | 用 `nvidia-smi` 检查显存和并行作业，查看面板阶段、原生日志与碰撞回执。 |
| FlashWorld 内存不足 | 待资源空闲后重试，或使用已核验的低内存加载器。已有完整生成结果可沿用原输出。 |
| Atlas 额度或网络故障 | 核对项目权限与额度，沿用原计划和操作 ID 重试。 |
| 相机配准误差大或深度覆盖差 | 检查单位、位姿、掩膜和原始相机，再定位受影响的重放区域。 |
| 控制端导入或连接失败 | 核对解释器与子模块提交、端口、策略服务日志及输入输出字段。 |
