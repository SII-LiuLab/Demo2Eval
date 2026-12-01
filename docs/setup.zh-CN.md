# 环境安装

[English](setup.md) · [使用指南](guide.zh-CN.md) · [下载清单与模型权重](#下载清单与模型权重)

以下命令从 Demo2Eval 检出根目录运行。先按用途选环境，每个 Python 环境只安装这一路径用到的依赖。

| 我要做什么 | 需要什么 |
| --- | --- |
| 读取录制、生成预览、跑 CPU 示例 | Demo2Eval、Python 3.11、`uv`、FFmpeg 和 ffprobe。 |
| 重放录制、检查物理 | 项目环境、RoboDojo 与 Isaac Sim／Isaac Lab，以及匹配的机器人描述和场景资产。 |
| 比较同步与异步策略评测 | 原生环境、AsyncSim 与 ManiMux，以及已启动的兼容策略端点。 |
| 渲染或生成高斯背景 | 已配准的高斯场和对应渲染器。生成新场时再按需安装[可选工具及权重](#下载清单与模型权重)。 |

## 安装基础环境

安装 Git、FFmpeg 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在 Ubuntu 上，`ffmpeg` 软件包同时提供 `ffmpeg` 和 `ffprobe`。已有检出时直接从 `uv sync` 开始。

```sh
git clone https://github.com/SII-LiuLab/Demo2Eval.git
cd Demo2Eval
uv sync --python 3.11 --locked --extra vision
uv run --no-sync demo2eval doctor
```

`vision` 安装 RGB 评分和深度图读写所需的 OpenCV。运行测试再加 `--extra dev`。[CPU 示例](guide.zh-CN.md#先在-cpu-上走一遍)会自行生成输入，只需基础环境。`pyproject.toml` 声明软件包，`uv.lock` 记录各包版本。

## 源码仓库和版本

| 组件 | 在 Demo2Eval 里负责什么 | 版本从哪里来 |
| --- | --- | --- |
| [RoboDojo fork](https://github.com/Melatonin-Amos/RoboDojo) | 原生任务、机器人状态和 PhysX。Demo2Eval 使用该 fork 的复位、观测时序与设备接口。 | 根目录的 `RoboDojo` 子模块指针。[RoboDojo 上游](https://github.com/RoboDojo-Benchmark/RoboDojo) |
| [AsyncSim](https://github.com/SII-LiuLab/AsyncSim) | 仿真时钟、传感器流和指令传输。 | 根目录的 `AsyncSim` 指针固定 `yiyang` 上的版本。Demo2Eval 用根目录单独固定的 RoboDojo 和 ManiMux。 |
| [ManiMux fork](https://github.com/Melatonin-Amos/manimux) | 推理调度、动作块接续和 Direct 执行。 | 根目录的 `ManiMux` 指针固定 `asyncsim-yiyang` 上的版本。准备控制端时由 Demo2Eval 加入配对时序支持。[ManiMux 上游](https://github.com/SII-LiuLab/manimux) |
| [Isaac Lab fork](https://github.com/yuechen0614/IsaacLab) 与 [CuRobo fork](https://github.com/yuechen0614/curobo) | RoboDojo 的原生环境和机器人／规划器支持。 | `RoboDojo/third_party` 的子模块指针及原生安装脚本。 |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | RoboDojo 原生启动时导入它的通信代码。运行模型服务时再加对应环境和权重。 | 原生路径用 `RoboDojo/XPolicyLab`，ManiMux 另记录一份模型服务源码。见[策略服务](#策略服务与检查点)。 |

每版 Demo2Eval 的 Git 树都记录了源码版本。用 `git submodule status --recursive` 核对当前版本，按下文用 `--checkout` 初始化所需路径。`--remote` 会追远端分支，改变实验版本。Git 访问私有依赖时需要仓库维护者开通权限。Python 包和第三方许可分别以各项目自己的锁文件、安装入口和许可文件为准。

## 原生环境

已验证的组合使用 Ubuntu、Python 3.11、Isaac Sim 5.1.0 和 NumPy 1.26。RoboDojo 安装器固定 PyTorch 2.7 CUDA 12.8 系列，并安装检出的 Isaac Lab 和 CuRobo。安装前按 NVIDIA 的要求核对 RTX GPU、驱动、内存和系统版本。[Isaac Sim 5.1 环境要求及条款](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

安装 CMake 和 C++ 工具链，在 Ubuntu 上对应 `cmake` 和 `build-essential`。以下命令使用已安装的 Conda。环境建一次即可复用。先按 Git 记录检出原生子模块，再从 `isaacsim` 阶段开始安装。RoboDojo 全量安装器里的子模块更新阶段会追远程分支。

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

这样会检出原生环境使用的 XPolicyLab 通信源码。模型专用子模块和权重按所选策略服务准备。在 `configs/local.yaml` 中让 `isaac_python` 指向上面解析出的解释器，`robot_asset` 指向实际机器人 USD。模板中的 `robodojo` 通过 `${project}` 找到检出目录。本地配置已被 Git 忽略。RoboDojo 基准资产、机器人网格和录制按各自条款获取。启动前先做[用例检查](guide.zh-CN.md#预检并重放第一轮)。

YAM 使用与录制匹配的 [i2rt 模型](https://github.com/i2rt-robotics/i2rt)。将 `YAM_MODELS` 设为模型目录，编译 URDF，并检查 USD 和它引用的文件。仿真中的 YAM 控制由 Demo2Eval 的[站点配置](../configs/robots/yam_station_source_load.yaml)提供。

```sh
mkdir -p workbench/example/robot
uv run --no-sync demo2eval robot-source "$YAM_MODELS" workbench/example/robot/yam.urdf
"$RUNTIME_PYTHON" -m demo2eval.simulation.worker robot \
  --source workbench/example/robot/yam.urdf --output workbench/example/robot/yam.usd
```

## 可选的 AsyncSim 控制端

配对的同步、异步模式都走 AsyncSim 和同一套 ManiMux 控制器。检出 AsyncSim 需要仓库访问权限。初始化两个根目录子模块后，准备一份本地 ManiMux 副本，并应用 Demo2Eval 的[时序兼容补丁](../patches/manimux-paired-clocks.patch)。补丁为现有运行时加入同步等待和时序回执。准备脚本输出到 Git 忽略的 `workbench/` 目录。[闭环使用指南](guide.zh-CN.md#运行闭环策略)列出了配对配置和验收项。

```sh
git submodule update --init --checkout AsyncSim ManiMux
uv run --no-sync python scripts/prepare_manimux.py
uv sync --project workbench/dependencies/manimux --python 3.11 --locked --extra xpolicylab
cp -n configs/local.example.yaml configs/local.yaml
```

启用 `configs/local.yaml` 中的 `asyncsim_source`、`manimux_source` 和 `controller_python`。后两个字段分别指向生成的副本和它的 Python。更新源码指针或补丁后，选择新目录准备。复核旧实验时也可用这些字段绑定已有的兼容控制端。模型服务单独管理源码和权重，控制端的 `xpolicylab` extra 提供 WebSocket 编解码。

```sh
uv run --no-sync demo2eval doctor --async-config configs/yam-policy-sync.example.yaml
```

`doctor` 在指定的控制端 Python 中验证导入。完整检查还需各跑一次并读回时序报告。原生 Python 运行 Isaac 和 AsyncSim 服务，控制端 Python 运行 ManiMux，模型端点在自己的环境加载权重。`policy-client` 支持 RoboDojo 原生安装器使用的 `websockets` 12.x。ManiMux 使用自己锁文件里的通信依赖，和 Isaac 环境隔离。

生成的控制端带有 CPU 测试，使用合成输入和本机 WebSocket 检查通信、调度和同步等待。

```sh
uv run --project workbench/dependencies/manimux --no-sync python -m pytest -q \
  workbench/dependencies/manimux/tests/unit/test_asyncsim_runtime.py
```

## 策略服务与检查点

| 路径 | 获取并核对 |
| --- | --- |
| 兼容的关节策略端点 | 服务需遵循 XPolicyLab 的 WebSocket 协议，返回绝对关节角与归一化夹爪开度组成的动作块。用[端点模板](../configs/policy-endpoint.example.yaml)绑定 URL、动作频率、相机映射和任务指令。 |
| YAM π0.5 或 XR1 基准 | 向实验提供者取得任务检查点、模型服务版本、相机预处理与归一化规则。π0.5 还要同版本的 tokenizer 和 OpenPI/JAX 环境。[OpenPI 公共权重](https://github.com/Physical-Intelligence/openpi#model-checkpoints)提供基础和 DROID 模型。[ManiMux 模型配方](https://github.com/SII-LiuLab/manimux#feature-matrix) |
| RoboDojo／OpenWAM | 按配套模型服务配方启动，分别记录模型代码、检查点和试验输入的版本。[OpenWAM 发布页](https://github.com/OpenWAM-Official/OpenWAM) |

RoboDojo 的 `XPolicyLab` 指向[上游项目](https://github.com/XPolicyLab/XPolicyLab)。ManiMux 集成版的模型配方记录了[批量推理 fork](https://github.com/2306nian/XPolicyLab)。[StarVLA](https://github.com/GuHaomingcs/starVLA) 与 [PRM-as-a-Judge](https://github.com/YuyangLiu2003/PRM-as-a-Judge) 是 ManiMux 其他工作流的子模块。按模型服务初始化所需子模块。若使用 `pi05-yam` 工具，按[原生工具清单](../configs/tools.native.yaml)绑定运行时、检查点、归一化统计和 tokenizer。

复现论文中的 YAM 回合还需取得高斯、前景和机器人资产、任务判据、复位布局、检查点和实测延迟。CPU 示例及无模型原生试跑可以独立检验软件。

## FlashWorld 与光栅化

生成新场需要 [FlashWorld](https://github.com/imlixinyang/FlashWorld)、对应检查点和 Wan 2.2 TI2V-5B Diffusers 快照。源码和权重版本见[参考清单](../demo2eval/runtime/reference-sources.toml)。按上游要求在独立 Python 中安装 FlashWorld，选用兼容 GPU 的 PyTorch／CUDA。存档环境使用 PyTorch 2.10 和 CUDA 12.8，参考卸载加载器需要约 64 GB 内存和 30 GB 显存余量。源码和 Wan 模型采用 Apache-2.0，FlashWorld 检查点采用 CC BY-NC-SA 4.0。

按[渲染配置](../configs/rendering/gsplat.yaml)的版本安装 [gsplat](https://github.com/nerfstudio-project/gsplat)，配套安装 PyTorch、含 NVCC 的 CUDA Toolkit 和 Ninja。填写 `perception_python`、`gsplat_source`、`gsplat_toolkit` 和可写的 `gsplat_cache`。使用已有场时，配好登记过的渲染器和场景绑定即可。

按需安装 Hugging Face CLI，把快照放入本地工作目录。`ref` 读取程序所用的参考版本数据。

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

以上下载块使用 Bash。按清单的 `flashworld.source_revision` 检出源码，再用 [FlashWorld 配置](../configs/reconstruction/flashworld.example.yaml)绑定解释器、权重与缓存。用[背景流程](guide.zh-CN.md#换一版背景)检查留出视角。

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
| **Depth Anything 3（DA3）Large**，离线深度与相机先验 | 存档瓶子使用[参考清单](../demo2eval/runtime/reference-sources.toml)中的 `depth-anything/DA3-LARGE` 版本，下载 `model.safetensors` 与 `config.json`（约 1.64 GB）。源码 Apache-2.0，此版权重 CC BY-NC 4.0。[安装](https://github.com/ByteDance-Seed/Depth-Anything-3) · [权重仓库](https://huggingface.co/depth-anything/DA3-LARGE) | 记录输入相机位姿、深度置信度和尺度来源，导出米制 camera-Z 深度后填 `fit_views[].depth_npy` 与 `depth_basis`。用 `background depth` 融合，再以 `background audit` 核对独立机位。 |
| **VGGT-Ω 1B/512**，离线多视角相机与深度候选 | 源码和 `vggt_omega_1b_512.pt` 权重（约 4.58 GB）版本见[参考清单](../demo2eval/runtime/reference-sources.toml)。FAIR 非商业研究许可，需申请访问。[源码](https://github.com/facebookresearch/vggt-omega) · [权重与访问申请](https://huggingface.co/facebook/VGGT-Omega/tree/main) · [许可](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) | 由上游程序输出内外参、深度和置信度。先用独立尺度证据对齐到场景米制坐标，再接入同一相机与深度接口。复核留出视角的重投影与深度后再重放。 |
| **LPIPS AlexNet v0.1**，可选感知评分 | 两份都需要。下载 torchvision 的 `alexnet-owt-7be5be79.pth`（ImageNet `IMAGENET1K_V1`）和 LPIPS v0.1 的线性层 `alex.pth`，分别遵守发布方条款。[AlexNet 权重](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) · [LPIPS 线性层](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/weights/v0.1/alex.pth) · [LPIPS 许可](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) | `visual_evidence.executable` 指向含兼容 `torch`、`torchvision`、`lpips` 的 Python。`lpips_weights` 按 AlexNet、LPIPS 线性层顺序填绝对路径。查看 `visual.yaml` 里的 `perceptual` 和每路 LPIPS 数值。 |

### 离线掩膜、深度和相机怎么接入

SAM 3、DA3 和 VGGT-Ω 在各自的上游环境生成输入，Demo2Eval 读取导出的本地文件。
按用途执行对应下载命令，并记录上游版本与文件哈希。

```sh
hf download facebook/sam3 sam3.pt --local-dir workbench/models/sam3
hf download "$(ref da3 repository)" model.safetensors config.json \
  --revision "$(ref da3 revision)" \
  --local-dir workbench/models/da3-large
hf download "$(ref vggt_omega repository)" vggt_omega_1b_512.pt \
  --revision "$(ref vggt_omega revision)" \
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
| **OpenUSD**，USD 依赖检查与网格导出 | 使用兼容的 `pxr`。与 Isaac 一起使用时，选择其配套 USD 库。遵循 OpenUSD 条款。[OpenUSD](https://openusd.org/) | `usd-mesh` 绑定 `usd_libraries`、`python_library`。核对导出单位和路径，用 `bundle check` 检查场景包。也可以在包配置中声明依赖文件清单。[场景包导出](guide.zh-CN.md#导出场景包) |
| **NVIDIA Warp**，可选 GPU 几何查询 | 安装与 CUDA 环境匹配的 `warp-lang`，存档几何任务使用 1.11.0。Apache-2.0，无需模型权重。[安装](https://github.com/NVIDIA/warp/blob/main/docs/user_guide/installation.rst) | 接触实验填 `backend: warp`，相机拟合诊断可用 `--rasterizer warp`。核对点到网格距离或留出视角误差。默认几何查询使用 CPU。 |
| **gsplat**，高斯光栅化 | 版本见[渲染配置](../configs/rendering/gsplat.yaml)（Apache-2.0），需匹配的 PyTorch、CUDA Toolkit（含 NVCC）和 Ninja。[源码](https://github.com/nerfstudio-project/gsplat) | 填 `perception_python`、`gsplat_source`、`gsplat_toolkit`、`gsplat_cache`。首次构建扩展后，用 `background audit` 查看预期视角。 |
| **3DGRUT / 3DGUT、Isaac NuRec**，可选逐场景拟合和原生 USDZ 回放 | 拟合版本见[参考清单](../demo2eval/runtime/reference-sources.toml)（Apache-2.0）。原生回放使用 Isaac 5.1 的 NuRec 渲染环境和该场景的高斯 USDZ。[源码](https://github.com/nv-tlabs/3dgrut) · [Isaac NuRec](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/assets/usd_assets_nurec.html) | 保存拟合清单和度量配准。将 USDZ 哈希与世界坐标绑定在 `render.neural_background`，独立渲染路径使用已注册的 PLY 配方。查看原生画面、相机布局及回放审计。 |
| **World Labs Atlas、Niantic SPZ**，导入已准备的高斯场 | 使用已有 SPZ、原计划和 MIT 许可的 SPZ v3.0.0 Python 绑定。[SPZ 版本](https://github.com/nianticlabs/spz/tree/v3.0.0) | 用 `--spz-site` 指向解码器，核对计划、导入场和移位视角。[Atlas 本地导入](guide.zh-CN.md#导入已有的-atlas-背景) |
| **Codex CLI、ImageGen**，可选在线评审与源片纹理生成 | 参考角色配置使用 Codex CLI 0.170.0 和 `gpt-6.2-sol`。安装后登录具备相应模型与工具的账户，权重由服务提供。[Codex CLI](https://developers.openai.com/codex/cli/) | 填 `agents.executable`、`agents.model`。启用 `imagegen-surface` 前授权来源裁剪，再查看结构化回执及纹理哈希。默认用人工评审。 |

在本地安装 SPZ Python 绑定后，用 `--spz-site workbench/tools/spz-site` 指向它。构建需要
同版本 Python、C++ 工具链和 CMake。

```sh
git clone --branch v3.0.0 --depth 1 https://github.com/nianticlabs/spz.git workbench/tools/spz
uv pip install --python .venv/bin/python --target workbench/tools/spz-site workbench/tools/spz
```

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
