# Demo2Eval 使用指南

[新本体与录制初始化](start.zh-CN.md) · [适配器接口](#适配器接口)

[接触诊断、分割、双语工作台与离线导出](refinement.zh-CN.md)

[English](guide.md) · [环境配置](setup.zh-CN.md) · [项目展示](../README.zh-CN.md)

以下命令在项目根目录执行。本指南从一条录制开始，到保存可复核的原生重放和采用决定。
先按环境文档准备基础 Python。做真实重放时，再配置 Isaac Sim、RoboDojo 和对应机器人资产。

## 先在 CPU 上走一遍

```sh
uv run --no-sync demo2eval doctor
uv run --no-sync python examples/offline.py workbench/first
uv run --no-sync demo2eval adapt workbench/first/mapping.yaml --output workbench/first/synthetic
uv run --no-sync demo2eval ingest workbench/first/synthetic --replay-source state --output workbench/first/ingest.json
```

`examples/offline.py` 生成米制几何预览 `workbench/first/preview.glb`、程序生成的录制和映射文件。
`adapt` 会复制 RGB 视频，按映射把关节角从度换为弧度，并在 `synthetic/adaptation.json` 记录输入哈希。
`ingest.json` 应列出一只臂、一路相机及约 1.92 秒内的 24 帧。重复示例时用新的输出目录。

## 接入真实录制

保留原片、原始时钟和标定文件。下面统一把示例输入、重放结果和 GPU 账本放在 `workbench/example`。

| 录制来源 | 传给 `ingest` 的路径 | 先核对的内容 |
| --- | --- | --- |
| NPY/MP4 schema 1 | 单次录制目录 | 元数据、各路 MP4、采集时钟和臂数组的标识、长度。 |
| RoboDojo HDF5 | HDF5 文件 | 数据缺少关节名、单位或采样时钟时，用 `--bindings` 补充并注明来源。 |
| DROID raw | 含 `trajectory.h5`、声明的 MP4 和元数据的目录 | 相机序列号、时钟映射、机器人通道顺序。 |
| 自己导出的数值数组和视频 | 先用映射 YAML 转出 NPY/MP4 目录 | 每路相机各一段视频，原始时钟与数组顺序对齐。 |

自己的导出可复制映射样例，填写 `episode`、文件路径和单位。以下命令假定它的 `episode` 为
`example-episode`。输出目录名要与该标识相同。机器人时钟用整数 Unix 纳秒，相机用原始 Unix 毫秒，
夹爪按映射转换成 [0, 1] 的开度。[录制映射样例](../configs/adapt.example.yaml)

```sh
mkdir -p workbench/example
cp configs/adapt.example.yaml workbench/example/mapping.yaml
# 编辑 mapping.yaml 后继续。
uv run --no-sync demo2eval adapt workbench/example/mapping.yaml --output workbench/example/example-episode
uv run --no-sync demo2eval ingest workbench/example/example-episode --replay-source state \
  --output workbench/example/ingest.json
```

已有支持格式时可直接核验。下面的 `RECORDING` 和 `BINDINGS` 需指向本机实际文件。
录制自带所需绑定时省略 `--bindings`。按录制拥有的控制通道选择 `--replay-source`。

```sh
uv run --no-sync demo2eval ingest "$RECORDING" --bindings "$BINDINGS" \
  --replay-source action --output workbench/example/ingest.json
```

先读回执中的 episode、机位、样本数和可用的臂与夹爪通道。重放的 `wire` 指已下发的控制，
`action` 指记录的动作目标，`state` 指反馈。原生 case 中的 `state-trajectory` 会对实测臂状态插值，
用作伺服目标。夹爪走其他通道时显式填写 `gripper_source`，并把选择随结果保留。
视频容器的播放帧率和原始采集时钟分别记录。

## 准备初始场景

初始场景保存到 `workbench/example/scene.yaml`，其中 `case` 必须等于录制回执的 episode。
平移和尺寸用米，世界坐标采用统一的右手系。姿态四元数按 XYZW 写，相机光学轴为右、下、前，
内参按 `[fx, fy, cx, cy]` 写，同时给出图像尺寸和标定的相机位姿或安装关系。

机器人对应真实关节顺序、夹爪传动、USD 资产与合法初态。物件要有实例名、初始位姿、渲染与碰撞表示，
并记录支撑面、摩擦和质量。任务定义从原始任务写出物件和成功判据，同时注明场景几何与位姿的估计来源。
如需把初始场景与直接观测绑定，可填 SHA256 `source_start` 回执。

YAM 的 NPY/MP4 录制可用 `seed-yam` 从本机模型、物件清单、初态、先验和任务定义生成初始场景。
下方模板适用于 `stack_blocks` 和 `stack_blocks_medium`。用当前录制的 ID、哈希、物件观测和先验
替换模板值。`EPISODE` 指向录制目录，`YAM_MODELS` 指向匹配硬件的 i2rt 模型来源。
在清单里为每个物件标注可见机位、源帧和视频 SHA256。在 `initial.yaml` 的机器人初态中
填写实测反馈首行。清单、初态与任务使用相同物件名。把位姿、标定和硬件先验的估计依据写入
相应配置。[YAM 模板](../examples/yam-stack/)

```sh
mkdir -p workbench/example
cp examples/yam-stack/*.yaml workbench/example/
# 按录制填写复制来的四份 YAML，再执行 seed-yam。
uv run --no-sync demo2eval seed-yam "$EPISODE" \
  --model-source "$YAM_MODELS" \
  --catalog workbench/example/catalog.yaml \
  --initial-state workbench/example/initial.yaml \
  --priors workbench/example/priors.yaml \
  --task workbench/example/task.yaml \
  --output workbench/example/scene.yaml
```

成功后得到 `scene.yaml`。如果报错，按提示修正 YAML 字段或录制绑定。
内置 YAM 适配器也支持 `put_the_coin_into_the_bin2` 和 `put bottles in bin`，
需要用该任务的形状、场景物件与判据。其他任务可提供自己的初始场景。

其他机器人在场景中填写对应的描述、USD 和指部传动。生成 USD 和配置运行时的指令见
[原生环境](setup.zh-CN.md#原生环境)。

## 填写 case 和预算

已有 `configs/local.yaml` 时保留原值。下列命令只在对应文件缺失时复制样例。

```sh
mkdir -p workbench/example
cp -n configs/local.example.yaml configs/local.yaml
cp -n configs/refine.example.yaml workbench/example/case.yaml
cp -n configs/budget.yaml workbench/example/budget.yaml
```

1. 在 `configs/local.yaml` 填写实际的 `isaac_python`、`robodojo` 和 `robot_asset`。
2. 在 `case.yaml` 指向当前的 `scene`、`recording` 和 `budget`。`${project}` 展开为项目根目录，
   case 文件里的普通相对路径按 case 所在目录展开。
3. 机器人重放统一用 `state-trajectory` 和 `replay` 硬伺服配置。单独记录了夹爪指令时可指定 `gripper_source`，必要时加 `bindings`。
   如果提供 `contact_subjects`，使用场景里的实例名。
4. 本地修改和评审使用 `agents: null`。第一次可以把 `max_rounds` 设为 3。
   原生重放一旦启动就占用一轮，包括运行失败的情况。排队与准备会留在账本中。
5. 在 `budget.yaml` 把 `gpu_hours` 从样例里的 0 改为有限正值，按录制长度和计划轮数设置。
   `artifacts_gb` 根据储存录像和轨迹的空间设置。

原任务缺少成败标注时可用 `source_outcome: unknown`，每轮成败由原生判据读回。
每次运行默认最多五轮。尚未获得合格候选时，第五轮后停止。设 `early_stop: null` 可关闭成功后的收益判断。
启用模型时，场景架构师提出一项修改或请求一批观测。只有物理通过且具备配对证据的版本才交给独立评审。详见[决策协议](refinement.zh-CN.md)。决策中断时先看回执，再手工提交有依据的提案。重新运行不会自动重发结果未知的模型请求。

硬伺服通过力驱动跟踪原时间戳上的关节轨迹，保留力矩和速度上限。本项目的手臂、夹爪刚度下限分别为 1600 和 5000，阻尼下限为 40，命令延迟为零。预检拒绝不匹配的配置，重放后复核 PhysX 读回值。策略评测沿用独立的控制配置。

`--check` 会用关节反馈和碰撞网格检查指端与桌面的间隙。默认只报告名为 `table` 的水平静态箱体。把已知工作面显式填入 `support_instance` 后，标称穿入超过 1 mm 会阻止非诊断重放。`unobserved` 列出无法检查的项目。标称轨迹与实际接触须分开判断。

用 `uv run --no-sync demo2eval verify workbench/example/run` 复核结束的运行。它检查原始输入、每轮任务和物理审计、全相机帧数及文件哈希，要求前五次原生启动内有合格成功并最终采用成功候选。统计范围是同一账本和录制路径。跨账本实验需要另行汇总。

## 预检并重放第一轮

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --check

uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --until-round 1
```

预检会列出任务、录制、相机、控制来源、轮数和超时。发现轨迹或场景绑定不一致时先修正输入。
第二条命令启动初始场景的完整重放。当预算中还有后续轮次时，第一轮完成后保存检查点。

常见文件如下。执行中断时先读状态和已经生成的回执，再确定失败发生在准备、求解、录制还是任务判定阶段。

```text
workbench/example/
  case.yaml                  本地用例
  budget.yaml                原生重放预算
  ledger.sqlite              作业、GPU 用量、状态
  run/
    inputs.json              冻结的路径和哈希
    run.json                 轮次、检查点、采用决定
    rounds/001/
      scene.yaml             本轮实际场景
      replay.yaml            原生任务结果与物理审计
      replay.npz             时钟、控制、运动、接触轨迹
      visual.yaml            有配对画面时的评分
      top.mp4                每个已采集相机各一份回放
      pairs/                 同一原片帧与回放对照
```

## 在重放工作台复核

`refine` 和 `dashboard` 会把运行加入同一工作台，默认地址为 `http://127.0.0.1:8768/`。
命令退出后仍可查看已登记的运行，指定目录时，打印的链接会打开对应标签。

```sh
uv run --no-sync demo2eval dashboard workbench/example/run --open
uv run --no-sync demo2eval dashboard workbench/example/run workbench/another-case/run
uv run --no-sync demo2eval dashboard
```

选择运行和相机。“最新”会跟随新轮次，也可以点表格中的轮次固定查看。任务结果、物理检查和采用决定独立显示。表格中的 SSIM 是各相机均值，重放和评分时间为实际耗时。

完整配对的视频按帧进度联动。进度条显示重放视频的秒数，原片的编码帧率可能与采集时钟不同。选择“对齐帧”或“事件”，点开大图核对采集时刻。事件图可能选取最近的真机曝光。离线报告只嵌入通过哈希校验的对照图。

| 面板 | 查看内容 |
|---|---|
| 物理 | 查看失败或未知项、穿透深度和跟踪误差。最大抬升为仿真中最高点与初始高度之差，净位移为起点到终点的三维直线距离，单位均为毫米。 |
| 接触 | 按机械臂和物体查看双指受力时长、无外部支撑时相对手掌的漂移及法向力峰值。 |
| 相机 | 查看当前机位的评分帧数、采集时间最大绝对偏差和图像指标。有估计掩码时可查看区域结果。时序残差衡量相邻帧间实仿图像残差的变化。 |
| 评审 | 查看采用决定、修改内容和下一步。缓存命中率按同时报告命中数和输入数的调用汇总后相除。实时页可打开运行产物。 |

横线表示缺少测量。单次仿真的物体运动无法说明真机轨迹误差或策略一致性。

重放时加 `--open-dashboard` 会打开浏览器。使用 `--no-dashboard` 可单独运行重放。
`dashboard --remove workbench/example/run` 移除该项，保留运行产物和其他运行的链接。
记录损坏时，对应项会显示读取失败。
`dashboard --stop` 关闭工作台并保留已登记的目录。默认端口被占用时，可用
`dashboard --port 8770` 和 `refine --dashboard-port 8770` 连接对应工作台。

## 提交修改、试背景与保存评审

每次选一项能从原片或物理读回解释的修改，保留录制和原生规格，以便比较效果。

### 提交本地修改

先把要引用的本地新文件路径放入 case 的 `assets`。以下示例假定第 1 轮有名为 `table` 的资产且已有材质。
把修改保存为 `workbench/example/edit.json`。

```json
{
  "parent": 1,
  "change": "调整桌面粗糙度",
  "evidence": "对照顶部复位帧和左腕释放阶段",
  "edits": [
    {"path": "/assets/table/material/roughness", "value_json": "0.42"}
  ]
}
```

`value_json` 是序列化成字符串的 JSON 值。材质原本为空时要提交完整材质对象。
重放前会核对受保护的场景字段及资产路径。

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --proposal workbench/example/edit.json --until-round 2
```

### 换一版背景

先安装 [FlashWorld 和渲染器](setup.zh-CN.md#flashworld-与光栅化)。复制[背景输入模板](../configs/reconstruction/background.example.yaml)，
填写 704×480 的干净 RGB 条件图和场景米制坐标中的已标定相机。手头有独立检查视角和 camera-Z 深度时，
可一并登记。在 case 中绑定[工具配置](../configs/reconstruction/tools.example.yaml)，首轮成功后请求下一个候选。

```sh
cp -n configs/reconstruction/background.example.yaml workbench/example/background-packet.yaml
# 先填完输入包并在 case 中配置 tool_profile。
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --tool local-flashworld --until-round 2
```

每轮选择一种候选来源。`background depth` 使用至少两路已标定的拟合视角。
新背景应按原片视角核对，并查看原生任务和物理报告。

#### 导入已有的 Atlas 背景

用 `demo2eval atlas import --help` 查看如何绑定已有计划、状态回执、已下载 SPZ 与本地解码器。
场景首次使用高斯背景时，填写渲染配方和允许替换的静态类别。运行
`demo2eval atlas audit PLAN STAGED_DIR` 检查导入结果，把本地清单绑定进 case，再和原片比较下一次原生重放。

### 保存采用决定

从 `run.json` 复制已测轮次的编号与 `scene_sha256`。例如把下面内容保存为
`workbench/example/review.json`，并换成真实发现。

```json
{
  "round_number": 2,
  "scene_sha256": "<复制本轮场景哈希>",
  "assessment": "顶部和腕视的桌面外观更接近原片。",
  "evidence": "检查了复位和释放阶段，原生任务及物理审计通过。",
  "priority": "下一步检查移位腕视里的房间覆盖。",
  "remaining_gain": "meaningful",
  "preference": "candidate"
}
```

`preference` 可取 `candidate`、`incumbent` 或 `insufficient_evidence`。
`remaining_gain` 可取 `meaningful`、`marginal` 或 `unknown`。
`agents: null` 时可用本地评审。以下命令保存评审后停在当前检查点。

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --review workbench/example/review.json --until-round 2
```

准备好下一轮时，也可把 `--review` 和下一份修改或工具一起交给 `refine`。

## 运行闭环策略

准备经复核的场景、合法复位和任务判据，再提供兼容的关节策略端点。按[控制端安装说明](setup.zh-CN.md#可选的-asyncsim-控制端)配好三个环境。将 `RUNTIME_PYTHON` 和 `ROBOT_USD` 设为本地绑定中对应的实际路径。

### 选择仿真时钟

| 配置 | 推理与物理 | 相机 |
| --- | --- | --- |
| [YAM 同步](../configs/yam-policy-sync.example.yaml) | `synchronous_wait` 等待模型回复时冻结物理。 | 同相采集，配置延迟为零。 |
| [YAM 异步](../configs/yam-policy-async.example.yaml) | `fixed` 使用声明的响应延迟，推理时 PhysX 继续步进。 | 各路分相采集，独立交付 RGB。 |

两种模式都使用 ManiMux Serial + Direct 和[同一份 YAM 站点配置](../configs/robots/yam_station_source_load.yaml)。Serial 决定何时发出下一个动作块请求，仿真时钟决定等待请求时环境怎么走。直接运行 `evaluate` 可以用 `--fixture-mode probe` 检查另一条原生入口。

### 各跑一个配对回合

复制端点模板，填写 URL、策略动作频率、任务指令和各机位映射。端点按弧度返回绝对关节角，每臂附一个 `[0, 1]` 的夹爪开度。保持 `target_interpolation: direct`。场景两臂的 `left`、`right` 标识和校准后的指轴需匹配站点配置。100 Hz 控制、150 Hz 模拟 SDK、策略动作和场景物理步进各有自己的时钟。

```sh
cp -n configs/policy-endpoint.example.yaml workbench/example/policy-endpoint.yaml
```

```sh
for mode in sync async; do
  uv run --no-sync demo2eval --workbench workbench/example evaluate \
    --scene workbench/example/scene.yaml --robodojo "$PWD/RoboDojo" \
    --python "$RUNTIME_PYTHON" --robot-asset "$ROBOT_USD" \
    --policy-config workbench/example/policy-endpoint.yaml \
    --async-config "configs/yam-policy-$mode.example.yaml" \
    --output "workbench/example/eval-$mode/report.yaml"
done
```

异步模板里的延迟与三个传感器名用于示范。正式评测时把模板复制到检出目录下，填入实测响应延迟、相机延迟及场景对应的采集相位，再传入本地文件。每项延迟统一用秒或帧数。两种模式配对使用同一端点、资产、复位、布局、种子、判据和控制配置。保存每次实际使用的检查点、软件版本及解析后的配置。

### 查看结果

| 检查项 | 到哪里看 |
| --- | --- |
| 评测完成且接口契约成立 | `report.yaml` 的 `complete` 和 `interface_accepted`。再单独查看原生任务是否成功。 |
| 同步等待冻结了物理 | `synchronous_timing.passed` 和 `frozen_waits` 覆盖每个已交付响应。 |
| 异步推理时有物理步和独立 RGB | `continuous_timing.passed` 检查相机线程、实际帧时间差及每次已交付推理与物理步的重叠。`physics-intervals-ns.npy` 保存实测步进。 |
| 两种模式用了同一套底层控制 | 核对解析后的站点配置、`*-station-scene.yaml` 和 `policy-actuation.npz`。后者记录实际反馈和下发驱动目标。 |

闭环入口是 [`adapters/backends/asyncsim.py`](../demo2eval/adapters/backends/asyncsim.py)。[`policy_timing.py`](../demo2eval/simulation/policy_timing.py) 核验时序，[`yam_actuation.py`](../demo2eval/simulation/yam_actuation.py) 执行站点控制。用 `replay --source state-trajectory` 重放时，重放配置用真机已达到的轨迹驱动手臂，检查 PhysX 接触和任务结果。[录制与重放](#预检并重放第一轮)

## 导出场景包

在[场景包样例](../configs/bundle.example.yaml)中绑定已复核的场景、机器人 USD 和部署时钟来源。
输出放在机器人源目录之外。机器人网格和纹理使用包内相对路径。

```sh
cp configs/bundle.example.yaml workbench/example/bundle-source.yaml
# 先填好 case、资源路径与时钟配置。
uv run --no-sync demo2eval bundle create workbench/example/bundle-source.yaml \
  --output workbench/example/deployment-bundle
uv run --no-sync demo2eval bundle check workbench/example/deployment-bundle
```

通过 OpenUSD 自动查找依赖，或用 `robot_dependencies` 声明已核对的相对资源路径。
`bundle check` 会检查包内资源哈希和场景布局。

## 暂停、续跑与排查

续跑继续使用同一 case、workbench 和输出目录。`--until-round N` 的 N 是绝对轮号。
运行中在 workbench 创建 `PAUSE` 可请求处理完本轮再存检查点，移除该标记后续跑。
检查点后可登记新候选资产，已登记文件继续按原哈希核验。更换录制、原生配置、评分协议或预算时，
为新实验指定新的输出目录。

| 遇到的情况 | 到哪里看 |
| --- | --- |
| 找不到录制、场景或资产 | 先看录制回执，再核对 case 路径、`configs/local.yaml` 的别名和场景内引用。 |
| 一直在等待 GPU | 查看同一个 GPU 账本的排队事件，核对当前显存和剩余额度。 |
| 启动或动力学阶段中断 | 看原生日志、已有的 `progress.json` 与 `replay.yaml`，从第一个失败的阶段排查。 |
| 任务成功但画面有明显偏差 | 按视角与阶段看对齐帧，用相机标定、原生语义标签、渲染覆盖和可选深度诊断定位问题。 |
| 已完成的运行没有显示 | 用 `demo2eval dashboard RUN_DIR` 加入准确的输出目录。账本可以位于另一个 workbench。 |

单独导出对照或处理诊断，可查看 `demo2eval export-video --help` 和 `demo2eval diagnose --help`。

## 适配器接口

通过包级入口连接录制、本体和运行时。完成 [CPU 示例](../README.zh-CN.md#从-cpu-示例开始) 后，可以直接读取首帧及其时间戳，无需启动仿真器。

```python
from pathlib import Path
from demo2eval.adapters import datasets

episode = datasets.read_episode(Path("workbench/first/synthetic"))
arm, camera = episode.arms[0], episode.sensors[0].name
timeline = datasets.command_timeline(episode, arm, "state")
origin = datasets.recording_origin(episode, [timeline])
times = datasets.camera_times(episode, camera, origin)
print(episode.episode, times[0], datasets.frame(episode, camera, 0).shape)
```

| 包 | 入口 | 职责 |
|---|---|---|
| [datasets](../demo2eval/adapters/datasets/) | `read_episode` 读取单条录制。`read_case(root, identity, bindings=...)` 还会从 NPY/MP4 集合中选取录制并核对 ID。 | 返回 `EvidenceBundle`，保留通道名称、单位、原始时间戳和缺失观测。 |
| [robots](../demo2eval/adapters/robots/) | `load_hardware` 读取本体，`describe` 绑定机器人规格，`validate_source` 检查资产。 | 用 `geometry_models` 计算运动学，用 `gripper_adapter` 处理实测开度。关节方向、限位和传动标定随本体声明。 |
| [backends](../demo2eval/adapters/backends/) | `validate_hardware`、`snapshot` 和 `compile_bundle` 准备原生重放。`bundle` 管理分发，`asyncsim` 处理控制器配置和时钟审计。 | 写入独立运行目录。任务判据由 [simulation](../demo2eval/simulation/) 计算，采用决定由 [refinement](../demo2eval/refinement/) 负责。 |

新增适配器时给出最小可复现输入、预期单位、一个歧义或失败样例和验证命令。分别报告 CPU 与原生验证范围。公开示例不要包含原始私有录制、本机路径或密钥。未完成的运行应沿用原代码版本。
