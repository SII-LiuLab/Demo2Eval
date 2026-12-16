# 从一条录制到一次可复核的重放

[English](start.md) · [环境安装](setup.zh-CN.md) · [命令详解](guide.zh-CN.md) · [场景迭代](refinement.zh-CN.md)

本指南用 Isaac Sim 重放实测轨迹，帮助你判断场景能否用于策略评测。所有命令都在仓库根目录运行。

| 你已经有的材料 | 从这里开始 |
|---|---|
| 暂时没有机器人或数据 | [在 CPU 上运行合成示例](../README.zh-CN.md#从-cpu-示例开始)。 |
| 一条新录制 | [检查通道](#recording)，生成场景草案。 |
| 已标定的场景和本体模型 | [绑定输入并重放](#replay)。 |
| 已有运行目录 | [查看验收结果](#verdict)或[查找输出文件](#workspace)。 |
| 已通过验收的场景 | [对比策略执行时序](#policy)。 |

<a id="recording"></a>
## 接入录制

目前 `init` 面向关节位置控制、每只臂一路归一化平行夹爪开度的录制。一个场景使用同一机器人系列。灵巧手、力矩控制或缺少关节反馈时需要接入新的适配器。仅凭视频无法唯一确定执行器限制、相机位姿和绝对尺寸。

将以下变量设为本机路径。首次 CPU 检查只用到 `RECORDING`、`HARDWARE` 和录制所需的 `BINDINGS`。

| 环境变量 | 指向文件 | 核对项 |
|---|---|---|
| `RECORDING` | RoboDojo 单条 HDF5 或[支持的录制目录](guide.zh-CN.md#接入真实录制) | 保留原始时间戳、样本与相机身份。 |
| `BINDINGS` | 通道绑定 YAML | 录制自带完整说明时省略该选项。每只臂均需绑定。 |
| `HARDWARE` | 本体描述 YAML | URDF 与 USD 关节和连杆一致，指尖行程有依据。 |
| `SCENE` | 完成的场景 YAML | 同一条录制、同名机械臂、已标定相机、合法复位和冻结判据。 |
| `RUNTIME_PYTHON` | [原生环境解释器](setup.zh-CN.md) | 使用虚拟环境里的入口，保留解释器符号链接。 |
| `BUDGET` | [预算模板](../configs/budget.yaml)的本地副本 | 填写正数的 GPU 小时预算和可用磁盘空间。 |

可从 [Piper](../configs/robots/piper.yaml)、[Piper X](../configs/robots/piper_x.yaml) 或 [ARX X5](../configs/robots/arx_x5.yaml) 的标称描述开始。复制到本地，按实际安装填写 URDF 和 USD 路径，核对关节顺序、指尖符号和硬件版本。若 `missing_model_files` 非空，仍可检查录制草稿，绑定原生场景前要补齐文件。

### 1. 对齐原始信号

<details>
<summary>展开两关节机械臂和平行夹爪的 YAML 示例</summary>

以下是两关节示例，名称和参数均需按真实硬件及录制替换。开度从合拢到张开，两个夹指的物理坐标允许异号。

**录制绑定**

```yaml
episode: recording_001
joints:
  left: [joint1, joint2]
joint_unit: rad
gripper_unit: normalized_opening
provenance: {kind: measured, source: "Replace with the actual channel definition"}
```

**机器人描述**

```yaml
family: example_arm
urdf: model.urdf
usd: model.usd
base_link: base_link
tool_link: flange
arm_joints: [joint1, joint2]
fingers:
  - {joint: finger_a, closed: 0, open: 0.04}
  - {joint: finger_b, closed: 0, open: -0.04}
tool_offset_m: [0, 0, 0]
opening_command_range: [0, 1]
provenance: {kind: estimated, source: "Replace with the hardware revision and measurement"}
```

</details>

机器人模型的 USD、URDF 使用相同文件主名，放在同一目录。硬件文件路径相对本体描述解析。转动手指和非线性行程见[传动契约](../demo2eval/domain/embodiment.py)。双臂分别提供同名通道和每只臂的样本。缺少独立曝光时间时，按实际来源说明采样频率和估计误差，不能用播放器帧率替代。

如果电机轴和实际夹垫是不同连杆，在本体 YAML 中填写 `contact_links: [left_inner_finger, right_inner_finger]`，替换为 URDF 与原生接触记录里的真实名称。该字段只指定双指承载的诊断通道，`fingers` 仍定义电机传动。单驱动夹爪缺少此绑定时，只能报告整臂接触。

### 2. 在 CPU 上检查输入

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --output workbench/draft
```

打开 `workbench/draft/intake.json`，核对指令、episode、关节顺序、首帧读数、样本数、时间范围和缺项。检查 `scene.draft.yaml` 中的空字段，补测缺项或标明估计依据。保留源文件摘要，不修改原录制。

### 3. 补齐米制场景

按[初始场景指南](guide.zh-CN.md#准备初始场景)填写统一米制坐标、弧度和 xyzw 四元数。确定各机械臂基座、相机内参、固定或连杆上的相机外参。用未参与拟合的视角复查。注意腕部相机可能被外壳挡住。

将可见表面、碰撞件和质量惯量分开处理。用多视角核对支撑高度、开口与手指间隙。初始位姿来自复位帧，不能从终态倒推。重放前冻结任务指令、必要的交互顺序、释放和支撑条件。至少检查一个应拒绝的反例和一个合理的替代成功。如果还没有判分器，可设 `kind: diagnostic`、`predicate_version: model-admission-1`、`objects: []`。该场景可以采接触数据，不会被认证为成功。

**绑定场景前**，请把修改另存为 YAML 文件，并让 `SCENE` 指向该文件。每次执行 `init` 都选择一个新目录。首次启动后，续跑同一实验要使用原运行目录和账本。

<details>
<summary>可选 · 使用同一工作站接入另一条示范</summary>

已有工作站标定时，将 `STATION` 指向一份 YAML。保留 `world_frame`、`sensors` 和以机械臂名为键的 `arms`。每只臂只放 `pose`、`actuators`、`provenance` 和可选的 `gravity_compensation`。可提供 `physics_dt_s` 与 `solver`。不要把上一条录制的初始关节角、物体、判据或最终结果装进工作站。相机内外参和基座位置都需要在新录制上复核。

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --station "$STATION" \
  --python "$RUNTIME_PYTHON" --robodojo "$PWD/RoboDojo" \
  --budget "$BUDGET" --output workbench/rig-check
```

系统自动填入新录制首帧并生成只用于诊断的空场景。在副本中加入本次观测到的物体与任务，按下节使用 `--scene` 重新绑定。工作站模式和完整场景模式二选一。

</details>

<a id="replay"></a>
## 原生重放

### 4. 绑定输入并预检

先安装[原生环境](setup.zh-CN.md#原生环境)。把 `configs/budget.yaml` 复制到本地，给副本设置大于零的 `gpu_hours`，并将 `BUDGET` 指向副本。仓库模板只允许执行 CPU 作业。

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --scene "$SCENE" \
  --python "$RUNTIME_PYTHON" --robodojo "$PWD/RoboDojo" \
  --budget "$BUDGET" --output workbench/case
uv run --no-sync demo2eval --workbench workbench refine workbench/case/case.yaml \
  --output workbench/case/run --check
```

系统从状态流首帧填入关节角与夹爪开度。新目录包含场景副本、case、输入报告和 `source-start.json`。源场景保持原样。核验通道、相机分辨率、原生模型与驱动参数。内容哈希只能校验输入身份，不能证明估计位姿正确。

每份旧账本可使用一次 `--history /path/to/ledger.sqlite`。首帧超出标称关节限位时，先核对硬件。如果确有依据，`--initial-joint-tolerance-rad` 可指定不超过 0.02 rad 的复位误差范围，原始轨迹不会被裁剪。即便预检退出码为零，也要看 `registration_conflict`、未知项和最小间隙。需要强制桌面预检时，在首轮前填写 `support_instance`。

### 5. 运行并诊断首轮

```bash
uv run --no-sync demo2eval --workbench workbench refine workbench/case/case.yaml \
  --output workbench/case/run --until-round 1 --no-dashboard
```

检查点记录运行停在哪一轮。打开 `workbench/case/run/run.json` 查看最近一轮。采集完成后，结合场景、原生报告和配对图像检查重放。

```bash
ROUND=workbench/case/run/rounds/001
uv run --no-sync demo2eval diagnose --scene "$ROUND/scene.yaml" --rollout "$ROUND"
```

<details>
<summary>排查抓空、滑脱或相机遮挡</summary>

若已保存 `contacts.npz`，可对已知接触窗口做本地读回。下面的对象、夹指和时间只用于说明命令格式。请按自己的轨迹替换，检查两指是否同时反向加载，以及物体何时脱离支撑。

```bash
uv run --no-sync demo2eval diagnose --scene "$ROUND/scene.yaml" --rollout "$ROUND" \
  --subject brush --window 8.3 12.6 --partners left/gripper_link1 left/gripper_link2 \
  --palm-link left/gripper_base
```

| 观察到的现象 | 下一步 |
|---|---|
| 通道缺失或错位 | 回查原始绑定，区分反馈状态和指令目标。 |
| 单边接触 | 先查安装、指尖几何、开度和物体位置，再考虑摩擦。 |
| 双指有力但物体没离桌 | 同时看承托消失、对向载荷、刷柄或夹持面的截面和滑移。 |
| 像素误差下降但腕部图像全黑 | 检查镜头外壳与裁剪面，拒绝失去可见性的标定。 |
| 任务通过但配对图缺失 | 补齐证据后再比较外观。 |

</details>

<a id="verdict"></a>
### 6. 核验采用的版本

```bash
uv run --no-sync demo2eval verify workbench/case/run
```

通过后，`first_verified_start` 表示这条录制在已登记账本中第几次启动通过，`adopted_round` 表示本次运行最终采用的场景轮次。

| 结果 | 怎么看，接下来做什么 |
|---|---|
| `success` | 核对采用的轮次与配对图，确认判据涵盖真实任务指令。 |
| `failure` | 至少一项任务条件未满足。从原片与重放首次出现偏差的地方查起。 |
| `unverified` | 查看 `physics.checks`。例如积木最终叠好了，夹指穿透超过 1 mm 仍会被拦下。 |
| `unavailable` | 先查原生作业日志和输入，再决定是否修改场景。 |

需要迭代时，可用[手工提案](guide.zh-CN.md#提交本地修改)或[已授权的模型](refinement.zh-CN.md)。`--diagnostic-until-s` 短重放计入启动次数，不能用于正式验收。标准核验要求同一录制在前五次启动中至少通过一次。对于事先声明了 `engineering: true` 的工程实验，运行 `verify --engineering` 并单列 `first_five_eligible`。

<a id="policy"></a>
## 策略评测

### 7. 比较两种时钟

按[环境说明](setup.zh-CN.md)准备控制器和策略端点，使用[配对命令](guide.zh-CN.md#运行闭环策略)。同步和异步两组都传 `--async-config`，分别选择对应配置。用实测值替换延迟示例。

固定场景、复位、判据、相机身份、端点、检查点、种子、站点、Serial 和 Direct。分别查看 `interface_accepted`、时序审计和任务结果。保存失败记录。时序审计失败的试验，即使任务成功，也不能拿来支撑时序比较。

<a id="workspace"></a>
## 运行目录与写入权限

[初始化程序](../demo2eval/cli/initialize_case.py)绑定场景副本。[重放循环](../demo2eval/refinement/loop.py)将每个候选写入独立轮次。[验收程序](../demo2eval/refinement/verify.py)根据存档输入复核选中的结果。

示例把 `--workbench` 设为 `workbench`，`--output` 设为 `workbench/case/run`。这两个选项独立。让每次实验使用专属空输出目录。续跑指向原输出目录，保留账本。

| 路径 | 谁在写、写什么 |
|---|---|
| `workbench/case/` | `init` 新建输入约定、初始场景和来源哈希。保留原始录制与配置。 |
| `workbench/case/run/` | 主机写 `inputs.json`、`case.yaml`、`run.json`、RoboDojo 的 `backend/` 副本、测量与资源记录。 |
| `run/rounds/NNN/` | 每轮生成独立的 `scene.yaml`、`runtime/`、重放轨迹、视频和评分。按需写入 `scene_architect-1/`、`scene_architect-2/`、`reviewer/` 和 `tools/`。 |
| `workbench/ledger.sqlite`、`runs/`、`refine/` | 运行器保存任务、输入快照、资源用量和录制锁。跨工作台时用 `--history` 登记旧账本。 |
| 其他路径 | 仪表盘使用源码树下的 `workbench/.dashboard` 或用户状态目录。系统临时目录、Isaac、GPU 和模型缓存也可能写入。可选 CLI 生图先写入 Codex 的图像目录。 |

[模型](../demo2eval/refinement/agent.py)返回有结构的观察请求、场景实验或停止理由。主机在[已重放的父场景](../demo2eval/refinement/proposal.py)上校验[允许的字段](../demo2eval/refinement/candidate.py)，如实例位姿、材料、获准的物理字段和传感器参数。普通编辑不能改录制、机器人、任务和参与判分的几何。几何准备工具需单独登记和复核。新一轮保留旧场景，记录代码与输入的哈希。

默认流程不会自动修改项目源码、原始示范、提示词或共享方法库。写入位置由操作员参数、工具与运行时决定。只有受支持且显式配置的工具启动文件系统与网络隔离，详见[工具边界](refinement.zh-CN.md#isolation)。`--check` 可以创建工作台目录，`--prepare-only` 可以调用工具和模型，二者均不启动下一次完整重放。
