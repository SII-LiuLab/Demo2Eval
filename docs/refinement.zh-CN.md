# 先诊断接触，再细化场景

[English](refinement.md) · [使用指南](guide.zh-CN.md) · [安装](setup.zh-CN.md)

仍通过 `ingest` 接入录制，准备有来源依据的初始场景，再用 `refine` 迭代。真实录制、机器配置、密钥与运行产物保留在本机。只有视频且没有尺度与控制证据时，可以测量图像，暂不授予物理重放成功。

## 启动前检查

```sh
demo2eval doctor --case workbench/example/case.yaml
demo2eval doctor --tools configs/tools.yaml --require isaac
demo2eval --workbench workbench/example refine workbench/example/case.yaml --output workbench/example/run --check
```

`doctor --case` 在主环境检查录制和本体，显式本体描述还会实际转换网格。`native_verified: false` 表示仍需原生验证。指定 `--tools` 时，`--require` 声明的能力缺失会返回非零，省略 `--require` 时检查整份目录。导入探测通过不代表已完成模型推理。

接续已测案例时，在新 case 里设置 `seed_run` 为旧结果目录，并指向同一录制的账本。系统校验旧作业和证据哈希，把旧轨迹作为候选的对照。`--prepare-only` 会在候选通过预检后暂停，沿用同一输出目录即可启动下一次回放。`max_rounds` 统计本次允许的新启动数。录制的累计首五窗口已结束时，需显式用 `engineering: true` 继续工程验证。首五资格仍由 `verify` 复核。

在 `historical_ledgers` 中登记同一录制的其他账本。即使路径不同，只要账本证明录制字节一致，启动也会计入累计数。预检否证已保存候选时，可将含 `candidate_sha256` 和 `reason` 的 JSON 回执传给 `--reject-prepared`。原草案和回执均保留，此操作消耗零次启动。

新建 `init` 草稿采用 2 ms 物理步长，旧场景沿用原步长。启动前查看 `plan.replay_clock`。SDK 优先采用 50 Hz 渲染和 25 Hz 相机与观测设置，其他步长会选择兼容频率或按需采集。动作与图像仍按原始录制的时间戳调度。

在 `collision-audit.json` 中，`replayable` 表示能否采集，`valid` 表示是否通过严格检查。采集误差上限 `replay_limit_m` 取 1 mm、声明最小尺寸的 3% 和已声明就位间隙的四分之一中的最小值，下限为 1 µm。超过 1 µm 的近似凸包仍不能通过验收。缺失、无效或异常拆成多个凸包的部件仍会阻止重放。

## 依据证据决策

[场景架构师](../demo2eval/refinement/prompts/scene_architect.md)在一次决策中只选一项。

| 选择 | 需要返回 | 主机如何处理 |
|---|---|---|
| observe | 能改变决策的问题、至多两个读回请求和两张原帧特写 | 从已存轨迹测量。仅在证据有变化时追加一次判断。 |
| propose | 实测父版本、一个可选准备工具、关联编辑、预测和否决条件 | 在父场景上应用一次。执行前核对保护字段，拒绝重复动力学。 |
| stop | 缺失的事实或停止理由 | 保存检查点与最后可信的实测父场景。 |

物理分歧重复时，[原片观察者](../demo2eval/refinement/prompts/source.md)只看原图。两个版本都通过且画面可配对时，[独立评审](../demo2eval/refinement/prompts/reviewer.md)比较相同时刻的画面，证据不足时可弃权。两者均无权修改判据。环境故障需先排除，再考虑调场景。

账本、case 和输入一起保留。角色、模型、推理强度、结构、提示词或有序图像集合变化时，不复用旧回答。请求中断且结果未知时先对账，再决定是否重发。可提交本地修改继续。原始录制或冻结协议变化时另开运行。对曾因本地校验失败而被拒绝的完整 HTTP 200 回复，再次处理相同请求时可重新解析。系统核对角色、输入、服务端返回的模型与推理强度，以及回复哈希，并保留原始回执。

## 分割、深度与前景

```sh
demo2eval sample "$RECORDING" --bindings "$BINDINGS" --camera cam_head --frames 0 --prompts bowl --output workbench/example/source.npz
"$VISION_PYTHON" -m demo2eval.adapters.models.perception mask workbench/example/source.npz "$SAM3_CHECKPOINT" workbench/example/masks.npz
PYTHONPATH="${DA3_API_ROOT:+$DA3_API_ROOT:}${PYTHONPATH:-}" \
  "$VISION_PYTHON" -m demo2eval.adapters.models.perception depth workbench/example/source.npz "$DA3_DIRECTORY" workbench/example/depth.npz
```

使用单独的 DA3 推理版本时，把 `DA3_API_ROOT` 设为包含 `depth_anything_3` 的目录。预检应导入 `depth_anything_3.api.DepthAnything3`，部分版本在导入时还会加载视频导出依赖。

在仓库根目录执行，或在视觉环境安装代码包。另行准备 SAM3、Depth Anything 3、本地权重和兼容 GPU。帧标识保留完整 episode ID，包括斜杠。掩码保留原图坐标。预测深度有独立采样网格，必须经独立尺度和留出视图核对后才能影响米制几何。

复制[工具样例](../configs/reconstruction/contact.example.yaml)，在 `configs/local.yaml` 的 `paths` 中绑定 `blender`。仅保留有实际资源的操作，将副本路径填入 case 的 `tool_profile`。`mask-fit` 在既有支撑面上做实例关联，用轮廓误差和 IoU 验证平移与偏航。本地模式的 `auto: true` 允许自动进行轮廓、支撑面和腕部拟合。开启 agent 后由场景架构师选择工具。手工操作仍可用 `--tool` 和 `--proposal`。

`blender-form` 接受以米为单位的本地 JSON。以下为开口容器和双孔示意，真实管架应列全孔位。

```json
{"form":"vessel","wall_m":0.0025,"base_radius_m":0.032}
```

```json
{"form":"rack","wall_m":0.003,"bore_m":0.0275,"slots_xy_m":[[-0.02,0],[0.02,0]]}
```

只替换可视资产。必须另外核对实际导入的碰撞体、开口和功能面。改变求解器或任务协议要另开输出目录并延续总预算。使用 gsplat 时，将 `raster_cache` 指向已验证的本机缓存，先完成冷启动编译和相机探测。

## 实验结果怎么看

- `upright / upright-1` 检查所有指定物体局部 +Z 朝上、底部位于支撑高度、已释放且稳定。`seating` 要求 `support_z_m`、`tilt_deg` 和 `clearance_m`。
- `insert / seated-inserts-1` 还需指定动态管架 `container`、管架局部 `slots_xy_m`、`rim_z_m` 和 `insertion_m`。`support_z_m` 为管底落座的局部高度。管轴须分别通过不同孔位，深度、落座、管架稳定、释放与双臂归位均需通过。新协议用于重建验证，需另行对照原任务完整评分规则。
- `sort` 配合 `sorted-baskets-1`，用 `destinations` 指定每件物体的目标筐。筐需要底面和四片斜壁碰撞体。所有物体要同时分对、获得支撑并保持稳定，夹爪释放、手臂归位。
- `hang` 配合 `threaded-loops-1`，以可自由运动的架子为 `container`。`hanging.support` 指定静态支撑物，`support_z_m` 指定桌面高度，`pegs_m` 为架子局部坐标下的挂杆端点对。用 `half_width_m` 标注孔沿局部 Y 轴的半宽，用 `xz_m` 标注负 Y 端面的凸多边形。两侧轮廓相同时可共用这一组点。轮廓不同时，另用 `positive_xz_m` 标注正 Y 端面，系统还会检查两端之间的杆轴是否穿进实体。标注都要与碰撞网格核对。不同挂杆要穿过相应环孔的两侧，架子必须承重，所有物体离桌，夹爪释放，手臂归位后持续稳定。
- 仅诊断场景使用 `diagnostic: true`。可用 `diagnostic_until_s` 从合法复位做短程关键帧检查。两种运行均不可采用。`capture_contacts: true` 保存逐点冲量，会增加内存及存储开销。
- `best_diagnostic_round` 只用于探索。`best_round` 是可采用版本，`score_best_round` 是成功场景中 SSIM 最高者。运行结束后仍需检查任务状态和物理审计。

## 角色、经验与网页

默认 `agents: null`。如已获得授权，可在调用进程内提供 `DEMO2EVAL_RESPONSES_URL`（含版本的 HTTPS 基础地址）和 `SUB2API_API_KEY`。在线模式会将选择的评审图片和提示发送给相应服务。密钥不要写入 YAML。原 CLI 模式和纹理工具仍保留。

```yaml
agents:
  transport: responses
  model: gpt-6.3-astra
  architect_effort: max
  reviewer_effort: max
  timeout_s: 480
  event_first: true
```

<a id="cache"></a>
### 区分三类复用

| 层次 | 命中条件 | 省掉什么 |
|---|---|---|
| 本地角色回执 | 同一调用目录，角色、传输、模型、强度、提示、结构、有序图片和响应哈希匹配 | 整次请求。仅确认过的回答可恢复。 |
| 测量与场景 | 测量绑定父场景、捕获、工具实现、输入和参数。场景另算完整哈希与动力学哈希。 | 重复测量或没有改变物理的重复仿真。在必要的诊断模式下规则不同。 |
| 服务端前缀 | 服务商根据实际请求前缀决定。客户端先传角色、物理字段和工具清单，再传任务、父场景，再传图像与本轮证据。特写和补证附在末尾。 | 可能减少输入计算。仍需传图、推理和输出。 |

在 `rounds/NNN/scene_architect-*/receipt.json` 查看 `provider.usage`、`first_event_s`、`first_output_s`、`elapsed_s`。只对同时有读数和输入总数的调用计算 **Σ cached_tokens / Σ input_tokens**。另报未计量数、超时数及总等待。相同 `prompt_cache_key` 无法保证命中。若首事件快但首输出慢，检查推理用量和队列。若工具很快而重放慢，单独计量启动、仿真和评分。

双指连杆的 `nominal_reset_reach` 最多列出前十二次闭爪时最近的初始物体与两指包围盒的距离下界。物体可能先被推动，距离为零也无法证明夹住。

GPU 账本不限制模型费用。使用服务商的额度控制，并在启动前限定重放轮数。

开启 `event_first` 后，物理决策会多看到一张原始复位图。上下文保留实测父场景、当前分歧、最近两次结果和至多两个相关反例。判断重复失败和选择回退父场景仍可查询更早的事实。原始证据留在本地，补证只追加新观测。

`contact-audit` 核对加载、时刻和相对运动，`collision-readback` 获取碰撞件清单或局部间隙，`control-audit` 核对实际施加目标。下面是以秒为单位的接触窗口示例。请使用录制里的真实对象和连杆名。

```json
{
  "kind": "observe",
  "evidence": "Did both fingers load before the object lost table support?",
  "trial_verdict": "unmeasured",
  "experiment": null,
  "closeups": [],
  "measurements": [{
    "tool_id": "contact-audit",
    "measurement_rounds": [1],
    "contact_window": {
      "subject": "brush", "partners": ["left/gripper_link1", "left/gripper_link2"],
      "start_s": 8.3, "end_s": 9.7, "palm_link": "left/gripper_base",
      "opening_threshold": null, "reference_axis_local": null
    }
  }]
}
```

`pad-surface` 是可选的 GPU 探针。[工具目录](../demo2eval/refinement/tools/catalog.py)列出权限与采集要求。只运行可信本地工具。环境白名单和进程组不能强制隔离文件与网络，不可信程序需要独立隔离环境。CLI 会话关闭 shell、插件和网页搜索，只有[贴图任务](../demo2eval/refinement/prompts/texture.md)能请求图像生成。托管服务将收到选定的文字和图片，使用前核对数据范围和费用。

## 空间关系与工具选择

先对照原始像素和采集时间。固定相机与腕相机都出现同方向误差时，先查共同坐标系、支撑高度和时间轴。只在腕部出现偏移时，分别看静止桌角和运动指尖。仅凭指尖无法唯一确定相机、机械臂基座和物体之间的关系。

| 需要判断 | 工具或字段 | 观察结果与约束 |
|---|---|---|
| 形状和遮挡 | `closeups` | 指定相机、原始帧号、像素框和问题。返回同一时刻的原图和重放。 |
| 标定与布局 | `camera-registration`、`planar-registration` | 前者只返回候选外参和焦距，后者检查物体在已知平面上的位置。 |
| 接触与交接 | `control-audit`、`contact-audit`、`collision-readback` | 先核实控制时间，再分别核实交出、接收两只手的双指承载区间。单指触碰不算交接。 |
| 刚体外观 | `blender-form` | 只改 GLB。另行检查碰撞包络、孔洞、质量分布和夹持。 |
| 静态高斯场 | `atlas-plan`、`background-artifact` | 前者离线检查 RGBD 包并估算上传量，后者在物理重放通过后绑定已登记的米制场。 |

在工具配置中按需声明操作。下方误差上限是示例，请根据成像条件和允许的空间误差在拟合前设定。

```yaml
actions:
  - id: wrist-check
    operation: camera-registration
    camera: cam_left_wrist
    target: station
    reference: ${project}/workbench/example/landmarks.yaml
    max_rmse_px: 10
    aim: Compare projected fingertips and table landmarks on disjoint frames.
```

按 [CameraReference](../demo2eval/domain/protocol.py) 标注全部视角，绑定录制、坐标系和每路原始文件哈希。用世界坐标或 `robot/link` 局部米制点标注 `point_m` 和对应 `pixel_xy`。每路至少两帧 `fit` 和一帧独立的 `check`。目标相机至少六个拟合点，覆盖两个空间方向。仅使用无畸变针孔相机。拟合局部平移、旋转和两轴共用的焦距比例。仅在两个分组均通过且留出误差下降时返回 `suggestion`。这仍依赖标注、时钟与运动学先验。评审若引用未展示的相机或帧，主机按证据不足处理。

毛束类表面需要为 `blender-form` 提供米制底座 STL（`mesh`）和 JSON（`reference`）。下例沿局部 +Y 排列 720 根可视细丝，`center_m` 为毛束包围盒中心。整体尺寸须匹配资产。物理上用独立的碰撞体表示有效接触面。弯曲、压缩和刚度需要另外建模。

```json
{"form":"filaments","counts":[60,12],"strands_per_tuft":6,"center_m":[0,0.02,0],"size_m":[0.10,0.04,0.02],"fiber_rgb":[0.006,0.31,0.57]}
```

在 `atlas-plan.reference` 中提供同一场景的本地 Atlas 包。模型无权提交。仅在确认数据许可和费用后，由操作者单独运行 [Atlas CLI](../demo2eval/cli/atlas.py)。高斯场须核对世界坐标、哈希、场景前景排除和遮挡边界。

<a id="isolation"></a>
### 隔离本地准备工具

在 Linux 上安装支持非特权用户命名空间的 Bubblewrap，然后给只依赖文件的工具加 `isolated: true`。下面的 YAML 是工具配置中的一项。将 `reference` 指向带有本次 episode 的本地提案。使用 `refine --tool table-finish` 时，先完成初始重放，并确认资产名是 table。

```yaml
actions:
  - id: table-finish
    operation: scene-edits
    target: table
    reference: ${project}/workbench/example/table-edit.json
    isolated: true
    auto: false
```

工作进程只读挂载系统运行库、Python 环境、软件包、当前场景及所需文件。它有独立临时目录，清空继承环境并隔离网络，只有本次输出目录可持久写入。缺少 bwrap、操作不受支持或依赖未声明都会失败，不回落到宿主执行。可用于 scene-edits、support-fit、mask-fit、fitted-visual、blender-form、blender-shell 和登记的文件式几何拟合。资源请用绝对路径。仅在信任配置与代码时使用。该模式不覆盖主进程内的数值读回、GPU 作业或模型后端。

### 解读接触读数

`early_load` 比较双指同时受力后，手掌抬高约 10 毫米时物体跟随了多少。结合支撑、受力方向和相对位姿变化判断是否滑移。插入任务还会对比离开支撑时的相对位姿与到达孔口前的实际位姿。两者都只用于诊断。先核对原片是否真的完成了指令，尤其是动作顺序和物体身份，不能从指令反推录制成功。

先看 `diagnose` 输出的 `task_components.actor_contacts.precontact_motion`。这里列出从第一帧到首次记录到机械臂接触之前，物体原点最大位移达到 1 毫米的对象。若 `first_robot_s` 为空，统计覆盖整条轨迹。`prior_contacts_s` 记录位移首次达到 1 毫米前各接触对象的首次受力时间，`load_path` 按时间列出一条可能的间接接触路径。对照原视频与支撑物的运动，区分自行滚动、被其他物体推走和任务要求的移动。接触顺序本身不能证明因果关系。该提示不参与评分。

若物体都已就位却在录制结束时失败，先查 `predicate_protocol.settling` 中的归位、松爪和连续静止时长。`diagnose` 的 `motion_window` 会从原生速度记录复核最后一段，列出超限物体和时间。若 `unchanged_pose_above_limit` 列出物体，说明整个检查窗口内位姿未动但速度读数超限。对照求解器读回值排查，不要把恒定位姿换算成零速度。

新建场景默认 `solver.stabilization: false`。低能量接触下，开启稳定化可能让位姿停止更新而速度仍非零。写出场景时会显式保存此项。读取旧 YAML 时，未写此项仍按历史默认值 `true` 处理。手写新文件时请明确指定。

`physics.linear_damping` 和 `physics.angular_damping` 可选，均从复位开始生效，省略时沿用后端默认值。调整前要有独立的运动观测，并核对加载值和自由运动衰减。

细圆柱若在 PhysX 中丢失外轮廓，可在独立初始场景中把 `collision_cooking.cylinder_sectors` 设为 64，每个原始侧面对应一个三棱柱。保留 SI 尺寸、质心和惯量。逐件检查加载结果与计算开销，部分碰撞可能回退到 CPU。

## 方法工程师与跨任务复用

[方法工程师](../demo2eval/refinement/prompts/method_engineer.md)按需运行。第一条命令会使用首个运行目录配置的模型读取不同场景的失败摘要。先核对请求的发送权限。审核草案，用登记的操作执行事先确定的验证案例，再用第二条命令核对结果。

```sh
demo2eval method RUN_A RUN_B --name recover-rim --version 1 --output draft.yaml
demo2eval method VALIDATION_A VALIDATION_B --validate draft.yaml --output reviewed.yaml
```

验证要覆盖至少两条不同示范。每条均需通过原生核验，采用的候选须与指定工具回执、父场景和任务一致，且指标达到改进要求。人工核对对照集、预算与适用范围后，通过 case 的 `methods` 显式引用复核文件。最多装入三条适用方法。保留原始运行目录与哈希。外部手写记录仍需人工核验。开源版使用已登记的实现，不自动编写或部署工具代码。

## 复核和查看结果

`verify` 要求累计前五次启动中出现完整原生成功，并且最终采用的版本也通过核验。两者可以不是同一轮。只有明确声明的工程续跑才使用 `verify --engineering`。更换输出目录不会重置录制历史。

```sh
demo2eval verify workbench/example/run
demo2eval dashboard workbench/example/run
demo2eval dashboard workbench/example/run --export workbench/review.html
```

导出完整对照视频时，`demo2eval export-video --episode EPISODE --rollout ROUND --output comparison.mp4` 默认逐帧读取所有原生机位视频，省去全量 RGB 数组。`--frames` 只用于完整帧缓存。失败轮次仅可用 `--diagnostic` 导出诊断视频，清单保留原判。

本地工作台默认显示英文，可随运行更新。通过按钮或 `?lang=en`、`?lang=zh-CN` 切换语言。导出使用新文件名，离线 HTML 内嵌校验过的对照图和结果摘要，不访问实时接口。分享前核对内容与使用权限。公开项目页独立发布。
