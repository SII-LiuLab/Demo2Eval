<h1 align="center">Demo2Eval</h1>
<p align="center"><strong>From a Single Demonstration to Faithful Real-World Robot Policy Evaluation</strong></p>

<p align="center">
  Kaifeng&nbsp;Zheng<sup>1,2,*</sup> · <a href="https://melatonin-amos.github.io/">Yiyang&nbsp;Jin</a><sup>1,2,*</sup> · <a href="https://cuzyoung.github.io/ZiyangGong.github.io/">Ziyang&nbsp;Gong</a><sup>1,2</sup> · Yun&nbsp;Hong<sup>1</sup> · Guantian&nbsp;Huang<sup>1</sup> · <a href="https://yangxue.site/">Xue&nbsp;Yang</a><sup>2,†</sup> · <a href="https://minghuanliu.com/">Minghuan&nbsp;Liu</a><sup>1,†</sup><br>
  <sub><sup>1</sup> Shanghai&nbsp;Innovation&nbsp;Institute　 <sup>2</sup> Shanghai&nbsp;Jiao&nbsp;Tong&nbsp;University</sub><br>
  <sub>* 同等贡献，署名顺序随机。　 †&nbsp;通讯作者。</sub>
</p>

<p align="center"><a href="https://sii-liulab.github.io/Demo2Eval/">项目主页</a> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2612.33436">论文</a> &nbsp;·&nbsp; <a href="https://sii-liulab.github.io/Demo2Eval/media/video/feature-film.mp4">▶ 影片</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/YiyangJin/Demo2Eval">Hugging Face</a> &nbsp;·&nbsp; <a href="docs/start.zh-CN.md">指南</a> &nbsp;·&nbsp; <a href="README.md">English</a></p>

<p align="center">
  <a href="https://sii-liulab.github.io/Demo2Eval/#reconstruction"><img width="72%" src="website/public/media/build/replay.webp" alt="重建的 YAM 双臂工作台、四只瓶子与通向桶口的示范轨迹"></a>
</p>

Demo2Eval 从一条机器人示范重建可交互的 Isaac Sim 任务。你可以[重放实测轨迹](https://sii-liulab.github.io/Demo2Eval/#reconstruction)检查接触，再用同一场景比较策略在同步和异步模式下的表现。

我们在 [Hugging Face](https://huggingface.co/datasets/YiyangJin/Demo2Eval) 上提供五项 YAM 任务的真机示范、场景布局和重建场景，方便在相同布局下比较不同版本的策略。完整的后训练示范集即将发布。

<table>
  <tr>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/scale.mp4"><img width="100%" src="website/public/media/editorial/scale-small.webp" alt="真机示范与四个仿真任务"><br><strong>真机试验</strong></a></td>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/reconstruction.mp4"><img width="100%" src="website/public/media/editorial/reconstruction-small.webp" alt="放瓶场景与重建的机械臂轨迹"><br><strong>场景重建</strong></a></td>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/timing.mp4"><img width="100%" src="website/public/media/editorial/timing-small.webp" alt="真机和仿真中的同一传送带任务"><br><strong>策略时序</strong></a></td>
  </tr>
</table>

<a id="从-cpu-示例开始"></a>

## 快速开始

在 Linux 上安装 Git、[uv](https://docs.astral.sh/uv/)、FFmpeg 和 ffprobe。[示例](examples/offline.py)会生成合成录制，无需 GPU、机器人或模型账号。

```bash
git clone --depth 1 https://github.com/SII-LiuLab/Demo2Eval.git
cd Demo2Eval
uv sync --python 3.11 --locked --extra vision
uv run --no-sync demo2eval doctor

DEMO=workbench/first
uv run --no-sync python examples/offline.py "$DEMO"
uv run --no-sync demo2eval adapt "$DEMO/mapping.yaml" --output "$DEMO/synthetic"
uv run --no-sync demo2eval ingest "$DEMO/synthetic" \
  --replay-source state --output "$DEMO/ingest.json"
```

用三维查看器打开 `workbench/first/preview.glb`，应能看到两块积木。检查同目录的 `ingest.json`，其中应有一只机械臂和 24 帧顶视图。再次运行时，请将 `DEMO` 设为新目录。

## 使用自己的示范

一条示范即可重建场景。若有更多示范，可对照不同的物体姿态和抓取方式，进一步校准物体的几何形状和接触位置。

支持 DROID raw、RoboDojo HDF5 和 NPY/MP4。[配置录制与本体](docs/start.zh-CN.md#recording)后，在 CPU 上生成场景草案。

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --output workbench/draft
```

打开 `workbench/draft/intake.json` 核对关节顺序和相机时间戳。补齐 `scene.draft.yaml` 中的米制几何、相机位姿和任务判据。

1. [重放示范](docs/start.zh-CN.md#replay) · 安装 [Isaac Sim 和 RoboDojo](docs/setup.zh-CN.md#原生环境)，绑定场景并运行预检。
2. [检查并改进场景](docs/refinement.zh-CN.md) · 对照原片和接触记录，选定版本后[核验重放](docs/start.zh-CN.md#verdict)。
3. [评测策略](docs/guide.zh-CN.md#运行闭环策略) · 在同一场景和初态下，分别运行同步与异步评测。

## 引用

```bibtex
@misc{zheng2026demo2evalsingledemonstrationfaithful,
      title={Demo2Eval: From a Single Demonstration to Faithful Real-World Robot Policy Evaluation},
      author={Kaifeng Zheng and Yiyang Jin and Ziyang Gong and Yun Hong and Guantian Huang and Xue Yang and Minghuan Liu},
      year={2026},
      eprint={2612.33436},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.33436},
}
```

[适配器接口](docs/guide.zh-CN.md#适配器接口) · [Apache-2.0](LICENSE) · [第三方说明](NOTICE)
