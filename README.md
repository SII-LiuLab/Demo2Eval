<h1 align="center">Demo2Eval</h1>
<p align="center"><strong>From a Single Demonstration to Faithful Real-World Robot Policy Evaluation</strong></p>

<p align="center">
  Kaifeng&nbsp;Zheng<sup>1,2,*</sup> · <a href="https://melatonin-amos.github.io/">Yiyang&nbsp;Jin</a><sup>1,2,*</sup> · <a href="https://cuzyoung.github.io/ZiyangGong.github.io/">Ziyang&nbsp;Gong</a><sup>1,2</sup> · Yun&nbsp;Hong<sup>1</sup> · Guantian&nbsp;Huang<sup>1</sup> · <a href="https://yangxue.site/">Xue&nbsp;Yang</a><sup>2,†</sup> · <a href="https://minghuanliu.com/">Minghuan&nbsp;Liu</a><sup>1,†</sup><br>
  <sub><sup>1</sup> Shanghai&nbsp;Innovation&nbsp;Institute　 <sup>2</sup> Shanghai&nbsp;Jiao&nbsp;Tong&nbsp;University</sub><br>
  <sub>* Equal contribution. Listing order is random.　 †&nbsp;Corresponding&nbsp;authors.</sub>
</p>

<p align="center"><a href="https://sii-liulab.github.io/Demo2Eval/">Project</a> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2612.33436">Paper</a> &nbsp;·&nbsp; <a href="https://sii-liulab.github.io/Demo2Eval/media/video/feature-film.mp4">▶ Film</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/YiyangJin/Demo2Eval">Hugging Face</a> &nbsp;·&nbsp; <a href="docs/start.md">Guide</a> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://sii-liulab.github.io/Demo2Eval/#reconstruction"><img width="72%" src="website/public/media/build/replay.webp" alt="A reconstructed YAM workcell with two arms, four bottles and the recorded paths to the bucket"></a>
</p>

Demo2Eval reconstructs an interactive Isaac Sim task from one robot demonstration. [Replay the recorded motion](https://sii-liulab.github.io/Demo2Eval/#reconstruction) to check contact, then evaluate a policy in the same scene under synchronous and asynchronous execution.

Our dataset on [Hugging Face](https://huggingface.co/datasets/YiyangJin/Demo2Eval) includes real-world demonstrations, layouts, and reconstructed scenes for five YAM tasks. Use the same layouts to compare policy checkpoints. The full set of post-training demonstrations is coming soon.

<table>
  <tr>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/scale.mp4"><img width="100%" src="website/public/media/editorial/scale-small.webp" alt="A robot demonstration with four simulated tasks"><br><strong>Real robot trials</strong></a></td>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/reconstruction.mp4"><img width="100%" src="website/public/media/editorial/reconstruction-small.webp" alt="Reconstructed bottle scene and arm trajectories"><br><strong>Scene reconstruction</strong></a></td>
    <td align="center" width="33%"><a href="https://sii-liulab.github.io/Demo2Eval/media/video/timing.mp4"><img width="100%" src="website/public/media/editorial/timing-small.webp" alt="The same conveyor task on the robot and in simulation"><br><strong>Policy timing</strong></a></td>
  </tr>
</table>

<a id="start-on-cpu"></a>

## Quick start

On Linux, install Git, [uv](https://docs.astral.sh/uv/), FFmpeg and ffprobe. The [example](examples/offline.py) generates its own recording and runs without a GPU, robot or model account.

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

Open `workbench/first/preview.glb` in a 3D viewer to see two blocks. Check `ingest.json` in the same directory for one arm and 24 overhead frames. To run the example again, set `DEMO` to a fresh directory.

## Use your own demonstration

You can reconstruct a scene from a single demonstration. Comparing demonstrations with different object poses and grasps can help you refine object geometry and contact points.

Demo2Eval accepts DROID raw, RoboDojo HDF5 and NPY/MP4 recordings. [Configure your recording and robot](docs/start.md#recording), then create a scene draft on CPU.

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --output workbench/draft
```

Check joint order and camera timestamps in `workbench/draft/intake.json`. Fill in metric geometry, camera poses and task criteria in `scene.draft.yaml`.

1. [Replay the demonstration](docs/start.md#replay) · Install [Isaac Sim and RoboDojo](docs/setup.md#native-runtime), bind the scene and run preflight.
2. [Refine the scene](docs/refinement.md) · Compare the recording with the contact traces, then [verify the selected replay](docs/start.md#verdict).
3. [Evaluate a policy](docs/guide.md#run-a-closed-loop-policy) · Run synchronous and asynchronous trials with the same scene and reset.

## Citation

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

[Adapter interfaces](docs/guide.md#adapter-interfaces) · [Apache-2.0](LICENSE) · [Third-party notices](NOTICE)
