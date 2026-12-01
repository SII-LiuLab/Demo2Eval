# Working in Demo2Eval

[Setup](docs/setup.md) · [User guide](docs/guide.md) · [环境安装](docs/setup.zh-CN.md) · [使用指南](docs/guide.zh-CN.md)

- Reproduce the issue from the root. Start with `uv run --no-sync demo2eval doctor` and the closest runnable example. Use `refine --check` for case bindings and `doctor --async-config` for controller imports.
- Keep recordings, generated assets, checkpoints and run outputs under ignored local paths. Put machine bindings in `configs/local.yaml`. Use checked-in templates, the lockfiles and the recorded Git submodules for portable examples.
- For policy-clock comparisons, pair the scene, reset, predicate, endpoint, seed, Serial/Direct and station profile. Check both the task result and the corresponding timing audit. Preserve achieved-motion replay when changing the policy controller.
- Use the smallest relevant tests. A contribution that changes native behavior should include a native verification or report its validation boundary. Use Conventional Commit subjects such as `fix(runtime): …` and `docs(setup): …`.

中文入口见上方链接。先检查环境与用例绑定，按需安装子模块。机器路径与私有资产只放本地；比较策略时保持同一套控制并核对原生时序。提交主题采用 Conventional Commits。
