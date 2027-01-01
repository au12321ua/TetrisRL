# TetrisRL · 看不到下一块的俄罗斯方块 AI

[English](README.md) · [项目主页](https://au12321ua.github.io/TetrisRL/zh/) · [研究文章](docs/README.md) · [模型库](models/README.md) · [评估数据](results/README.md) · [论文](papers/README.md)

我们用自我对局训练俄罗斯方块价值网络。随着一局能玩的时间越来越长，我们开始关心两个问题。模型很少遇险时，怎样给它更多练习脱险的机会？大多数对局在测试结束时还没有出局，怎样比较两份模型？

## 观看模型

准备 Python 3.12 和 uv，克隆仓库后在根目录运行以下命令。

```sh
uv sync --locked
uv run --locked scripts/play.py --policy p030-s101-r1104-avg --height 20 --seed 900100
```

七份推理权重均随仓提供，默认在 CPU 上运行。省略 `--policy` 时使用 64 维深度重启版。[安装和复现指南](docs/reproduction.md)介绍了只安装 CPU 版依赖的方法。训练配置见[宽网络训练](docs/width-training.md)。

棋盘宽 10 列，七种方块独立等概率出现。模型只看到盘面和当前块，选定朝向与列后从顶部直落，不能预览、暂存或横移塞缝。先消行，再判断是否越过顶线。最后一步的消行也计入成绩。

## 两种网络宽度的比较

在 7、8、10、12、16 和 20 行六种棋盘上换一批来块复测后，入选的 256 维快照比 128 维快照的综合压力分高 **22.9%**（配对 95% 区间为 19.4%～26.3%）。综合分根据加权出局率计算，不能直接换算成消行增幅。两次训练都用了种子 101，更换训练种子后差距有多大仍待验证。

| 宽度和轮次 | 参数量 | 六高度综合分 | 10×20 平均寿命估计，亿块（95% 区间） |
|---|---:|---:|---:|
| [256 维 · 第 1104 轮](models/p030-s101-r1104-avg.pt) | 1,137,521 | 2.6695 | 435.3（390.4～482.0） |
| [128 维 · 第 1200 轮](models/p029-s101-r1200-avg.pt) | 292,849 | 2.1730 | 307.9（294.5～322.6） |

我们根据有限窗口内的加权出局率估计平均寿命。区间只反映抽样波动。使用 Python 和 NumPy 运行 `python scripts/recompute_width.py`，可以从[分组数据](results/network-width/README.md)复算。早期的 [64 维消行机会模型](results/p024/README.zh-CN.md)采用了不同的训练安排。

## 研究文章与论文

可以从[网络宽度与遗忘](docs/network-width.md)、[我们为什么把险局训练提前了 900 轮](docs/checkpoint-selection.md)或[四手棋的数学例子](docs/occupancy-measures.md)读起。[全部文章](docs/README.md) · [两篇英文预印本与复算](papers/README.md)

## 致谢与引用

感谢 misakamm 开源 [tetr-ai V2.0](https://github.com/misakamm/tetr-ai)。[贡献者与移植说明](docs/credits.md) · [原创代码和权重的 MIT 许可](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)

[v0.5.0 发布页](https://github.com/au12321ua/TetrisRL/releases/tag/v0.5.0)提供两份新模型的推理权重、评估复算包和 SHA-256 校验值。另见[软件引用](CITATION.cff)和[更新记录](CHANGELOG.md)。

```bibtex
@software{tetrisrl2027,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2027},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.5.0}
}
```
