# TetrisRL

[English](README.md)

我们实现了一个俄罗斯方块引擎，用自我对局训练神经网络，让它在一局中尽可能多地消行。同一份权重可以在不同高度的棋盘上玩。我们还开发了评估和训练工具，用来估计模型在超长对局中平均能放多少块，并让它专门练习棋盘堆高后如何脱险。

我们移植了 misakamm 开源的 tetr-ai V2.0 作为对照。你可以观看它和神经网络在相同发块顺序下对局，也可以自己训练模型，用仓库里的逐局记录和评估数据复算成绩。

## 游戏规则

- 棋盘宽 10 列。这里展示可见高度为 10 行和 20 行的成绩。顶线上方另有 4 行隐藏空间，供新方块出生。
- 每次独立随机发块，七种形状出现的概率各为 1/7。双方只能看到可见棋盘和当前块，不能预览下一块，也不能暂存。
- 每步先选定朝向和列，再从棋盘上方垂直落下，第一次碰到底部或已有积木就锁定。下落途中不能转向或横移塞缝。
- **先消行，再判负。** 方块锁定后，所有满行同时消除，上方格子随整行下移，顶线外的格子也一起下移。此时只要还有一格在顶线外，对局就结束。最后一步消掉的行照常计入成绩。

例如，方块锁定时最高一格超出顶线一行，消一行就能把它拉回棋盘，继续游戏。如果超出两行，只消一行仍会出局，这一行也计入成绩。

## 模型与成绩

我们用一个结合卷积和 Transformer 的小型价值网络，评估当前块每种落法留下的棋盘。模型把当步消行数和未来消行的折扣估值相加，选择得分最高的落点。

两版模型都有 79,345 个参数。第一版在六种高度上自玩训练了 1200 轮。接下来 300 轮，10×20 棋盘上同时进行的 42 路自玩中，有 4 路专门从实战中收集的险局开始，其余 38 路照常自玩。

| 策略 | 10×10 平均消行 ± 标准误 | 消行中位数 | 10×20 平均寿命（亿块，95% 区间） |
|---|---:|---:|---:|
| 第 1500 轮 · 加入险局训练 | 76,951 ± 5,295 | 60,495.5 | **45.44**（34.65～59.58） |
| 第 1200 轮 · 原始模型 | 78,546 ± 7,301 | 52,308 | 2.364（2.196～2.544） |
| tetr-ai V2.0 · 启发式策略 | 8,450 ± 270 | 5,956.5 | 6.961（6.145～7.776） |

**10×10** 上，两个模型用相同的 128 条发块序列逐局对照，tetr-ai 另用 1,000 局作独立参照。全部自然出局，截断率为 0。第 1500 轮与第 1200 轮的平均消行之比为 0.980（95% 区间 0.784～1.234），现有样本仍不能排除新版退步。

**10×20** 上，寿命指从空盘开始到出局总共落下的方块数。我们先测棋盘平均多久会堆高一次，再从这些局面换不同的后续方块反复续玩，估计有多少次无法脱险。第 1500 轮和第 1200 轮分别用了 32 组和 224 组独立样本。tetr-ai 的均值来自直接打到出局的 250 局。

新模型的估计平均寿命是原模型的 **19.22 倍**（95% 区间 14.53～25.43），是 tetr-ai 直接长测均值的 **6.53 倍**（4.87～8.75）。主要改善在于棋盘堆高后更常脱险。两份模型来自同一个训练种子，区间只反映评估抽样误差。

**模型下载。** 默认使用[第 1500 轮权重](models/p020-s101-r1500-avg.pt)。仓内也保留了[第 1200 轮权重](models/p013-s101-r1200-avg.pt)，用 `--policy p013-s101-r1200-avg` 即可指定。两份都是参数平均快照。[模型标识和 SHA-256 校验值](models/index.json) · [v0.2.0 更新说明](CHANGELOG.md)

想了解模型是怎么练出来的，可以从这三篇文章读起。

- [首版技术报告 · 棋盘价值网络](docs/technical-report.md)介绍第 1200 轮模型怎样给落点评分，以及第一批限长对局的成绩。
- [棋盘快满了，俄罗斯方块 AI 还能救回来吗？](docs/recovery-training.md)从同一块 J 的两种放法说起，讲我们为什么让四路自玩专练险局。
- [一局俄罗斯方块能玩多久？](docs/h20-lifetime.md)用一组真实计数，演示如何从险局续玩估计平均寿命。

## 观看对局

![左侧是第 1500 轮模型，右侧是 tetr-ai V2.0，双方在 10×10 棋盘上使用相同的 56 个方块](docs/media/head-to-head.gif)

左侧为第 1500 轮模型，右侧为 tetr-ai V2.0。双方在 10×10 棋盘上使用同一条发块序列的前 56 块（种子 900100）。动图用来观察落子方式，表中成绩来自单独的评估。

克隆仓库并准备好 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录运行下列命令即可用 CPU 观战。按**空格**暂停，按 **R** 重开。

```bash
uv run --locked scripts/play.py --policy both --device cpu --seed 900100
```

Linux 和 Windows 上的锁文件默认安装 CUDA 版 PyTorch。只需 CPU 时，依次执行 `uv venv` 和 `uv pip install --torch-backend cpu --no-sources -e .`，后续把 `uv run --locked` 换成 `uv run --no-sync`。没有图形界面时，在观战命令末尾加 `--max-pieces 56 --gif out/demo.gif` 即可导出动图。

## 复算成绩与训练模型

只需 Python 和 NumPy，在仓库根目录运行 `python scripts/recompute.py` 即可复算。加 `--json` 可查看各项对照。[评估数据](results/README.md)包含完整对局、长局计数、固定盘面续玩结果和训练记录。

```bash
uv run --locked scripts/train.py --smoke --output-dir out/smoke
uv run --locked scripts/train.py --config configs/p013.json --output-dir out/base
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --output-dir out/recovery
```

第一条命令只在 CPU 上试跑两小轮。后两条用于正式训练，需要 Linux、CUDA 和支持 C++17 的编译器。险局续训从你自己生成的完整训练断点分叉。随仓的推理权重不含优化器和回放缓冲区。

[安装与复现指南](docs/reproduction.md) · [模型索引](models/index.json)

## 致谢、引用与许可

感谢 misakamm 开源 [tetr-ai V2.0](https://github.com/misakamm/tetr-ai)。我们把它移植到上面的规则下，也用它的评分为训练目标筛选落点，并沿用了部分棋盘特征。详见[项目贡献者、致谢与移植说明](docs/credits.md)。

引用时请注明使用的版本和模型标识。见 [CITATION.cff](CITATION.cff) 或[首发版 v0.1.0](https://github.com/au12321ua/TetrisRL/releases/tag/v0.1.0)。

```bibtex
@software{tetrisrl2026,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2026},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.2.0}
}
```

原创代码和发布的权重采用 [MIT 许可](LICENSE)，移植部分保留 [tetr-ai 的版权和 MIT 声明](THIRD_PARTY_NOTICES.md)。
