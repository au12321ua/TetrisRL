# TetrisRL · 无预览的俄罗斯方块 AI

[项目主页](https://au12321ua.github.io/TetrisRL/zh/) · [论文预印本](https://doi.org/10.5281/zenodo.25405006) · [IID 俄罗斯方块 AI 基准测试](https://au12321ua.github.io/TetrisRL/zh/benchmark/) · [English](README.md)

在 **10×20 棋盘、IID 等概率发块、无预览、无暂存、顶部直落**的规则下，我们用[前向通量采样](docs/h20-lifetime.md)估计，TetrisRL 第 1500 轮发行模型**平均每局消行 18.17 亿行**（95% 区间 13.86～23.83 亿行）。同一套规则下，我们移植的 tetr-ai V2.0 [直接玩完 250 局](results/h20-lifetime/tetr-ai-direct.csv)，平均每局消行 **2.784 亿行**。

我们用自我对局训练神经网络，让它专门练习堆高后如何脱险。你可以[逐步回放一段险局](https://au12321ua.github.io/TetrisRL/zh/#replay)、[观看双方对局](#观看对局)、[下载模型](models/p020-s101-r1500-avg.pt)，也可以[复算成绩](#复算成绩与训练模型)。

## P-024 · 一局能玩几十亿手，怎么从 55 份模型里选一份？

同样两份模型，在高 20 的棋盘上初筛，1326 的加权分数是 1422 的 **2.054 倍**。换一批题，差距缩到 **1.343 倍**。一次短测究竟能看出多少？

- [六高度加权评估](results/p024/README.zh-CN.md)给险盘和连续四手难接的来块更多试验次数，再按概率计分。公开 [324 套日程对照](results/p024/diagnostics/README.md)和 [5,080 条分组记录](results/p024/data.md)，可以从初筛一路复算到最终选择。
- [第 1326 轮研究模型](models/p024-s101-r1326-avg.pt)只看走完这步留下的棋盘，计算有几种块下一手能消行并存活。[四种线性策略的对照](results/p024/controls/README.md)展示了只加一项和联合调权的差别。

最终 1326 的综合分比 1314 高 **0.76%**，配对比值为 1.0076，95% 区间为 0.9842～1.0319。新模型还没有独立整局寿命估计，首页基准和默认模型保持不变。

```bash
python scripts/recompute_p024.py
uv run --locked scripts/play.py --policy p024-s101-r1326-avg --height 10 --device cpu
```

## 论文实验 · 第 1500 轮的三种续训方式

三份模型都从第 1200 轮的同一断点继续训练 300 轮。点击模型名下载权重。

| 模型 | 高 20 的训练起点 | 10×20 估计平均寿命，亿块（95% 区间） |
|---|---|---:|
| [A · 常规续训](models/p013-s101-r1500-avg.pt) | 42 路常规自玩 | 2.21（1.83～2.66） |
| [B · 简单重启](models/p025-s101-r1500-avg.pt) | 其中 4 路从均高首次上穿 8 的盘面开始 | 30.04（24.33～37.08） |
| [C · 深度重启](models/p020-s101-r1500-avg.pt) | 其中 4 路从均高 12、14、16 的盘面开始 | 47.51（38.88～58.05） |

B 的估计寿命是 A 的 **13.61 倍**，C 是 B 的 **1.58 倍**。让 B 和 C 接手来自 A、C 的相同均高 12 入口，按两种来源的风险比取几何平均，C 在脱险前出局的风险比 B 低 **60.7%**。结果限于一个训练种子。C 仍是默认模型，论文用了独立的评估随机流，因此与本页开头的基准估计略有不同。

用 `python scripts/recompute_paper.py` 从计数复算，或用 `uv run --locked scripts/play.py --policy p025-s101-r1500-avg --device cpu` 观看 B。[论文数据、训练与评估命令](results/paper/README.md#中文说明)

## 游戏规则

- 棋盘宽 10 列。原版基准使用 10 行和 20 行，P-024 另测 7、8、12、16 行。顶线上方另有 4 行隐藏空间，供新方块出生。
- 每次独立随机发块，七种形状出现的概率各为 1/7。双方只能看到可见棋盘和当前块，不能预览下一块，也不能暂存。
- 每步先选定朝向和列，再从棋盘上方垂直落下，第一次碰到底部或已有积木就锁定。下落途中不能转向或横移塞缝。
- **先消行，再判负。** 方块锁定后，所有满行同时消除，上方格子随整行下移，顶线外的格子也一起下移。此时只要还有一格在顶线外，对局就结束。最后一步消掉的行照常计入成绩。

例如，方块锁定时最高一格超出顶线一行，消一行就能把它拉回棋盘，继续游戏。如果超出两行，只消一行仍会出局，这一行也计入成绩。

## 原版基准与默认模型

我们用一个结合卷积和 Transformer 的小型价值网络，评估当前块每种落法留下的棋盘。模型把当步消行数和未来消行的折扣估值相加，选择得分最高的落点。

两版模型都有 79,345 个参数。第一版在六种高度上自玩训练了 1200 轮。接下来 300 轮，10×20 棋盘上同时进行的 42 路自玩中，有 4 路专门从实战中收集的险局开始，其余 38 路照常自玩。

| 策略 | 10×10 平均消行 ± 标准误 | 消行中位数 | 10×20 平均寿命（亿块，95% 区间） |
|---|---:|---:|---:|
| 第 1500 轮 · 加入险局训练 | 76,951 ± 5,295 | 60,495.5 | **45.44**（34.65～59.58） |
| 第 1200 轮 · 原始模型 | 78,546 ± 7,301 | 52,308 | 2.364（2.196～2.544） |
| tetr-ai V2.0 · 启发式策略 | 8,450 ± 270 | 5,956.5 | 6.961（6.145～7.776） |

**10×10** 上，两个模型用相同的 128 条发块序列逐局对照，tetr-ai 另用 1,000 局作独立参照。全部自然出局，截断率为 0。第 1500 轮与第 1200 轮的平均消行之比为 0.980（95% 区间 0.784～1.234），现有样本仍不能排除新版退步。

**10×20** 上，寿命指从空盘开始到出局总共落下的方块数。我们先测棋盘平均多久会堆高一次，再从这些局面换不同的后续方块反复续玩，估计有多少次无法脱险。第 1500 轮和第 1200 轮分别用了 32 组和 224 组独立样本。tetr-ai 的均值来自直接打到出局的 250 局。

**从块数换算消行数。** 每块增加四格，每消一行移除十格，平均寿命乘以 0.4 就能近似得到平均消行数。终局残留含越界格在内最多 204 格，因此换算最多高估 20.4 行，主要不确定性来自寿命估计。tetr-ai 移植版用逐局记录里的实际消行数。上游原版先判越界再消行，其自报成绩对应另一套规则。

第 1500 轮四槽模型的估计平均寿命是原模型的 **19.22 倍**（95% 区间 14.53～25.43），是 tetr-ai 直接长测均值的 **6.53 倍**（4.87～8.75）。主要改善在于棋盘堆高后更常脱险。两份模型来自同一个训练种子，区间只反映评估抽样误差。

**模型下载。** 默认使用[第 1500 轮权重](models/p020-s101-r1500-avg.pt)。仓内也保留了[第 1200 轮权重](models/p013-s101-r1200-avg.pt)，用 `--policy p013-s101-r1200-avg` 即可指定。两份都是参数平均快照。[模型标识和 SHA-256 校验值](models/index.json) · [v0.4.0 更新说明](CHANGELOG.md)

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

**论文预印本** · Xingyao Huang (2026). [Learning to Recover in Tetris via Rare-Event Sampling](https://zenodo.org/records/25405006). Zenodo · CC BY 4.0

论文比较常规续训、简单重启和深度重启。上文的 19.22 倍比较的是第 1500 轮和第 1200 轮。[复算指南](results/paper/README.md)列出了归档范围和限制。

```bibtex
@misc{huang2026recover,
  author = {Huang, Xingyao},
  title  = {Learning to Recover in {Tetris} via Rare-Event Sampling},
  year   = {2026},
  note   = {Zenodo preprint},
  doi    = {10.5281/zenodo.25405006},
  url    = {https://doi.org/10.5281/zenodo.25405006}
}
```

**软件** · 引用时请注明使用的版本和模型标识。见 [CITATION.cff](CITATION.cff) 或[首发版 v0.1.0](https://github.com/au12321ua/TetrisRL/releases/tag/v0.1.0)。

```bibtex
@software{tetrisrl2026,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2026},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.4.0}
}
```

原创代码和发布的权重采用 [MIT 许可](LICENSE)，移植部分保留 [tetr-ai 的版权和 MIT 声明](THIRD_PARTY_NOTICES.md)。
