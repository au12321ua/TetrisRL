# TetrisRL

[English](README.md) | **简体中文**

[![tests](https://github.com/au12321ua/TetrisRL/actions/workflows/test.yml/badge.svg)](https://github.com/au12321ua/TetrisRL/actions/workflows/test.yml)

用自玩训练的俄罗斯方块价值网络，在相同的发块序列上与手工调参的 tetr-ai V2.0 启发式策略对比。仓库包含游戏引擎、训练与评估代码、发布的模型权重和逐局评估数据。

这里的设定比现代俄罗斯方块更窄。两种策略都只能看到棋盘和当前块，没有下一块预览，也没有暂存（hold）。方块从顶部直接落下，不能侧滑或塞缝。七种方块独立、均匀地随机发放。

![价值网络（左）与 tetr-ai V2.0（右）在同一发块序列上对局](docs/media/head-to-head.gif)

## 结果速览

- **10×10 棋盘：** 网络的平均消行是 tetr-ai 的 **6.4 倍**（128 局配对，每局上限 30 万块）。
- **10×20 棋盘：** 长局计算开销大，只测了 **10 个种子**，每局上限 3000 万块。网络 10 局中有 8 局活到上限，tetr-ai 10 局全部活到上限。在这个小样本上，**网络不如 tetr-ai 稳定**。
- **10×20 上没有详细测试数据。** 除这 10 局长局外，只有一组 100 局、每局上限 10 万块的评估，两种策略全部活到上限。

## 快速开始

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。演示用 CPU 即可运行，左右两盘接收同一串方块。

```bash
uv sync --locked
uv run scripts/play.py --policy both --seed 900100     # 打开窗口观看
uv run scripts/play.py --policy both --seed 900100 --max-pieces 56 --gif out/demo.gif   # 无桌面环境时导出 GIF
```

> [!NOTE]
> 在 Linux 和 Windows 上，锁文件会安装 CUDA 12.8 版 PyTorch，体积有数 GB，CPU 演示也不例外。只用 CPU 的话可以不走锁文件：
> `uv venv && uv pip install --torch-backend cpu -e .`

## 评估

表中每组的两种策略使用相同的发块种子，每局都从空盘开始。活到上限的局按当时成绩计入，完整寿命未知，因此平均值是下界。消行在越界判定之前结算，所以靠消行把露出顶线的格子救回来，这一局可以继续。

| 棋盘、每局上限 | 策略 | 局数 | 平均消行 ± 标准误 | 中位消行 | 达到上限 |
|---|---|---:|---:|---:|---:|
| 10×10，30 万块 | 价值网络 | 128 | 61,927 ± 3,797 | 51,404 | 32/128 |
| 10×10，30 万块 | tetr-ai V2.0 | 128 | 9,650 ± 828 | 7,007 | 0/128 |
| 10×20，10 万块 | 价值网络 | 100 | 39,998 ± 0.1 | 39,998 | 100/100 |
| 10×20，10 万块 | tetr-ai V2.0 | 100 | 39,998 ± 0.1 | 39,998 | 100/100 |
| 10×20，3000 万块 | 价值网络 | 10 | 9,861,737 ± 1,427,660 | 11,999,998 | 8/10 |
| 10×20，3000 万块 | tetr-ai V2.0 | 10 | 11,999,997 ± 0.6 | 11,999,998 | 10/10 |

**为什么以 10×10 为主要基准。** 在标准 10×20 棋盘上，两种策略在可承受的上限内几乎都不会死，短评估区分不出强弱。矮棋盘让对局在 30 万块内结束，差距才能体现出来。10×10 上配对消行差为 +52,277 行，bootstrap 95% 区间为 +44,754～+59,765。

**10×20 数据能说明什么、不能说明什么。** 网络在 10 局长局中有 2 局死亡，分别在第 196 万块和第 459 万块。tetr-ai 在这两条序列上都活到了上限。10 局不足以估计失败率，10×20 上也没有更多评估。

**其他局限。** 所有结果来自同一个训练种子的一次训练。tetr-ai 的成绩来自本项目的移植版在本引擎规则下的实测（见[致谢](#致谢)），不是上游实现的成绩。

```bash
# CPU 短评估
uv run scripts/evaluate.py --policy both --preset quick --output out/quick.json

# 完整 10×10 评估（耗时较长，需要 NVIDIA GPU）
uv run scripts/evaluate.py --policy both --preset h10 --device cuda --output out/h10.json

# 从存档的逐局数据复算上表全部数字（只需 NumPy）
uv run scripts/recompute_results.py
```

详见：[技术报告](docs/technical-report.md) · [逐局数据](results/README.md)

## 方法

网络对每个候选落点落子后的棋盘评分，估计此后的折扣消行数。对局时，它评估当前块所有合法的直落位置，选分数最高的一个。训练在自玩数据上做一步拟合价值迭代（fitted value iteration），每个棋盘的目标对七种可能的下一块取平均。输入是棋盘加上十项手工几何特征，其中七项来自 tetr-ai 的评分项。模型是小型 CNN 加自注意力，共 79,345 个参数，约 324 KiB。

发布的权重是训练 1200 轮后的参数平均快照。训练使用六种棋盘高度（7～20），在单张 RTX 4090 上用时 7 小时 42 分钟。

```bash
# CPU 小规模训练：验证采样、更新到保存的完整流程
uv run scripts/train.py --smoke --output-dir out/smoke

# 用发布模型的配置完整训练（Linux、CUDA、支持 C++17 的 g++）
uv run scripts/train.py --output-dir out/train
```

运行测试：`uv run pytest -q`。

## 目录结构

```text
tetrisrl/          Python 包
  game/            引擎、规则、Gymnasium 环境
  learning/        价值网络、训练循环、自玩
  baselines/       tetr-ai V2.0 移植（Python 参考实现）
  native/          C++ 候选生成与 tetr-ai 移植，首次使用时用 g++ 编译
  release.py       加载发布模型，供对局和评估使用
scripts/           对局、评估、训练、复算
configs/           训练配置
models/            发布权重与 index.json（SHA-256、配置、报告）
results/           存档的逐局结果与评估协议
docs/              技术报告、致谢、媒体文件
tests/             pytest 测试
```

## 致谢

感谢 misakamm（御坂美琴）公开 [tetr-ai](https://github.com/misakamm/tetr-ai)。TetrisRL 移植了它 V2.0 版只看当前块的启发式评分，有 Python 和 C++ 两个实现，用作上文的对比基线。本项目还借用了它的若干棋盘特征，并在计算训练目标时用它筛选候选落点。移植范围和研究背景见[致谢与来源](docs/credits.md)。

## 引用

如果使用了本项目，请引用：

```bibtex
@software{tetrisrl2026,
  author = {au12321ua},
  title  = {TetrisRL: a self-play value network for straight-drop Tetris},
  year   = {2026},
  url    = {https://github.com/au12321ua/TetrisRL},
  version = {0.1.0}
}
```

## 许可

原创代码和发布的权重采用 MIT 许可（[LICENSE](LICENSE)）。tetr-ai 移植部分保留上游作者的版权和 MIT 许可声明（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
