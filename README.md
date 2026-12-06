# TetrisRL

用自玩训练俄罗斯方块 AI，在相同的发块序列上比较策略。这里提供游戏引擎、可运行的训练和评估代码，以及各条路线选定的模型权重。

![P-013 棋盘价值网络与 tetr-ai V2.0 在相同发块序列上的逐步对局](docs/media/head-to-head.gif)

## 先看一局

在仓库根目录用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 安装。下列演示使用 CPU，窗口左、右两盘接收同一串方块。无桌面环境时可以直接导出 GIF。

```bash
uv sync --locked
uv run scripts/play.py --policy both --seed 900100
uv run scripts/play.py --policy both --seed 900100 --max-pieces 56 --fps 8 --gif out/paired.gif
```

## 发布模型

| 模型 | 权重 ID | 训练种子 / 轮次 | 选择依据 |
|---|---|---|---|
| P-013 · 棋盘价值网络 | `p013-s101-r1200-avg` | 101 / 1200，参数平均 | 首发推荐。已测快照中 10×10 平均消行最高，另有 10×20 配对长局记录。 |

模型 ID 固定指向一份权重。索引记录默认推荐项、各权重的 SHA-256、配置及技术报告。后续路线沿用自己的编号；评估时可用精确 ID 指定网络。P-013 包含 79,345 个可训练参数，权重约 324 KiB，随仓分发。[模型索引](models/index.json) · [P-013 权重](models/p013-s101-r1200-avg.pt)

## 评估成绩

两种策略都只看当前块和可见棋盘，从顶部选择直落位置，方块独立均匀采样。`project_rules_v2` 从隐藏区出生，锁定后先消行再判越界。每组使用相同种子配对。

| 棋盘、每局上限 | 策略 | 局数 | 上限内平均消行 ± 标准误 | 中位消行 | 达到上限 |
|---|---|---:|---:|---:|---:|
| 10×10，30 万块 | P-013 | 128 | 61,927 ± 3,797 | 51,404 | 32/128 |
| 10×10，30 万块 | tetr-ai V2.0 移植版 | 128 | 9,650 ± 828 | 7,007 | 0/128 |
| 10×20，3000 万块 | P-013 | 10 | 9,861,737 ± 1,427,660 | 11,999,998 | 8/10 |
| 10×20，3000 万块 | tetr-ai V2.0 移植版 | 10 | 11,999,997 ± 0.63 | 11,999,998 | 10/10 |

在这批 10×10 棋局中，P-013 的平均消行是 tetr-ai 的 **6.42 倍**。这些发块种子也用于比较同一训练轨迹上的快照，标准误按评估局计算。10×20 长局里，tetr-ai 在全部十局活到上限。达到上限的局按当时成绩计入，其完整寿命未知。[技术报告](docs/p013-technical-report.md) · [逐局数据与复算方法](results/README.md)

```bash
# 短评估，CPU 即可
uv run scripts/evaluate.py --policy both --preset quick --output out/quick.json

# 10×10 正式口径，需要较长时间；此命令使用 NVIDIA GPU
uv run scripts/evaluate.py --policy both --preset p013-h10 --device cuda --output out/p013-h10.json
```

## 训练

P-013 对落子后的棋盘估计未来折扣消行。训练时对七种可能来块计算期望目标；对局时用当前块的全部合法落点评分。首发权重在六种棋盘高度上训练，单张 RTX 4090 用时 7 小时 42 分钟。

```bash
# 小规模 CPU 训练，验证从采样、更新到保存模型的流程
uv run scripts/train.py --smoke --output-dir out/smoke
uv run scripts/evaluate.py --checkpoint out/smoke/run.snapshots/average-000002.pt --preset quick --output out/smoke-eval.json

# 使用发布模型的训练配置，从头训练 1200 轮
uv run scripts/train.py --config configs/p013.json --output-dir out/p013
```

训练配置按 Linux、NVIDIA CUDA 和可用的 C++17 编译器 `g++` 编写。锁文件在 Linux/Windows 上使用 PyTorch 的 CUDA 12.8 发行包，CPU 演示也使用这一依赖。工程检查可运行 `uv run pytest -q`。[完整配置](configs/p013.json) · [技术报告与复现范围](docs/p013-technical-report.md)

## tetr-ai 与项目来源

感谢御坂美琴（misakamm）公开 **tetr-ai V2.0**。TetrisRL 移植了它只看当前块的整数评分和固定权重，提供独立可玩的 `tetr-ai-v2` 策略、Python 参考实现和 C++ 实现。P-013 的十项几何输入中，七项能表达上游评分的盘面部分。计算训练目标时，tetr-ai 还为每种来块筛出最多八个落点供目标网络评估。上表的成绩来自移植策略在本项目引擎下的实测。[tetr-ai 原项目](https://github.com/misakamm/tetr-ai) · [移植范围与研究来源](docs/credits.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

## 许可

TetrisRL 原创代码和随仓发布的 P-013 权重均采用 MIT 许可。tetr-ai 移植代码保留上游作者的版权与 MIT 许可声明。[项目许可](LICENSE) · [第三方版权声明](THIRD_PARTY_NOTICES.md)
