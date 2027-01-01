# 128 维和 256 维网络的训练方法

We trained the 128D and 256D networks independently. The commands below recreate the two-stage training recipe using the bundled restart pools. For inference, see the [model library](../models/README.md). To check the published numbers without training, use the [grouped measurements](../results/network-width/README.md). The original optimizer, replay and environment states are not included.

## 网络和训练设置

我们用两个卷积层把棋盘编码为空间特征。每个空间位置对应一个向量，另有一个向量汇总整个棋盘的信息。这个汇总向量还会接收十项几何特征和一项消行机会特征。模型用两层四头自注意力更新这些向量，最后从汇总向量估计后续的折扣消行数。

这里的维度指每个向量的长度。两个宽度对应的每头维度分别为 32 和 64，前馈层中间维度分别为 256 和 512。两者使用相同的棋盘编码，权重各自初始化。64 维消行机会模型在第 1200 轮后才开始十槽专项训练。比较它与宽网络时，还需要考虑训练日程和起盘分布的差异。

两个宽度都从第 1 轮开始普通自玩。第 300 轮结束后，我们从各自的完整断点分叉，在部分对局中从已有棋盘开始训练。两个专项分支都训练到第 1200 轮。我们比较了多个轮次的平均权重，选出 128 维第 1200 轮和 256 维第 1104 轮。这里的比较使用开发题和单个训练种子，详见[分组数据和复算](../results/network-width/README.md)。

每轮有 252 路自玩，六个高度各 42 路。每路推进 128 手，共 32,256 手。专项阶段保持这个总量，每轮有 1,536 手来自以下 12 路。其他对局继续普通自玩。表内数字指每列方块堆叠高度的平均值，层级表示采集入口时使用的门槛。

| 可见高度 | 专项路数 | 起盘层级 | 回落结束条件 | 训练入口 |
|---:|---:|---|---|---|
| 12 | 2 | 8 和 10 各一路 | 均高小于 6 | [h12](../configs/p024-starts/h12.npz) |
| 16 | 4 | 10 两路，12 和 14 各一路 | 均高小于 8 | [h16](../configs/p024-starts/h16.npz) |
| 20 | 4 | 每次按 1∶2∶1 抽取 12、14、16 | 均高小于 8 | [深层入口](../results/training/starts.npz) |
| 20 | 2 | 8 和 10 各一路 | 均高小于 6 | [中层入口](../configs/wide-h20-mid.npz) |

专项对局也会在出局或达到 256 手时结束。高 20 的中层入口与深层入口来自同一批训练采集，分别抽取盘面和后续来块。中层入口有 611 张第 8 层棋盘和 4,096 张第 10 层棋盘。[专项配置](../configs/wide-mixed.json)记录四份起盘文件的 SHA-256。命令行加载内置起盘库时会核对这些摘要。

训练使用种子 101、折扣因子 0.99、每轮 500 次更新、每批 1,020 条样本。训练目标会枚举七种可能的来块，每种使用 tetr-ai 评分靠前的八个候选。实际选步只读当前块和可见棋盘，比较所有顶部直落候选。每轮更新后保存一份参数平均快照，便于选择轮次。

## 从头训练

以下命令在仓库根目录运行。需要 Linux、可用的 CUDA 和支持 C++17 的 g++。先按[安装说明](reproduction.md)准备环境。两个宽度分别运行，且各自的普通阶段必须完成到第 300 轮才能接上这里的训练日程。输出目录请使用空目录。

**128 维**用[普通训练配置](../configs/p029.json)从头训练，然后开始十二槽专项。

```bash
uv run --locked scripts/train.py --config configs/p029.json --output-dir out/w128/base
uv run --locked scripts/train.py --fork-from out/w128/base/run.checkpoints --restart wide --rounds 1200 --output-dir out/w128/mixed
```

**256 维**用[另一份配置](../configs/p030.json)重新初始化，参数维度随完整断点传递。

```bash
uv run --locked scripts/train.py --config configs/p030.json --output-dir out/w256/base
uv run --locked scripts/train.py --fork-from out/w256/base/run.checkpoints --restart wide --rounds 1200 --output-dir out/w256/mixed
```

`--rounds` 指累计轮次。历史训练在第 600 轮保存了阶段断点，之后沿用相同训练设置继续到第 1200 轮。上述命令把专项阶段连在一起。训练脚本保存快照和完整断点，换题评估由独立程序完成。对照所选轮次时，可查看 `out/w128/mixed/run.snapshots/average-001200.pt` 和 `out/w256/mixed/run.snapshots/average-001104.pt`。

## 复现边界

仓库包含两份选中权重、训练配置、起盘库和评估分组数据。原始完整断点、各步轨迹和其他轮次的全部权重均未随仓提供。训练命令支持重新开展同一方案。设备、库版本、推理批次和浮点舍入差异都可能影响接近同分的选步，后续轨迹也会变化。复核文中成绩可直接从分组数据开始。

训练中断后，可在相同代码、环境和原始输出目录下用 `--resume out/w256/mixed/run.checkpoints` 恢复自己的专项训练。用于观战的平均快照只含网络规格和参数，无法恢复这些训练状态。
