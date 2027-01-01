# 评估与训练数据

[128 维与 256 维网络](../results/network-width/README.md)的训练轨迹和换题细测用 `python scripts/recompute_width.py` 复算。两条训练路线的起点与配置见[训练说明](../docs/width-training.md)。[数学预印本](../papers/occupancy-measures/README.md)的表 2 用 `python scripts/check_tetris_math.py --benchmarks` 复算。

[六高度加权评估和第 1326 轮模型](p024/README.zh-CN.md)包含训练、复放样例及独立验收的边界。用 `python scripts/recompute_p024.py` 从分组数据复算 55 份快照的筛选，用 `python scripts/recompute_p024_controls.py` 单独核对四种线性策略。两项复算仅需 Python 和 NumPy。

[论文实验与命令](paper/README.md)涵盖第 1500 轮常规续训 A、简单重启 B 和深度重启 C。运行 `python scripts/recompute_paper.py` 可单独复算这组比较。

在仓库根目录运行 `python scripts/recompute.py`，可以从逐局记录和采样计数复算早期基准的表格、寿命倍率和同轮险局对照。只需 Python 和 NumPy，无需模型文件、PyTorch 或 GPU。加 `--json` 可查看各关概率、重抽区间、入口来源和训练采集量。

| 想核对的结果 | 数据 | 统计单位 |
|---|---|---|
| 10×10 平均消行与中位数 | [完整对局](h10-complete/README.md) | 四版模型各 128 局，按发块种子配对。tetr-ai 另用 1,000 局。全部自然出局。 |
| 10×20 平均寿命、遇险频率及各关恶化率 | [长局计数](h20-lifetime/README.md) | 模型按独立采集组估计，tetr-ai 另有 250 局直接长测和 64 组方法验证。 |
| 同盘面换策略、换手和同轮对照 | [固定入口续玩](recovery/README.md) | 每组 3,000 个入口，每个续玩 10 次。按祖先空盘段配对重抽。 |
| 训练入口、四路专项自玩和回放分布 | [训练记录](training/README.md) | 独立采集的 12,288 条起点，另有 300 轮的逐轮计数。 |
| 首发限长成绩与早期 8 组粗测 | [历史结果](historical.md) | 旧上限和早期采样量单独保留。 |

**19.22 倍**比较的是第 1500 轮和第 1200 轮从空盘开始的估计寿命。**92.8%** 比较的是同为第 1500 轮、两种训练方式在固定入口上恶化到均高 18 的次数。**6.53 倍**用第 1500 轮寿命估计除以 tetr-ai 直接长测的均值。三项对照的起点、分母各不相同。实验设计见[险局训练](../docs/recovery-training.md)，寿命计算见[方法和算例](../docs/h20-lifetime.md)。

归档提供统计所需的记录。实际重放还需要对应权重和运行环境，详见[复现指南](../docs/reproduction.md)。原版基准只包含同一训练种子的一条基础轨迹及其续训分支，不反映跨训练种子的变动。

## 首发版限长逐局数据

[episodes.csv](episodes.csv) 收录 960 条历史对局记录。[protocol.json](protocol.json) 给出各组的棋盘、种子区间、局长上限、策略标识和配对重采样配置。每行保留发块种子、实际落下的块数、累计消行及结束类型。所有对局从空盘开始。

| 数据组 | 每种策略的局数 | 数据来源 |
| --- | ---: | --- |
| `p013-h10` | 128 | P-013 第 1200、1800、2400 轮参数平均模型，P-011 的 tetr-ai A 组，以及 P-010 的 `pooled_dt8` 第 1200 轮 |
| `p013-h20` | 100 | P-013 第 1200 轮参数平均模型，P-011 的 tetr-ai B 组，以及 P-010 的 `pooled_dt8` 第 1200 轮 |
| `p014-h20-long` | 10 | P-014 第 1200 轮参数平均模型和 tetr-ai 的最终 3000 万块档 |

`terminated` 表示自然结束，`truncated` 表示走满评估上限时仍存活。同组按 `seed` 配对。长局使用高 20 短局的前十个种子，两组有重叠。CSV 直接保留历史报告的结果字段，省去运行目录、棋盘状态和 RNG 状态。它包含历史快照的比较记录，发行权重索引列出了本版提供的模型。[发行权重](../models/index.json)

已安装 NumPy 的环境可直接运行以下命令。复算无需 PyTorch、GPU 或模型权重。脚本输出 JSON，包含平均消行、样本标准误、中位数、截断比例、生存关口、6.42 倍的原始比值和历史配对 bootstrap 区间。[复算脚本](../scripts/recompute_results.py)

```bash
python scripts/recompute_results.py
```

种子范围、逐局结束条件和各组行数由脚本核对。标准误为样本标准差除以局数平方根。配对 bootstrap 以同一发块种子的一对结果为单位，有放回抽样 20,000 次，报告 2.5% 和 97.5% 分位数。关口统计按实际落子数判断，达到评估上限仍存活的比例按结束类型统计。完整实验口径及限制见[首版技术报告](../docs/technical-report.md)。
