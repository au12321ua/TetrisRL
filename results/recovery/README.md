# 同盘面续玩和中途换手

取两套初次上穿均高 12 的棋盘，分别由第 1200 轮模型和 tetr-ai 在 10×20 上走出。两套各有 3,000 条记录，每条配 10 个后续发块流。回落到均高 8 以下即结束并算脱险，先达到 18 或提前出局算恶化。此处只测一段险局，不能从这些记录直接计算从空盘开始的寿命。

[协议](protocol.json)记录模型摘要、随机种子和每组的策略定义。运行 `python scripts/recompute_recovery.py` 只需 NumPy。输出中的 `reached_14_16_18` 是每组曾达到 14、16、18 的次数。总共 14 组、420,000 次续玩。

## 如何读数组

- [p013-entries12.npz](p013-entries12.npz) 和 [tetrai-entries12.npz](tetrai-entries12.npz) 分别含 `rows`（3,000 × 20，从顶至底的 10 位行掩码）、`roots`（祖先空盘段编号）和 `dead`（入口是否已出局，这两批均为否）。
- [outcomes.npz](outcomes.npz) 中每个数组都是 3,000 × 10，行对应入口，列对应重复号。按组名读取的数组存最高关口，0 表示未达 14，其他值为 14、16、18。`_pieces` 是此段落子数，`_switch` 是换手前已走的步数，−1 表示未换手。原始记录含终局标记的组另存 `_died`。所有数组均可用 `numpy.load(path, allow_pickle=False)` 读取。
- `p013` 和 `tetrai` 都从原模型的入口出发。后缀 `_on_tetrai` 表示改用 tetr-ai 走出的入口。后缀 `_to_14`、`_to_16` 表示首次达到这一高度，下一块起永久交给对方。没有触发换手的续玩也计入分母。
- `baseline1500` 表示常规续训第 1500 轮，`mixed1500` 表示加入四路险局起点的第 1500 轮。1300、1400 同理。六组都从原模型的同一批入口出发。

同一套入口的同一行同一列共用发块。随机流由起点来源、基础种子 220200002 和从 0 开始的 `10 × 入口编号 + 重复号` 确定。换手后使用同一条序列的剩余部分。复算时对同一入口来源的所有策略共用祖先重抽次数，按原实验的抽样实现重抽 4,000 次，种子 220200003。两批入口各有 942 和 1,137 个祖先，不能把 30,000 次续玩当作相互独立的样本。

[重放脚本](../../scripts/verify_recovery.py) 用原来的棋盘和发块逐次比对结果。只跑 tetr-ai 可在 Linux CPU 上执行 `uv run --locked scripts/verify_recovery.py --arm tetrai --entries 20`。涉及网络时需有对应的冻结参数平均权重和 CUDA。[训练数据](../training/README.md)使用独立采集的入口。

## 开头那块 J

[险局训练](../../docs/recovery-training.md)的开篇配图取自 `p013-entries12.npz` 的 `rows[4]`，用该棋盘第 10 条发块序列，尝试编号为 `4 × 10 + 9 = 49`。这是按数组顺序找到的第一条 `p013` 恶化而 `mixed1500` 脱险的记录。前 17 块依次为 `S S I S Z J T O L Z I O Z Z I L I`。

在 `outcomes.npz` 中查看 `[4, 9]` 即可核对结局。`p013` 用了 65 块达到均高 18，`mixed1500` 用了 17 块回落到均高 8 以下。两边都没有出局。要在 CUDA 环境里核对这条记录和它之前的 49 条，可在仓库根目录运行下列命令。

```bash
uv run --locked scripts/verify_recovery.py --arm p013 --entries 5
uv run --locked scripts/verify_recovery.py --arm mixed1500 --entries 5
```
