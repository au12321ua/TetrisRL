# Learning to Recover in Tetris via Rare-Event Sampling

[Zenodo preprint](https://doi.org/10.5281/zenodo.25405006) · [Model IDs and SHA-256](models.json) · [中文说明](#中文说明)

All three policies share the seed-101 checkpoint at round 1,200. They trained for another 300 rounds each. The 10×20 estimates below count **placements from empty**. The 10×10 scores count **lines** in 128 uncapped games per policy.

| Round 1,500 | Inference weights | Mean lifetime in millions of pieces (95% CI) | Mean lines ± SE |
|---|---|---:|---:|
| A · Ordinary | [p013-s101-r1500-avg](../../models/p013-s101-r1500-avg.pt) | 221 (183–266) | 63,188 ± 5,828 |
| B · Simple restarts | [p025-s101-r1500-avg](../../models/p025-s101-r1500-avg.pt) | 3,004 (2,433–3,708) | 72,248 ± 7,164 |
| C · Deep restarts | [p020-s101-r1500-avg](../../models/p020-s101-r1500-avg.pt) | 4,751 (3,888–5,805) | 74,887 ± 6,357 |

C is the existing default. Its earlier estimate of 4,544 million pieces used different evaluation streams. B and C each use four of 42 height-20 slots for recovery. B samples 611 natural crossings of mean height 8 uniformly with replacement. C samples layers 12, 14 and 16 in proportions 1:2:1. Pool size, ancestry and segment frequency also vary. A originally ran on an earlier training implementation. Intervals measure evaluation uncertainty for these weights under a single training seed.

## Check the estimates

From the repository root with Python and NumPy, run the first command for the full report or the second for a summary alongside the older benchmark.

```bash
python scripts/recompute_paper.py
python scripts/recompute.py
```

- [Lifetime trials](lifetime.csv) cover 32 groups × 4 repeats per arm. Count the pieces and entries once per group. Each stage ends at success 64. Multiply successive 63 / (attempts − 1) estimates, average the products over repeats and multiply by entries. Divide total pieces by the sum of those estimated losses. The paired log jackknife deletes the same group across policies and uses a t critical value with 31 degrees of freedom.
- [Handoff trials](counts.csv) retain each source's first two stages. Weight each repeat by its estimated crossings of 12, including its 1/4 share of the group. Compare controllers on the same positions until loss or recovery below 8. The geometric mean of B/C loss risk ratios across A and C sources gives a **60.7% reduction** for C, computed as 1 − 1/ratio. There is no B-source handoff sample.
- [Complete games](high10-by-seed.csv) use paired seeds and 10,000 paired bootstrap draws. Both B/A and C/B intervals include 1. [Training counts](training.csv) group live afterstates and replay draws by actual mean height after clearing lines. In [12, 18), B and C recorded 2,699 and 74,023 live specialist transitions.
- The archive supports the main comparisons from counts. It omits full optimizer checkpoints, raw simulation databases and complete move traces. The commands below run the public implementation. New training runs can diverge numerically from the historical runs.

## Play and train

Use Python 3.12 and uv. The demo runs on CPU. Full training and evaluation require CUDA and a C++17 compiler. The three forks need the same **full** parent checkpoint. Keep the parent directory intact.

```bash
uv run --locked scripts/play.py --policy p025-s101-r1500-avg --device cpu --seed 900100
uv run --locked scripts/train.py --config configs/p013.json --output-dir out/base
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --restart ordinary --output-dir out/A
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --restart simple --output-dir out/B
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --restart deep --output-dir out/C
```

For a small CPU check, use `configs/p020-smoke-parent.json` in a fresh parent directory and add `--rounds 2` to each fork. The [simple](starts.npz) and [deep](../training/starts.npz) training pools ship with the repository. To rebuild B's pool from the released parent policy, run the collection command in the [training guide](../../docs/reproduction.md) and then the following command.

```bash
uv run --locked scripts/build_starts.py --collection out/collection --simple --output out/rebuilt/simple.npz
```

## Replay evaluation

Replace B with A or C to test another policy. For handoffs choose source A or C and controller A, B or C. The two archived pool files preserve 32 × 4 × 64 first crossings each, including duplicates, root IDs and terminal flags.

```bash
uv run --locked scripts/evaluate_complete.py --paper B --verify-prefix
uv run --locked scripts/evaluate_lifetime.py --protocol results/paper/B.json --output out/B-smoke --smoke
uv run --locked scripts/evaluate_handoff.py --source A --controller B --smoke
```

The first command checks 64 moves across all 128 openings. Replace `--verify-prefix` with `--output out/B-h10` to play to completion. Remove `--smoke` to evaluate all groups and use a fresh directory such as `out/B-h20`. The handoff command prints trial counts and whether they match the archive. Full simulations can take hours.

## 中文说明

论文比较同一父断点续训到第 1500 轮的 A 常规续训、B 简单重启、C 深度重启。B 从均高首次上穿 8 的 611 个活盘等概率抽取，C 按 1∶2∶1 选择均高 12、14、16 的起点。两个方案都使用高 20 的四个专项槽，降至 8 以下、出局或满 256 步时重新抽盘。训练起点与评估入口分开。

运行 `python scripts/recompute_paper.py` 可从计数复算主要结果。高 20 的空盘平均寿命比 B/A 为 13.61（10.02～18.47），C/B 为 1.58（1.20～2.09）。在 A、C 两批均高 12 的相同入口接手，C 相对 B 的出局风险降低 60.7%（58.0%～63.2%）。高 10 未确认消行差异。原首页的 19.22 倍比较 C 与第 1200 轮父模型，使用另一批评估随机流。

上方命令依次演示 CPU 观战、三路续训、起点重建与 CUDA 评估。推理权重不含优化器、回放和自玩状态。完整续训需要先生成父断点。公开程序统一了训练入口，A 的历史实现与 B、C 有差异，且两种重启的库大小、祖先分布和开段频率也不同。结论限于这三份权重，无法单独归因于重启深度。
