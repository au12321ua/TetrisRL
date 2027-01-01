# TetrisRL

## v0.5.0 · Research and wider networks

- Added [128D and 256D models](models/README.md), training configurations and [grouped measurements](results/network-width/README.md). Deep restarts remain the default.
- Added [small-board reproduction](papers/occupancy-measures/README.md), a [research index](docs/README.md) and bilingual navigation for the site.

[v0.5.0 发布页](https://github.com/au12321ua/TetrisRL/releases/tag/v0.5.0)提供 128 维第 1200 轮与 256 维第 1104 轮的推理权重、分组数据、复算程序和 SHA-256 校验值。两份网络都从第 301 轮开始加入险局练习。命令行默认模型仍为 64 维深度重启版。

## v0.4.0 · Weighted screening and the round 1326 model

- [Weighted screening](results/p024/README.md) adds a sampler that jointly stratifies boards and four-piece difficulty sequences. Use `scripts/evaluate_weighted.py` to run a group batch and `scripts/recompute_p024.py` to reconstruct selection from the archived measurements.
- The [round 1326 network](models/p024-s101-r1326-avg.pt) adds a clear-opportunity feature and ten recovery slots across four heights. The two training configurations, start pools and 1,500 rounds of metrics accompany the inference weights.
- [Linear player tests](results/p024/controls/README.md), [budget studies](results/p024/diagnostics/README.md), [all 55 checkpoint scores and paired comparisons](results/p024/data.md) and the bilingual site show the evidence behind the choice. Round 1326 scored 12.0% higher across six heights than the round 1500 deep-restart model. It has no independent lifetime result. The default four-slot policy and previous benchmarks are unchanged.

[加权加压法](docs/weighted-pressure.md)和[消行机会](docs/clear-opportunities.md)讲述了评估方法与新特征的由来。[中文报告](results/p024/README.zh-CN.md)介绍六高度加权评估和第 1326 轮模型，附 55 份快照初筛、换题复测、细筛、线性策略对照和训练数据。新模型仅完成开发选模，保留原默认模型及长局基准。

## v0.3.0 · Preprint models and reproducibility

The [preprint](https://doi.org/10.5281/zenodo.25405006) compares three policies at round 1,500. This release adds the ordinary (A) and simple-restart (B) weights. The deep-restart model (C) remains the default, with unchanged weights. The earlier benchmark and its seeds remain available.

- Run `python scripts/recompute_paper.py` with NumPy to check the lifetime ratios, handoff risks, paired 10×10 games and training coverage.
- Use `--restart ordinary`, `--restart simple` or `--restart deep` with `scripts/train.py --fork-from`. Both training pools are included. Inference weights alone cannot resume training.
- [Reproduction guide](results/paper/README.md) with CUDA commands for complete games, lifetime estimation and paired handoffs.

新增常规续训 A、简单重启 B 两份权重，保留原默认深度重启 C。新增简单重启训练库、三组评估计数及接手盘面。使用同一父断点即可运行三种续训方式。论文与旧版基准使用不同评估随机流，保留两套结果。

## v0.2.0 · Recovery training and long-game evaluation

The new default model, `p020-s101-r1500-avg`, continues the original model for 300 rounds. Four of the 42 parallel 10×20 games repeatedly start from difficult positions. The model still sees only the current piece and the visible board.

- **10×20** — Estimated mean lifetime rose from 236.4 million to **4.544 billion pieces** (95% CI 3.465–5.958 billion). That is **19.22×** the original estimate (14.53–25.43) and **6.53×** the direct mean of our tetr-ai V2.0 port (4.87–8.75). The network estimates use forward flux sampling. The heuristic played 250 complete games.
- **10×10** — The new model averaged 76,951 ± 5,295 lines (standard error) over 128 complete games. On the same sequences, the original averaged 78,546 ± 7,301. The paired ratio was 0.980 (0.784–1.234). A decline remains possible.
- **Fixed positions** — At round 1,500, ordinary continued training reached mean height 18 in 361 of 30,000 continuations, compared with 26 for recovery training. This separate comparison uses the same training seed and starting positions.

Play both sides with `uv run --locked scripts/play.py --policy both`. Select the original with `--policy p013-s101-r1200-avg`. The historical capped evaluation presets still use the original model for `both`. Run `python scripts/recompute.py` with NumPy to verify the results without loading a model.

The new [averaged weights](models/p020-s101-r1500-avg.pt) contain 79,345 parameters and occupy 331,511 bytes. The file’s SHA-256 is `5f09ca4b79f27fa89b1bc3addc82889f20234d748f2964286d9efd80d63d9340`. Training from a fork requires your own full parent checkpoint. Results reflect one training seed. The package includes records for rounds 1,300 and 1,400, with only the round 1,200 and 1,500 weights bundled.

Read about [the original network](docs/technical-report.md), [recovery training](docs/recovery-training.md) and [how we estimated mean lifetime](docs/h20-lifetime.md) in Chinese.

## v0.2.0 · 险局训练和长局评估

本版默认使用第 1500 轮参数平均模型 `p020-s101-r1500-avg`。它从第 1200 轮继续训练 300 轮，在 10×20 的 42 路自玩中抽出 4 路专练险局。推理仍只用当前块和可见棋盘。

- **10×20** 上，估计平均寿命从 2.364 亿块升至 **45.44 亿块**（95% 区间 34.65～59.58），是原模型的 **19.22 倍**（14.53～25.43），是 tetr-ai V2.0 移植版直接均值的 **6.53 倍**（4.87～8.75）。网络使用前向通量采样，tetr-ai 直接玩完 250 局。
- **10×10** 上，同一批 128 条发块序列全部玩到出局。新版平均消行 76,951 ± 5,295，原版 78,546 ± 7,301，误差项为标准误。均值比为 0.980（0.784～1.234），仍不能排除退步。
- **固定入口**另做同轮比较。两条路线都取第 1500 轮，同一批 30,000 次续玩里，常规续训有 361 次恶化到均高 18，险局续训有 26 次。区间只反映这个训练种子下的评估误差。

仓库保留原模型和首发限长预设。第 1300、1400 轮只附评估材料。推理权重不含完整训练状态，分叉训练需要自己生成的父断点。可用 `python scripts/recompute.py` 仅靠 NumPy 核对结果。

[中文首页](README.zh-CN.md) · [首版技术报告](docs/technical-report.md) · [险局训练](docs/recovery-training.md) · [寿命估计](docs/h20-lifetime.md) · [训练与复现](docs/reproduction.md) · [模型与摘要](models/index.json) · [数据](results/README.md)

## v0.1.0 · 2026-12-06

The [original release](https://github.com/au12321ua/TetrisRL/releases/tag/v0.1.0) includes the round 1,200 model, the tetr-ai V2.0 port and capped paired evaluations. [首发版限长成绩](results/historical.md)保留原有种子、局数和截断比例。另见 [v0.1.0 标签中的技术报告原文](https://github.com/au12321ua/TetrisRL/blob/v0.1.0/docs/p013-technical-report.md)。
