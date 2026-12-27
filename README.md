# TetrisRL — Survival Tetris AI without preview

[Project site](https://au12321ua.github.io/TetrisRL/) · [Preprint](https://doi.org/10.5281/zenodo.25405006) · [IID Tetris AI benchmark](https://au12321ua.github.io/TetrisRL/benchmark/) · [简体中文](README.zh-CN.md)

On a **10×20 board with uniform IID pieces, no preview, no hold and straight drops**, we estimate that TetrisRL clears **1.817 billion lines per game** on average (95% interval 1.386–2.383 billion). This is a forward flux sampling estimate for the released round 1,500 model. Under the same rules, our port of misakamm’s tetr-ai V2.0 averaged **278.4 million lines** in [250 complete games](results/h20-lifetime/tetr-ai-direct.csv).

We trained a neural network through self-play and gave it extra practice recovering from high stacks. You can [replay a recovery step by step](https://au12321ua.github.io/TetrisRL/#replay), [watch both players](#watch-a-game), [download the model](models/p020-s101-r1500-avg.pt) or [recompute the results](#check-the-results-and-train-a-model).

## P-024 · Choosing among 55 checkpoints

Round 1326 scored **2.054×** as high as round 1422 at height 20. On fresh groups that gap shrank to **1.343×**. How much can one short test tell us about a player that rarely loses?

- [Weighted screening across six board heights](results/p024/README.md). We sample risky boards and difficult four-piece sequences more often and count each loss by its probability weight. Explore [324 sampling schedules](results/p024/diagnostics/README.md) and [recompute the shortlist](results/p024/data.md) from 5,080 group records.
- [Round 1326 research model](models/p024-s101-r1326-avg.pt). It counts how many piece types could clear a line and survive on the next move, using only the visible board. The [linear controls](results/p024/controls/README.md) show how the result changes with the board height and which weights we tune.

Round 1326 edged out 1314 by **0.76%** on the development score (paired ratio 1.0076, 95% interval 0.9842–1.0319). Its independent game lifetime remains unmeasured. The benchmark above and the default model are unchanged.

```bash
python scripts/recompute_p024.py
uv run --locked scripts/play.py --policy p024-s101-r1326-avg --height 10 --device cpu
```

## Preprint experiments at round 1,500

All three policies continued from the same round-1,200 checkpoint for 300 rounds. Select a model to download its weights.

| Model | Practice on 10×20 boards | Estimated mean lifetime in millions of pieces (95% CI) |
|---|---|---:|
| [A · Ordinary training](models/p013-s101-r1500-avg.pt) | 42 ordinary games | 221 (183–266) |
| [B · Simple restarts](models/p025-s101-r1500-avg.pt) | 4 of 42 games restart at first crossings of mean height 8 | 3,004 (2,433–3,708) |
| [C · Deep restarts](models/p020-s101-r1500-avg.pt) | 4 of 42 games restart at heights 12, 14 or 16 | 4,751 (3,888–5,805) |

Estimated lifetime rose **13.61×** from A to B and **1.58×** from B to C. When B and C took over the same positions at mean height 12, C had **60.7%** lower risk of losing before recovery, based on the geometric mean of risk ratios across A and C sources. These results cover one training seed. C remains the default. Independent evaluation streams explain why its preprint estimate differs from the benchmark above.

Run `python scripts/recompute_paper.py` to check the counts or `uv run --locked scripts/play.py --policy p025-s101-r1500-avg --device cpu` to watch B. [Data, training and evaluation commands](results/paper/README.md)

## Game rules

- The board is 10 columns wide. The original benchmark uses 10 and 20 visible rows. P-024 also covers 7, 8, 12 and 16. Four hidden rows above the board give new pieces room to spawn.
- Pieces are drawn independently. All seven shapes are equally likely. Players see only their own visible board and the current piece. There is no preview or hold.
- The player picks an orientation and a column. The piece drops straight down from above the board and locks at first contact. It cannot slide under an overhang or rotate on the way down.
- **Full rows clear before the game checks for a top-out.** All full rows clear together. Cells above them shift down, including cells above the visible board. The game ends if any cell still sits above the top edge. Lines cleared on the final move count.

For example, if the highest cell is one row above the board, clearing one line brings it back into play. If it is two rows above, the same clear earns one line and the game ends.

## Original benchmark and default model

A small network combines convolutions and a Transformer to estimate the value of the board after each possible straight drop. It scores a move by adding the lines it clears now to the discounted value of future clears. The model picks the highest-scoring move.

Both models have 79,345 parameters. We trained the first for 1,200 rounds across six board heights. For the next 300 rounds, four of the 42 parallel games on the 10×20 board repeatedly started from difficult positions collected during play. The other 38 continued regular self-play. We call this recovery training.

| Player | 10×10 mean lines ± SE | Median lines | 10×20 mean lifetime in pieces (95% CI) |
|---|---:|---:|---:|
| Round 1,500 · recovery training | 76,951 ± 5,295 | 60,495.5 | **4.544 billion** (3.465–5.958 billion) |
| Round 1,200 · original model | 78,546 ± 7,301 | 52,308 | 236.4 million (219.6–254.4 million) |
| tetr-ai V2.0 · heuristic | 8,450 ± 270 | 5,956.5 | 696.1 million (614.5–777.6 million) |

**On 10×10 boards**, the two models played the same 128 piece sequences. SE denotes the standard error of the mean. The heuristic played 1,000 independent games. All games ended naturally. The ratio of mean lines for round 1,500 to round 1,200 was 0.980 (95% CI 0.784–1.234). The interval is wide enough to include a decline.

**On 10×20 boards**, we estimated how many pieces each model can play from an empty board before topping out. We measured how often the stack grew high, then replayed those positions with different piece sequences to estimate how often the player failed to recover. The estimates use 32 independent groups for round 1,500 and 224 for round 1,200. The heuristic’s mean comes from 250 complete games.

**From pieces to lines.** Each piece adds four cells. Each cleared row removes ten. Multiply mean lifetime by 0.4 to approximate mean lines per game. The terminal board can retain at most 204 cells including overflow, so the conversion overstates the mean by at most 20.4 lines. The main uncertainty comes from estimating lifetime. We use the recorded line counts for the heuristic. Upstream tetr-ai checks for top-out before clearing lines, so its own reported score belongs to a different ruleset.

The round 1,500 recovery model’s estimated mean lifetime was **19.22 times** the original model’s (95% CI 14.53–25.43) and **6.53 times** the heuristic’s direct mean (4.87–8.75). It recovered more often once the stack was high. These intervals describe evaluation uncertainty for the models we tested. We used one training seed.

**Weights.** The [round 1,500 model](models/p020-s101-r1500-avg.pt) runs by default. The [round 1,200 model](models/p013-s101-r1200-avg.pt) remains available with `--policy p013-s101-r1200-avg`. Both files contain averaged parameters. [Model IDs and SHA-256 checksums](models/index.json) · [v0.4.0 changes](CHANGELOG.md)

Three articles in Chinese tell the story behind these results.

- [The original board value network](docs/technical-report.md) explains how the round 1,200 model scores placements and how it fared in the first capped games.
- [Can the model recover when the board fills up?](docs/recovery-training.md) starts with two ways to place a J and follows the experiments that led us to change four of the parallel games.
- [How long does a game last?](docs/h20-lifetime.md) works through an example using the recorded counts to estimate mean lifetime.

## Watch a game

![Round 1,500 on the left and tetr-ai V2.0 on the right, playing the same 56 pieces on 10×10 boards](docs/media/head-to-head.gif)

Round 1,500 plays on the left and tetr-ai V2.0 on the right. Both get the same first 56 pieces on a 10×10 board (seed 900100). The clip shows how they play. The table above uses separate evaluation runs.

From a clone of this repository with Python 3.12 and [uv](https://docs.astral.sh/uv/), open a CPU demo with the following command. Press **Space** to pause or **R** to restart.

```bash
uv run --locked scripts/play.py --policy both --device cpu --seed 900100
```

The lockfile installs the CUDA build of PyTorch on Linux and Windows. For a smaller CPU install, use `uv venv`, then `uv pip install --torch-backend cpu --no-sources -e .` and replace `uv run --locked` with `uv run --no-sync`. For a headless demo, append `--max-pieces 56 --gif out/demo.gif`.

## Check the results and train a model

With just Python and NumPy installed, run `python scripts/recompute.py` from the repository root. Add `--json` for the individual comparisons. The [archived data](results/README.md) include complete games, long-game counts, fixed-position replays and training records.

```bash
uv run --locked scripts/train.py --smoke --output-dir out/smoke
uv run --locked scripts/train.py --config configs/p013.json --output-dir out/base
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --output-dir out/recovery
```

The first command runs two tiny CPU rounds. The next two run full training on Linux with CUDA and a C++17 compiler. The recovery run continues from your own full training checkpoint. The bundled inference weights lack the optimizer and replay buffer.

[Installation and reproduction (Chinese)](docs/reproduction.md) · [Model registry](models/index.json)

## Credits, citation and license

Thanks to misakamm for [tetr-ai V2.0](https://github.com/misakamm/tetr-ai). Our port plays by the rules above. We also use its scoring to shortlist placements for training targets and borrow several board features. See [contributors, credits and porting details (Chinese)](docs/credits.md).

**Preprint** · Xingyao Huang (2026). [Learning to Recover in Tetris via Rare-Event Sampling](https://zenodo.org/records/25405006). Zenodo · CC BY 4.0

The paper compares ordinary training, simple restarts and deep restarts. The 19.22× figure above compares rounds 1,500 and 1,200. See the [reproduction guide](results/paper/README.md) for archive coverage and limitations.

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

**Software** · Please cite the version you use and specify the model ID. See [CITATION.cff](CITATION.cff) or the [original v0.1.0 release](https://github.com/au12321ua/TetrisRL/releases/tag/v0.1.0).

```bibtex
@software{tetrisrl2026,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2026},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.4.0}
}
```

The original code and released weights use the [MIT license](LICENSE). The port retains [tetr-ai’s copyright and MIT notice](THIRD_PARTY_NOTICES.md).
