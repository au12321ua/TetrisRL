# TetrisRL

**English** | [简体中文](README.zh-CN.md)

[![tests](https://github.com/au12321ua/TetrisRL/actions/workflows/test.yml/badge.svg)](https://github.com/au12321ua/TetrisRL/actions/workflows/test.yml)

A Tetris value network trained by self-play, evaluated head-to-head against the hand-tuned tetr-ai V2.0 heuristic on identical piece sequences. This repository ships the game engine, the training and evaluation code, the released weights, and the per-episode results.

The setting is narrower than modern Tetris. Both agents see only the board and the current piece: no next-piece preview, no hold. Each piece drops straight down from the top, so there is no sliding or tucking. The seven pieces are drawn independently and uniformly at random.

![The value network (left) and tetr-ai V2.0 (right) playing the same piece sequence](docs/media/head-to-head.gif)

## Results at a glance

- **10×10 board:** the network clears **6.4×** as many lines as tetr-ai on average (128 paired games, capped at 300k pieces each).
- **10×20 board:** long games are expensive to run, so only **10 paired games** were played with a 30M-piece cap. The network survived to the cap in 8 of the 10, tetr-ai in all 10. On this small sample the network is **less consistent than tetr-ai**.
- **No detailed 10×20 evaluation exists** beyond these 10 long games and a 100-game run with a 100k-piece cap, where both agents survived every game.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The demos run on CPU. Both boards receive the same piece sequence.

```bash
uv sync --locked
uv run scripts/play.py --policy both --seed 900100     # opens a window
uv run scripts/play.py --policy both --seed 900100 --max-pieces 56 --gif out/demo.gif   # no display needed
```

> [!NOTE]
> On Linux and Windows the lockfile installs the CUDA 12.8 build of PyTorch, which is several GB, even for the CPU demos. For a CPU-only setup, skip the lockfile:
> `uv venv && uv pip install --torch-backend cpu -e .`

## Evaluation

Each table group uses the same piece seeds for both agents, and every game starts from an empty board. A game that is still alive at the piece cap is counted with its score at that point, so its full length is unknown and the mean is a lower bound. A line clear that brings blocks back below the top edge saves the game: lines are cleared before checking for top-out.

| Board, piece cap per game | Agent | Games | Mean lines ± SE | Median lines | Reached cap |
|---|---|---:|---:|---:|---:|
| 10×10, 300k | Value network | 128 | 61,927 ± 3,797 | 51,404 | 32/128 |
| 10×10, 300k | tetr-ai V2.0 | 128 | 9,650 ± 828 | 7,007 | 0/128 |
| 10×20, 100k | Value network | 100 | 39,998 ± 0.1 | 39,998 | 100/100 |
| 10×20, 100k | tetr-ai V2.0 | 100 | 39,998 ± 0.1 | 39,998 | 100/100 |
| 10×20, 30M | Value network | 10 | 9,861,737 ± 1,427,660 | 11,999,998 | 8/10 |
| 10×20, 30M | tetr-ai V2.0 | 10 | 11,999,997 ± 0.6 | 11,999,998 | 10/10 |

**Why 10×10 is the main benchmark.** On the standard 10×20 board both agents almost always reach any affordable cap, so a short run cannot tell them apart. The shorter board makes games end within 300k pieces and separates the agents. On 10×10 the paired difference is +52,277 lines (bootstrap 95% CI +44,754 to +59,765).

**What the 10×20 data can and cannot say.** The network topped out in 2 of the 10 long games, at 1.96M and 4.59M pieces. tetr-ai survived both of those sequences to the cap. Ten games are too few to estimate failure rates, and there is no further 10×20 evaluation.

**Other limits.** All results come from one training run with a single seed. The tetr-ai numbers come from our port running under this engine's rules (see [Acknowledgements](#acknowledgements)), not from the upstream implementation.

```bash
# Short CPU check
uv run scripts/evaluate.py --policy both --preset quick --output out/quick.json

# Full 10×10 protocol (long; NVIDIA GPU)
uv run scripts/evaluate.py --policy both --preset h10 --device cuda --output out/h10.json

# Recompute every number above from the archived episodes (NumPy only)
uv run scripts/recompute_results.py
```

Details: [technical report](docs/technical-report.md) (Chinese) · [per-episode data](results/README.md)

## Method

The network scores the board left after each candidate placement by estimating the discounted lines to be cleared from then on. At play time it evaluates every legal straight-drop placement of the current piece and picks the best. Training uses one-step fitted value iteration on self-play data. The target for each board averages over the seven possible next pieces. The input is the board plus ten hand-crafted geometric features, seven of which come from tetr-ai's scoring terms. The model is a small CNN followed by self-attention, with 79,345 parameters (about 324 KiB).

The released weights are a weight-averaged snapshot after 1,200 training rounds. Training used six board heights (7–20) and took 7 h 42 min on one RTX 4090.

```bash
# Tiny CPU run: exercises sampling, updates and checkpointing
uv run scripts/train.py --smoke --output-dir out/smoke

# Full training with the released configuration (Linux, CUDA, g++ with C++17)
uv run scripts/train.py --output-dir out/train
```

Run the test suite with `uv run pytest -q`.

## Repository layout

```text
tetrisrl/          Python package
  game/            engine, rules, Gymnasium environment
  learning/        value network, training loop, rollouts
  baselines/       tetr-ai V2.0 port (Python reference)
  native/          C++ candidate generator and tetr-ai port, compiled with g++ on first use
  release.py       loading released models for play and evaluation
scripts/           play, evaluate, train, recompute_results
configs/           training configurations
models/            released weights and index.json (SHA-256, config, report)
results/           archived per-episode results and evaluation protocol
docs/              technical report, credits, media
tests/             pytest suite
```

## Acknowledgements

Thanks to misakamm (御坂美琴) for publishing [tetr-ai](https://github.com/misakamm/tetr-ai). TetrisRL includes a port of its V2.0 current-piece heuristic, in Python and C++, which serves as the baseline above. It also borrows several of its board features and uses it to shortlist candidates when computing training targets. See [credits](docs/credits.md) for the porting scope and research background.

## Citation

If you use this work, please cite:

```bibtex
@software{tetrisrl2026,
  author = {au12321ua},
  title  = {TetrisRL: a self-play value network for straight-drop Tetris},
  year   = {2026},
  url    = {https://github.com/au12321ua/TetrisRL},
  version = {0.1.0}
}
```

## License

The original code and the released weights are MIT-licensed ([LICENSE](LICENSE)). The tetr-ai port keeps the upstream author's copyright and MIT notice ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
