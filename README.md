# TetrisRL · Learning to play without a preview

[简体中文](README.zh-CN.md) · [Project site](https://au12321ua.github.io/TetrisRL/) · [Models](models/README.md) · [Benchmarks](results/README.md) · [Papers](papers/README.md)

We train value networks through self-play. As games grew longer, two practical questions became important. How often does the network get to practise recovering from a high stack? How can we compare checkpoints when most games outlast our tests?

## Watch a model

From a clone of this repository with Python 3.12 and uv, run

```sh
uv sync --locked
uv run --locked scripts/play.py --policy p030-s101-r1104-avg --height 20 --seed 900100
```

The seven inference checkpoints are included. CPU inference is the default. Omit `--policy` for the 64D deep-restart model. [Setup and CPU-only installation (Chinese)](docs/reproduction.md) · [Training the wider networks (Chinese)](docs/width-training.md)

We use ten columns and seven equally likely, independent pieces. The policy knows the board and the current piece. It selects an orientation and column for a straight drop, with no hold or preview. After locking, full lines clear before the overflow check. The last move counts.

## Comparing network widths

On a fresh development panel at heights 7, 8, 10, 12, 16 and 20, the selected 256D checkpoint scored **22.9%** higher than the selected 128D checkpoint (paired 95% interval 19.4–26.3%). The score combines weighted top-out rates. The difference is specific to two training runs with seed 101. We have yet to measure how it varies across training seeds.

| Checkpoint | Parameters | Six-height score | Estimated mean lifetime on 10×20, billion pieces (95% interval) |
|---|---:|---:|---:|
| [256D · 1104](models/p030-s101-r1104-avg.pt) | 1,137,521 | 2.6695 | 43.53 (39.04–48.20) |
| [128D · 1200](models/p029-s101-r1200-avg.pt) | 292,849 | 2.1730 | 30.79 (29.45–32.26) |

We estimated lifetime from weighted losses over a limited window. Intervals reflect sampling variation only. Run `python scripts/recompute_width.py` with NumPy to check the results from [grouped data](results/network-width/README.md). See [the earlier 64D study](results/p024/README.md) for a different training schedule and selection procedure.

## Research

The [article index](docs/README.md) includes Chinese essays on [network width](docs/network-width.md), [using training curves to schedule recovery practice](docs/checkpoint-selection.md) and [a short example of occupancy measures](docs/occupancy-measures.md). For the mathematical details and the earlier recovery experiments, see the [two English preprints and reproduction instructions](papers/README.md).

## Credits and citation

We thank misakamm for [tetr-ai V2.0](https://github.com/misakamm/tetr-ai). [Credits](docs/credits.md) · [MIT license for original code and weights](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

[Release v0.5.0](https://github.com/au12321ua/TetrisRL/releases/tag/v0.5.0) includes both inference checkpoints, the evaluation archive and SHA-256 checksums. See the [software citation](CITATION.cff) and [changelog](CHANGELOG.md).

```bibtex
@software{tetrisrl2027,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2027},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.5.0}
}
```
