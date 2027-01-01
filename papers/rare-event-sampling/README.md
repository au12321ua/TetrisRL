# Learning to Recover in Tetris via Rare-Event Sampling

Xingyao Huang · [Zenodo preprint](https://doi.org/10.5281/zenodo.25405006) · 2026 · Not peer reviewed

Three continuations share the same initial model. The study compares ordinary self-play, simple restarts and deep restarts at round 1500. See the [recovery article in Chinese](../../docs/recovery-training.md), [experimental protocol](../../results/paper/README.md) and [model index](../../models/index.json).

To recompute the comparisons, run `python scripts/recompute_paper.py` from the repository root with NumPy installed. The [archived records](../../results/paper/) support offline recalculation. The release includes inference weights. Resuming the original optimizer state would require additional checkpoints.

The newer 128D and 256D experiments use a different training schedule. Their scores are reported [separately](../../results/network-width/README.md).
