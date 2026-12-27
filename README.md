# TetrisRL · Playing Tetris without a preview

[Project site](https://au12321ua.github.io/TetrisRL/) · [简体中文](README.zh-CN.md) · [Setup and reproduction (Chinese)](docs/reproduction.md)

We trained a neural network through self-play to clear as many lines as possible in Tetris. Once it could routinely play long games on a 10×20 board, we ran into two problems. It rarely got a chance to practice escaping a high stack. And every time we wanted to see how much it had learned, we had to wait for it to lose.

Our preprint [*Learning to Recover in Tetris via Rare-Event Sampling*](https://doi.org/10.5281/zenodo.25405006) (Xingyao Huang, 2026) tackles the first problem by comparing three ways to continue training. **Research in this repository has since moved beyond the preprint.** We now have a faster way to screen checkpoints and a new feature that counts how many ways the next piece could clear a line.

## Game rules

- The board is 10 columns wide, with four hidden spawn rows. We test six visible heights of 7, 8, 10, 12, 16 and 20 rows.
- Every piece is an independent, uniform draw from seven shapes (IID). Players see the visible board and the current piece. There is no preview or hold.
- Pick a rotation and a column, then drop straight down. The piece locks on contact. It cannot slide under an overhang or rotate on the way down.
- **Clear full rows before checking for a top-out.** Cells above the cleared rows move down, including cells above the visible board. If any remain above the top, the game ends. The last clear counts.

## Round 1326 vs. the round 1500 deep-restart model

A single game can last billions of moves. To see more losses in a short test, we sample risky boards and difficult four-piece sequences more often and weight the outcomes by their probabilities under ordinary play.

We used two simulation budgets to choose among 55 checkpoints from one training run. The first screen used 2.36 million moves per checkpoint. We retested the top six on fresh samples, then compared three finalists and two earlier models at 35.98 million moves each. We selected [the averaged weights from round 1326](models/p024-s101-r1326-avg.pt).

Round 1326 scored **12.0% higher** across six board heights than the preprint’s **round 1500 deep-restart model**. The largest difference came on **10×16**, where the new network’s weighted top-out rate was **41.3% lower**. On 10×20 the score ratio was 1.0174 and the interval included 1, leaving the comparison unresolved.

| Board | Round 1326 relative score | Paired 95% interval |
|---|---:|---:|
| 10×7 | 1.0047 | 0.9739–1.0373 |
| 10×8 | 0.9811 | 0.9479–1.0160 |
| 10×10 | 1.0891 | 1.0270–1.1556 |
| 10×12 | 1.0616 | 0.9918–1.1361 |
| 10×16 | 1.7033 | 1.5904–1.8274 |
| 10×20 | 1.0174 | 0.9523–1.0917 |
| **Six-height score** | **1.1201** | 1.0946–1.1465 |

At each height we divide the weighted top-out rate per move of round 1500 by that of round 1326. Higher is better. The overall score is the geometric mean of the six ratios. The screening gain does not translate directly into lines cleared. We have no independent lifetime estimate for round 1326 yet, so round 1500 remains the default.

[How we designed the test (Chinese)](docs/weighted-pressure.md) · [Run the evaluator](scripts/evaluate_weighted.py) · [Recompute the scores](results/p024/data.md)

## Can a T clear this row?

Both boards have a mean column height of 10.2, a peak of 15 and four holes. All ten of our previous geometry features match. Drop the same T in the same place. The board on the left clears a line. The one on the right is one cell short.

![The orange T completes row 12 on the left. Column five is still empty on the right.](docs/media/clear-opportunities.svg)

Try all seven shapes. **Five** have a way to clear a line and survive on the left, **two** on the right. When our new network compares placements, it gets that fraction for each resulting board. The next draw stays hidden.

The 79,409-parameter network trained from scratch for 1,200 rounds, followed by 300 rounds of recovery practice. At heights 10, 12, 16 and 20 we started 1, 2, 3 and 4 parallel games respectively from difficult positions. Round 1326 was 126 rounds into this second stage.

[Finding the feature (Chinese)](docs/clear-opportunities.md) · [Try all seven shapes](https://au12321ua.github.io/TetrisRL/#boards) · [Training, results and commands](results/p024/README.md)

## Earlier work

On 10×20, the preprint estimated that deep restarts produced a mean lifetime **1.58×** that of simple restarts from the same parent network. A separate [long-game benchmark](https://au12321ua.github.io/TetrisRL/benchmark/) estimated **1.82 billion lines per game** for the default model (95% interval 1.39–2.38 billion).

[Preprint experiments and models](results/paper/README.md) · [First network](docs/technical-report.md) · [Recovery training](docs/recovery-training.md) · [Estimating lifetime](docs/h20-lifetime.md)

## Acknowledgments and license

Thanks to misakamm for [tetr-ai V2.0](https://github.com/misakamm/tetr-ai). We ported this player, adapted several board features and used its scores to rank the difficulty of each piece on a given board. [Contributors and porting notes](docs/credits.md)

Our code and released weights use the [MIT license](LICENSE). The port retains its [upstream copyright and license](THIRD_PARTY_NOTICES.md). The preprint is available under CC BY 4.0. [Cite this project](CITATION.cff)

<details markdown="1">
<summary>BibTeX for the preprint and software</summary>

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

```bibtex
@software{tetrisrl2026,
  author  = {au12321ua},
  title   = {TetrisRL: a self-play value network for straight-drop Tetris},
  year    = {2026},
  url     = {https://github.com/au12321ua/TetrisRL},
  version = {0.4.0}
}
```

</details>
