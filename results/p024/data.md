# Recomputing the P-024 checkpoint choice

[Study and results](README.md) · [Protocol](protocol.json) · [NumPy implementation](../../scripts/recompute_p024.py)

Run either command from the repository root with Python and NumPy. Neither command loads the game, PyTorch or a checkpoint.

```bash
python scripts/recompute_p024.py
python scripts/recompute_p024.py --json > p024.json
```

The first command prints the shortlist, the six-height scores, the chosen round and two paired comparisons. The JSON also includes the initial 55 scores, split samples, comparisons with and without height 20, alternative scoring windows, leave-one-group-out counts and concentration of weighted losses. Each interval is a triple `[estimate, lower_95, upper_95]`. The script checks both CSV digests and requires every expected group. A zero group rate would leave a ranking unresolved. No scored group here had a zero rate.

## What the files contain

A **group** is one independently simulated population, starting from empty boards. Every four moves the simulator resamples within each population. Many descendants can therefore share a history. Comparisons pair entire populations by group ID within a height. The runs start with matching random streams across policies. The boards and actual pieces can diverge.

| File | Rows | Measurements |
|---|---:|---|
| [screen.csv](screen.csv) | 2,600 | 57 models × 40 groups in `initial`, then 8 × 40 fresh groups in `retest` |
| [fine.csv](fine.csv) | 2,480 | Five models × 496 new groups, including the extra eight groups per model at height 20 |
| [protocol.json](protocol.json) | | Simulation settings, bootstrap keys, model IDs and SHA-256 hashes, timings and original audit totals |

Both CSVs use `height`, `model` and `group` as identifiers. A numeric model label identifies an averaged P-024 checkpoint by round. The two controls `old4` and `old10` are the earlier four- and ten-restart-slot networks at round 1,500. The two bundled weights used here are [old4](../../models/p020-s101-r1500-avg.pt) and [1326](../../models/p024-s101-r1326-avg.pt). The protocol lists digests for all 57 weights under `snapshots`. In all arrays indexed by height, the order is 7, 8, 10, 12, 16, 20.

The **rate** for a group over a window is the sum of the weights of all particles that top out during the window, divided by the number of moves in that window. Each population carries total weight one at every move. A particle starts again on an empty board after a top-out. In particular, the rate counts repeated top-outs rather than the fraction of particles that ever failed.

- In `screen.csv`, `rate` covers moves 257–512 at heights 7–12 and 257–768 at heights 16 and 20. The `stage` column identifies initial group IDs starting at 3000 and retest IDs starting at 3100. All groups have 96 particles.
- In `fine.csv`, `rate1` through `rate6` cover consecutive blocks of 128 moves, starting at move 1. The last two cells are blank where simulation stopped at 512. At heights 7–12 the main analysis averages blocks 2–4. The sensitivity check uses blocks 3–4. At heights 16 and 20 both use blocks 3–6. Warm-up moves can still affect the boards being scored.
- The final column `root_share` is the largest fraction of that group's **main-window** loss weight attributable to descendants of one start from an empty board. Each first move after a clear to empty or a top-out begins a new root. Multiply this fraction by the group's share of total loss weight at that height for that model, then take the maximum across groups to get `largest_root`. This is a concentration diagnostic. It does not enter the score.

For example, the first height-7 group for `old4` has main-window rate approximately 0.0002947, the mean of the second, third and fourth block rates in the first data row. The group alone carries only part of this model's total at height 7.

## Following the decision

1. For each model and height, average the rates across groups. Divide the corresponding `old4` average by that average. Take the geometric mean of these six ratios for the score. Higher scores indicate lower weighted top-out rates relative to `old4`.
2. Pick the six highest-scoring P-024 rounds from 55. Retest all six and both controls. Carry forward the three highest-scoring rounds on the fresh groups. In the JSON, `screen.initial_scores` includes all snapshots and the controls. The split and deletion checks in `screen.initial` are restricted to those six candidates. The `flags` list revisits every height-specific ratio of at least 1.5 between two of the six. Its `wins` count is the number of fresh groups where the numerator model had a lower rate.
3. Use fresh groups again for the fine screen. For each height sample its group IDs with replacement, preserving all five model columns. Recompute all scores and each model's minimum across heights in every draw. Use 10,000 draws and the 2.5th and 97.5th percentiles. To reproduce the random indices use NumPy's `default_rng(SeedSequence(242330000, spawn_key=(1, height)))` and `integers(n, size=(10000, n))`, with `n` the group count for that comparison.
4. Compare candidate minima with the highest observed candidate minimum. Keep the leader and anyone whose paired ratio interval includes one, then choose the highest point score among those eligible. Both controls remain outside the candidate set.
5. Start with height-20 groups 0–7. Add groups 8–15 if height 20 is the chosen model's weakest height or omitting it changes the choice. The latter condition triggered. `first8` and `extra8` reuse the same five lower heights. `primary` uses all 16 groups at height 20. `warm256` uses the later window on the same trajectories. The separate `base_halves` and `final_halves` split the groups at **every** height.

The intervals describe sensitivity to group sampling for these fixed checkpoints. They exclude uncertainty from training seeds, checkpoint selection, the supplement decision and finite-window bias. They are pointwise intervals without adjustment for multiple comparisons. No independent evaluation of natural game lifetime or lines cleared is included for round 1,326.

## Scope of the archive

The CSVs support recomputing the decision from group measurements. They omit individual actions, particle weights, ancestry trees and the other checkpoints. The `audit` field records checks performed on the original trajectories. The archived aggregates alone cannot rerun those checks. The screen replay covered both batches for the eight retested models. The fine replay covered all recorded moves and independently re-evaluated the policy on samples of one move per 128-move block across all slots. Simulation times include warm-up and inference, excluding file I/O, loading and verification.
