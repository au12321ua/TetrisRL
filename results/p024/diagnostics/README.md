# Choosing a screening budget

[Back to checkpoint selection](../README.md) · [Checkpoint selection data](../data.md)

These two development studies used earlier networks. The labels `m` and `t` identify four and ten restart slots respectively, followed by the training round. All six averaged checkpoints came from one parent run, seed 101. The studies target uniform IID draws on ten columns under `project_rules_v2`, with straight drops, no preview and no hold.

## How many groups and moves per height?

[Schedules](schedules.csv) contains 324 combinations evaluated on the **same two batches** of groups. The first batch informed the schedule choice. The second used fresh random streams and the same six networks. Schedules share group subsets and time windows within each batch. There were 324 configurations, far fewer independent measurements.

| Schedule | Moves per model | Development spread | Fresh spread | Cross-batch RMS |
|---|---:|---:|---:|---:|
| Original | 1,966,080 | 0.1807 | 0.1974 | 0.1175 |
| Mixed | 2,064,384 | 0.1128 | 0.1206 | 0.0256 |
| low6 | 2,359,296 | 0.1078 | 0.1166 | 0.0368 |
| low4-8 | 2,359,296 | 0.1064 | 0.1142 | 0.0416 |

Among 291 configurations costing at most 120% of the original, `low6` had the lowest development spread when we required more than four groups on all four shorter boards and longer windows on both taller boards. Removing those constraints favored `low4-8`. Spread measures repeatability. It cannot establish which round plays the longest natural games.

The [two baselines](baselines.csv) use the same columns. The original schedule used earlier strata, with joint board and piece stratification only at height 20. Mixed used the grid's risk strata but also extended the window at height 12. The gain over the original includes changes to the sampler.

- `groups7_8` and `groups10_12` apply to each of the two indicated heights. The other group counts apply to one height each. Every group has 96 particles and 256 warm-up moves. Heights 7, 8 and 10 score 256 moves. The `scored` columns give the remaining window lengths. Total `moves` includes warm-up.
- [Group rates](group-rates.csv) gives weighted top-outs per move for each checkpoint. Filter by `batch`, `sampler` (`grid` includes mixed), `height` and `scored_moves`. Within a filter, `index` identifies a paired group. Windows with different lengths can use the same trajectories.
- For `dev_spread` or `fresh_spread`, at each height enumerate all unordered pairs of disjoint subsets of half the requested group count from the available rows. For each subset average rates by model, then compute the 15 pairwise log ratios. Let *v* be the mean squared change between subset log ratios, averaging over all splits and model pairs at this height. The six-height spread is `sqrt(sum(v)) / 6`, treating the heights independently.
- For `top3`, use the first requested number of groups by index, then rank by the six-height geometric mean of reciprocal rates. `cross_batch_rms` measures the RMS change of the 15 combined log ratios between the two full batches. This comparison has just one fresh batch. Times are RTX 4090 simulation seconds per model. Blank cells mean the required subset ran within a larger batch without separate timing.

## Eight narrow populations or one wide population?

[Height-20 rates](height20.csv) gives six repeats per method for each of two earlier networks. Each repeat uses 768 particles × 768 moves, or 589,824 placements. We score the last 512 moves. Models share random stream IDs within a repeat. Methods use separate streams. The first two narrow repeats reuse the two grid batches. We had already seen the historical references and one wide result when setting the repeat count.

| Method | Groups × slots | Stratification | Relative RMSE of top-out rate |
|---|---:|---|---:|
| narrow | 8 × 96 | Original risk coefficients | 19.53% |
| wide | 1 × 768 | Same coefficients | 13.96% |
| fit | 1 × 768 | Refit on each model's earlier games at heights 16 and 20 | 17.03% |

Each row's `rate` averages weighted top-outs per move across its groups. `reference_pieces` is the corresponding historical estimate of mean lifetime from independent splitting. In [references.csv](references.csv), sum `pieces` and divide by the sum of `expected_losses` for each model to recover this value. Each of the 32 source groups includes 128 complete segments and four sets of splitting continuations. The 32 groups are paired by model. Simulation `seconds` exclude collecting historical data and fitting coefficients.

Recompute the relative root-mean-square errors from this directory with Python.

```python
import csv, math, statistics
with open("height20.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for method in ("narrow", "wide", "fit"):
    errors = [float(r["rate"]) * float(r["reference_pieces"]) - 1
              for r in rows if r["method"] == method]
    print(method, f"{math.sqrt(statistics.mean(x*x for x in errors)):.2%}")
```

The wide method's advantage came mainly from `t1400`. On `m1500` the error rose from 13.05% to 15.75%. Resampling paired source groups and paired repeats gives a wide-to-narrow RMSE ratio of 0.715 with a 95% interval of 0.432–1.310. These estimates include sampling error in the references. Six repeats on two related checkpoints give limited evidence about other policies.

To reproduce the interval, use NumPy `default_rng(SeedSequence(242200000, spawn_key=key))`. Draw 10,000 rows of 32 group indices with replacement using key `(2,)` and recompute both reference lifetimes for each row. Draw 10,000 rows of six repeat indices with replacement for each method, using keys `(3, 0)`, `(3, 1)` and `(3, 2)` in table order. Keep both models together at each index. Compute the RMSE ratio within each draw and take its 2.5th and 97.5th percentiles.
