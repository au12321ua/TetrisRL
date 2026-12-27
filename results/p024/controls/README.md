# Can a linear policy use the chance of clearing a line?

[Back to checkpoint selection](../README.md) · [Complete games](episodes.csv) · [Splitting counts](stages.csv) · [Recomputation script](../../../scripts/recompute_p024_controls.py)

These tests concern **four linear players**. Round 1,326 is a neural network and took no part in this comparison. The labels A0–A3 are local to this study.

For each board after a placement, count how many of the seven possible next pieces have at least one straight drop that clears a line and survives. Call that count *K*. Under uniform IID draws the chance of such an opportunity is *K*/7. The player can compute it from the board alone.

We kept the project's game rules and tie-breaking fixed. The board is ten columns wide, with no hold or preview. Rows clear before the game checks for overflow. We varied the weights in the port of tetr-ai's linear score and whether the score could use *K*.

| Policy | How we chose the weights | 10×10 mean lines ± SE | Median lines | 10×20 mean lifetime in millions of pieces (95% interval) |
|---|---|---:|---:|---:|
| A0 | Original 11 weights | 8,703 ± 498 | 6,349 | 720 (527–984) |
| A1 | Original weights plus 750 × *K* | 8,155 ± 491 | 5,692.5 | 1,040 (735–1,471) |
| A2 | Retuned 11 weights together | 8,156 ± 515 | 5,303 | 736 (608–891) |
| A3 | Retuned 12 weights together, including the coefficient on *K* | 11,105 ± 672 | 8,239.5 | 603 (391–929) |

Adding the new term to the original policy left the comparison inconclusive on both boards. Retuning all 12 weights improved mean lines at height 10 by **36.1%** over retuning 11. The interval for the lifetime ratio at height 20 spans one. Each tuning run used a single seed. This comparison measures the resulting policies, and cannot isolate the effect of *K* or establish how well the change transfers to another training run.

| Comparison | 10×10 ratio of mean lines (95% interval) | 10×20 lifetime ratio (95% interval) |
|---|---:|---:|
| A1 / A0 | 0.937 (0.799–1.096) | 1.444 (0.873–2.391) |
| A3 / A2 | 1.361 (1.164–1.592) | 0.818 (0.518–1.294) |
| A3 / A0 | 1.276 (1.088–1.500) | 0.837 (0.510–1.375) |

## How to check the results

Run the following from the repository root with Python and NumPy.

```bash
python scripts/recompute_p024_controls.py
```

The JSON output contains the four summaries, differences in mean lines, paired ratios and intervals. It also separates the frequency of reaching a dangerous stack from the risk of losing during that excursion. A3 encountered danger less frequently than A2, about once per 5,221 pieces versus 4,436. Its estimated losses per million such excursions were higher, 8.67 versus 6.03.

**Height 10.** [episodes.csv](episodes.csv) contains 256 complete games per policy with matching seeds 241500000–241500255. Every game started empty and ended naturally. We resample paired game seeds 10,000 times with seed 241800000 and take the 2.5th and 97.5th percentiles.

**Height 20.** [stages.csv](stages.csv) contains one row per policy and source group. Each of the 32 groups per policy contains 128 segments from an empty board to the next empty board or loss. The `pieces` column counts moves in those segments. An `entry` starts when mean column height crosses 8 from below. Returning below 8 ends that excursion. We estimate the risk of reaching each successive height 10, 12, 14, 16 and 18, then topping out, before recovery. An early loss counts as success through subsequent stages.

Each stage stops at 64 successes. For each `attempts` column with count *N*, the fixed-success estimate is 63 / (*N* − 1). Multiply the six estimates by the group's number of entries to estimate its expected losses. Divide total pieces by total expected losses across groups to estimate mean lifetime. The paired interval uses a delete-one-group jackknife on the log ratio and a Student critical value with 31 degrees of freedom. All intervals are pointwise.

**Selection before testing.** A1 came from scanning 11 coefficients on 48 development sequences per height. All height-20 games in that scan reached the cap, so the shorter boards mattered for selection. A2 and A3 used the cross-entropy method with 12 rounds of 96 candidates and eight elites, screening on 2, 6 and 16 games per height in successive stages. Validation picked rounds 12 and 4 respectively. Development used heights 7, 8, 10, 12, 16 and 20. This archive covers the frozen-policy tests. It omits the optimizer runs, fitted weights and raw trajectories.
