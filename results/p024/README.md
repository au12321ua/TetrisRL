# How do you choose among 55 models when a game can last billions of moves?

[中文详解](README.zh-CN.md) · [Round 1326 weights](../../models/p024-s101-r1326-avg.pt) · [Data and protocol](data.md) · [Sampling code](../../tetrisrl/experiments/weighted.py)

We used two simulation budgets to choose among 55 checkpoints from one training run. The first screen used 2.36 million moves per checkpoint. We retested the top six on fresh samples, then compared three finalists and two earlier models at 35.98 million moves each. We selected **round 1326**.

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

## Try it

Run these from the repository root. The first two commands need only Python and NumPy. The third plays the new network under ordinary uniform IID draws. The last runs a short sampler check on Linux with a C++17 compiler.

```bash
python scripts/recompute_p024.py
python scripts/recompute_p024_controls.py
uv run --locked scripts/play.py --policy p024-s101-r1326-avg --height 10 --device cpu
uv run --locked scripts/evaluate_weighted.py --height 7 --groups 1 --size 16 --steps 32 --warmup 8 --seed 900104 --device cpu
```

Use `python scripts/recompute_p024.py --json` for all comparisons. The short check only exercises the code. Its sample is too small to rank checkpoints.

## 1 · Give rare losses enough chances to appear

Consider two 10×7 boards. Both have mean column height 4.8 and zero holes. On the left, O, T, S and Z have no surviving placement. On the right every piece has a way out. Add one empty row at the top and both boards can survive all seven pieces.

```text
..........    ..........
.########.    ########..
.########.    ########..
.########.    ########..
.########.    ########..
.########.    ########..
.########.    ########..
```

The [enumeration test](../../tests/test_weighted.py) checks the 4/7 and 0/7 forced-loss probabilities. Whether a player finds a surviving move is another question.

Every policy sees the visible board and current piece, with no hold, preview or search. All pieces drop straight down. Lines clear before the overflow check. To study rare failures we change **how we sample histories**.

1. Start an independent group of *N* empty boards. Each slot carries probability mass 1/*N*.
2. Before each drop the sampler ranks all seven pieces from easiest to hardest on the current board. It uses each piece's best surviving tetr-ai score, putting forced losses last. If every move loses, the best terminal score orders those pieces. Ties go to the lower piece ID. A uniform rank from 0 to 6 gives a uniform piece because the order is a permutation.
3. At the start of a four-drop block, consider every parent and all 2,401 possible **rank strings**. They specify difficulties, with the actual piece determined only when its board is known. The player receives one piece at a time. Even when two models share a random stream, they can receive different pieces.
4. A fitted board score and the sum of the four ranks put each possibility in a stratum. Share the slots as evenly as possible across occupied strata. Within each, sample in proportion to incoming mass using a random offset and evenly spaced points. If a stratum carries 0.01 of the total mass and gets 8 slots, each child represents 0.00125. Counting all eight equally with the rest of the population would exaggerate that stratum's importance.
5. Play four moves. Add a slot's weight each time it tops out and immediately reset that board to empty. Then resample again. Histories can share ancestors. We measure uncertainty by resampling **whole independent groups**.

For a parent of weight *w*, the expected mass of any specific rank string is *w*/2,401. The [implementation](../../tetrisrl/experiments/weighted.py) first groups strings by sum, assigns a sum with multiplicity *m* mass *wm*/2,401, then samples uniformly from its *m* strings. The board score uses heights, holes, wells, transitions and proximity to the ceiling. The rank term adds 0.205 per unit above a sum of 12. The frozen coefficients came from four older snapshots. They allocate trials and never affect the model's move or reward.

**Scoring.** Average the weighted losses per move over the scoring window and then over groups at a given height. Call this rate *J*. Divide the four-slot reference rate by the tested rate. A ratio above one favors the tested model. The overall score is the geometric mean of the six ratios. For example, 1.13 means the reference rate is 1.13 times the tested rate. A short measurement from empty boards can retain warm-up bias. Inverting its rate does not establish mean lifetime.

### What changed the measurement?

- **Bad draws cluster near losses.** In 128 complete height-10 games by an earlier ten-slot network, 60 four-piece windows just before a loss had rank sum at least 16, versus 28 windows ending on move 256. We excluded the losing move. Board difficulty also changed, so these retrospective counts cannot predict the risk after a bad draw.
- **One history can dominate.** Reweighting entire stressed games gave one of 70 losses 91% of the total loss weight for a historical height-20 network. That motivated shorter blocks. In a separate height-16 heuristic experiment, just two sampled starting boards contributed 56.73% of early loss weight. Replaying all 106 recorded visits to their retrospectively defined board class put the *class* at 22.26%. The two exact visits contributed 0.152% in that library. A high-weight sample is worth investigating before generalizing from it.
- **Width and duration matter.** We compared [324 schedules and three ways of allocating a height-20 budget](diagnostics/README.md). On two historical networks, the relative RMS error in height-20 loss rate against independent splitting estimates was 19.53% for eight groups of 96 slots and 13.96% for one group of 768 slots per equal budget. The error ratio interval was 0.432–1.310. The wider group helped one network and hurt the other. We used multiple independent wide groups for the final screen.
- **The reference has uncertainty too.** On the original heuristic at height 20, a separate fitted sampler gave an inverse rate of 761.8 million pieces. [250 complete games](../h20-lifetime/tetr-ai-direct.csv) averaged 696.1 million. A fresh full-cycle splitting run gave 748.5 million. The 9.45% gap to the direct mean alone cannot identify sampler bias.

These development checks guided the design. The historical window, ancestry and full-cycle checks above are summaries. The release includes the schedule and width comparisons, the linear control counts and the neural selection archive. It omits the complete trajectory trees and raw simulation databases.

## 2 · What the new model sees

After a possible move, ask which of the seven shapes could **clear at least one line and survive** on their next drop. Count each shape once, even if several placements work. Under uniform IID draws, *K*/7 is the chance of having such an opportunity. It requires no knowledge of the upcoming piece. Clearing the entire board leaves *K* at zero, a good reason to let the network learn how to use this feature in context.

We first tried it with [four linear players](controls/README.md). Adding a fixed bonus to the original weights gave inconclusive results. Optimizing all 12 weights together gave **11,105 ± 672** lines on 10×10 versus **8,156 ± 515** from optimizing 11 weights. Medians were 8,239.5 and 5,303 over 256 paired games each, all uncapped. The mean ratio was **1.361 [1.164, 1.592]**. The corresponding 10×20 lifetime ratio was **0.818 [0.518, 1.294]**. These measurements concern the linear players only.

The new CNN and Transformer value network, `spatial_geom10q`, adds 64 initially zero weights to the ten-feature projection. It has **79,409 parameters**. As before, it picks the placement maximizing immediate lines plus 0.99 times predicted future value. Training targets use the best eight tetr-ai candidates per shape. At play time the policy considers every straight drop.

### Train and inspect the run

```bash
uv run --locked scripts/train.py --config configs/p024.json --output-dir out/p024-base
uv run --locked scripts/train.py --fork-from out/p024-base/run.checkpoints --restart p024 --output-dir out/p024-mixed
```

The [base run](../../configs/p024.json) trained from scratch for 1,200 rounds. Each height had 42 slots. The [continuation](../../configs/p024-mixed.json) trained another 300 rounds, assigning 1, 2, 3 and 4 slots at heights 10, 12, 16 and 20 respectively to difficult starts. We included the [three smaller-board pools](../../configs/p024-starts/) and reused the [height-20 pool](../training/starts.npz). A fork requires your own full checkpoint. Exact resume checks the source digest and runtime, so keep the code and environment of an ongoing run. The [released parameters](../../models/p024-s101-r1326-avg.pt) are an inference snapshot from 126 rounds into the continuation.

[training.csv](training.csv) records each of the 1,500 rounds, including exploration probability, learning rate, batch size, replay occupancy, loss, target statistics, transitions and optimizer updates. The four restart columns count **moves** from dedicated slots. Seed 101 produced 48,384,000 moves and 750,000 updates over the full run, taking 10.9 hours on an RTX 4090. Training used different settings from earlier runs. The neural comparison cannot isolate the effect of *K*/7.

## 3 · How round 1326 was chosen

We screened five ordinary checkpoints and 50 checkpoints spaced six rounds apart after the fork. Of the 55, six earned a retest. Within those six, splitting the first groups in half gave two top-three lists with **no overlap**. Removing one paired group changed membership 17 times in 40 attempts. On fresh groups, both halves retained 1326, 1290 and 1314, and all 40 deletions kept the same three.

The final screen used fresh groups again. Each cell below compares the model with the default four-slot network (`old4`). The earlier ten-slot network (`old10`) is a separate control. Both controls are round 1500. Only the first three rows could be selected.

| Round | H7 | H8 | H10 | H12 | H16 | H20 | Score [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1326** | 1.005 | 0.981 | 1.089 | 1.062 | 1.703 | 1.017 | **1.1201** [1.0946, 1.1465] |
| 1314 | 0.988 | 0.993 | 1.087 | 1.090 | 1.681 | 0.966 | 1.1116 [1.0838, 1.1390] |
| 1290 | 0.969 | 0.942 | 1.062 | 1.076 | 1.824 | 0.940 | 1.1015 [1.0754, 1.1271] |
| old10 | 0.996 | 1.004 | 0.963 | 0.996 | 1.849 | 0.944 | 1.0897 [1.0604, 1.1202] |
| old4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

We compared each candidate's lowest ratio with the best such minimum. Round 1290's minimum fell short. The interval comparing 1314's minimum with 1326's included one, so both went through to the overall score comparison. Round 1326 had the higher point estimate.

**Why double the height-20 budget?** Excluding height 20 would have selected 1314. This triggered a planned eight more groups per model. With the five shorter boards held fixed, the 1326/1314 overall score ratio was 0.9987 without height 20, 1.0098 with the first eight groups and 1.0055 with the second eight. Pooling all 16 gave 1.0076. The [selection script](../../scripts/recompute_p024.py) repeats this decision from group rates.

![Round 1326 versus the earlier ten-slot network. The advantage varies by height and scoring window.](ratios.svg)

**Against old10**, the strongest result was at height 10. Height 16 favored old10 by point estimate. The last two rows score the same trajectories from move 129 or 257 at heights 7–12. The overall ratio changes from **1.0279 [1.0021, 1.0538]** to **1.0242 [0.9960, 1.0529]**. The second interval includes one. Neither number tells us the difference in lines cleared or game lifetime.

Intervals use 10,000 paired group bootstrap draws. They describe sampling variation for these checkpoints. They do not adjust for multiple comparisons, selection, the decision to extend height 20, training variation or finite-window bias.

### Replay a batch

The commands below reproduce the first fine-screen batch for each extreme height with the released network. Use Linux, CUDA and a C++17 compiler. Use `--policy p020-s101-r1500-avg` for the four-slot reference or `--checkpoint` for your own compatible spatial value network.

```bash
uv run --locked scripts/evaluate_weighted.py --height 7 --device cuda --output out/h7.json
uv run --locked scripts/evaluate_weighted.py --height 20 --device cuda --output out/h20.json
```

| Height | Groups per model | Batch | Scored moves |
|---|---:|---:|---|
| 7, 8, 10, 12 | 90 each | 6 × 96 | 129–512 |
| 16 | 120 | 8 × 96 | 257–768 |
| 20 | 16 | 1 × 768 | 257–768 |

Increment `--start` by the number of groups in a batch. Group IDs start at zero. The first six group rates at height 7 average 0.00026516537. The first height-20 group gives 1.92699767 × 10⁻¹⁰. Small numerical differences across devices can change close moves. Use the [archived rates](fine.csv) for exact statistical recomputation. A zero-loss group remains in the output and marks the comparison unresolved.

Five policies took 179,896,320 simulated moves and 184.24 minutes on an RTX 4090 in the final screen. The original audit replayed every recorded move through the game engine and reran policy inference on a sample of 1,405,440 moves. [Archive coverage and data dictionary](data.md) · [Linear controls](controls/README.md) · [Earlier lifetime benchmark](../h20-lifetime/README.md)
