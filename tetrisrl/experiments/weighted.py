"""Four-drop joint resampling for the six-height P-024 development screen."""

from itertools import product

import numpy as np

from tetrisrl.experiments.lifetime_policy import FrozenBoardStepper
from tetrisrl.native.heuristic import tetrai_piece_order

HEIGHTS = (7, 8, 10, 12, 16, 20)
BLOCK = 4
STREAM = 102
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.int8)
POP = BITS.sum(1, dtype=np.int16)
# Frozen log-linear projection fitted on historical networks. Integer thousandths.
COEF = np.array([66, -187, 575, 55, 6, 298, -18, 55, 123, 55, -46, 205])
RANKS = np.array(list(product(range(7), repeat=BLOCK)), dtype=np.int8)
SUMS = RANKS.sum(axis=1)
SIZE = np.bincount(SUMS)
START = np.cumsum(SIZE) - SIZE
TABLE = RANKS[np.argsort(SUMS, kind="stable")]


class ScreeningPolicy(FrozenBoardStepper):
    heights = HEIGHTS

    @staticmethod
    def _predictor(network, device):
        from tetrisrl.learning.fvi.evaluation import PackedEvaluationPredictor
        return PackedEvaluationPredictor(network, device)


def features(rows):
    """Each board is an array of 10-bit masks, top to bottom."""
    h = rows.shape[1]
    filled = np.bitwise_or.accumulate(rows, axis=1)
    heights = BITS[filled].sum(1, dtype=np.int32)
    total = heights.sum(1)
    peak = heights.max(1)
    mask = filled ^ rows
    holes = POP[mask].sum(1)
    layers = (mask != 0).sum(1)
    highest = np.where(holes, h - np.argmax(mask != 0, axis=1), 0)
    edge = POP[mask & 513].sum(1)
    lower = np.minimum(np.roll(heights, 1, axis=1), np.roll(heights, -1, axis=1))
    lower[:, [0, -1]] = heights[:, [1, -2]]
    deep = np.maximum(lower - heights - 2, 0).sum(1)
    vertical = (POP[rows[:, :-1] ^ rows[:, 1:]].sum(1)
                + POP[1023 ^ rows[:, -1]] + POP[rows[:, 0]] - 10)
    horizontal = (POP[(rows ^ (rows >> 1)) & 511] + (1 - rows % 2) + (1 - rows // 512)).sum(1) - 2*h
    close = np.maximum(heights - (h-3), 0).sum(1)
    return np.stack([total, holes, layers, highest, edge, deep, 10*peak - total, vertical,
                     horizontal, np.maximum(peak - (h-4), 0)**2, close], axis=1)


def bins(rows):
    """One stratum per (parent, rank sum). The score never enters the player's payoff."""
    board = features(rows) @ COEF[:-1]
    score = board[:, None] + (np.arange(len(SIZE)) - 12) * COEF[-1]
    return np.clip(score // 1000 - 1, 0, min(rows.shape[1] + 1, len(rows) - 1))


def resample(rows, weights, rng):
    """Systematic sampling per stratum, then uniform ranks conditional on their sum."""
    n = len(rows)
    labels = bins(rows).ravel()
    probs = (weights[:, None] * (SIZE / len(TABLE))).ravel()
    order = np.argsort(labels, kind="stable")
    strata = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    each, extra = divmod(n, len(strata))
    # Consume n draws even if there are fewer strata, for paired stream alignment.
    offsets = rng.random(n)
    chosen = np.empty(n, np.int32)
    mass = np.empty(n)
    start = 0
    for j, ids in enumerate(strata):
        count = each + int(j < extra)
        cdf = np.cumsum(probs[ids])
        u = (np.arange(count) + offsets[j]) / count
        sl = slice(start, start + count)
        chosen[sl] = ids[np.searchsorted(cdf, u * cdf[-1], side="right")]
        mass[sl] = cdf[-1] / count
        start += count
    parents, sums = divmod(chosen, len(SIZE))
    ranks = TABLE[START[sums] + rng.integers(SIZE[sums])]
    if not (mass > 0).all() or abs(mass.sum() - 1) > 1e-12:
        raise ArithmeticError("particle weights lost probability mass")
    return parents, mass, ranks


def simulate(step, *, height, groups, size, steps, seed, start=0):
    """Return weighted losses at each turn. Batch only the policy calls across groups."""
    if (height not in HEIGHTS or groups < 1 or size < height + 2 or steps < BLOCK
            or steps % BLOCK or min(seed, start) < 0):
        raise ValueError("invalid height, population, block length or stream")
    streams = [np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STREAM, height, i)))
               for i in range(start, start + groups)]
    rows = np.zeros((groups, size, height), np.uint16)
    weights = np.full((groups, size), 1 / size)
    ranks = np.empty((groups, size, BLOCK), np.int8)
    losses = np.empty((steps, groups))
    ids = np.arange(groups * size)
    boards = rows.reshape(-1, height)
    for t in range(0, steps, BLOCK):
        for g, gen in enumerate(streams):
            parents, mass, ranks[g] = resample(rows[g], weights[g], gen)
            rows[g], weights[g] = rows[g, parents], mass
        for k in range(BLOCK):
            # Ranks specify a permutation lookup on the *current* board. Future
            # ranks never reach the policy. A loss immediately resets that slot.
            pieces = tetrai_piece_order(boards)[ids, ranks[:, :, k].ravel()]
            after, dead = step(boards, pieces)
            losses[t+k] = (weights * dead.reshape(groups, size)).sum(1)
            boards[:] = after
            boards[dead] = 0
    return losses
