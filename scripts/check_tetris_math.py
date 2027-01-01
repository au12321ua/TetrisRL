"""Finite, deterministic certificates for the occupancy measures preprint. No gameplay sampling."""

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tetrisrl.game.engine import PIECE_NAMES, Tetris, column_tops
from tetrisrl.game.rules import PROJECT_RULES

SCALE = 1 << 38
SEED = 31007171  # Only initializes the engine. Every piece is explicitly set.


@dataclass
class Graph:
    width: int
    height: int
    boards: list[tuple[int, ...]]
    actions: list[list[tuple[int, int]]]
    starts: np.ndarray
    end: np.ndarray  # The last extra state (len(boards)) means terminal.
    lines: np.ndarray
    features: dict[str, np.ndarray]

    @property
    def n(self):
        return len(self.boards)

    def labels(self, name):
        """A group of pre-draw boards is one cell. Number empty board's group first."""
        if name == "full":
            return np.arange(self.n)
        if name == "rank":
            return forced_depth(self) - 1
        if name == "mirror":
            table = np.array([int(f"{i:0{self.width}b}"[::-1], 2) for i in range(1 << self.width)])
            boards = np.asarray(self.boards)
            left = boards @ (1 << (self.width * np.arange(self.height)))
            right = table[boards] @ (1 << (self.width * np.arange(self.height)))
            return np.unique(np.minimum(left, right), return_inverse=True)[1]
        f = np.column_stack([self.features[c] for c in name.split("+")])
        return np.unique(f, axis=0, return_inverse=True)[1].ravel()


def enumerate_graph(width, height, *, settlement="post"):
    """BFS on live pre-draw boards. Variants only change overflow timing and scoring.

    post credits final clears, post0 ignores them, and pre0 stops at lock overflow.
    All three keep the same straight drops from above, including losing actions.
    """
    if settlement not in ("post", "post0", "pre0"):
        raise ValueError(f"Unknown settlement: {settlement}")
    game = Tetris(height, width, SEED, "iid", PROJECT_RULES)
    actions = []
    for p in range(7):
        game.piece = p
        actions.append(game.legal_placements())
    starts = np.r_[0, np.cumsum(list(map(len, actions)))[:-1]]
    boards = [(0,) * height]
    ids = {boards[0]: 0}
    nxt, clear = [], []
    for board in boards:  # New successors are appended to this BFS queue.
        game.rows = list(board)
        tops = column_tops(game.rows, width)
        dest, scores = [], []
        for p, choices in enumerate(actions):
            game.piece = p
            for rot, col in choices:
                if settlement == "pre0" and game.drop_row(rot, col, tops=tops) < 0:
                    dest.append(-1)
                    scores.append(0)
                    continue
                s = game.preview_place(rot, col, tops=tops)
                target, lines = tuple(s[0]), s[1]
                if not s.terminal and target not in ids:
                    ids[target] = len(boards)
                    boards.append(target)
                dest.append(-1 if s.terminal else ids[target])
                scores.append(0 if s.terminal and settlement == "post0" else lines)
        nxt.append(dest)
        clear.append(scores)
    end = np.array(nxt, dtype=np.int32)
    end[end < 0] = len(boards)
    cells = (np.asarray(boards)[:, :, None] >> np.arange(width)) & 1
    skyline = np.max(cells * np.arange(height, 0, -1)[None, :, None], axis=1)
    features = {
        "peak": skyline.max(1),
        "total": skyline.sum(1),
        "mass": cells.sum((1, 2)),
        "skyline": skyline,
        "columns": cells.sum(1),
        "rows": cells.sum(2),
    }
    return Graph(width, height, boards, actions, starts, end, np.array(clear, dtype=np.int64), features)


def viable(g, label):
    """Greatest set in which an optimistically chosen representative can always continue."""
    size = int(label.max()) + 1
    active = np.r_[np.ones(size, bool), False]
    nxt = np.r_[label, size][g.end]
    depths = [size]
    while True:
        safe = np.logical_or.reduceat(active[nxt], g.starts, axis=1).all(1)
        new = np.zeros(size + 1, bool)
        np.logical_or.at(new, label, safe)
        assert np.all(new <= active)
        if np.array_equal(active, new):
            return new[:-1], safe, depths
        depths.append(int(new.sum()))
        active = new


def forced_depth(g):
    """Earliest possible forced loss, using worst-case draws and best replies.

    Requires a uniformly absorbing graph. Zero denotes the terminal state.
    At step j the recursion returns the true depth capped at j.
    """
    r = np.zeros(g.n + 1, int)
    for _ in range(g.n + 1):
        nxt = 1 + np.maximum.reduceat(r[g.end], g.starts, axis=1).min(axis=1)
        if np.array_equal(nxt, r[:-1]):
            return nxt
        r[:-1] = nxt
    raise ValueError("There is a nonempty set that can survive every piece forever")


def rank_bound(g):
    """A single additional test function makes total mass bounded, in integer arithmetic."""
    r = forced_depth(g)
    h = int(r.max())
    p = len(g.actions)
    # w_i = p^h + ... + p^(h-i+1), including w_0 = 0.
    w = [0]
    for i in range(h):
        w.append(w[-1] + p ** (h - i))
    assert h == len(set(r))
    levels = np.array(w, dtype=object)[np.r_[r, 0]]
    gain = np.maximum.reduceat(levels[g.end], g.starts, axis=1).sum(1)
    assert (p * (levels[:-1] - 1) >= gain).all()
    return {"limit": h, "counts": np.bincount(r).tolist()[1:], "time_bound": w[-1]}


def backup(g, label, values, alive):
    """Integer *sum* over the seven pieces. Pick a board before drawing the piece."""
    future = np.r_[values[label], 0][g.end]
    score = future + (SCALE if alive else SCALE * g.lines)
    per_board = np.maximum.reduceat(score, g.starts, axis=1).sum(1)
    out = np.zeros_like(values)
    np.maximum.at(out, label, per_board)
    return out


def small_candidate(g, label, alive):
    """Suggest values by solving a succession of small policy systems.
    Floating-point convergence is not the certificate. The integer residual below is.
    """
    n = int(label.max()) + 1
    v = np.zeros(n)
    ids = np.r_[label, n][g.end]
    for _ in range(100):
        q = np.r_[v, 0.0][ids] + (1 if alive else g.lines)
        per_board = np.maximum.reduceat(q, g.starts, axis=1).sum(1)
        best = np.full(n, -np.inf)
        np.maximum.at(best, label, per_board)
        winners = np.flatnonzero(per_board == best[label])
        reps = np.full(n, g.n)
        np.minimum.at(reps, label[winners], winners)
        choice = np.column_stack(
            [j + q[reps, j : j + len(a)].argmax(1) for j, a in zip(g.starts, g.actions, strict=True)]
        )
        successor = ids[reps[:, None], choice]
        counts = np.zeros((n, n + 1))
        np.add.at(counts, (np.arange(n)[:, None], successor), 1)
        rhs = np.full(n, 7) if alive else g.lines[reps[:, None], choice].sum(1)
        updated = np.linalg.solve(7 * np.eye(n) - counts[:, :-1], rhs)
        if np.max(np.abs(updated - v)) < 1.0e-9:
            assert updated.min() > -1.0e-8 and updated.max() * SCALE < 2**58
            return np.maximum(0, np.rint(SCALE * updated)).astype(np.int64)
        v = updated
    raise RuntimeError("Small policy system did not stabilize")


def solve(g, label, alive):
    """Only for transient relaxations. Simultaneous iteration, rounding down."""
    if g.height >= 3 and label.max() < 100:
        v = small_candidate(g, label, alive)
        err = int(np.abs(backup(g, label, v, alive) - 7 * v).max())
        assert err < 7 * SCALE and err < 1000
        return v, err
    v = np.zeros(int(label.max()) + 1, np.int64)
    for _ in range(10000):
        assert v.max() < 2**58  # Intermediate seven-term sums fit in int64.
        residual = backup(g, label, v, alive) - 7 * v
        assert residual.min() >= 0
        if residual.max() < 7:
            return v, int(residual.max())
        v += residual // 7
    raise RuntimeError("No fixed-point certificate within the iteration limit")


def certify(g, name):
    label = g.labels(name)
    active, _, depths = viable(g, label)
    ans = {"cells": len(active), "survival_sets": depths, "empty_viable": bool(active[label[0]])}
    if active.any():
        return ans
    vt, dt = solve(g, label, True)
    vl, dl = solve(g, label, False)
    t_upper = F(7 * int(vt[label[0]]), 7 * SCALE - dt)
    bound = max(dt, dl) * t_upper / (7 * SCALE)
    ans.update(
        lines=int(vl[label[0]]) / SCALE,
        duration=int(vt[label[0]]) / SCALE,
        lines_int=int(vl[label[0]]),
        time_int=int(vt[label[0]]),
        residual_lines=dl,
        residual_time=dt,
        error_fraction=str(bound),
        error_bound=math.nextafter(float(bound), math.inf) if bound else 0.0,
    )
    return ans


def refine(g, keep_actions):
    """Coarsest partition preserving (reward, successor class) for each piece.
    Without labels, actions may be matched in either direction, with repetitions ignored.
    """
    label = np.zeros(g.n, dtype=int)
    sizes = [1]
    while True:
        term = int(label.max()) + 1
        outcomes = 5 * np.r_[label, term][g.end] + g.lines
        if keep_actions:
            code = np.column_stack([label, outcomes])
            _, new = np.unique(code, axis=0, return_inverse=True)
            new = new.ravel()
        else:
            groups = {}
            by_piece = np.split(outcomes, g.starts[1:], axis=1)
            new = np.empty(g.n, dtype=int)
            for i, rows in enumerate(zip(*by_piece, strict=True)):
                key = (label[i],) + tuple(frozenset(row) for row in rows)
                new[i] = groups.setdefault(key, len(groups))
        n = int(new.max()) + 1
        if n == sizes[-1]:
            return sizes, label
        sizes.append(n)
        label = new


def inverse(a):
    """Plain Gauss-Jordan over rationals. This is used on the 14-state example only."""
    n = len(a)
    rows = [[F(v) for v in row] + [F(i == j) for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        k = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[k] = rows[k], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i and rows[k][i]:
                rows[k] = [v - rows[k][i] * w for v, w in zip(rows[k], rows[i], strict=True)]
    return np.array([row[n:] for row in rows], dtype=object)


def distribution(g, mode):
    """Conditional action probabilities, separately normalized inside each piece."""
    size = g.end.shape
    if mode == "uniform":
        return np.tile([F(1, len(aa)) for aa in g.actions for _ in aa], (g.n, 1))
    v, _ = solve(g, g.labels("full"), mode == "time")
    q = np.r_[v, 0][g.end] + (SCALE if mode == "time" else SCALE * g.lines)
    policy = np.full(size, F(0), dtype=object)
    for j, count in zip(g.starts, map(len, g.actions), strict=True):
        policy[np.arange(g.n), j + q[:, j : j + count].argmax(1)] = F(1)
    return policy


def exact(g, policy):
    """Fixed-policy Green matrix, visits, x, means, variances, renewal and flow residuals."""
    n = g.n
    assert policy.shape == g.end.shape
    assert (policy >= 0).all() and (np.add.reduceat(policy, g.starts, axis=1) == 1).all()
    prob = policy * F(1, 7)
    k = np.full((n, n + 1), F(0), dtype=object)
    np.add.at(k, (np.arange(n)[:, None], g.end), prob)
    I = np.eye(n, dtype=int)
    N = inverse(I - k[:, :-1])
    d = N[0]
    x = d[:, None] * prob
    assert (d @ k == np.r_[d - I[0], 1]).all()
    assert (np.add.reduceat(x, g.starts, axis=1) * 7 == d[:, None]).all()
    assert (x[g.end == n].sum() == 1) and (x.sum() == d.sum())
    scores = g.lines.astype(object)
    v = N @ (scores * prob).sum(1)
    t = N.sum(1)
    assert (x * scores).sum() == v[0]
    q = scores + np.r_[v, F(0)][g.end]
    u = np.add.reduceat(q * policy, g.starts, axis=1)
    assert (u.sum(1) * F(1, 7) == v).all()
    counts = list(map(len, g.actions))
    noise_piece = ((u - v[:, None]) ** 2).sum(1) * F(1, 7)
    noise_action = (prob * (q - np.repeat(u, counts, axis=1)) ** 2).sum(1)
    var = d @ (noise_piece + noise_action)
    assert var == d @ ((2 * q - scores) * scores * prob).sum(1) - v[0] ** 2
    assert 2 * d @ t - t[0] - t[0] ** 2 == (x * (F(1) + np.r_[t, F(0)][g.end] - t[:, None]) ** 2).sum()
    seg_k = k[:, :-1].copy()
    seg_k[:, 0] = F(0)
    seg_N = inverse(I - seg_k)
    fail = seg_N @ k[:, n]
    assert d[0] * fail[0] == 1 and (seg_N[0] == d * fail[0]).all()
    facts = {
        "lines": v[0],
        "time": t[0],
        "empty_visits": d[0],
        "fail": fail[0],
        "var_lines": var,
        "piece_var": d @ noise_piece,
        "action_var": d @ noise_action,
    }
    return facts, (x, d, k, N, v, t, fail)


def verify_optima(g):
    """Verify primal and dual certificates, not just iteration convergence."""
    data = {}
    for mode in ("uniform", "lines", "time"):
        facts, (x, _, _, _, v, t, _) = exact(g, distribution(g, mode))
        if mode != "uniform":
            value, c = (v, g.lines) if mode == "lines" else (t, 1)
            q = c + np.r_[value, F(0)][g.end]
            dual = np.maximum.reduceat(q, g.starts, axis=1)
            slack = np.repeat(dual, list(map(len, g.actions)), axis=1) - q
            assert (slack >= 0).all() and (x * slack == 0).all()
            assert (dual.sum(1) * F(1, 7) == value).all()
            assert (x * c).sum() == value[0]
        data[mode] = {k: str(z) for k, z in facts.items()}
    return data


def transition_width(g):
    """Exact worst ambiguity of the (B,p,F)-flow with unmarked termination."""
    flows = []
    values = []
    kernels = []
    for mode in ("lines", "time"):
        pi = distribution(g, mode)
        facts, (x, _, _, _, _, _, _) = exact(g, pi)
        values.append(facts["lines"])
        logs = np.full((g.n, 7, g.n + 1), F(0), dtype=object)
        k = logs.copy()
        for i in range(g.n):
            for p, j in enumerate(g.starts):
                for e in range(j, j + len(g.actions[p])):
                    logs[i, p, g.end[i, e]] += x[i, e]
                    k[i, p, g.end[i, e]] += pi[i, e]
        flows.append(logs)
        kernels.append(k)
    assert (flows[0] == flows[1]).all() and (kernels[0] == kernels[1]).all()
    spread = np.zeros_like(g.lines)
    for i in range(g.n):
        for p, j in enumerate(g.starts):
            group = {}
            for e in range(j, j + len(g.actions[p])):
                group.setdefault(g.end[i, e], []).append(e)
            for dest, block in group.items():
                diff = np.ptp(g.lines[i, block])
                assert dest == g.n or diff == 0
                spread[i, block] = diff
    certificate = verify_optima(replace(g, lines=spread))["lines"]
    assert F(certificate["lines"]) == values[0] - values[1]
    return certificate["lines"]


def support_point(g, time_weight, line_weight):
    """Exact optimum of a signed linear combination. Small 5x1 graph only."""
    assert (g.width, g.height) == (5, 1)
    c = time_weight + line_weight * g.lines.astype(object)
    pi = distribution(g, "lines")
    for _ in range(100):
        facts, (x, _, _, _, v, t, _) = exact(g, pi)
        value = time_weight * t + line_weight * v
        score = c + np.r_[value, F(0)][g.end]
        best = np.maximum.reduceat(score, g.starts, axis=1)
        if (best.sum(1) * F(1, 7) == value).all():
            gap = np.repeat(best, list(map(len, g.actions)), axis=1) - score
            assert (gap >= 0).all() and (gap * x == 0).all()
            assert value[0] == (c * x).sum()
            return facts["time"], facts["lines"]
        pi.fill(F(0))
        for j, actions in zip(g.starts, g.actions, strict=True):
            col = j + score[:, j : j + len(actions)].argmax(1)
            pi[np.arange(g.n), col] = F(1)
    raise RuntimeError("Policy iteration failed to certify a signed direction")


def lifetime_polygon(g):
    """Certify all exposed vertices and supporting half-planes of the (E T,E L) set."""
    directions = [(-1, 0), (1, -2), (5601, -5602), (2, -1), (0, 1)]
    vertices = [support_point(g, *d) for d in directions]
    assert len(set(vertices)) == 5
    faces = []
    # The candidate vertices are counterclockwise. Check each consecutive
    # supporting line by optimizing along its outward normal on the full graph.
    for i, (t0, l0) in enumerate(vertices):
        t1, l1 = vertices[(i + 1) % len(vertices)]
        a, b = l1 - l0, t0 - t1
        scale = a.denominator * b.denominator
        a, b = int(a * scale), int(b * scale)
        divisor = math.gcd(a, b)
        a, b = a // divisor, b // divisor
        bound = a * t0 + b * l0
        assert bound == a * t1 + b * l1
        assert all(a * t + b * l < bound for t, l in vertices if (t, l) not in ((t0, l0), (t1, l1)))
        top = support_point(g, a, b)
        assert a * top[0] + b * top[1] == bound
        faces.append([a, b, str(bound)])
    # Vertical width is piecewise linear and attains its maximum at a vertex abscissa.
    sections = {}
    for t, _ in vertices:
        values = [
            t0[1] + (t - t0[0]) * (t1[1] - t0[1]) / (t1[0] - t0[0])
            for i, t0 in enumerate(vertices)
            for t1 in (vertices[(i + 1) % len(vertices)],)
            if t0[0] != t1[0] and min(t0[0], t1[0]) <= t <= max(t0[0], t1[0])
        ]
        sections[t] = max(values) - min(values)
    return {
        "points": [[str(t), str(l)] for t, l in vertices],
        "facets": faces,
        "width": str(max(sections.values())),
        "at": str(max(sections, key=sections.get)),
    }


def witness(g):
    """A positive circulation that appears when only peak-height flow is checked."""
    assert (g.width, g.height) == (5, 2)
    assert PIECE_NAMES == "IOTSZJL"
    cases = [
        ((0, 19), [(0, 1), (0, 2), (2, 2), (0, 2), (0, 1), (3, 2), (1, 2)]),
        ((16, 25), [(0, 0), (0, 1), (2, 1), (0, 1), (0, 0), (3, 1), (1, 1)]),
    ]
    totals = np.zeros((2, 3), int)
    for j, (b, acts) in enumerate(cases):
        i = g.boards.index(b)
        assert g.features["peak"][i] == j + 1
        for p, a in enumerate(acts):
            e = g.starts[p] + g.actions[p].index(a)
            dest = g.end[i, e]
            assert dest < g.n
            peak = g.features["peak"][dest]
            assert peak in (1, 2)
            totals[j, peak - 1] += 1
            totals[j, 2] += g.lines[i, e]
    assert totals.tolist() == [[3, 4, 5], [4, 3, 6]]
    return totals.tolist()


def level_flows(kernel, peak, height):
    """Crossings, first hits and information on a full segment (small dense kernels).

    Live states are zero-based with the empty board first. The last output column
    is the cemetery. The empty row starts a segment; its incoming column ends one.
    """
    n = len(peak)
    assert peak[0] == 0 and np.all(peak[1:] > 0) and kernel.shape == (n, n + 1)
    np.testing.assert_allclose(kernel.sum(1), 1, atol=1e-13, rtol=0)
    assert np.min(kernel) >= 0 and kernel[0, 0] == 0
    step = kernel[:, :n].copy()
    step[:, 0] = 0
    unit = np.zeros(n)
    unit[0] = 1
    risk = np.linalg.solve(np.eye(n) - step, kernel[:, n])
    q = risk[0]
    assert q > 0 and risk.min() >= -1e-14
    outcome_risk = np.r_[0.0, np.maximum(risk[1:], 0), 1.0]
    # Second method of charging information, using only local transitions.
    ratios = np.divide(
        outcome_risk[None, :], risk[:, None], out=np.zeros_like(kernel), where=risk[:, None] > 0
    )
    local = (kernel * ratios * np.log(ratios, where=ratios > 0, out=np.zeros_like(ratios))).sum(1)
    visit = np.linalg.solve(np.eye(n) - step.T, unit)
    level = np.r_[peak, height + 1]
    out = []
    last_info = last_j = 0.0
    last_b = 1.0
    for i in range(height + 1):
        here = peak <= i
        beyond = level > i
        block = step[here][:, here]
        pre = np.linalg.solve(np.eye(len(block)) - block.T, unit[here])
        hit = pre @ kernel[here][:, beyond]
        b = hit.sum()
        conditional = hit * outcome_risk[beyond] / q
        positive = conditional > 0
        assert abs(conditional.sum() - 1) < 1e-11
        j = conditional[positive] @ np.log(conditional[positive] * b / hit[positive])
        cumulative = pre @ (risk[here] * local[here]) / q
        info = cumulative - last_info
        a = b / last_b
        up = visit[here] @ kernel[here][:, beyond].sum(1) / q
        down = visit[~here] @ kernel[~here][:, ~beyond].sum(1) / q
        assert abs(up - down - 1) < 1e-11
        assert abs(info + np.log(a) - j + last_j) < 1e-11
        row = {
            "cut": i,
            "U": up,
            "down_across_same_cut": down,
            "b": b,
            "m": up * q / b,
            "a": a,
            "entrance_KL": j,
            "step_KL": info,
        }
        if i:
            prev = out[-1]
            r = prev["down_across_same_cut"] / up
            assert abs(r + 1 / up - prev["m"] / (a * row["m"])) < 1e-11
            row.update(r=r)
        out.append(row)
        last_info, last_j, last_b = cumulative, j, b
    assert abs(last_info + np.log(q)) < 1e-11
    assert abs(out[-1]["b"] - q) < 1e-11 and abs(out[0]["U"] * q - 1) < 1e-11
    return {"q": q, "D": visit.sum(), "lifetime": visit.sum() / q, "levels": out}


def zero_value_choices(g):
    """Unproductive boards cannot earn a line under any strategy or sequence."""
    zero = np.ones(g.n + 1, bool)
    while True:
        empty_edges = (g.lines == 0) & zero[g.end]
        new = empty_edges.all(1)
        if np.array_equal(new, zero[:-1]):
            break
        zero[:-1] = new
    # No move on this piece can score now or later. Some moves last longer.
    block = np.logical_and.reduceat(empty_edges, g.starts, axis=1)
    can_live = np.logical_or.reduceat(g.end < g.n, g.starts, axis=1)
    can_die = np.logical_or.reduceat(g.end == g.n, g.starts, axis=1)
    return zero[:-1], block & can_live & can_die


def zero_ties_example(g):
    """Equally scoring policies with different lifetimes, using only exact zero ties."""
    zero, ties = zero_value_choices(g)
    pi = distribution(g, "lines").astype(float)
    result = {"zero_boards": int(zero.sum()), "ties": int(ties.sum())}
    for prefer_live in (False, True):
        for i, p in zip(*np.nonzero(ties), strict=True):
            j = g.starts[p]
            stop = j + len(g.actions[p])
            pi[i, j:stop] = 0.0
            pi[i, j + np.argmax((g.end[i, j:stop] < g.n) == prefer_live)] = 1.0
        k = np.zeros((g.n, g.n + 1))
        np.add.at(k, (np.arange(g.n)[:, None], g.end), pi / 7)
        d = np.linalg.solve(np.eye(g.n) - k[:, : g.n].T, np.eye(g.n)[0])
        result["continue" if prefer_live else "stop"] = {
            "time": d.sum(),
            "q": 1 / d[0],
            "lines": d @ ((g.lines * pi).sum(1) / 7),
        }
    for item in ("q", "lines"):
        assert abs(result["continue"][item] - result["stop"][item]) < 1e-12
    assert result["continue"]["time"] > result["stop"]["time"]
    return result


def peak_example(g):
    """Use the fixed greedy tie-break obtained from the integer value table."""
    assert g.height == 2 and g.width == 5
    pi = distribution(g, "lines").astype(float)
    k = np.zeros((g.n, g.n + 1))
    np.add.at(k, (np.arange(g.n)[:, None], g.end), pi / 7)
    return level_flows(k, g.features["peak"], g.height)


def grouped_rates(roots, events, draws, rng):
    """Resample whole root families. All treatments share the same draws within a pool."""
    assert events.ndim == 3 and events.shape[0] == len(roots)
    keys, ids = np.unique(roots, return_inverse=True)
    n = len(keys)
    totals = np.zeros((n, events.shape[2]), np.int64)
    np.add.at(totals, ids, events.sum(1))
    counts = np.bincount(ids) * events.shape[1]
    out = []
    for j in range(0, draws, 128):
        sample = rng.integers(0, n, size=(min(128, draws - j), n))
        out.append(totals[sample].sum(1) / counts[sample].sum(1)[:, None])
    return np.vstack([totals.sum(0) / counts.sum(), *out])


def split_effects(origin1, origin0):
    """Input columns give policy 1, policy 0 on a common input population."""
    a, b = origin1.T
    c, d = origin0.T
    assert a.shape == c.shape
    entry = ((a - c) + (b - d)) / 2
    decision = ((a - b) + (c - d)) / 2
    np.testing.assert_allclose(a - d, entry + decision, rtol=0, atol=1e-14)
    return {"total": a - d, "entry": entry, "decision": decision, "interaction": (a - b) - (c - d)}


def one_row_counts(width):
    """Closed form in Appendix C. Entry j-1 counts successful piece prefixes for row j."""
    if width < 5:
        raise ValueError("The one-row theorem requires width at least 5")
    exceptions = {5: (5, 4, 3, 1), 6: (4, 1), 7: (3, 9, 22, 4), 9: (6, 8, 6, 2), 13: (6, 9, 9, 3)}
    ordinary = ((1,), (6, 10, 12, 4), (5, 1), (3, 10, 24, 4))
    return exceptions.get(width, ordinary[width % 4])


def one_row_tail_check(g):
    """Two independent objectives on the original graph, using exact integer arithmetic.

    At each step of the first cycle a surviving board has fixed mass 4t mod W.
    One step gives the next line or terminates without scoring if this is a clearance
    time. First maximize each goal separately. Then maximize the expected sum, and
    check that a single stationary policy attains ALL the individual optima.
    """
    assert g.height == 1 and g.width >= 5
    w = g.width
    rounds = 4 // math.gcd(4, w)
    times = [(w * j + 3) // 4 for j in range(1, rounds + 1)]
    cycle = times[-1]
    assert cycle == w // math.gcd(4, w) and cycle * 7**cycle < 2**63
    pieces = np.repeat(np.arange(7), list(map(len, g.actions)))
    last = np.maximum.reduceat(g.lines, g.starts, axis=1).sum(1)
    v = np.r_[last, np.int64(0)]
    maxima = []
    for step in range(1, cycle + 1):
        if step > 1:
            v[:-1] = np.maximum.reduceat(v[g.end], g.starts, axis=1).sum(1)
        if step in times:
            maxima.append(int(v[0]))
    assert tuple(maxima) == one_row_counts(w), (w, maxima)

    # Multiply the expected line count up to the forced reset by 7**remaining.
    # Mass selects which Bellman step to use at each reachable board.
    actions = np.empty((g.n, 7), int)
    v = np.zeros(g.n + 1, np.int64)
    for t in range(cycle - 1, -1, -1):
        states = np.flatnonzero(g.features["mass"] == 4 * t % w)
        q = g.lines[states] * 7 ** (cycle - 1 - t) + v[g.end[states]]
        best = np.maximum.reduceat(q, g.starts, axis=1)
        chosen = np.where(q == best[:, pieces], np.arange(q.shape[1]), q.shape[1])
        actions[states] = np.minimum.reduceat(chosen, g.starts, axis=1)
        v[states] = best.sum(1)

    dest = g.end[np.arange(g.n)[:, None], actions]
    lines = g.lines[np.arange(g.n)[:, None], actions]
    paths = np.zeros(g.n + 1, np.int64)
    paths[0] = 1
    counts = []
    for t in range(1, cycle + 1):
        scored = int(paths[:-1] @ lines.sum(1))
        if t in times:
            counts.append(scored)
        else:
            assert scored == 0
        new = np.zeros_like(paths)
        np.add.at(new, dest, paths[:-1, None])
        paths = new
    assert counts == maxima and int(paths[0]) == maxima[-1] and not paths[1:-1].any()
    tail = [F(c, 7**t) for c, t in zip(counts, times, strict=True)]
    assert F(int(v[0]), 7**cycle) == sum(tail)
    return {
        "times": times,
        "counts": counts,
        "optimal_lines": str(sum(tail) / (1 - tail[-1])),
        "segment_return": str(tail[-1]),
    }


def one_row_widths():
    """Fixed-width tests of a first-clearance law; no game sampling."""
    result = {}
    for width in range(5, 20):
        g = enumerate_graph(width, 1)
        value = certify(g, "full")
        error = F(value["error_fraction"])
        lines = F(value["lines_int"], SCALE)
        duration = F(value["time_int"], SCALE)
        exact_tails = one_row_tail_check(g)
        assert abs(F(exact_tails["optimal_lines"]) - lines) <= error
        value.update(exact_tails)
        k, offset = divmod(width - 1, 4)
        r = offset + 1
        if width >= 9:
            # Construct a central gap with 4 cells on the left, all other I's on the right.
            board = (0,)
            for x in [0, *range(4 + r, width, 4)]:
                j = g.boards.index(board)
                idx = g.actions[0].index((0, x))
                assert g.lines[j, idx] == 0 and g.end[j, idx] < g.n
                board = g.boards[g.end[j, idx]]
            i = g.boards.index(board)
            drawn = np.maximum.reduceat(g.lines[i], g.starts)
            pieces = "".join(p for p, z in zip(PIECE_NAMES, drawn, strict=True) if z)
            assert pieces == ("ITSZJL", "OSZJL", "TJL", "I")[offset]
            best = np.maximum.reduceat(g.lines, g.starts, axis=1).sum(1)
            assert max(best[g.features["mass"] == 4 * k]) == len(pieces)
            front = F(len(pieces), 7 ** (k + 1))
            upper = front / (1 - F(1, 7 ** (k - 1)))
            assert front - error <= lines <= upper + error
            value.update(first_clear=str(front), upper=str(upper), pieces=pieces)
        if not width % 4:
            assert abs(lines - F(1, 7 ** (width // 4) - 1)) <= error
            assert abs(duration - F(7, 6)) <= error
        result[str(width)] = value
    return result


def paper_benchmarks():
    """Appendix D. Each objective has its own optimization and integer residual."""
    tables = {}
    for h in (1, 2, 3):
        for rule in (("post",) if h == 1 else ("pre0", "post0", "post")):
            graph = enumerate_graph(5, h, settlement=rule)
            row = certify(graph, "full")
            if "error_fraction" not in row:
                raise RuntimeError("No finite full-graph certificate")
            row["edges"] = int(graph.end.size)
            if h == 1:
                opt = verify_optima(graph)
                row["exact_lines"] = opt["lines"]["lines"]
                row["exact_time"] = opt["time"]["time"]
            tables[f"5x{h}-{rule}"] = row
    return {"integer_scale": SCALE, "benchmarks": tables}


def run(full=False):
    result = {"integer_scale": SCALE}
    for h in range(1, (3 if full else 2) + 1):
        g = enumerate_graph(5, h)
        features = (
            "full",
            "mirror",
            "rank",
            "peak",
            "mass",
            "total",
            "peak+mass",
            "peak+total",
            "peak+mass+total",
            "skyline",
            "skyline+columns",
        )
        data = {
            "boards": g.n,
            "variables": g.end.size,
            "dimension": g.end.size - 7 * g.n,
            "projections": {name: certify(g, name) for name in features},
        }
        data["depth"] = rank_bound(g)
        for keep in (True, False):
            data["labelled" if keep else "sets"] = refine(g, keep)[0]
        if h == 1:
            data["rational"] = verify_optima(g)
            data["transition_width"] = transition_width(g)
            data["polygon"] = lifetime_polygon(g)
        if h == 2:
            data["false_circuit"] = witness(g)
            data["crossings"] = peak_example(g)
            data["zero_ties"] = zero_ties_example(g)
        result[f"5x{h}"] = data
    if full:
        result["one_row"] = one_row_widths()
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable verification.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--full", action="store_true", help="Include the 5x3 graph and one-row widths 5 through 19"
    )
    cli.add_argument(
        "--benchmarks", action="store_true", help="Only compute the seven Appendix D rows"
    )
    options = cli.parse_args()
    if options.benchmarks and options.full:
        cli.error("--benchmarks is a standalone check")
    results = paper_benchmarks() if options.benchmarks else run(options.full)
    print(json.dumps(results, indent=2))
