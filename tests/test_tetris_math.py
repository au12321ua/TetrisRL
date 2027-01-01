"""Small mathematical checks. No model inference, evaluation seeds or sampled games."""

import itertools
import random
from fractions import Fraction as F
from functools import cache

import numpy as np
import pytest

from scripts import check_tetris_math as m
from reference_engine import ROTATIONS
from reference_engine import Tetris as Grid
from tetrisrl.game.rules import PROJECT_RULES


@pytest.fixture(scope="module", params=[1, 2])
def graph(request):
    return m.enumerate_graph(5, request.param)


def naive_row(grid, rows):
    """Independent coordinate engine. Do not use the production bit operations."""
    grid.board = np.array([[(r >> i) & 1 for i in range(grid.width)] for r in rows], np.int8)
    for p in range(7):
        grid.piece = p
        for r, x in grid.legal_placements():
            z, reward, lost = grid._settle(r, x, grid.drop_row(r, x))
            b = tuple(sum(1 << i for i, v in enumerate(row) if v != 0) for row in z)
            yield (p, r, x), None if lost else b, int(reward)


def check_boards(g, indices):
    grid = Grid(g.height, g.width, m.SEED, "iid", PROJECT_RULES)
    actions = [(p, r, x) for p, moves in enumerate(g.actions) for r, x in moves]
    for i in indices:
        b = g.boards[i]
        edges = naive_row(grid, b)
        for a, j, reward, e in zip(actions, g.end[i], g.lines[i], edges, strict=True):
            assert e == (a, None if j == g.n else g.boards[j], reward)
            if j != g.n:
                assert g.features["mass"][j] - g.features["mass"][i] == 4 - g.width * reward
                if reward == 0:
                    assert g.features["total"][j] - g.features["total"][i] >= 4
        col = [[(row >> k) & 1 for row in reversed(b)] for k in range(g.width)]
        skyline = [max([0] + [k + 1 for k, v in enumerate(c) if v]) for c in col]
        assert list(g.features["skyline"][i]) == skyline
        assert list(g.features["columns"][i]) == [sum(c) for c in col]
        assert g.features["total"][i] == sum(skyline)
        assert g.features["peak"][i] == max(skyline)
        assert g.features["mass"][i] == sum(map(sum, col))


def test_complete_small_graph(graph):
    check_boards(graph, range(graph.n))
    assert (graph.n, graph.end.size) == {1: (14, 938), 2: (511, 34237)}[graph.height]
    check = m.certify(graph, "full")
    mirror = m.certify(graph, "mirror")
    assert (check["lines_int"], check["time_int"]) == (mirror["lines_int"], mirror["time_int"])
    if graph.height == 2:
        assert m.witness(graph) == [[3, 4, 5], [4, 3, 6]]
        assert m.certify(graph, "peak")["empty_viable"]


def slow_viable(g, label):
    live = set(label)
    sizes = [len(live)]
    while True:
        good = []
        for row in g.end:
            parts = np.split(row, g.starts[1:])
            good.append(all(any(j < g.n and label[j] in live for j in part) for part in parts))
        new = {c for c, ok in zip(label, good, strict=True) if ok}
        if new == live:
            return np.array([i in live for i in range(len(set(label)))]), good, sizes
        live = new
        sizes.append(len(live))


def slow_backup(g, label, values, time):
    """Max over a common board first, expectation over p second, then the best action."""
    out = [0] * len(values)
    for i, c in enumerate(label):
        best = []
        for j, choices in zip(g.starts, g.actions, strict=True):
            opts = []
            for e in range(j, j + len(choices)):
                k = g.end[i, e]
                bonus = int(values[label[k]]) if k < g.n else 0
                opts.append(bonus + m.SCALE * (1 if time else int(g.lines[i, e])))
            best.append(max(opts))
        out[c] = max(out[c], sum(best))
    return out


def slow_refine(g, keep):
    labels = [0] * g.n
    sizes = [1]
    while True:
        lookup, new = {}, []
        for i in range(g.n):
            parts = []
            for j, choices in zip(g.starts, g.actions, strict=True):
                outcomes = [
                    (int(g.lines[i, e]), labels[t] if t < g.n else -1)
                    for e, t in enumerate(g.end[i, j : j + len(choices)], start=j)
                ]
                parts.append(tuple(outcomes) if keep else frozenset(outcomes))
            key = (labels[i], tuple(parts))
            new.append(lookup.setdefault(key, len(lookup)))
        if len(lookup) == sizes[-1]:
            return sizes, labels
        labels = new
        sizes.append(len(lookup))


def test_finite_partitions_and_random_operators(graph):
    rng = np.random.default_rng(31007172)
    for keep in (False, True):
        sizes, labels = m.refine(graph, keep)
        expected, slow_labels = slow_refine(graph, keep)
        assert sizes == expected
        assert len(set(zip(labels, slow_labels, strict=True))) == expected[-1]
    for _ in range(12):
        raw = rng.integers(0, rng.integers(1, graph.n + 1), size=graph.n)
        labels = np.unique(raw, return_inverse=True)[1]
        values = rng.integers(0, 500 * m.SCALE, size=labels.max() + 1)
        for a, b in zip(m.viable(graph, labels), slow_viable(graph, labels), strict=True):
            np.testing.assert_equal(a, np.asarray(b))
        for time in (True, False):
            expected = slow_backup(graph, labels, values, time)
            np.testing.assert_equal(m.backup(graph, labels, values, time), np.asarray(expected))


def test_bigger_graph():
    g = m.enumerate_graph(5, 3)
    assert (g.n, g.end.size) == (16507, 1105969)
    rng = np.random.default_rng(31007173)
    check_boards(g, rng.choice(g.n, size=150, replace=False))
    # Independent upper and lower certificates for the ill-conditioned example.
    labels = g.labels("peak+total")
    assert not m.viable(g, labels)[0].any()
    for time in (False, True):
        v, err = m.solve(g, labels, time)
        assert (
            max(abs(val - 7 * int(a)) for val, a in zip(slow_backup(g, labels, v, time), v, strict=True))
            == err
        )
        assert err < 20
    assert m.certify(g, "mass")["empty_viable"]


def test_random_rational_policies_and_mixture():
    """Independently propagate the live-state mass. Compare with the rational inverse."""
    g = m.enumerate_graph(5, 1)
    res = m.verify_optima(g)
    assert res["lines"]["lines"] == "1933/16806"
    assert res["time"]["time"] == "9835/8403"
    assert m.transition_width(g) == "245/2801"
    rng = random.Random(31007174)
    policies = [m.distribution(g, mode) for mode in ("lines", "uniform")]
    for _ in range(5):
        pi = np.full(g.end.shape, F(0), dtype=object)
        for row in pi:
            for moves, j in zip(g.actions, g.starts, strict=True):
                for _ in range(3):
                    row[j + rng.randrange(len(moves))] += F(1, 3)
        policies.append(pi)
    for pi in policies:
        facts, (x, d, k, N, v, t, fail) = m.exact(g, pi)
        direct = np.zeros(g.n)
        mass = np.eye(g.n)[0]
        for _ in range(250):
            direct += mass
            nxt = np.zeros_like(mass)
            for i in np.flatnonzero(mass):
                for e in np.flatnonzero(pi[i]):
                    j = g.end[i, e]
                    if j < g.n:
                        nxt[j] += mass[i] * float(pi[i, e]) / 7
            mass = nxt
            if mass.sum() < 1.0e-15:
                break
        assert mass.sum() < 1.0e-15
        np.testing.assert_allclose(d.astype(float), direct, atol=1.0e-13)
        np.testing.assert_allclose(
            np.linalg.inv(np.eye(g.n) - k[:, :-1].astype(float)), N.astype(float), atol=1.0e-13
        )
        for i in np.flatnonzero(d)[1:]:
            p = m.inverse(np.eye(g.n - 1, dtype=int) - np.delete(np.delete(k[:, :-1], i, 0), i, 1))[0]
            hit = p @ np.delete(k[:, i], i)
            assert hit * N[i, i] == d[i]
            assert hit * fail[i] <= fail[0]
        assert facts["time"] == t[0]
    pi, sigma = policies[:2]
    _, (x, _, _, _, v, _, _) = m.exact(g, pi)
    _, (y, _, _, _, w, _, _) = m.exact(g, sigma)
    blend = (2 * x + y) * F(1, 3)
    d = blend.sum(1)
    conditional = 7 * blend / d[:, None]
    _, (z, _, _, _, u, _, _) = m.exact(g, conditional)
    assert (z == blend).all() and u[0] == (2 * v[0] + w[0]) / 3
    assert (conditional != (2 * pi + sigma) * F(1, 3)).any()
    agg = g.lines + np.r_[w, F(0)][g.end] - w[:, None]
    assert (x * agg).sum() == v[0] - w[0]


def test_memory_example():
    """Two policies select between 8x1 I placements once per game or once per visit."""
    g = m.enumerate_graph(8, 1)
    assert g.n >= 2
    j = g.boards.index((15,))
    left = g.actions[0].index((0, 0))
    right = g.actions[0].index((0, 4))
    up = g.actions[0].index((1, 0))
    assert g.end[0, left] == j and g.end[0, up] == g.n
    assert g.end[j, right] == 0 and g.lines[j, right] == 1
    assert (g.end[[0, j], g.starts[1] :] == g.n).all()
    assert (g.lines[[0, j], g.starts[1] :] == 0).all()

    # Restrict to the two used states. Every exit is encoded by index 2.
    def take(action_prob):
        return np.array([[F(0), action_prob / 7], [F(1, 7), F(0)]])

    visits = lambda a: m.inverse(np.eye(2, dtype=int) - take(a))[0]
    d = (visits(F(1)) + visits(F(0))) * F(1, 2)
    assert tuple(d) == (F(97, 96), F(7, 96))
    aa = visits(F(1))[0] / (2 * d[0])
    assert aa == F(49, 97) and (visits(aa) == d).all()
    assert ((take(F(1)) @ take(F(1)))[0, 0] / 2, (take(aa) @ take(aa))[0, 0]) == (F(1, 98), F(1, 97))


def all_groupings(n):
    """Restricted-growth strings give one representative per set partition."""
    if n == 1:
        yield (0,)
    else:
        for tail in all_groupings(n - 1):
            for i in range(max(tail) + 2):
                yield (*tail, i)


def test_minimum_bounded_partition():
    """Brute force all partitions on small random transition systems, including cycles."""
    rng = np.random.default_rng(31007175)
    seen = set()
    for n in range(1, 7):
        for _ in range(6):
            end = rng.integers(0, n + 1, size=(n, 4))
            for i in range(n):
                # At least one piece forces a move to a strictly higher id.
                j = 2 * rng.integers(2)
                end[i, j : j + 2] = rng.integers(i + 1, n + 1, size=2)
            g = m.Graph(
                0, 0, [()] * n, [[(0, 0), (1, 0)]] * 2, np.array([0, 2]), end, np.zeros_like(end), {}
            )
            rank = m.forced_depth(g)
            independent = slow_viable(g, np.arange(n))[2]
            assert independent[-1] == 0
            assert m.rank_bound(g)["limit"] == len(independent) - 1
            assert not slow_viable(g, rank - 1)[0].any()
            smallest = min(
                max(code) + 1 for code in all_groupings(n) if not slow_viable(g, np.array(code))[0].any()
            )
            assert smallest == max(rank)
            seen.add(smallest)
    assert len(seen) >= 3
    # A single state survives both possible pieces.
    g.end[:] = 0
    with pytest.raises(ValueError):
        m.forced_depth(g)


def test_forced_depth_in_tetris():
    g = m.enumerate_graph(5, 3)
    rank = m.forced_depth(g)
    assert m.rank_bound(g) == {"limit": 3, "counts": [15485, 1005, 17], "time_bound": 399}
    assert m.certify(g, "rank")["duration"] == pytest.approx(77.0)
    # Enumerate the choices defining the game depth with no vectorized reductions.
    for i in random.Random(31007176).sample(range(g.n), 500):
        predicted = 1 + min(
            max(rank[j] if j < g.n else 0 for j in g.end[i, start : start + len(aa)])
            for start, aa in zip(g.starts, g.actions, strict=True)
        )
        assert rank[i] == predicted


def slow_path_segments(k, peak, height):
    """Propagate one step at a time, tracking highest cut passed on each history.

    Mark a terminal hand with all the first-hit states already seen. This
    finite expansion supplies an independent check of the dense first-hit solves.
    """
    n = len(peak)
    live = {(0, ()): 1.0}
    counts = np.zeros(height + 1)
    by_dest = np.zeros((height + 1, n + 1))
    by_dest_fail = np.zeros_like(by_dest)
    duration = fail = 0.0
    for _ in range(300):
        again = {}
        duration += sum(live.values())
        for (source, path), p in live.items():
            for j, prob in enumerate(k[source]):
                if prob == 0:
                    continue
                mass = p * prob
                z = peak[j] if j < n else height + 1
                counts[peak[source] : z] += mass
                history = path + (j,) * max(0, z - len(path))
                if j == 0 or j == n:
                    for i, dest in enumerate(history):
                        by_dest[i, dest] += mass
                        if j == n:
                            by_dest_fail[i, dest] += mass
                    if j == n:
                        fail += mass
                else:
                    key = (j, history)
                    again[key] = again.get(key, 0.0) + mass
        live = again
        if sum(live.values()) < 1e-16:
            break
    assert sum(live.values()) < 1e-16
    return duration, fail, counts, by_dest, by_dest_fail


def test_crossings_first_hits_and_information():
    g = m.enumerate_graph(5, 2)
    data = m.peak_example(g)
    assert data["q"] == pytest.approx(0.988425711545245)
    assert data["levels"][1]["U"] == pytest.approx(1.46028961126)
    rng = np.random.default_rng(31007177)
    peak = np.array([0, 1, 2, 2, 3])
    for _ in range(8):
        k = rng.integers(1, 11, size=(5, 6)).astype(float)
        k[0, 0] = 0
        k[:, 5] += 5
        k /= k.sum(1, keepdims=True)
        data = m.level_flows(k, peak, 3)
        time, q, counts, first, failed = slow_path_segments(k, peak, 3)
        np.testing.assert_allclose([time, q], [data["D"], data["q"]], atol=1e-13, rtol=1e-13)
        for i, row in enumerate(data["levels"]):
            hit = first[i].sum()
            p = first[i] / hit
            f = failed[i] / q
            kl = sum(a * np.log(a / b) for a, b in zip(f, p, strict=True) if a > 0)
            np.testing.assert_allclose(
                [counts[i] / q, hit, counts[i] / hit, kl],
                [row["U"], row["b"], row["m"], row["entrance_KL"]],
                atol=2e-13,
                rtol=2e-13,
            )


def test_zero_ties_and_reachability(graph):
    """Compute paths to rewards by ordinary graph search, independent of fixed point code."""
    g = graph
    zero, ties = m.zero_value_choices(g)
    for i in range(g.n):
        todo = {i}
        visited = set()
        while todo:
            j = todo.pop()
            visited.add(j)
            if g.lines[j].max() > 0:
                break
            todo.update(x for x in g.end[j] if x < g.n and x not in visited)
        else:
            assert zero[i]
            continue
        assert not zero[i]
    for i in range(g.n):
        for p, (j, aa) in enumerate(zip(g.starts, g.actions, strict=True)):
            good = False
            live = set()
            for e in range(j, j + len(aa)):
                k = g.end[i, e]
                live.add(k < g.n)
                good |= g.lines[i, e] > 0 or k < g.n and not zero[k]
            assert ties[i, p] == (not good and len(live) == 2)
    if g.height == 2:
        z = m.zero_ties_example(g)
        assert (z["zero_boards"], z["ties"]) == (105, 29)
        assert z["stop"]["time"] == pytest.approx(3.803591306)
        assert z["continue"]["time"] == pytest.approx(3.819981474)


def test_integer_cut_paths_and_clock():
    rng = random.Random(31007178)
    g = m.enumerate_graph(5, 3)
    # Check on every possible live and terminal edge.
    s = 5
    z = s * g.features["peak"] + (4 * g.features["mass"]) % s
    zn = np.r_[z, s * (g.height + 1)][g.end]
    dist = np.abs(zn - z[:, None])
    assert dist.min() >= 1 and dist.max() <= 5 * s - 1
    for _ in range(100):
        n = rng.randint(1, 22)
        paths = [
            [0] + [rng.randrange(n) for _ in range(rng.randrange(25))] + [n]
            for _ in range(rng.randint(1, 9))
        ]
        total = sum(abs(a - b) for path in paths for a, b in itertools.pairwise(path))
        up = [sum(a <= i < b for path in paths for a, b in itertools.pairwise(path)) for i in range(n)]
        down = [
            sum(b < i <= a for path in paths for a, b in itertools.pairwise(path)) for i in range(n + 1)
        ]
        assert all(up[i] - down[i + 1] == len(paths) for i in range(n))
        assert 2 * sum(up) - len(paths) * n == total
        products = F(n)
        for i in range(1, n):
            product = F(1)
            for j in range(i, n):
                product *= F(down[j], up[j])
                products += product
        assert products == F(sum(up), len(paths))


def test_entry_continuation_pairing():
    """Use an explicit list of repeated rows for the cluster bootstrap."""
    rng = np.random.default_rng(31007180)
    for size in (4, 30, 78):
        arms = []
        for arm in (0, 1):
            roots = rng.integers(0, size // 2, size=size)
            events = rng.random(size=(size, 5, 2)) < 0.35
            n = 133
            seed = 31007181 + arm
            rates = m.grouped_rates(roots, events, n, np.random.default_rng(seed))
            unique = sorted(set(roots))
            indices = np.random.default_rng(seed).integers(0, len(unique), size=(n, len(unique)))
            np.testing.assert_allclose(rates[0], events.mean((0, 1)))
            for i, draw in enumerate(indices):
                sample = np.concatenate([events[roots == unique[j]] for j in draw])
                np.testing.assert_allclose(rates[i + 1], sample.mean((0, 1)))
            arms.append(rates)
        effects = m.split_effects(*arms)
        for i, (one, zero) in enumerate(zip(*arms, strict=True)):
            total = one[0] - zero[1]
            assert effects["total"][i] == pytest.approx(total)
            # Change the policy on origin 0 first, or on origin 1 last.
            a = zero[0] - zero[1]
            b = one[0] - one[1]
            assert effects["decision"][i] == pytest.approx((a + b) / 2)
            assert effects["entry"][i] == pytest.approx(total - (a + b) / 2)
            assert effects["interaction"][i] == pytest.approx(b - a)


def test_polygon_and_scalarizations():
    g = m.enumerate_graph(5, 1)
    polygon = m.lifetime_polygon(g)
    vertices = [tuple(map(F, point)) for point in polygon["points"]]
    assert vertices == [
        (1, 0),
        (F(8, 7), 0),
        (F(7, 6), F(200, 8403)),
        (F(9835, 8403), F(463, 16806)),
        (F(9835, 8403), F(1933, 16806)),
    ]
    assert polygon["width"] == "1933/20048" and polygon["at"] == "8/7"
    # Independent floating-point value iteration with plain action loops.
    rng = random.Random(31007182)
    for _ in range(16):
        a, b = rng.randrange(-25, 26), rng.randrange(-25, 26)
        v = [0.0] * (g.n + 1)
        for _ in range(60):
            new = []
            for i in range(g.n):
                local = [
                    max(a + b * int(g.lines[i, e]) + v[g.end[i, e]] for e in range(j, j + len(aa)))
                    for j, aa in zip(g.starts, g.actions, strict=True)
                ]
                new.append(sum(local) / 7)
            v = new + [0.0]
        t, l = m.support_point(g, a, b)
        assert a * t + b * l == max(a * u + b * w for u, w in vertices)
        assert float(a * t + b * l) == pytest.approx(v[0], abs=1e-12)


def test_one_row_widths_and_row_counts():
    values = m.one_row_widths()
    rng = random.Random(31007183)
    for w in range(5, 20):
        g = m.enumerate_graph(w, 1)
        sample = rng.sample(range(g.n), min(g.n, 12))
        check_boards(g, sample)
        if w >= 9:
            _, r = divmod(w - 1, 4)
            grid = Grid(1, w, m.SEED, "iid", PROJECT_RULES)
            full = (1 << w) - 1
            gap = ((1 << (r + 1)) - 1) << 4
            can = {m.PIECE_NAMES[e[0]] for e, _, score in naive_row(grid, [full ^ gap]) if score}
            assert can == set(values[str(w)]["pieces"])


def test_marked_row_waiting_time():
    """Track the actual bottom-square contact, not the number of lines cleared."""
    grid = Grid(2, 5, m.SEED, "iid", PROJECT_RULES)
    board = (0, 0)
    for p, r, c in ["I00", "I00", "J22", "O00", "L02"]:
        move = (m.PIECE_NAMES.index(p), int(r), int(c))
        (board,) = [z for a, z, _ in naive_row(grid, board) if a == move]
        assert board
    assert board == (16, 15)
    pending = [16]
    edges = {}
    for top in pending:
        edges[top] = {p: set() for p in m.PIECE_NAMES}
        for (p, r, c), dest, reward in naive_row(grid, (top, 15)):
            y = grid.drop_row(r, c)
            touched = any(i + y == 1 for i, _ in ROTATIONS[p][r])
            if touched:
                assert reward > 0
            elif dest:
                assert dest[1] == 15
                if dest[0] not in pending:
                    pending.append(dest[0])
            edges[top][m.PIECE_NAMES[p]].add((touched, dest[0] if dest else None))

    def reduce(top):
        win, keep = set(), {}
        for p, options in edges[top].items():
            if any(t and d is not None for t, d in options):
                win.add(p)
            elif any(d is not None for _, d in options):
                keep[p] = {d for _, d in options if d is not None}
        return win, keep

    assert reduce(16) == (set(), {"I": {0}})
    assert reduce(0) == (set("TSJL"), {"I": {15, 30}})
    assert reduce(15) == (set("IL"), {"J": {28}})
    assert reduce(30) == (set(), {"L": {7}})
    assert reduce(28) == (set(), {"O": {3}, "S": {6}})
    assert reduce(3) == (set("TSJL"), {})
    assert reduce(6) == (set("TSL"), {})

    def value(touched, successor, v, must_live):
        if touched:
            return F(not must_live or successor is not None)
        return v.get(successor, F(0))

    for must_live in (True, False):
        v = {z: F(0) for z in pending}
        chance = []
        for _ in range(8):
            v = {
                z: sum(max(value(*e, v, must_live) for e in options) for options in actions.values()) / 7
                for z, actions in edges.items()
            }
            chance.append(v[16])
        if must_live:
            assert chance == [0, F(4, 49), F(30, 343), F(30, 343)] + [F(211, 2401)] * 4
        else:
            assert chance == [0] + [F(5, 49)] * 7


def count_lines_without_clock(width):
    """Direct target-line recursion with cell-by-cell drops. Stop immediately on success."""
    grid = Grid(1, width, m.SEED, "iid", PROJECT_RULES)

    @cache
    def options(board):
        return tuple(naive_row(grid, board))

    @cache
    def success(board, goal):
        by_piece = [F(0)] * 7
        for (p, _, _), dest, reward in options(board):
            if reward == goal:
                chance = F(1)
            elif dest is not None and dest != (0,):
                chance = success(dest, goal - reward)
            else:
                chance = F(0)
            by_piece[p] = max(chance, by_piece[p])
        return sum(by_piece) / 7

    return [success((0,), j) for j in range(1, 5)]


def test_one_row_absorbing_targets():
    rng = random.Random(31007185)
    for w in [5, 6, 7, 8, 9, *rng.sample(range(10, 13), 2)]:
        actual = m.one_row_tail_check(m.enumerate_graph(w, 1))
        expected = count_lines_without_clock(w)
        computed = [F(c, 7**t) for c, t in zip(actual["counts"], actual["times"], strict=True)]
        assert expected == computed + [0] * (4 - len(computed))
        assert F(actual["segment_return"]) == computed[-1]
        assert F(actual["optimal_lines"]) == sum(expected) / (1 - computed[-1])
