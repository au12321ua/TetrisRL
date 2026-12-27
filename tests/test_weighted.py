"""Scalar checks for the P-024 sampler and its information boundary."""

from collections import defaultdict
from itertools import product
import json
import shutil

import numpy as np
import pytest

from scripts.evaluate_weighted import main
from tetrisrl.baselines.tetrai import placements_reference
from tetrisrl.experiments.weighted import HEIGHTS, bins, features, resample, simulate
from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.native.heuristic import tetrai_piece_order, tetrai_step_batch

native = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")


def scalar_features(rows):
    h = len(rows)
    cells = [[(int(row) >> col) & 1 for col in range(10)] for row in rows]
    heights = [max((h-i for i, cell in enumerate(col) if cell), default=0) for col in zip(*cells)]
    holes = [(h-i, j) for i, row in enumerate(cells) for j, cell in enumerate(row)
             if not cell and heights[j] > h-i]
    walls = [h, *heights, h]
    deep = sum(max(0, min(a, c) - b - 2) for a, b, c in zip(walls, walls[1:], walls[2:]))

    def changes(line):
        return sum(a != b for a, b in zip(line, line[1:]))

    vertical = sum(changes([0, *col, 1]) for col in zip(*cells)) - 10
    horizontal = sum(changes([1, *row, 1]) for row in cells) - 2*h
    return [sum(heights), len(holes), len({i for i, j in holes}), max((i for i, j in holes), default=0),
            sum(j in (0, 9) for i, j in holes), deep, 10*max(heights)-sum(heights), vertical, horizontal,
            max(0, max(heights)-h+4)**2, sum(max(0, x-h+3) for x in heights)]


def scalar_draw(rows, weights, rng):
    # Enumerate all 2,401 possible rank strings, retaining parent-major order.
    strings = defaultdict(list)
    for ranks in product(range(7), repeat=4):
        strings[sum(ranks)].append(ranks)
    strata = defaultdict(list)
    n, h = rows.shape
    for i, row in enumerate(rows):
        a, b, c, d, e, f, g, v, w, x, y = scalar_features(row)
        board = 66*a - 187*b + 575*c + 55*d + 6*e + 298*f - 18*g + 55*v + 123*w + 55*x - 46*y
        for total, options in strings.items():
            level = max(0, min(h+1, n-1, (board + 205*(total-12)) // 1000 - 1))
            strata[level].append((i, total, weights[i] * len(options) / 2401))
    shifts = rng.random(n)
    parents, mass, choices = [], [], []
    for j, level in enumerate(sorted(strata)):
        entries = strata[level]
        count = n // len(strata) + int(j < n % len(strata))
        weight = sum(p for _, _, p in entries) / count
        for k in range(count):
            residual = (k + shifts[j]) * weight
            for parent, total, p in entries:
                residual -= p
                if residual < 0:
                    parents.append(parent)
                    mass.append(weight)
                    choices.append(strings[total])
                    break
    indices = rng.integers([len(options) for options in choices])
    return parents, mass, [options[i] for options, i in zip(choices, indices, strict=True)]


@pytest.mark.parametrize("height", HEIGHTS)
def test_scalar_joint_distribution(height):
    rng = np.random.default_rng(900101 + height)
    for n in (height + 2, 96):
        rows = rng.integers(1023, size=(n, height), dtype=np.uint16)
        for row in rows:
            row[:rng.integers(height+1)] = 0
        weights = rng.dirichlet(np.ones(n))
        np.testing.assert_array_equal(features(rows), [scalar_features(row) for row in rows])
        seed = int(rng.integers(2**32))
        expected = scalar_draw(rows, weights, np.random.default_rng(seed))
        actual = resample(rows, weights, np.random.default_rng(seed))
        for observed, target in zip(actual, expected, strict=True):
            np.testing.assert_allclose(observed, target, atol=1e-15, rtol=1e-13)


def order_and_losses(row):
    game = Tetris(len(row), 10, 900123, "iid", PROJECT_RULES, rows=list(map(int, row)))
    keys = []
    for piece in range(7):
        game.piece = piece
        keys.append(min((m.terminal, -m.score, piece) for m in placements_reference(game)))
    return [key[-1] for key in sorted(keys)], sum(k[0] for k in keys)


@native
def test_native_rank_and_two_wells_example():
    gen = np.random.default_rng(900102)
    for h in HEIGHTS:
        rows = gen.integers(1023, size=(5, h), dtype=np.uint16)
        for row in rows:
            row[:gen.integers(h+1)] = 0
        np.testing.assert_array_equal(tetrai_piece_order(rows), [order_and_losses(row)[0] for row in rows])
    boards = np.array([[0] + [r]*6 for r in (510, 255)] * 48, dtype=np.uint16)
    assert [order_and_losses(row)[1] for row in boards[:2]] == [4, 0]
    assert bins(boards)[:2, 12].tolist() == [5, 1]
    assert [order_and_losses([0, *row])[1] for row in boards[:2]] == [0, 0]


@native
def test_groups_are_independent_and_reset_on_loss():
    config = dict(height=7, size=12, steps=32, seed=900103)
    together = simulate(tetrai_step_batch, groups=3, start=41, **config)
    for g in range(3):
        single = simulate(tetrai_step_batch, groups=1, start=41+g, **config)
        np.testing.assert_array_equal(together[:, g], single[:, 0])

    def lose(rows, pieces):
        assert rows.shape == (12, 7) and pieces.shape == (12,)
        assert not rows.any()
        return np.ones_like(rows), np.ones(12, bool)

    np.testing.assert_allclose(simulate(lose, groups=1, **config), 1)


@native
def test_cpu_command_keeps_zero_groups(tmp_path):
    path = tmp_path / "rate.json"
    main(["--height", "7", "--device", "cpu", "--steps", "4", "--warmup", "0", "--size", "10",
          "--groups", "1", "--output", str(path), "--seed", "900104"])
    report = json.loads(path.read_bytes())
    assert report["policy"] == "p024-s101-r1326-avg"
    assert report["group_rates"] == [0] and report["unresolved"]


@pytest.mark.parametrize("flags", [["--size", "8"], ["--steps", "129"], ["--warmup", "512"]])
def test_invalid_sampling_plan(flags):
    with pytest.raises(SystemExit):
        main(flags)
