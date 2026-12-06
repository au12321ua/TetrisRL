import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from tetrisrl import Tetris
from tetrisrl.learning.fvi.candidates import board_candidates
from tetrisrl.native.candidates import generate_candidates, native_available

needs_native = pytest.mark.skipif(not native_available(), reason="g++ unavailable")


def random_games(height, width, count, seed, rules="legacy_visible_spawn_v1"):
    """随机棋盘与当前块：密度从空到接近堆满，含无合法落点和已结束的局。"""
    rng = np.random.default_rng(seed)
    games = []
    for k in range(count):
        game = Tetris(height, width, seed=seed * 1000 + k, randomizer="iid", rules=rules)
        density = rng.choice([0.0, 0.2, 0.5, 0.8, 0.95])
        filled = rng.random((height, width)) < density
        start = int(rng.integers(0, height + 1))  # 上方 start 行留空，模拟不同堆高
        filled[:start] = False
        if rng.random() < 0.2:  # 偶尔放满行，覆盖消行
            filled[int(rng.integers(height))] = True
        game.rows = [int(sum(1 << c for c in np.flatnonzero(row))) for row in filled]
        game.piece = int(rng.integers(7))
        game.game_over = bool(rng.random() < 0.05)
        games.append(game)
    return games


def assert_same(games):
    expected = [board_candidates(g) for g in games]
    planes, actions, lines, counts, terminal = generate_candidates(games, "native", with_terminal=True)
    assert counts.tolist() == [len(e) for e in expected]
    flat = [c for e in expected for c in e]
    assert len(planes) == len(flat)
    assert terminal.tolist() == [c.terminal for c in flat]
    for i, (rot, x, post, pre, placed, n) in enumerate(flat):
        assert actions[i].tolist() == [rot, x] and lines[i] == n
        assert planes[i, 0].tolist() == post and planes[i, 1].tolist() == pre and planes[i, 2].tolist() == placed
    reference = generate_candidates(games, "python", with_terminal=True)
    for a, b in zip(reference, (planes, actions, lines, counts, terminal)):
        assert np.array_equal(a, b)
    return len(flat), sum(1 for e in expected if not e)


@needs_native
@pytest.mark.parametrize("rules", ["legacy_visible_spawn_v1", "project_rules_v2"])
@pytest.mark.parametrize("height,width", [(1, 4), (2, 3), (4, 4), (6, 7), (7, 10), (10, 10), (12, 10),
                                          (16, 10), (20, 10), (20, 16), (32, 10)])
def test_native_matches_python_on_random_boards(height, width, rules):
    total, empty = assert_same(random_games(height, width, 300, seed=height * 100 + width, rules=rules))
    assert total > 0
    if height >= 4:
        assert empty > 0  # 覆盖无合法落点


@needs_native
@pytest.mark.parametrize("height", [8, 10, 20])
def test_native_matches_python_along_games(height):
    rng = np.random.default_rng(height)
    games = [Tetris(height, 10, seed=640000 + k, randomizer="iid") for k in range(16)]
    steps = 0
    while any(not g.game_over for g in games) and steps < 400:
        assert_same(games)
        for g in games:
            if not g.game_over:
                options = g.legal_placements()
                g.place(*options[int(rng.integers(len(options)))])
        steps += 1
    assert any(g.game_over for g in games)


@needs_native
def test_native_rejects_unsupported_sizes():
    with pytest.raises(ValueError):
        generate_candidates([Tetris(33, 10, seed=1, randomizer="iid")], "native")
    with pytest.raises(ValueError):
        generate_candidates([Tetris(10, 10, seed=1), Tetris(12, 10, seed=1)], "native")
