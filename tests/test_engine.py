import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tetrisrl import ROTATIONS, Tetris, TetrisEnv
from tetrisrl.game.engine import rows_to_array

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_engine  # 旧的 numpy 实现，作为对照


def test_rotation_counts():
    assert [len(r) for r in ROTATIONS] == [2, 1, 4, 2, 2, 4, 4]  # I O T S Z J L


def test_placement_counts_on_empty_board():
    g = Tetris(seed=0)
    expected = {0: 7 + 10, 1: 9, 2: 8 * 2 + 9 * 2, 3: 8 + 9, 4: 8 + 9, 5: 8 * 2 + 9 * 2, 6: 8 * 2 + 9 * 2}
    for pid, n in expected.items():
        g.piece = pid
        assert len(g.legal_placements()) == n, PIECE_NAME(pid)


def PIECE_NAME(i):
    return "IOTSZJL"[i]


def test_line_clear():
    g = Tetris(seed=0)
    b = np.zeros((20, 10), np.int8)
    b[-1, :] = 1
    b[-1, 0:4] = 0
    b[-2, 5] = 2
    g.set_board(b)
    g.piece = 0  # I 横放
    n = g.place(0, 0)
    assert n == 1
    assert g.board[-1].sum() == 2 and g.board[-1, 5] == 2  # 上面那格掉下来
    assert g.lines == 1


def test_preview_does_not_mutate():
    g = Tetris(seed=1)
    before = g.board.copy(), g.piece
    rows, _ = g.preview_place(*g.legal_placements()[0])
    assert np.array_equal(g.board, before[0]) and g.piece == before[1]
    assert rows_to_array(rows, 10).sum() == 4


def test_seven_bag():
    g = Tetris(seed=3)
    g._bag = []  # reset() 已从第一袋抽走两块，从新袋开始检查
    seq = [g._draw() for _ in range(70)]
    for i in range(0, 70, 7):
        assert sorted(seq[i : i + 7]) == list(range(7))


def test_game_ends_and_is_deterministic():
    def run(seed):
        env = TetrisEnv()
        _, info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        done, total = False, 0
        while not done:
            _, r, term, trunc, info = env.step(rng.choice(np.flatnonzero(info["action_mask"])))
            total += r
            done = term or trunc
        return info["pieces"], total

    assert run(42) == run(42)
    assert run(42)[0] < 200


def test_gym_api():
    check_env(TetrisEnv(), skip_render_check=True)


def test_fast_drop_matches_naive_drop():
    """公式算出的落点必须和"逐格下落"完全一致（包括有悬空/洞的棋盘）。"""
    rng = np.random.default_rng(0)
    g = Tetris(seed=0)
    for _ in range(300):
        b = (rng.random((20, 10)) < 0.3).astype(np.int8) * (rng.random((20, 10)) < rng.random())
        b[: int(rng.integers(0, 5))] = 0  # 有时清空顶部，有时不清，覆盖快堆满的情况
        g.set_board(b)
        g.piece = int(rng.integers(7))
        for rot in range(g.num_rotations()):
            for x in range(-1, 11):
                naive = None
                if g.fits(g.piece, rot, 0, x):
                    naive = 0
                    while g.fits(g.piece, rot, naive + 1, x):
                        naive += 1
                assert g.drop_row(rot, x) == naive


@pytest.mark.parametrize("rules", ["legacy_visible_spawn_v1", "project_rules_v2"])
@pytest.mark.parametrize("height,randomizer", [(20, "7bag"), (10, "7bag"), (10, "iid")])
def test_matches_reference_engine(height, randomizer, rules):
    """位运算引擎和旧 numpy 引擎逐步对照：合法落点、预览结果、消行、棋盘必须完全一致。"""
    rng = np.random.default_rng(123)
    for seed in range(300):
        new = Tetris(height=height, seed=seed, randomizer=randomizer, rules=rules)
        old = reference_engine.Tetris(height=height, seed=seed, randomizer=randomizer, rules=rules)
        while not new.game_over:
            assert new.piece == old.piece and new.next_piece == old.next_piece
            legal = new.legal_placements()
            assert legal == old.legal_placements()
            for rot, x in legal:
                rows, n = new.preview_place(rot, x)
                board, n_old = old.preview_place(rot, x)
                assert n == n_old and np.array_equal(rows_to_array(rows, 10), (board > 0).astype(np.int8))
            rot, x = legal[rng.integers(len(legal))]
            assert new.place(rot, x) == old.place(rot, x)
            assert np.array_equal(new.board, old.board)
            assert np.array_equal(rows_to_array(new.rows, 10), (new.board > 0).astype(np.int8))
        assert old.game_over


def test_afterstates_match_preview():
    g = Tetris(seed=7)
    rng = np.random.default_rng(7)
    while not g.game_over:
        a = g.afterstates()
        assert [(r, x) for r, x, _, _ in a] == g.legal_placements()
        for rot, x, rows, n in a:
            assert (rows, n) == g.preview_place(rot, x)
        g.place(*g.legal_placements()[rng.integers(len(a))])
