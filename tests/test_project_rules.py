"""P-001 的独立边界样例；不作模型强度实验。"""

import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from tetrisrl import ROTATIONS, Tetris, TetrisEnv
from tetrisrl.experiments.config import GameConfig
from tetrisrl.game.engine import MASKS, column_tops
from tetrisrl.game.render import render_rgb
from tetrisrl.game.rules import LEGACY_RULES, PROJECT_RULES
from tetrisrl.learning.fvi.candidates import board_candidates
from tetrisrl.learning.fvi.model import BoardValueNet, load_board_value
from tetrisrl.learning.fvi.checkpoints import save_network
from tetrisrl.learning.fvi.replay import to_device
from tetrisrl.learning.fvi.rollout import Predictor, ResidentRollout, flatten_segments, play_games
from tetrisrl.learning.fvi.targets import compute_targets, sampled_targets
from tetrisrl.learning.fvi.targets import learnable_indices, sample_batches
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.native.candidates import generate_candidates, native_available


def top_case(y):
    game = Tetris(4, 10, seed=640101, randomizer="iid", rules=PROJECT_RULES)
    board = np.zeros((4, 10), np.int8)
    support = y + 4
    board[support - 1] = 1
    board[support - 1, 3] = 0
    board[support, 3] = 2
    game.set_board(board)
    game.piece = 0
    assert game.drop_row(1, 3) == y
    return game


@pytest.mark.parametrize("y,terminal", [(-1, False), (-2, True), (-3, True)])
def test_clear_before_overflow_independent_expected_cells(y, terminal):
    game = top_case(y)
    before = copy.deepcopy(game.__dict__)
    result = game.preview_place(1, 3)
    assert result.terminal is terminal and result[1] == 1
    assert game.rng.bit_generator.state == before["rng"].bit_generator.state
    assert game.rows == before["rows"]
    next_piece = game.next_piece
    assert game.place(1, 3) == 1
    assert game.rows == [8] * (y + 5) + [0] * (-y - 1)
    assert game.board[0, 3] == 1
    assert game.lines == game.pieces == 1
    assert game.game_over is terminal
    assert game.last_placement == {"piece": 0, "rot": 1, "x": 3, "y": y}
    if terminal:
        assert game.end_reason == "overflow"
        assert game.next_piece == next_piece
        assert game.rng.bit_generator.state == before["rng"].bit_generator.state
        assert len(game.overflow_rows) == -y - 1
        with pytest.raises(RuntimeError):
            game.place(1, 3)
    else:
        assert not game.overflow_rows
        assert game.piece == next_piece


def test_spawn_above_full_top_does_not_lose_or_render_at_bottom():
    game = Tetris(10, rules=PROJECT_RULES, seed=640102)
    board = np.zeros((10, 10), np.int8)
    board[0] = 1
    game.set_board(board)
    for p in range(7):
        game.next_piece = p
        game._spawn()
        assert not game.game_over
        assert game.y == -len(MASKS[p][0])
        assert game.move(-1)
        assert np.array_equal(render_rgb(game), render_rgb(game, show_current=False))
    with pytest.raises(ValueError, match="visible"):
        game.set_board(np.zeros((14, 10), np.int8))


@pytest.mark.parametrize("randomizer", ["iid", "7bag"])
def test_hidden_spawn_coordinates_and_gym_trajectory(randomizer):
    game = Tetris(6, seed=640103, randomizer=randomizer, rules=PROJECT_RULES)
    env = TetrisEnv(6, randomizer=randomizer, rules=PROJECT_RULES)
    env.reset(seed=640103)
    rng = np.random.default_rng(640104)
    while not game.game_over:
        assert game.y == -len(MASKS[game.piece][0]) + int(
            game.fits(game.piece, 0, -len(MASKS[game.piece][0]) + 1, game.x))
        rot, x = game.legal_placements()[int(rng.integers(len(game.legal_placements())))]
        expected = game.place(rot, x)
        obs, reward, done, truncated, info = env.step(rot * 10 + x)
        assert reward == expected and done == game.game_over and not truncated
        assert game.rows == env.game.rows and game.piece == env.game.piece
        assert game.next_piece == env.game.next_piece
        assert game.rng.bit_generator.state == env.game.rng.bit_generator.state
        assert obs["board"].shape == (6, 10) and info["rules"] == PROJECT_RULES
    check_env(TetrisEnv(6, randomizer=randomizer, rules=PROJECT_RULES), skip_render_check=True)


def test_terminal_reward_mask_and_truncation_priority():
    env = TetrisEnv(4, max_pieces=1, rules=PROJECT_RULES)
    env.reset(seed=640105)
    env.game = top_case(-2)
    assert env.action_mask()[13]
    _, reward, terminated, truncated, info = env.step(13)
    assert reward == 1 and terminated and not truncated
    assert info["end_reason"] == "overflow" and not info["action_mask"].any()
    env.reset(seed=640105)
    env.game = top_case(-1)
    _, reward, terminated, truncated, info = env.step(13)
    assert reward == 1 and not terminated and truncated and info["action_mask"].any()


@pytest.mark.parametrize("backend", [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not native_available(), reason="g++ unavailable")),
])
def test_all_terminal_candidates_are_retained_with_real_rewards(backend):
    game = Tetris(2, seed=640106, rules=PROJECT_RULES)
    game.rows, game.piece = [1022, 1], 0
    candidates = board_candidates(game)
    assert len(candidates) == 17 and all(c.terminal for c in candidates)
    assert max(c[5] for c in candidates) == 1
    _, actions, rewards, counts, terminal = generate_candidates([game], backend, with_terminal=True)
    assert terminal.all() and counts.tolist() == [17]
    assert actions[np.argmax(rewards)].tolist() == [1, 0]
    with pytest.raises(ValueError, match="terminal"):
        generate_candidates([game], backend)


def test_hidden_entry_drop_matches_naive_on_random_boards():
    rng = np.random.default_rng(640107)
    game = Tetris(10, rules=PROJECT_RULES)
    for _ in range(100):
        game.rows = rng.integers(0, 1024, size=10).tolist()
        game.piece = int(rng.integers(7))
        for rot, x in game.legal_placements():
            y = -4
            while game.fits(game.piece, rot, y + 1, x):
                y += 1
            assert game.drop_row(rot, x, tops=column_tops(game.rows, 10)) == y
            higher = -20
            while all(r + higher + 1 < game.height and
                      (r + higher + 1 < 0 or not (game.rows[r + higher + 1] & (1 << (c + x))))
                      for r, c in ROTATIONS[game.piece][rot]):
                higher += 1
            assert higher == y


class Constant(torch.nn.Module):
    gamma = .9

    def forward(self, planes):
        return torch.ones(len(planes), device=planes.device) * 10000


def test_terminal_candidate_td_targets_keep_reward_and_remove_future_value():
    planes = np.zeros((2, 3, 4), dtype=np.uint16)
    data = flatten_segments([{"sets": [(planes, np.array([0., 0.]), np.zeros(2, bool)),
                                       (planes, np.array([1., 2.]), np.ones(2, bool))],
                             "chosen": [0, 1], "terminal": True}], 4)
    buffer = to_device(data, "cpu")
    expected = torch.tensor([2., 0.])
    assert torch.equal(compute_targets(Constant(), buffer), expected)
    assert torch.equal(sampled_targets(Constant(), [buffer], torch.arange(2)), expected)
    eligible = learnable_indices([buffer])
    assert eligible.tolist() == [0]
    batches = sample_batches(2, FVIConfig(batch_size=8, updates_per_round=2),
                             torch.Generator().manual_seed(17), "cpu", eligible)
    assert not batches.any()  # 裁剪后的死亡图像留在轨迹中，但不成为价值回归样本。


def test_rules_serialization_and_explicit_legacy_rejection(tmp_path):
    net = BoardValueNet(height=4, rules=PROJECT_RULES)
    path = tmp_path / "network.pt"
    save_network(net, path)
    assert load_board_value(path, "cpu").rules == PROJECT_RULES
    resident = ResidentRollout(GameConfig(height=4, rules=PROJECT_RULES), 2,
                               range(640200, 640300), 123, backend="python")
    state = resident.state_dict()
    with pytest.raises(ValueError, match="rules"):
        ResidentRollout.from_state_dict(GameConfig(height=4), range(640200, 640300), 123, state)
    with pytest.raises(ValueError, match="rules"):
        play_games(Predictor(BoardValueNet(height=4), "cpu"), [640210],
                   GameConfig(height=4, rules=PROJECT_RULES))


def test_new_rules_resident_resume_matches_continuous_collection():
    config = GameConfig(height=4, max_pieces=9, rules=PROJECT_RULES)
    net = BoardValueNet(height=4, rules=PROJECT_RULES)
    seeds = range(640300, 640600)
    resident = ResidentRollout(config, 2, seeds, 123)
    resident.collect(Predictor(net, "cpu"), 4, epsilon=.4)
    saved = copy.deepcopy(resident.state_dict())
    restored = ResidentRollout.from_state_dict(config, seeds, 123, saved)
    a = resident.collect(Predictor(net, "cpu"), 12, epsilon=.4)
    b = restored.collect(Predictor(net, "cpu"), 12, epsilon=.4)
    assert a[0] == b[0]
    for key in a[1]:
        np.testing.assert_array_equal(a[1][key], b[1][key])
    assert resident.state_dict() == restored.state_dict()


def test_settlement_matches_independent_reference_on_arbitrary_boards():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reference_engine
    rng = np.random.default_rng(640800)
    for height, width in ((1, 4), (3, 4), (7, 10)):
        for _ in range(30):
            board = (rng.random((height, width)) < rng.uniform(.1, .9)).astype(np.int8)
            # 决策时没有尚未清除的满行。
            for row in board:
                if row.all():
                    row[0] = 0
            game = Tetris(height, width, seed=640801, rules=PROJECT_RULES)
            ref = reference_engine.Tetris(height, width, seed=640801, rules=PROJECT_RULES)
            game.set_board(board)
            ref.board = board.copy()
            game.piece = ref.piece = int(rng.integers(7))
            game.game_over = ref.game_over = False
            for candidate in board_candidates(game):
                rot, x = candidate[:2]
                y = ref.drop_row(rot, x)
                after, lines, terminal = ref._settle(rot, x, y)
                assert candidate[5] == lines and candidate.terminal == terminal
                expected = [sum(1 << c for c, value in enumerate(row) if value) for row in after]
                assert candidate[2] == expected
