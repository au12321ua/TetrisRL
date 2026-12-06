import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from tetrisrl import Tetris, TetrisEnv
from tetrisrl.learning.fvi.candidates import board_candidates


@pytest.mark.parametrize("randomizer", ["iid", "7bag"])
@pytest.mark.parametrize("height", [10, 20])
def test_engine_and_gym_have_identical_trajectories(height, randomizer):
    """相同 seed、相同动作时，整局及 reset(None) 后的下一局都要逐步相同。"""
    for seed in range(10):
        game = Tetris(height=height, seed=seed, randomizer=randomizer)
        env = TetrisEnv(height=height, randomizer=randomizer, max_pieces=100)
        obs, info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for episode in range(2):
            if episode:
                game.reset()
                obs, info = env.reset()
            while True:
                assert np.array_equal(obs["board"], game.board > 0)
                assert obs["piece"] == game.piece == env.game.piece
                assert game.next_piece == env.game.next_piece
                legal = game.legal_placements()
                assert np.flatnonzero(info["action_mask"]).tolist() == [r * game.width + x for r, x in legal]
                rot, x = legal[int(rng.integers(len(legal)))]
                reward = game.place(rot, x)
                obs, actual, term, trunc, info = env.step(rot * game.width + x)
                assert actual == reward
                assert game.rows == env.game.rows
                assert info["lines"] == game.lines and info["pieces"] == game.pieces
                assert term == game.game_over
                if term or trunc:
                    assert trunc == (game.pieces >= 100 and not game.game_over)
                    break


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("randomizer", ["iid", "7bag"])
def test_observation_contract_and_gym_checker(preview, randomizer):
    env = TetrisEnv(height=10, randomizer=randomizer, preview=preview)
    obs, info = env.reset(seed=0)
    assert set(obs) == ({"board", "piece", "next"} if preview else {"board", "piece"})
    assert env.observation_space.contains(obs)
    obs["board"][:] = 1
    assert env.game.rows == [0] * 10  # 观测不能反向修改引擎。
    check_env(env, skip_render_check=True)


@pytest.mark.parametrize("action", [1.9, "1", True, np.bool_(False), -1, 40, [1]])
def test_malformed_actions_raise_without_changing_episode(action):
    env = TetrisEnv()
    env.reset(seed=42)
    before = pickle.dumps(env.game.__dict__)
    with pytest.raises(ValueError):
        env.step(action)
    assert pickle.dumps(env.game.__dict__) == before
    action = np.flatnonzero(env.action_mask())[0]
    env.step(action)  # 无效输入不应该结束本局，numpy 整数应当被接受。


def test_masked_action_ends_episode_without_placing():
    env = TetrisEnv()
    _, info = env.reset(seed=42)
    before = pickle.dumps(env.game.__dict__)
    illegal = int(np.flatnonzero(~info["action_mask"])[0])
    _, reward, term, trunc, info = env.step(illegal)
    assert reward == 0 and term and not trunc and info["illegal_action"]
    assert not info["action_mask"].any()
    assert pickle.dumps(env.game.__dict__) == before
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    env.reset(seed=42)
    env.step(np.flatnonzero(env.action_mask())[0])


def test_reset_required_and_truncation_keeps_final_state_actions():
    env = TetrisEnv(max_pieces=1)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    _, info = env.reset(seed=42)
    _, _, term, trunc, info = env.step(np.flatnonzero(info["action_mask"])[0])
    assert not term and trunc and info["action_mask"].any()
    before = pickle.dumps(env.game.__dict__)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.flatnonzero(info["action_mask"])[0])
    assert pickle.dumps(env.game.__dict__) == before


def test_numpy_integer_cap_returns_python_bool_flags():
    env = TetrisEnv(max_pieces=np.int64(2))
    _, info = env.reset(seed=0)
    for _ in range(2):
        _, _, term, trunc, info = env.step(np.flatnonzero(info["action_mask"])[0])
        assert type(term) is bool and type(trunc) is bool
    assert trunc


def test_natural_termination_takes_priority_over_cap():
    env = TetrisEnv(height=4, width=4, max_pieces=1)
    env.reset(seed=0)
    env.game.piece = env.game.next_piece = 0  # 竖 I 放下后，下一块横 I 的出生位置被堵住。
    _, _, term, trunc, info = env.step(4)
    assert term and not trunc and info["pieces"] == 1
    assert not info["action_mask"].any()
    before = pickle.dumps(env.game.__dict__)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    assert pickle.dumps(env.game.__dict__) == before


def test_engine_rejects_placements_after_game_over():
    game = Tetris(height=4, width=4, seed=0)
    game.piece = game.next_piece = 0
    game.place(1, 0)
    assert game.game_over
    before = pickle.dumps(game.__dict__)
    for operation in (lambda: game.place(0, 0), game.hard_drop, lambda: game.preview_place(0, 0)):
        with pytest.raises(RuntimeError):
            operation()
        assert pickle.dumps(game.__dict__) == before
    assert game.legal_placements() == game.afterstates() == board_candidates(game) == []
    assert game.soft_drop() is None
    assert not game.move(1) and not game.rotate()
    assert pickle.dumps(game.__dict__) == before


def test_candidate_previews_do_not_consume_rng_or_modify_state():
    rng = np.random.default_rng(8)
    for randomizer in ("iid", "7bag"):
        game = Tetris(height=10, seed=8, randomizer=randomizer)
        for _ in range(50):
            if game.game_over:
                game.reset()
            before = pickle.dumps(game.__dict__)
            afterstates = game.afterstates()
            for rot, x, rows, lines in afterstates:
                assert game.preview_place(rot, x) == (rows, lines)
            assert [candidate[:2] for candidate in board_candidates(game)] == [(r, x) for r, x, _, _ in afterstates]
            assert pickle.dumps(game.__dict__) == before
            game.place(*game.legal_placements()[int(rng.integers(len(afterstates)))])
