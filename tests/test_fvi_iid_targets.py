"""独立棋盘引擎对照七块期望、回放范围及完整续训。"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reference_engine
from tetrisrl.experiments.config import GameConfig
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi.checkpoints import load_checkpoint
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.multiheight import MultiHeightRollout, grouped_buffer, mixed_targets
from tetrisrl.learning.fvi.replay import to_device
from tetrisrl.learning.fvi.rollout import Predictor, play_games
from tetrisrl.learning.fvi.targets import iid_mean_targets, round_targets
from tetrisrl.learning.fvi.trainer import train_fvi
from tetrisrl.native.candidates import native_available


class ToyValue:
    rules, gamma = PROJECT_RULES, 0.75

    def __init__(self, width=10):
        self.width = width
        self.boards = 0

    def __call__(self, planes):
        self.boards += len(planes)
        flat = planes.flatten(1).to(torch.int32) & 65535
        weights = torch.arange(1, flat.shape[1] + 1, device=flat.device)
        return (((flat * weights).sum(dim=1) % 181).float() - 90) / 16


def row_masks(board):
    return [sum(1 << c for c, cell in enumerate(row) if cell) for row in board]


def scalar_actions(rows, width, gamma, value):
    """逐块逐动作使用 numpy 引擎结算，显式构造候选的三个平面。"""
    height = len(rows)
    game = reference_engine.Tetris(height, width, seed=9348027, randomizer="iid", rules=PROJECT_RULES)
    game.board = np.array([[(int(row) >> c) & 1 for c in range(width)] for row in rows], dtype=np.int8)
    results = []
    for piece, rotations in enumerate(reference_engine.ROTATIONS):
        game.piece = piece
        options = []
        for rot, x in game.legal_placements():
            y = game.drop_row(rot, x)
            after, lines, terminal = game._settle(rot, x, y)
            score = lines
            if not terminal:
                placed = np.zeros_like(game.board)
                for dy, dx in rotations[rot]:
                    if y + dy >= 0:
                        placed[y + dy, x + dx] = 1
                planes = row_masks(after) + row_masks(game.board | placed) + row_masks(placed)
                score += gamma * value(planes)
            options.append((score, lines, terminal))
        results.append(options)
    return results


def scalar_value(planes):
    return ((sum(i * row for i, row in enumerate(planes, 1)) % 181) - 90) / 16


def scalar_target(actions):
    return float(np.mean([max(score for score, _, _ in choices) for choices in actions]))


@pytest.mark.parametrize("backend", [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not native_available(), reason="g++ unavailable")),
])
@pytest.mark.parametrize("height,width", [(1, 4), (7, 10), (20, 10), (32, 16)])
def test_iid_target_matches_seven_piece_scalar_reference(backend, height, width):
    rng = np.random.default_rng(9348028 + height)
    full = (1 << width) - 1
    boards = [np.zeros(height, dtype=np.uint16)]
    for density in (0.2, 0.5, 0.8, 0.98):
        for headroom in (0, 1, height // 2):
            board = rng.random((height, width)) < density
            board[:headroom] = False
            rows = np.array([full ^ 1 if r == full else r for r in row_masks(board)], dtype=np.uint16)
            boards.append(rows)
    boards.extend((boards[1], boards[0]))
    rows = torch.from_numpy(np.asarray(boards).view(np.int16))
    net = ToyValue(width)
    expected = torch.tensor([scalar_target(scalar_actions(row, width, net.gamma, scalar_value))
                             for row in boards])
    actual = iid_mean_targets(net, rows, backend=backend, board_chunk=3, chunk=19)
    torch.testing.assert_close(actual, expected)
    expected_candidates = sum(
        not terminal
        for row in {tuple(board) for board in boards}
        for piece in scalar_actions(row, width, net.gamma, scalar_value)
        for _, _, terminal in piece
    )
    assert net.boards == expected_candidates
    observed_shapes = []

    def fixed_block(data):
        observed_shapes.append(len(data))
        return net(data)

    padded = iid_mean_targets(net, rows, backend=backend, board_chunk=8, chunk=128, forward=fixed_block, pad=True)
    assert observed_shapes and set(observed_shapes) == {128}
    torch.testing.assert_close(padded, actual)


def test_iid_target_keeps_lines_on_terminal_and_bootstraps_top_rescue():
    # 竖 I 在同一列填满一步消行：左例仍有隐藏格，右例把最后一个隐藏格带回可见棋盘。
    wide = 1023 ^ 8
    boards = [(0, wide, 8, 0), (0, 0, wide, 8)]
    rows = torch.tensor(boards, dtype=torch.int16)
    cases = {}
    for value in (-100.0, 100.0):
        net = ToyValue()
        actions = [scalar_actions(board, net.width, net.gamma, lambda _: value) for board in boards]
        assert (1, 1, True) in actions[0][0]
        assert (1 + net.gamma * value, 1, False) in actions[1][0]
        expected = torch.tensor([scalar_target(case) for case in actions])
        actual = iid_mean_targets(net, rows, forward=lambda x: torch.full((len(x),), value))
        torch.testing.assert_close(actual, expected)
        cases[value] = actual
    assert cases[-100.0][0] > 0
    assert cases[100.0][1] > cases[100.0][0]


def test_sampled_and_full_match_real_truncated_replay_at_two_heights():
    config = GameConfig(max_pieces=2, rules=PROJECT_RULES)
    net = ToyValue()
    resident = MultiHeightRollout(config, [7, 10], 4, range(9348111, 9348211), 101)
    finished, data, _ = resident.collect(Predictor(net, "cpu"), 4, epsilon=0.5)
    assert len(finished) == 4 and all(episode.truncated for episode in finished)
    buffer = [to_device(block, "cpu") for block in data]
    # 加入真正因顶部溢出结束的一步，验证全池计算时终局 afterstate 为零。
    top = (1023 ^ 8, 8, 0, 0, 0, 0, 0, 0, 0, 0)
    dead, ended, _ = play_games(Predictor(net, "cpu"), [9348800], config, collect=True,
                                epsilon=1.0, start_rows=top)
    assert dead[0].terminated and len(ended["x"]) == 1
    buffer.append(to_device(ended, "cpu"))
    groups = grouped_buffer(buffer)
    batches = {h: torch.tensor([[1, 3, 1], [2, 0, sum(len(b["x"]) for b in blocks) - 1]])
               for h, blocks in groups.items()}
    sampled, _, flat, stats = mixed_targets(net, buffer, batches, "sampled", piece_target="iid_mean")
    full, _, _, _ = mixed_targets(net, buffer, batches, "full", piece_target="iid_mean")
    for h, blocks in groups.items():
        end = torch.cat([block["x_terminal"] for block in blocks])
        expected = torch.tensor([0.0 if terminal else scalar_target(scalar_actions(rows, net.width, net.gamma, scalar_value))
                                 for rows, terminal in zip(flat[h][:, 0].numpy(), end)])
        torch.testing.assert_close(sampled[h], expected[batches[h]])
        torch.testing.assert_close(full[h], sampled[h])
        assert stats[str(h)]["targets_computed"] == len(torch.unique(batches[h]))
        # iid 目标只依赖 post 平面和终局标记，实际抽到的候选及奖励不参与求值。
        changed = [block | {"cand_reward": block["cand_reward"] + 1000} for block in blocks]
        single, _, _ = round_targets(net, changed, batches[h], "sampled", piece_target="iid_mean")
        torch.testing.assert_close(single, sampled[h])


@pytest.mark.parametrize("mode", ["iid_mean", "iid_tetrai8"])
def test_iid_training_resume_preserves_model_replay_and_sampling(tmp_path, mode):
    from test_fvi_checkpoints import equal_tree

    settings = FVIConfig(arch="pooled", train_heights="7,10", rounds=2, rollout_slots=2, slot_steps=2,
                         batch_size=4, updates_per_round=1, buffer_capacity=12, target_ema=0.2, gamma=0.99,
                         piece_target=mode, rollout_seed=9348900, rollout_seed_span=100)
    config = GameConfig(max_pieces=3, rules=PROJECT_RULES)
    full, split = tmp_path / "full.json", tmp_path / "split.json"
    train_fvi(settings, config, full, device="cpu")
    train_fvi(replace(settings, rounds=1), config, split, device="cpu")
    train_fvi(settings, config, split, device="cpu", resume=split.with_suffix(".checkpoints"))
    a, b = (load_checkpoint(output.with_suffix(".checkpoints")) for output in (full, split))
    assert a["training"]["piece_target"] == b["training"]["piece_target"] == mode
    for key in ("online", "optimizer", "target", "resident", "buffer", "sampling_rng"):
        equal_tree(a[key], b[key])


def test_iid_target_validates_piece_law_rules_and_horizon(tmp_path):
    with pytest.raises(ValueError, match="piece_target"):
        FVIConfig(piece_target="mean")
    with pytest.raises(ValueError, match="n_step"):
        FVIConfig(piece_target="iid_mean", target_mode="full", n_step=2)
    settings = FVIConfig(piece_target="iid_mean")
    for config in (GameConfig(), GameConfig(randomizer="7bag", rules=PROJECT_RULES)):
        with pytest.raises(ValueError, match="iid pieces and project_rules_v2"):
            train_fvi(settings, config, tmp_path / "invalid.json", device="cpu")

@pytest.mark.parametrize("backend", [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not native_available(), reason="g++ unavailable")),
])
def test_tetrai_shortlist_matches_scalar_ranking_and_targets(backend):
    from tetrisrl.baselines.tetrai import placements_reference, _selection_key
    from tetrisrl.native.heuristic import tetrai_top8
    from tetrisrl.game.engine import Tetris

    rng = np.random.default_rng(9834512)
    for height in (7, 10, 20):
        boards = rng.integers(0, 1023, size=(8, height), dtype=np.uint16)
        boards[0] = 0
        boards[1] = boards[2]
        ranks = tetrai_top8(boards, backend)
        expected = []
        game = Tetris(height, 10, seed=31, randomizer="iid", rules=PROJECT_RULES)
        for i, rows in enumerate(boards):
            actions = scalar_actions(rows, 10, ToyValue.gamma, scalar_value)
            game.rows = rows.tolist()
            best = []
            for p in range(7):
                game.piece = p
                options = placements_reference(game)
                indices = sorted(range(len(options)), key=lambda j: _selection_key(options[j], p))[:8]
                np.testing.assert_array_equal(ranks[i, p], indices)
                best.append(max(actions[p][idx][0] for idx in indices))
            expected.append(np.mean(best))
        actual = iid_mean_targets(ToyValue(), torch.tensor(boards.astype(np.int16)),
                                  shortlist=ranks, board_chunk=3, backend=backend)
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float32))
