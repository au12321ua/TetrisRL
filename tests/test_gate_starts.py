"""P-020 专项起点、逐手续玩、截断与断点恢复的 CPU 对照。"""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference_engine import Tetris as ReferenceTetris
from tetrisrl.experiments.config import EpisodeResult, GameConfig
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi.gate_starts import gate_end_reason
from tetrisrl.learning.fvi.multiheight import MultiHeightRollout
from tetrisrl.learning.fvi.replay import to_device
from tetrisrl.learning.fvi.rollout import ResidentRollout
from tetrisrl.native.candidates import native_available


LEVELS = (12, 14, 16)
GATE_SLOTS = 4
CAP = 4
POLICY_SEED = 101
SEEDS = range(9340000, 9340500)
CONFIG = GameConfig(20, 10, "iid", None, PROJECT_RULES)


class ZeroValue:
    network = SimpleNamespace(rules=PROJECT_RULES, gamma=.99)

    def values(self, planes):
        return np.zeros(len(planes), dtype=np.float32)


def bit_rows(board):
    return np.sum((board != 0) * (1 << np.arange(10)), axis=1).astype(np.uint16)


def height_sum(board):
    return sum(next((20 - y for y in range(20) if board[y, x]), 0) for x in range(10))


def entry_library(tmp_path):
    rng = np.random.default_rng(9341027)
    entries = {}
    for level in LEVELS:
        boards = []
        for _ in range(5):
            grid = np.zeros((20, 10), dtype=bool)
            for x, top in enumerate(rng.integers(18 - level, 21 - level, size=10)):
                grid[top, x] = True
                grid[top + 1:, x] = rng.random(19 - top) < .25
            grid[grid.all(axis=1), 0] = False
            boards.append(bit_rows(grid))
        entries[level] = np.asarray(boards)
    # 前两个固定发块分别为 S、O。第一个贪心落点出局，第二个 O 能消掉顶行并回落。
    entries[16][0] = [0x155, 0x02A] + [0] * 16 + [0x280, 0]
    entries[14][3] = [0] * 5 + [0b1111111100, 0b11] + [0] * 13
    path = tmp_path / "entries.npz"
    np.savez(path, purpose=np.array("p020-training-v1"), collection_seed=220300000, branch_seed=220300001,
             **{f"rows_{level}": rows for level, rows in entries.items()},
             **{f"roots_{level}": np.arange(5, dtype=np.int64) + level * 10 for level in LEVELS})
    return path, entries


def settings(path):
    return SimpleNamespace(gate_slots=GATE_SLOTS, gate_starts=str(path), gate_cap=CAP,
                           danger_slot_counts=lambda: {}, quota_counts=lambda _: None)


def candidates(game):
    """逐落点、逐格下落，使用独立的 NumPy 引擎结算。"""
    result = []
    for rot, x in game.legal_placements():
        rows, reward, terminal = game._settle(rot, x, game.drop_row(rot, x))
        result.append((rot, x, bit_rows(rows), reward, terminal))
    return result


class ReferenceGates:
    def __init__(self, entries):
        self.entries = entries
        self.seed = 221000000
        self.draw = np.random.default_rng(220300002)
        self.starts = defaultdict(int)
        self.slots = [self.spawn() for _ in range(GATE_SLOTS)]

    def spawn(self):
        level = (12, 14, 14, 16)[self.draw.integers(4)]
        index = int(self.draw.integers(5))
        seed = self.seed
        self.seed += 1
        self.starts[str(level)] += 1
        game = ReferenceTetris(seed=seed, randomizer="iid", rules=PROJECT_RULES)
        game.board[:] = (self.entries[level][index][:, None] >> np.arange(10)) & 1
        rng = np.random.default_rng(np.random.SeedSequence([seed, POLICY_SEED], spawn_key=(3,)))
        return SimpleNamespace(game=game, seed=seed, level=level, index=index, rng=rng)

    def collect(self, steps, epsilon):
        records, episodes = defaultdict(list), []
        ends = dict.fromkeys(("terminated", "recovered", "capped"), 0)
        for _ in range(steps):
            for i, actor in enumerate(self.slots):
                game = actor.game
                choices = candidates(game)
                if actor.rng.random() < epsilon:
                    rot, x, *_ = choices[actor.rng.integers(len(choices))]
                else:
                    rot, x, *_ = max(choices, key=lambda c: c[3])
                reward = game.place(rot, x)
                terminal = game.game_over
                records[actor.seed].append((actor.level, bit_rows(game.board), reward, terminal,
                                            [] if terminal else candidates(game)))
                reason = ("terminated" if terminal else "recovered" if height_sum(game.board) < 80 else
                          "capped" if game.pieces >= CAP else None)
                if reason is not None:
                    episodes.append(EpisodeResult(actor.seed, game.lines, game.pieces, terminal, not terminal))
                    ends[reason] += 1
                    self.slots[i] = self.spawn()
        starts = {str(level): self.starts.pop(str(level), 0) for level in LEVELS}
        return records, episodes, {"starts": starts, "ends": ends, "steps": steps * GATE_SLOTS}


def check_gate_transitions(chunk, records):
    offset = 0
    for seed, count, terminal in chunk["segments"]:
        sources = chunk["x_start_source"][offset:offset + count]
        if seed in records:
            expected = records.pop(seed)
            assert len(expected) == count and terminal == expected[-1][3]
            for i, (level, rows, reward, died, following) in enumerate(expected, offset):
                assert chunk["x_start_source"][i] == level
                np.testing.assert_array_equal(chunk["x"][i, 0], rows)
                assert chunk["x_reward"][i] == reward and chunk["x_terminal"][i] == died
                assert (chunk["next_set"][i] == -1) == died
                if not died:
                    group = chunk["cand_set"] == chunk["next_set"][i]
                    np.testing.assert_array_equal(chunk["cand"][group, 0], [c[2] for c in following])
                    np.testing.assert_array_equal(chunk["cand_reward"][group], [c[3] for c in following])
                    np.testing.assert_array_equal(chunk["cand_terminal"][group], [c[4] for c in following])
        else:
            assert not sources.any()
        offset += count
    assert not records and offset == len(chunk["x"])


def check_ordinary_transitions(chunk, expected):
    mask = chunk["x_start_source"] == 0
    for key in ("x", "x_reward", "x_terminal"):
        np.testing.assert_array_equal(chunk[key][mask], expected[key])
    # 下一块候选保持原样，集合 ID 因专项轨迹插入而重新编号。
    for a, b in zip(chunk["next_set"][mask], expected["next_set"], strict=True):
        assert (a < 0) == (b < 0)
        if a >= 0:
            group = chunk["cand_set"] == a
            expected_group = expected["cand_set"] == b
            for key in ("cand", "cand_reward", "cand_terminal"):
                np.testing.assert_array_equal(chunk[key][group], expected[key][expected_group])


@pytest.mark.parametrize("backend", ["python", pytest.param("native", marks=pytest.mark.skipif(
    not native_available(), reason="g++ unavailable"))])
def test_gate_fork_matches_scalar_rollouts_and_restores(tmp_path, monkeypatch, backend):
    monkeypatch.setattr("tetrisrl.learning.fvi.rollout.default_backend", lambda: backend)
    path, entries = entry_library(tmp_path)
    policy, epsilon = ZeroValue(), .12
    parent = MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED)
    parent.collect(policy, 5, epsilon)
    parent_state = parent.state_dict()
    child = MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, parent_state,
                               danger_settings=settings(path))
    assert child.groups[7].state_dict() == parent_state["groups"][7]
    ordinary_state = parent_state["groups"][20] | {"slots": parent_state["groups"][20]["slots"][GATE_SLOTS:]}
    ordinary = ResidentRollout.from_state_dict(CONFIG, SEEDS[1::2], POLICY_SEED, ordinary_state)
    child_state = child.groups[20].state_dict()
    assert child_state["started"] == ordinary_state["started"]
    assert child_state["slots"][GATE_SLOTS:] == ordinary_state["slots"]
    reference = ReferenceGates(entries)
    total_ends = defaultdict(int)
    for count in (9, 13):
        records, expected_episodes, expected_metrics = reference.collect(count, epsilon)
        episodes, chunks, timing = child.collect(policy, count, epsilon)
        _, ordinary_chunk, _ = ordinary.collect(policy, count, epsilon)
        assert "x_start_source" not in chunks[0]
        assert chunks[1]["x_start_source"].dtype == np.uint8
        assert timing["steps"] == 14 * count
        assert timing["heights"]["20"]["gate_starts"] == expected_metrics
        assert [e for e in episodes if e.seed >= 221000000] == expected_episodes
        check_gate_transitions(chunks[1], records)
        check_ordinary_transitions(chunks[1], ordinary_chunk)
        assert to_device(chunks[1], "cpu")["x_start_source"].dtype == torch.uint8
        for reason, n in expected_metrics["ends"].items():
            total_ends[reason] += n
        child_state = child.groups[20].state_dict()
        ordinary_state = ordinary.state_dict()
        assert child_state["started"] == ordinary_state["started"]
        assert child_state["slots"][GATE_SLOTS:] == ordinary_state["slots"]
        for saved, expected in zip(child_state["slots"][:GATE_SLOTS], reference.slots):
            assert saved["seed"] == expected.seed and saved["gate_source"] == expected.level
            assert saved["gate_index"] == expected.index and saved["gate_root"] == expected.level * 10 + expected.index
            assert saved["game"]["pieces"] == expected.game.pieces
            assert saved["game"]["piece"] == expected.game.piece
            assert saved["game_rng"] == expected.game.rng.bit_generator.state
            assert saved["policy_rng"] == expected.rng.bit_generator.state
            np.testing.assert_array_equal(saved["game"]["rows"], bit_rows(expected.game.board))
        state = child.state_dict()
        child = MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, state,
                                   danger_settings=settings(path))
        assert child.state_dict() == state
    assert all(total_ends[reason] > 0 for reason in ("terminated", "recovered", "capped"))


def test_gate_library_checksum_and_seed_overlap(tmp_path):
    path, _ = entry_library(tmp_path)
    options = {"danger_settings": settings(path)}
    child = MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, **options)
    state = child.state_dict()
    assert state["groups"][20]["started"] == 7 - GATE_SLOTS
    with pytest.raises(ValueError, match="must stay enabled"):
        MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, state)
    with pytest.raises(ValueError, match="overlap"):
        MultiHeightRollout(CONFIG, (7, 20), 14, range(220999990, 221000030), POLICY_SEED, **options)
    wrong_source = child.state_dict()
    wrong_source["groups"][20]["slots"][0]["gate_root"] = -1
    with pytest.raises(ValueError, match="invalid gate slot source"):
        MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, wrong_source, **options)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="file hash"):
        MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, state, **options)


@pytest.mark.parametrize("key,value,error", [
    ("purpose", None, "missing purpose"), ("purpose", "p019-formal", "invalid purpose"),
    ("collection_seed", [220300000], "invalid collection_seed"), ("branch_seed", 220200001, "invalid branch_seed"),
    ("rows_12", np.zeros((1, 20), dtype=np.uint16), r"average height outside \[12, 18\)"),
    ("rows_16", np.tile([0, 341, 682] + [0] * 17, (1, 1)).astype(np.uint16), r"average height outside \[16, 18\)"),
])
def test_gate_rejects_nontraining_entries(tmp_path, key, value, error):
    path, _ = entry_library(tmp_path)
    with np.load(path, allow_pickle=False) as source:
        payload = dict(source)
    del payload[key]
    if value is not None:
        payload[key] = value
    if key.startswith("rows_"):
        payload[f"roots_{key[5:]}"] = np.array([0], dtype=np.int64)
    np.savez(path, **payload)
    with pytest.raises(ValueError, match=error):
        MultiHeightRollout(CONFIG, (7, 20), 14, SEEDS, POLICY_SEED, danger_settings=settings(path))


@pytest.mark.parametrize("height,terminal,steps,expected", [
    (8, False, 255, None), (8, False, 256, "capped"), (7, False, 256, "recovered"),
    (7, True, 256, "terminated"), (19, False, 255, None),
])
def test_gate_end_strict_boundary_and_priority(height, terminal, steps, expected):
    # 洞下面的空格不改变列高。两行合计十个列顶，兼顾合法盘面无满行。
    rows = [0] * 20
    rows[19 - height] = 0b0101010101
    rows[20 - height + 1] = 0b1010101010
    game = SimpleNamespace(rows=rows, height=20, width=10, game_over=terminal, pieces=steps)
    assert gate_end_reason(game, 256) == expected
