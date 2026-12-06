from itertools import product
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tetrisrl.baselines.tetrai import (
    PATTERNS, Components, TetrAiPolicy, _selection_key, placements_reference,
)
from tetrisrl.game.engine import PIECE_NAMES, Tetris
from tetrisrl.game.rules import LEGACY_RULES, PROJECT_RULES
from tetrisrl.native.heuristic import NativeEpisode, load_native, tetrai_candidates


needs_native = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
POLICY = TetrAiPolicy()


def _game(rows, name, seed=90000):
    game = Tetris(len(rows), seed=seed, rows=rows, randomizer="iid", rules=PROJECT_RULES)
    game.piece = PIECE_NAMES.index(name)
    return game


def _native_from_game(game):
    episode = NativeEpisode(90000, game.height, rules=game.rules)
    episode.rows[:] = game.rows
    episode.current = game.piece
    return episode


def _candidate(game, action):
    expected = next(q for q in placements_reference(game) if q[:2] == action)
    native = next(q for q in tetrai_candidates(game) if q[:2] == action)
    assert native == expected
    return native


@needs_native
@pytest.mark.parametrize("name,singles,pairs", [
    ("J", {-2, 0, 2}, {(0, -1), (0, 0), (0, 1)}),
    ("L", {-2, 0, 2}, {(-1, 0), (0, 0), (1, 0)}),
    ("O", {0}, set()),
    ("S", {-1, 1}, {(0, -1), (0, 1)}),
    ("T", {-1, 1}, {(-1, 1), (0, 0), (1, -1)}),
    ("Z", {-1, 1}, {(-1, 0), (1, 0)}),
])
def test_piece_patterns_match_audited_sets(name, singles, pairs):
    expected = {(d,) for d in singles} | pairs
    assert set(PATTERNS) == set("JLOSTZ") and PATTERNS[name] == expected
    actual = set()
    pattern_mask = load_native().tetrai_pattern_mask
    piece_bit = 1 << PIECE_NAMES.index(name)
    for a, b in product(range(-32, 33), repeat=2):
        if b == 0 and pattern_mask(1, a, 0) & piece_bit:
            actual.add((a,))
        if pattern_mask(2, a, b) & piece_bit:
            actual.add((a, b))
    assert actual == expected


@needs_native
@pytest.mark.parametrize("height", [10, 20])
def test_random_boards_every_piece_and_candidate(height):
    rng = np.random.default_rng(90100 + height)
    game = _game([0] * height, "I")
    for index in range(30):
        # 交替检验贴顶盘和有余量的盘。每个已结算的盘面排除满行。
        empty_top = 0 if index % 2 else int(rng.integers(1, height))
        cells = rng.random((height - empty_top, 10)) < rng.uniform(.15, .90)
        game.rows = [0] * empty_top + [
            int(mask) % 1023 for mask in (cells @ (1 << np.arange(10)))
        ]
        for piece in range(7):
            game.piece = piece
            expected = placements_reference(game)
            actual = tetrai_candidates(game)
            assert actual == expected, (height, index, PIECE_NAMES[piece], game.rows)
            assert [q[:2] for q in actual] == game.legal_placements()
            _, trace = _native_from_game(game).advance(POLICY, 1, trace=True)
            assert tuple(trace[0][:2]) == POLICY.act(game)


@needs_native
def test_clear_to_empty_score_anchor():
    game = _game([0] * 9 + [0b1111110000], "I")
    q = _candidate(game, (0, 0))
    assert (q.y, q.post_rows, q.cleared, q.terminal) == (9, [0] * 10, 1, False)
    assert q.components == Components(36, 1, 20, 10, 0, 0, 0, 0, 0, 0, 24)
    assert q.score == -107580


def _solid_rows(heights):
    return [sum(1 << c for c, height in enumerate(heights) if height >= above_bottom)
            for above_bottom in range(10, 0, -1)]


@needs_native
@pytest.mark.parametrize("heights,well_score", [
    ([0, 3, 0, 3, 2, 3, 5, 5, 5, 5], 2 * (6320 + 5880 + 352) - 6320),
    ([3, 0, 3, 1, 4, 1, 4, 5, 5, 5], 2 * (5880 + 1760 + 5000) - 5880),
])
def test_well_scores_use_edge_regions_and_are_mirrored(heights, well_score):
    after = _solid_rows(heights)
    before = heights.copy()
    before[7] -= 2
    before[8] -= 2
    q = _candidate(_game(_solid_rows(before), "O"), (0, 7))
    mirrored = _candidate(_game(_solid_rows(before[::-1]), "O"), (0, 1))
    assert q.post_rows == after and mirrored.post_rows == _solid_rows(heights[::-1])
    assert q.components.well_score == mirrored.components.well_score == well_score


@needs_native
def test_first_hole_row_uses_max_height_only_among_its_hole_columns():
    # 第 3 行的洞在列 0 和 8，其列高分别为 8、9。列 3 高 10，但直到第 4 行才有洞。
    rows = [8, 264, 265, 8] + [257] * 6
    q = _candidate(_game(rows, "O"), (0, 5))
    assert q.y == 8
    assert q.components.holes == 8
    assert (q.components.x0_holes, q.components.x1_holes, q.components.x2_holes) == (1, 1, 0)
    assert q.components.hole_depth == 9


@needs_native
def test_adaptability_counts_overlapping_windows():
    # 前四列同高，T 仅匹配两个互相重叠的 (0, 0)。J/L/O 也各得 6 分。
    heights = [1, 1, 1, 1, 4, 1, 4, 1, 4, 0]
    q = _candidate(_game(_solid_rows([0] * 4 + heights[4:]), "I"), (0, 0))
    assert q.post_rows == _solid_rows(heights)
    assert q.components.shape_adaptability == 24


@needs_native
def test_negative_lh4_and_live_candidate_beats_higher_terminal_score():
    game = _game([1023 ^ (1 << 4)] + [0] * 9, "T")
    q = _candidate(game, (2, 3))
    assert (q.y, q.components.LH4, q.cleared, q.terminal) == (-1, -3, 1, False)
    assert q.post_rows == [56] + [0] * 9
    assert any(c.terminal and c.score > q.score for c in tetrai_candidates(game))
    assert POLICY.act(game) == (2, 3)
    result, trace = _native_from_game(game).advance(POLICY, 1, trace=True)
    assert trace == [[2, 3, 1]] and result.truncated


@needs_native
@pytest.mark.parametrize("name,rows,action,reward,max_reward", [
    ("O", [1022] + [0] * 9, (0, 4), 0, 0),
    ("I", [1022, 1] + [0] * 8, (1, 0), 1, 1),
    # 清一行会留下多口深井。全终局时完整评分选的是不消行的横 I。
    ("I", [1022] + [0b0101010101] * 9, (0, 3), 0, 1),
])
def test_all_terminal_uses_score_key_and_death_at_cap_keeps_last_reward(name, rows, action, reward, max_reward):
    game = _game(rows, name)
    candidates = tetrai_candidates(game)
    assert all(q.terminal for q in candidates)
    assert max(q.cleared for q in candidates) == max_reward
    assert POLICY.act(game) == action
    if name == "O":
        assert len({q.score for q in candidates}) == 1
    episode = _native_from_game(game)
    result, trace = episode.advance(POLICY, 1, trace=True)
    assert trace == [[*action, reward]]
    assert result.terminated and not result.truncated and (result.pieces, result.lines) == (1, reward)
    assert game.place(*action) == reward
    assert episode.rows.tolist() == game.rows and episode.overflow_rows == game.overflow_rows
    assert episode.end_reason == game.end_reason == "overflow"


def test_tiebreak_uses_signed_original_x_and_original_rotation_order():
    game = _game([0] * 10, "J")
    candidates = {q[:2]: q._replace(score=0) for q in placements_reference(game)}
    assert _selection_key(candidates[1, 0], game.piece) == (False, 0, 8, -1, 1)
    assert _selection_key(candidates[1, 4], game.piece) < _selection_key(candidates[3, 4], game.piece)
    assert _selection_key(candidates[0, 3], game.piece) < _selection_key(candidates[2, 3], game.piece)


@needs_native
@pytest.mark.parametrize("height,seed,cap,end_reason", [(10, 90002, 3000, "overflow"), (20, 90003, 113, None)])
def test_iid_trajectory_rng_chunking_and_restore(height, seed, cap, end_reason):
    game = Tetris(height, seed=seed, randomizer="iid", rules=PROJECT_RULES)
    stepped = NativeEpisode(seed, height, rules=PROJECT_RULES, track_peak=True)
    scalar_rng = np.random.default_rng(seed)
    expected_piece = int(scalar_rng.integers(7))
    trace = []
    while not game.game_over and game.pieces < cap:
        assert game.piece == stepped.current == expected_piece
        rot, x = POLICY.act(game)
        reward = game.place(rot, x)
        result, move = stepped.advance(POLICY, game.pieces, trace=True)
        assert move == [[rot, x, reward]]
        trace.extend(move)
        assert stepped.rows.tolist() == game.rows
        assert stepped.end_reason == game.end_reason and result.terminated == game.game_over
        assert stepped.last_placement == game.last_placement and stepped.overflow_rows == game.overflow_rows
        assert (result.lines, result.pieces) == (game.lines, game.pieces)
        # 引擎另缓存一块预览。标量 RNG 只推进已成为当前块的发块。
        if not game.game_over:
            expected_piece = int(scalar_rng.integers(7))
        assert stepped.current == expected_piece
        assert stepped.rng.bit_generator.state == scalar_rng.bit_generator.state
    assert stepped.end_reason == end_reason
    if end_reason:
        assert stepped.pieces < cap
    else:
        assert stepped.pieces == cap

    for chunk in (7, 127, 65536):
        episode = NativeEpisode(seed, height, rules=PROJECT_RULES, track_peak=True)
        assert episode.advance(POLICY, cap, chunk=chunk, trace=True) == (stepped.result(), trace)
        assert episode.document() == stepped.document()

    split = NativeEpisode(seed, height, rules=PROJECT_RULES, track_peak=True)
    _, prefix = split.advance(POLICY, 47, chunk=13, trace=True)
    restored = NativeEpisode.restore(json.loads(json.dumps(split.document())))
    result, suffix = restored.advance(POLICY, cap, chunk=31, trace=True)
    assert prefix + suffix == trace and result == stepped.result()
    assert restored.document() == stepped.document()
    assert NativeEpisode.restore(json.loads(json.dumps(restored.document()))).document() == stepped.document()


@needs_native
def test_information_boundary():
    game = _game([0] * 6 + [2, 259, 243, 1019], "Z")
    before = POLICY.act(game), tetrai_candidates(game)
    game.next_piece = object()
    game._bag = object()
    game.rng = object()
    assert (POLICY.act(game), tetrai_candidates(game)) == before


def test_rules_and_width_mismatch_are_rejected():
    with pytest.raises(ValueError, match=PROJECT_RULES):
        TetrAiPolicy(rules=LEGACY_RULES)
    with pytest.raises(ValueError, match=PROJECT_RULES):
        POLICY.act(Tetris(height=10, seed=90000))
    with pytest.raises(ValueError, match=PROJECT_RULES):
        tetrai_candidates(Tetris(height=10, seed=90000))
    with pytest.raises(ValueError, match="rules differ"):
        NativeEpisode(90000, 10).advance(POLICY, 1)
    with pytest.raises(ValueError, match="width 10"):
        NativeEpisode(90000, 10, 9, PROJECT_RULES).advance(POLICY, 1)
