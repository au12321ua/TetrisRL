import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from tetrisrl.experiments.lifetime_streams import PIECES, SELECT, Streams, configuration_key
from tetrisrl.baselines.tetrai import TetrAiPolicy
from tetrisrl.experiments.lifetime_branches import _Pool, _run_stage, run_excursions
from tetrisrl.experiments.lifetime_library import EntryLibrary, height_sums
from tetrisrl.experiments.lifetime_policy import _first_maxima
from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.native.heuristic import tetrai_step_batch


def _height(rows):
    return sum(next((20 - i for i, row in enumerate(rows) if int(row) & (1 << x)), 0)
               for x in range(10))


def _board(score):
    rows = np.zeros(20, dtype=np.uint16)
    for x in range(10):
        height = min(score, 20)
        if height:
            rows[-height] |= 1 << x
        score -= height
    return rows


def _toy_step(rows, pieces):
    after = []
    dead = []
    for row, piece in zip(rows, pieces, strict=True):
        terminal = int(piece) == 1
        score = min(200, max(0, _height(row) + (-13, -10, 0, 1, 2, 17, 34)[piece]))
        after.append(_board(score))
        dead.append(terminal)
    return np.array(after), np.array(dead)


def _scalar_stage(step, pool, streams, level, count, cap, boundary, target):
    selection = streams.rng(SELECT, level)
    passed = []
    draws = [0] * len(pool.rows)
    hits = [0] * len(pool.rows)
    pieces = 0
    for attempt in range(cap):
        parent = int(selection.integers(len(pool.rows)))
        draws[parent] += 1
        rows = pool.rows[parent].copy()
        dead = pool.dead[parent]
        rng = streams.rng(PIECES, level, attempt)
        while not dead and (target is None or _height(rows) < 10 * target):
            values, flags = step(rows[None], np.array([rng.integers(7)], dtype=np.int32))
            rows, dead = values[0], flags[0]
            pieces += 1
            if _height(rows) < 10 * boundary:
                break
        if dead or (target is not None and _height(rows) >= 10 * target):
            passed.append((rows, pool.roots[parent], dead))
            hits[parent] += 1
            if len(passed) == count:
                break
    return passed, draws, hits, attempt + 1, pieces


@pytest.mark.parametrize("batch_size", [1, 4, 32])
def test_batched_excursions_match_scalar_reference(batch_size):
    state_rng = np.random.default_rng(219001930)
    for group in range(8):
        rows = np.array([_board(x) for x in state_rng.integers(80, 135, size=16)])
        dead = state_rng.random(len(rows)) < .15
        roots = np.repeat(np.arange(8), 2)
        pool = _Pool(rows, roots, dead)
        streams = Streams(219001931, configuration_key({"test": "excursions"}), replicate=2, batch=group)
        for level, gate in enumerate([10, 12, 14, 16, 18, None]):
            passed, draws, hits, attempts, pieces = _scalar_stage(
                _toy_step, pool, streams, level, 12, 75, 8, gate)
            pool, stage = _run_stage(_toy_step, pool, streams, level, 12, 75, batch_size, 8, gate)
            assert stage["successes"] == len(passed)
            assert stage["draws_by_entry"] == draws
            assert stage["successes_by_entry"] == hits
            assert stage["cost"]["attempts"] == attempts
            assert stage["cost"]["accepted_pieces"] == pieces
            assert stage["cost"]["pieces"] >= pieces
            assert stage["cost"]["started_attempts"] >= attempts
            assert stage["p"] == ((12 - 1) / (attempts - 1) if len(passed) == 12 else None)
            assert sum(stage["events"].values()) == attempts
            assert stage["output_roots"] == len({r for _, r, _ in passed})
            for a, b, c, (board, root, terminal) in zip(pool.rows, pool.roots, pool.dead, passed, strict=True):
                np.testing.assert_array_equal(a, board)
                assert b == root and c == terminal
            if stage["p"] is None:
                break


def test_slow_earlier_success_is_kept_and_speculation_is_counted():
    class ScriptedStreams(Streams):
        def rng(self, purpose, level, index=0):
            if purpose == PIECES:
                return SimpleNamespace(integers=lambda high: index % 7)
            return super().rng(purpose, level, index)

    def delayed_step(rows, pieces):
        after = []
        for row, piece in zip(rows, pieces, strict=True):
            score = _height(row)
            if score == 80 and piece:
                score = 100
            elif score == 90:
                score = 105
            else:
                score += 1
            after.append(_board(score))
        return np.array(after), np.zeros(len(after), dtype=bool)

    starts = _Pool(np.array([_board(80)]), np.array([8]), np.array([False]))
    passed, stage = _run_stage(delayed_step, starts, ScriptedStreams(0, ()), 0, 2, 15, 4, 8, 10)
    assert [_height(board) for board in passed.rows] == [105, 100]
    assert stage["p"] == 1.
    assert stage["draws_by_entry"] == [2]
    assert stage["cost"]["attempts"] == 2
    assert stage["cost"]["started_attempts"] == 4
    assert stage["cost"]["accepted_pieces"] == 12
    assert stage["cost"]["pieces"] == 14


def test_persisted_entries_cross_multiple_gates_and_terminal_entry_passes_without_moves():
    def dead_in_one(rows, pieces):
        assert np.all(rows == _board(180))
        rows[:] = 0
        return rows, np.ones(len(pieces), dtype=bool)

    rows = np.array([_board(180), _board(0)])
    rows.flags.writeable = False
    result = run_excursions(
        dead_in_one, 7, rows, np.array([1, 2]), np.array([False, True]),
        streams=Streams(219001932, (), batch=7), successes=(8,) * 6, caps=(16,) * 6, batch_size=5)
    assert result["status"] == "complete"
    assert result["p"] == 1.
    assert result["cumulative"] == [1.] * 6
    assert [s["events"]["carried"] for s in result["stages"][:-1]] == [8] * 5
    assert result["stages"][-1]["events"]["death"] > 0
    np.testing.assert_array_equal(rows, [_board(180), _board(0)])


def test_attempt_cap_and_empty_library():
    def immediate_return(rows, pieces):
        return np.zeros_like(rows), np.zeros(len(pieces), dtype=bool)

    common = {"streams": Streams(219001933, ()), "successes": (2, 2),
              "caps": (5, 5), "batch_size": 3, "gates": (10,)}
    rows = np.array([_board(80)])
    roots, dead = np.array([0]), np.array([False])
    result = run_excursions(immediate_return, 0, rows, roots, dead, **common)
    assert result["status"] == "insufficient"
    assert result["failed_level"] == 0
    assert result["p"] is None
    assert result["stages"][0]["cost"]["attempts"] == 5
    assert result["stages"][0]["cost"]["pieces"] == 5
    assert len(result["stages"]) == 1
    result = run_excursions(immediate_return, 0, rows[:0], roots[:0], dead[:0], **common)
    assert result["status"] == "no_entries"
    assert not result["stages"]
    assert result["cost"]["pieces"] == 0


def test_vectorized_heights_and_greedy_ties_match_scalar_references():
    rng = np.random.default_rng(219190031)
    rows = np.zeros((32, 20), dtype=np.uint16)
    for board, top in zip(rows, rng.integers(21, size=len(rows)), strict=True):
        board[top:] = rng.integers(1023, size=20 - top)
    np.testing.assert_array_equal(height_sums(rows), [_height(board) for board in rows])

    counts = rng.integers(1, 35, size=64)
    scores = rng.integers(-3, 12, size=counts.sum()).astype(np.float32)
    ends = counts.cumsum()
    starts = ends - counts
    expected = [start + scores[start:end].argmax() for start, end in zip(starts, ends, strict=True)]
    np.testing.assert_array_equal(_first_maxima(scores, counts), expected)


def test_collection_resumes_from_last_commit_with_rng_and_terminal_entries(tmp_path):
    def walk(rows, pieces):
        heights = height_sums(rows)
        # Retrace after an upcrossing, use seeded pieces for the next entry,
        # and eventually finish either normally or directly from below the threshold.
        scores = np.select(
            [heights == 0, heights == 90, heights == 50, heights >= 80],
            [90, 50, 80 + pieces, 10], default=0,
        )
        dead = (heights == 10) & (pieces == 0)
        return np.stack([_board(score) for score in scores]), dead

    options = {"group": 0, "roots": 12, "streams": Streams(219199299, ()),
               "policy": {"name": "test"}, "batch_size": 5, "checkpoint_steps": 2}
    with EntryLibrary(tmp_path / "continuous.sqlite") as lib:
        whole = lib.collect_group(walk, **options)
        version = lib.snapshot([0])
        expected_entries = lib.read_entries(version, 0)
        expected_roots = lib.read_roots(version, 0)

    assert whole.complete and whole.entries > whole.roots and whole.deaths > 0
    path = tmp_path / "interrupted.sqlite"
    calls = 0

    def interrupted(rows, pieces):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("interrupted inference")
        return walk(rows, pieces)

    with EntryLibrary(path) as lib:
        with pytest.raises(RuntimeError, match="interrupted inference"):
            lib.collect_group(interrupted, **options)
        assert lib.group_summary(0).pieces == 10
        with pytest.raises(ValueError, match="incomplete"):
            lib.snapshot([0])

    with EntryLibrary(path) as lib:
        assert lib.collect_group(walk, **options) == whole
        assert lib.snapshot([0]) == version
        for actual, expected in zip(lib.read_roots(version, 0), expected_roots, strict=True):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(lib.read_entries(version, 0), expected_entries, strict=True):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_native_tetrai_batch_step_matches_python_for_live_and_terminal_boards():
    rng = np.random.default_rng(219190032)
    rows = np.zeros((48, 20), dtype=np.uint16)
    for board, top in zip(rows, np.tile([0, 2, 8, 14], 12), strict=True):
        board[top:] = rng.integers(1, 1023, size=20 - top)
    pieces = rng.integers(7, size=len(rows))
    expected_boards, expected_terminal = [], []
    policy = TetrAiPolicy()
    for board, piece in zip(rows, pieces, strict=True):
        game = Tetris(20, rows=board.tolist(), seed=0, rules=PROJECT_RULES, randomizer="iid")
        game.piece = int(piece)
        game.place(*policy.act(game))
        expected_boards.append(game.rows)
        expected_terminal.append(game.game_over)

    assert 0 < sum(expected_terminal) < len(rows)
    after, terminal = tetrai_step_batch(rows, pieces)
    np.testing.assert_array_equal(after, expected_boards)
    np.testing.assert_array_equal(terminal, expected_terminal)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_frozen_p013_cuda_graph_matches_reference_greedy_scores():
    import torch
    from tetrisrl.experiments.lifetime_policy import P013Stepper
    from tetrisrl.learning.fvi.rollout import candidate_values
    from tetrisrl.learning.fvi.candidates import board_candidates
    from tetrisrl.release import MODEL_DIR

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(219190033)
    rows = np.zeros((24, 20), dtype=np.uint16)
    for board, top in zip(rows, np.tile([0, 1, 4, 14], 6), strict=True):
        board[top:] = rng.integers(1, 1023, size=20 - top)
    pieces = rng.integers(7, size=len(rows), dtype=np.int32)
    step = P013Stepper(MODEL_DIR / "p013-s101-r1200-avg.pt")
    placements = step.place(rows, pieces)
    boards, cleared, flags, actions = [], [], [], []
    for row, piece in zip(rows, pieces, strict=True):
        game = Tetris(20, rows=row.tolist(), seed=0, rules=PROJECT_RULES, randomizer="iid")
        game.piece = int(piece)
        candidates = board_candidates(game)
        planes = np.array([(c[2], c[3], c[4]) for c in candidates], dtype=np.uint16)
        terminal = np.array([c.terminal for c in candidates])
        lines = np.array([c[5] for c in candidates], dtype=np.float32)
        values = candidate_values(step.predictor.reference, planes, terminal)
        choice = int((lines + 0.99 * values).argmax())
        boards.append(planes[choice, 0])
        cleared.append(lines[choice])
        flags.append(terminal[choice])
        actions.append(candidates[choice][:2])

    np.testing.assert_array_equal(placements.rows, boards)
    np.testing.assert_array_equal(placements.lines, cleared)
    np.testing.assert_array_equal(placements.terminal, flags)
    np.testing.assert_array_equal(placements.actions, actions)
