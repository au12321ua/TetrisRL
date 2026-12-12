"""Random scalar checks for uncapped play, interruption and fixed-position continuations."""

from hashlib import sha256

import numpy as np
import pytest

from scripts.evaluate_complete import opening_digest, play, read_protocol
from scripts.verify_recovery import replay
from tetrisrl.experiments.lifetime_policy import Placements
from tetrisrl.experiments.lifetime_streams import PIECES, Streams
from tetrisrl.game.engine import Tetris, column_tops
from tetrisrl.game.rules import PROJECT_RULES


def move(game):
    options = game.legal_placements()
    action = options[(sum(game.rows) + game.piece) % len(options)]
    return action, game.place(*action)


def place(rows, pieces):
    moves = []
    for row, piece in zip(rows, pieces, strict=True):
        game = Tetris(10, 10, 0, "iid", PROJECT_RULES, rows=row)
        game.piece = int(piece)
        action, lines = move(game)
        moves.append((game.rows, game.game_over, action, lines))
    return Placements(*(np.array(v) for v in zip(*moves, strict=True)))


@pytest.mark.parametrize("block", [3, 17, 256])
def test_uncapped_play_and_resume_match_individual_games(tmp_path, block):
    seeds = (240000000 + np.random.default_rng(220369999).choice(10000, 24, replace=False)).tolist()
    trace = np.full((64, len(seeds)), 65535, dtype="<u2")
    expected = []
    for k, seed in enumerate(seeds):
        game = Tetris(10, 10, seed, "iid", PROJECT_RULES)
        while not game.game_over:
            piece, t = game.piece, game.pieces
            (rot, x), lines = move(game)
            if t < len(trace):
                trace[t, k] = rot * 10 + x + 40 * piece + 280 * lines + 1400 * game.game_over
        expected.append((seed, game.lines, game.pieces))
    assert opening_digest(place, seeds, 64) == sha256(trace.tobytes()).hexdigest()

    def interrupt(*_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        play(place, seeds, tmp_path, "test", block=block, on_block=interrupt)
    with pytest.raises(ValueError, match="another protocol"):
        play(place, seeds, tmp_path, "other", block=block)
    episodes = play(place, seeds, tmp_path, "test", block=block)
    assert all(e.terminated and not e.truncated for e in episodes)
    assert [(e.seed, e.lines, e.pieces) for e in episodes] == expected


def test_frozen_height10():
    protocol, _ = read_protocol()
    assert list(protocol["snapshots"]) == ["1200", "1300", "1400", "1500"]
    assert not protocol["game"]["max_pieces"]


def board(height):
    row = np.zeros(20, np.uint16)
    row[-height:] = 1023
    return row


@pytest.mark.parametrize("gate", [None, 14, 16])
def test_batched_continuations_match_persistent_scalar_switch(gate):
    # Synthetic transitions deliberately include drops below the handoff height and early deaths.
    initial = np.random.default_rng(231111110).integers(12, 14, 100)
    ids = np.arange(70, 70 + len(initial))
    streams = Streams(231111111, (1, 2, 3))

    def step(rows, pieces, direction=1):
        levels = np.count_nonzero(rows, axis=1) + (pieces - 3) * direction
        return np.stack([board(v) for v in levels]), (pieces == 6) & (levels >= 15)

    def reverse(rows, pieces):
        return step(rows, pieces, -1)

    actual = replay(np.stack([board(h) for h in initial]), ids, streams, step,
                    switch_at=gate, after=reverse if gate else None)
    for k, index in enumerate(ids):
        rng = streams.rng(PIECES, 0, int(index))
        position, count, highest, dead, h = -1, 0, 0, False, initial[k]
        while 8 <= h < 18 and not dead:
            if gate and position < 0 and h >= gate:
                position = count
            piece = int(rng.integers(7))
            h += piece - 3 if position < 0 else 3 - piece
            dead = piece == 6 and h >= 15
            total = sum(20 - x for x in column_tops(board(h).tolist(), 10))
            highest = max([highest] + [g for g in (14, 16, 18) if total >= g * 10 or dead])
            count += 1
        assert tuple(actual[key][k] for key in ("", "_pieces", "_died", "_switch")) == (
            highest, count, dead, position)
