"""Independent, cell-by-cell check of the three Appendix D scoring conventions."""

import random

import numpy as np
import pytest

from reference_engine import ROTATIONS, Tetris
from scripts import check_tetris_math as math
from tetrisrl.game.engine import PIECE_NAMES, Tetris as BitTetris, rows_to_array
from tetrisrl.game.rules import PROJECT_RULES


def settle_cells(grid, piece, rot, col, rule):
    grid.piece = piece
    y = grid.drop_row(rot, col)
    cells = {(int(i), int(j)) for i, j in np.argwhere(grid.board)}
    cells.update((int(i + y), int(j + col)) for i, j in ROTATIONS[piece][rot])
    if rule == "pre0" and any(i < 0 for i, _ in cells):
        return None, 0
    full = {i for i, _ in cells if all((i, j) in cells for j in range(grid.width))}
    left = [(i + sum(r > i for r in full), j) for i, j in cells if i not in full]
    if any(i < 0 for i, _ in left):
        return None, len(full) if rule == "post" else 0
    rows = [0] * grid.height
    for i, j in left:
        rows[i] |= 1 << j
    return tuple(rows), len(full)


@pytest.mark.parametrize("rule", ["pre0", "post0", "post"])
def test_settlement_edges(rule):
    rng = random.Random(31007211)
    for w, h in [(5, 1), (5, 2), (5, 3), (6, 2)]:
        graph = math.enumerate_graph(w, h, settlement=rule)
        grid = Tetris(h, w, math.SEED, "iid", PROJECT_RULES)
        for i in rng.sample(range(graph.n), min(graph.n, 90)):
            grid.board = np.array([[(r >> j) & 1 for j in range(w)] for r in graph.boards[i]], np.int8)
            for piece, moves in enumerate(graph.actions):
                for k, (rot, col) in enumerate(moves, start=graph.starts[piece]):
                    dst = graph.end[i, k]
                    actual = (None if dst == graph.n else graph.boards[dst], graph.lines[i, k])
                    assert actual == settle_cells(grid, piece, rot, col, rule)


@pytest.mark.parametrize("height,rule,lines,time", [
    (2, "pre0", 0.394805, 2.899118),
    (2, "post0", 1.197475, 3.832722),
    (2, "post", 1.449757, 3.832722),
    (3, "pre0", 2.097800, 5.812770),
    (3, "post0", 3.899429, 7.985162),
    (3, "post", 4.078171, 7.985162),
])
def test_benchmark_rounding(height, rule, lines, time):
    cert = math.certify(math.enumerate_graph(5, height, settlement=rule), "full")
    for key, expected in [("lines", lines), ("duration", time)]:
        assert abs(cert[key] - expected) + cert["error_bound"] < 0.5e-6


def test_alternating_skews_repeat_on_8x4():
    """Section A.4. After the first SZSZ, each further SZSZ restores the board."""
    game = BitTetris(4, 8, math.SEED, "iid", PROJECT_RULES)
    grid = Tetris(4, 8, math.SEED, "iid", PROJECT_RULES)
    for last_clear in (1, 2):
        for col, name in zip((0, 2, 4, 6), "SZSZ"):
            game.piece = PIECE_NAMES.index(name)
            grid.board = rows_to_array(game.rows, game.width)
            expected = settle_cells(grid, game.piece, 1, col, "post")
            result = game.preview_place(1, col)
            assert not result.terminal
            game.rows, lines = result
            assert (tuple(game.rows), lines) == expected
            assert lines == (last_clear if col == 6 else 0)
        # Top row first, after moves four and eight.
        assert game.rows == [0, 0, 0b10011001, 0b01100110]


def test_table_2_archive():
    import json
    from pathlib import Path

    archive = Path(__file__).resolve().parents[1] / "papers/occupancy-measures/benchmarks.json"
    assert math.paper_benchmarks() == json.loads(archive.read_bytes())
