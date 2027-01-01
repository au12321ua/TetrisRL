"""Independent check of the one-row tail law in Appendix C. No sampled games."""

import math
import random
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import check_tetris_math as theory
from reference_engine import ROTATIONS


def gap_positions(width, start, stop, size):
    """Old cells are [start, stop), or [0, 0) on an empty board."""
    for x in range(width - size + 1):
        if x + size <= start:
            runs = (x, start - x - size, width - stop)
        elif x >= stop:
            runs = (start, x - stop, width - x - size)
        else:
            continue
        if all(length % 4 == 0 for length in runs):
            yield x


def naive_gaps(width, start, stop, size):
    """Actually place all possible horizontal I's, in any order."""
    @cache
    def visit(free):
        if len(free) == size:
            return {min(free)} if max(free) - min(free) + 1 == size else set()
        result = set()
        for col in range(width - 3):
            tile = set(range(col, col + 4))
            if tile <= free:
                result.update(visit(free - tile))
        return result

    return visit(frozenset(range(width)).difference(range(start, stop)))


def prefix_counts(width, independent):
    """Optimize each tail separately or take the best attainable lexicographic vector."""
    def choose(vectors):
        if independent:
            return tuple(map(max, zip(*vectors, strict=True)))
        return max(vectors)

    # Use the reference engine's cells, independently of the appendix's offset table.
    pieces = []
    for rotations in ROTATIONS:
        shapes = []
        for cells in rotations:
            bottom = int(cells[:, 0].max())
            left = min(x for r, x in cells.tolist() if r == bottom)
            shapes.append([(x - left, bottom - r) for r, x in cells.tolist()])
        pieces.append(shapes)

    @cache
    def solve(start, stop, goals):
        size = (width - (stop - start) - 1) % 4 + 1
        zero = (0,) * goals
        plans = [zero]
        # Horizontal I's must leave the gap BEFORE the scoring piece is known.
        for x in gap_positions(width, start, stop, size):
            by_piece = []
            for shapes in pieces:
                options = [zero]
                for shape in shapes:
                    if sum(y == 0 for _, y in shape) != size:
                        continue
                    if any(not 0 <= x + dx < width for dx, _ in shape):
                        continue
                    # Every fit scores once, even if it loses immediately.
                    later = zero[1:]
                    if goals > 1 and max(y for _, y in shape) == 1:
                        top = [x + dx for dx, y in shape if y == 1]
                        assert max(top) - min(top) + 1 == len(top) == 4 - size
                        later = solve(min(top), max(top) + 1, goals - 1)
                    options.append((1,) + later)
                by_piece.append(choose(options))
            plans.append(tuple(map(sum, zip(*by_piece, strict=True))))
        return choose(plans)

    return solve(0, 0, 4 // math.gcd(width, 4))


def test_gaps_match_explicit_tilings():
    rng = random.Random(31007203)
    for _ in range(500):
        width = rng.randrange(5, 21)
        length = rng.randrange(4)
        start = rng.randrange(width - length + 1) if length else 0
        stop = start + length
        size = (width - length - 1) % 4 + 1
        assert set(gap_positions(width, start, stop, size)) == naive_gaps(width, start, stop, size)


def test_tail_maxima_attainable_together():
    for width in range(5, 65):
        upper = prefix_counts(width, independent=True)
        joint = prefix_counts(width, independent=False)
        assert joint == upper == theory.one_row_counts(width), width


def test_gap_counts_match_uncompressed_graph():
    rng = random.Random(31007204)
    for width in rng.sample(range(5, 14), 5):
        graph = theory.enumerate_graph(width, 1)
        full = theory.one_row_tail_check(graph)
        assert prefix_counts(width, independent=False) == tuple(full["counts"])
