"""tetr-ai V2.0 当前块评分的逐格参照，使用本项目 v2 规则。

来源 https://github.com/misakamm/tetr-ai/tree/b336d5dc36f957d0e20613bcc286cd8efc21f906
MIT License
Copyright (c) 2026 御坂美琴
完整许可文本见 tetrisrl/native/cpp/tetrai.cpp。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from tetrisrl.game.engine import BOTTOMS, CELL_COORDS, MASKS, PIECE_NAMES, WIDTHS, Tetris, column_tops, lock_rows
from tetrisrl.game.rules import PROJECT_RULES

BUILTIN = "builtin:tetr-ai-v2"
WIDTH = 10
UPSTREAM = "https://github.com/misakamm/tetr-ai"
UPSTREAM_COMMIT = "b336d5dc36f957d0e20613bcc286cd8efc21f906"
# 按字母对应上游的 IJLOSTZ 与本项目的 IOTSZJL。表内为原 4×4 方框的最左占用列。
ORIGINAL_MIN_X = {
    "I": (0, 2), "J": (0, 1, 0, 0), "L": (0, 1, 0, 0), "O": (0,),
    "S": (0, 1), "T": (0, 1, 0, 0), "Z": (0, 1),
}


class Components(NamedTuple):
    LH4: int
    rows_cleared: int
    row_transitions: int
    col_transitions: int
    holes: int
    x0_holes: int
    x1_holes: int
    x2_holes: int
    hole_depth: int
    well_score: int
    shape_adaptability: int


WEIGHTS = (15 * 67, 60 * 86, -60 * 100, -60 * 95, -60 * 401, -90 * 88,
           -60 * 88, -60 * 88, -60 * 75, -6, 10 * 117)


class ScoredPlacement(NamedTuple):
    rot: int
    x: int
    y: int
    post_rows: list[int]
    cleared: int
    terminal: bool
    components: Components
    score: int


def _patterns(bottoms):
    patterns = set()
    for bottom in bottoms:
        if len(bottom) >= 2:
            diff = tuple(b - a for a, b in zip(bottom, bottom[1:]))
            patterns.update((diff, tuple(-d for d in diff)))
    return frozenset(patterns)


PATTERNS = {name: _patterns(bottoms) for name, bottoms in zip(PIECE_NAMES, BOTTOMS, strict=True)
            if name != "I"}


def shape_adaptability_reference(heights):
    diffs = [b - a for a, b in zip(heights, heights[1:])]
    total = 0
    for patterns in PATTERNS.values():
        matches = 0
        for start in range(len(diffs)):
            for pattern in patterns:
                if tuple(diffs[start:start + len(pattern)]) == pattern:
                    matches += 1
        total += (0, 4, 6)[min(matches, 2)]
    return total


def components_reference(rows, lh4, cleared):
    """逐格统计结算后可见棋盘的分量，另带锁定时行号和本步消行数。"""
    height = len(rows)
    cells = [[bool(row & (1 << c)) for c in range(WIDTH)] for row in rows]
    row_transitions = col_transitions = 0
    for row in cells:
        previous = True
        for occupied in [*row, True]:
            row_transitions += previous != occupied
            previous = occupied

    heights = [0] * WIDTH
    holes_by_edge_distance = [0] * (WIDTH // 2)
    first_hole_row = height
    hole_depth = 0
    for c in range(WIDTH):
        previous = False
        for r in range(height):
            occupied = cells[r][c]
            col_transitions += previous != occupied
            previous = occupied
            if occupied and heights[c] == 0:
                heights[c] = height - r
            if not occupied and heights[c]:
                holes_by_edge_distance[min(c, WIDTH - 1 - c)] += 1
                if r < first_hole_row:
                    first_hole_row = r
                    hole_depth = heights[c]
                elif r == first_hole_row:
                    hole_depth = max(hole_depth, heights[c])
        col_transitions += not previous  # 底部视为实心

    well_scores = []
    for c, center in enumerate(heights):
        left = heights[c - 1] if c else height
        right = heights[c + 1] if c + 1 < WIDTH else height
        depth = min(left, right) - center
        if depth <= 2:
            well_scores.append((0, 352, 1760)[max(0, depth)])
        else:
            distance = min(c, WIDTH - 1 - c, 3)
            deep = (5330, 4890, 4890, 4010)[distance]
            well_scores.append(990 + (depth - 2) * deep)

    return Components(lh4, cleared, row_transitions, col_transitions, sum(holes_by_edge_distance),
                      *holes_by_edge_distance[:3], hole_depth, 2 * sum(well_scores) - max(well_scores),
                      shape_adaptability_reference(heights))


def score(components):
    return sum(value * weight for value, weight in zip(components, WEIGHTS, strict=True))


def validate_game(rules, width):
    if rules != PROJECT_RULES:
        raise ValueError(f"tetr-ai requires {PROJECT_RULES}")
    if width != WIDTH:
        raise ValueError(f"tetr-ai requires width {WIDTH}")


def placements_reference(game):
    """复用引擎落点与锁定结算，逐格评分并保留每个候选的原始分量。"""
    validate_game(game.rules, game.width)
    if game.game_over:
        return []
    piece = game.piece
    tops = column_tops(game.rows, game.width)
    candidates = []
    for rot, masks in enumerate(MASKS[piece]):
        for x in range(game.width - WIDTHS[piece][rot] + 1):
            y = game.drop_row(rot, x, tops=tops)
            locked = lock_rows(game.rows, game.width, masks, x, y)
            cleared = len(locked.cleared)
            lh4 = sum(y + r for r, _ in CELL_COORDS[piece][rot])
            components = components_reference(locked.rows, lh4, cleared)
            candidates.append(ScoredPlacement(rot, x, y, locked.rows, cleared, locked.terminal,
                                              components, score(components)))
    return candidates


def _selection_key(candidate, piece):
    rot, left = candidate.rot, candidate.x
    center_bias = abs(2 * left + WIDTHS[piece][rot] - WIDTH)
    original_x = left - ORIGINAL_MIN_X[PIECE_NAMES[piece]][rot]
    return candidate.terminal, -candidate.score, center_bias, original_x, rot


def top8_reference(boards):
    """Rank the engine's rotation/column placements for each possible next piece."""
    ranks = []
    for rows in boards:
        game = Tetris(len(rows), WIDTH, seed=0, rows=rows.tolist(), randomizer="iid", rules=PROJECT_RULES)
        per_piece = []
        for piece in range(len(PIECE_NAMES)):
            game.piece = piece
            options = placements_reference(game)
            order = sorted(range(len(options)), key=lambda index: _selection_key(options[index], piece))
            per_piece.append(order[:8])
        ranks.append(per_piece)
    return ranks


@dataclass(frozen=True)
class TetrAiPolicy:
    rules: str = PROJECT_RULES

    def __post_init__(self):
        validate_game(self.rules, WIDTH)

    def act(self, game):
        candidates = placements_reference(game)
        if not candidates:
            raise RuntimeError("no legal placements; reset before choosing an action")
        best = min(candidates, key=lambda candidate: _selection_key(candidate, game.piece))
        return best.rot, best.x

    def document(self):
        return {
            "format": "tetr-ai-v2", "version": 1, "upstream_version": "V2.0",
            "upstream_repo": UPSTREAM, "upstream_commit": UPSTREAM_COMMIT,
            "rules": self.rules, "width": WIDTH, "information": "current_piece_only",
            "score_reduction": "int64", "weights": dict(zip(Components._fields, WEIGHTS, strict=True)),
            "all_terminal": "same_score_and_tiebreak_as_live_candidates",
        }
