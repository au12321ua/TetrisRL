"""三平面候选的朴素 Python 实现；与原生后端逐项对照。"""

from __future__ import annotations

from tetrisrl.game.engine import MASKS, WIDTHS, lock_rows, column_tops
from tetrisrl.game.rules import Candidate


def board_candidates(game):
    """按 engine.afterstates 的顺序列出 (rot, x, post_rows, pre_rows, piece_rows, lines)。"""
    if game.game_over:
        return []
    piece, width, height, base = game.piece, game.width, game.height, game.rows
    tops = column_tops(base, width)
    out = []
    for rot, masks in enumerate(MASKS[piece]):
        for x in range(width - WIDTHS[piece][rot] + 1):
            y = game.drop_row(rot, x, tops=tops)
            if y is None:
                continue
            result = lock_rows(base, width, masks, x, y)
            out.append(Candidate((rot, x, result.rows, result.pre, result.placed, len(result.cleared)),
                                 result.terminal))
    return out
