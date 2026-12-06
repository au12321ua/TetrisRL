"""俄罗斯方块引擎（位运算版），不依赖任何渲染。

棋盘表示
--------
- rows: 长度为 height 的 Python int 列表，row 0 在最上面；第 c 列被占用 <=> rows[r] 的第 c 位为 1。
  碰撞检测 = 按位与，消行 = 过滤掉等于 FULL 的行。全是整数运算，没有 numpy 调用开销。
- colors: (height, width) 的 int8 数组，0 为空、1..7 为方块种类，只给渲染用，只在真正落子时更新。

提供两套接口：
- 落点级（给 AI 用）：legal_placements() / place(rot, x) / preview_place(rot, x)。
- 按键级（给人玩）：move / rotate / soft_drop / hard_drop。
"""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

from tetrisrl.game.rules import Candidate, HIDDEN_ROWS, LEGACY_RULES, PROJECT_RULES, validate_rules

PIECE_NAMES = "IOTSZJL"

# 每种方块在 4x4 网格里的初始形状（row, col）
_BASE_SHAPES = {
    "I": [(1, 0), (1, 1), (1, 2), (1, 3)],
    "O": [(0, 1), (0, 2), (1, 1), (1, 2)],
    "T": [(0, 1), (1, 0), (1, 1), (1, 2)],
    "S": [(0, 1), (0, 2), (1, 0), (1, 1)],
    "Z": [(0, 0), (0, 1), (1, 1), (1, 2)],
    "J": [(0, 0), (1, 0), (1, 1), (1, 2)],
    "L": [(0, 2), (1, 0), (1, 1), (1, 2)],
}


def _normalize(cells):
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return tuple(sorted((r - r0, c - c0) for r, c in cells))


def _build_rotations():
    """对每种方块顺时针旋转 4 次，去重后得到不同的朝向（O 1 个，I/S/Z 2 个，其余 4 个）。"""
    rotations = []
    for name in PIECE_NAMES:
        cells = _BASE_SHAPES[name]
        seen = []
        for _ in range(4):
            norm = _normalize(cells)
            if norm not in seen:
                seen.append(norm)
            cells = [(c, -r) for r, c in cells]  # 顺时针旋转 90°
        rotations.append([np.array(s, dtype=np.int64) for s in seen])
    return rotations


ROTATIONS = _build_rotations()  # ROTATIONS[piece][rot] -> (4, 2) 的 (row, col) 数组，渲染用


def _col_extent(shape, fn):
    return tuple(int(fn(shape[shape[:, 1] == c, 0])) for c in range(shape[:, 1].max() + 1))


# 下面这些表都按 [piece][rot] 索引，预先算好，运行时只查表
MASKS = [[tuple(sum(1 << int(c) for r2, c in s if r2 == r) for r in range(s[:, 0].max() + 1)) for s in rots]
         for rots in ROTATIONS]  # 每一行的位掩码（x=0 时）
WIDTHS = [[int(s[:, 1].max()) + 1 for s in rots] for rots in ROTATIONS]
BOTTOMS = [[_col_extent(s, np.max) for s in rots] for rots in ROTATIONS]  # 每列最低格的行号
TOPS = [[_col_extent(s, np.min) for s in rots] for rots in ROTATIONS]  # 每列最高格的行号
DROP_PROFILES = [[tuple((c, top, bottom) for c, (top, bottom) in enumerate(zip(tops, bottoms)))
                  for tops, bottoms in zip(piece_tops, piece_bottoms)]
                 for piece_tops, piece_bottoms in zip(TOPS, BOTTOMS)]
CELL_COORDS = [[tuple((int(r), int(c)) for r, c in shape) for shape in rots] for rots in ROTATIONS]


def column_tops(rows: list[int], width: int) -> list[int]:
    """每列最上面那个已占格子的行号；空列为 height。"""
    height = len(rows)
    tops = [height] * width
    seen = 0
    full = (1 << width) - 1
    for r, row in enumerate(rows):
        new = row & ~seen
        if new:
            seen |= new
            while new:
                low = new & -new  # 取最低位的 1
                tops[low.bit_length() - 1] = r
                new ^= low
            if seen == full:
                break
    return tops


def rows_to_array(rows: list[int], width: int) -> np.ndarray:
    """位行 -> (height, width) 的 0/1 数组。"""
    arr = np.array(rows, dtype=np.int64)[:, None] >> np.arange(width)
    return (arr & 1).astype(np.int8)


def clear_lines(rows: list[int], width: int) -> tuple[list[int], int]:
    full = (1 << width) - 1
    if full not in rows:
        return rows.copy(), 0
    kept = [r for r in rows if r != full]
    n = len(rows) - len(kept)
    return ([0] * n + kept if n else kept), n


@dataclass
class LockResult:
    rows: list[int]
    pre: list[int]
    placed: list[int]
    cleared: tuple[int, ...]
    overflow: tuple[tuple[int, int], ...]

    @property
    def terminal(self):
        return bool(self.overflow)


def lock_rows(rows, width, masks, x, y):
    """完整结算一块；隐藏格先随消行下移，再判越界。参考见 reference_engine。"""
    height = len(rows)
    pre, placed, hidden = list(rows), [0] * height, {}
    for i, mask in enumerate(masks):
        r, bits = y + i, mask << x
        if r < 0:
            hidden[r] = bits
        else:
            pre[r] |= bits
            placed[r] |= bits
    full = (1 << width) - 1
    cleared = tuple(r for r, bits in enumerate(pre) if bits == full)
    post = [0] * len(cleared) + [bits for bits in pre if bits != full]
    overflow = []
    for r, bits in hidden.items():
        dest = r + len(cleared)
        if dest < 0:
            overflow.append((dest, bits))
        else:
            post[dest] |= bits
    return LockResult(post, pre, placed, cleared, tuple(overflow))


class Tetris:
    def __init__(self, height: int = 20, width: int = 10,
                 seed: int | np.random.SeedSequence | None = None,
                 randomizer: str = "7bag", rules: str = LEGACY_RULES, *,
                 rows: Sequence[int] | None = None):
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        if randomizer not in ("iid", "7bag"):
            raise ValueError("randomizer must be 'iid' or '7bag'")
        self.height = height
        self.width = width
        self.randomizer = randomizer
        self.rules = validate_rules(rules)
        self.full_row = (1 << width) - 1
        self.rng = np.random.default_rng(seed)
        if rows is None:
            self.reset()
        else:
            self.reset(rows=rows)

    # ------------------------------------------------------------------ 基础
    def reset(self, seed: int | None = None, *, rows: Sequence[int] | None = None):
        """用空盘或已结算的可见棋盘开新局，再按新局的发块流出生。"""
        if rows is not None:
            rows = [index(row) for row in rows]
            if len(rows) != self.height or any(not 0 <= row < self.full_row for row in rows):
                raise ValueError("starting rows must be a visible board without full rows")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.rows = [0] * self.height if rows is None else rows
        self.colors = (np.zeros((self.height, self.width), dtype=np.int8) if rows is None
                       else rows_to_array(rows, self.width))
        self._bag: list[int] = []
        self.next_piece = self._draw()
        self.lines = 0
        self.pieces = 0
        self.score = 0
        self.game_over = False
        self.end_reason = None
        self.last_placement = None
        self.overflow_rows = ()
        self._spawn()

    @property
    def board(self) -> np.ndarray:
        """(height, width) 数组，0 为空、1..7 为方块种类。修改棋盘请用 set_board()。"""
        return self.colors

    def set_board(self, board: np.ndarray):
        """用数组设置棋盘（测试/调试用）。非 0 即占用。"""
        if np.shape(board) != (self.height, self.width):
            raise ValueError("board must contain exactly the visible H rows")
        self.colors = np.asarray(board, dtype=np.int8).copy()
        self.rows = [int(sum(1 << int(c) for c in np.flatnonzero(row))) for row in self.colors]

    def _draw(self) -> int:
        """iid 为独立均匀抽样；7bag 为每袋七种各一块。预取下一块不改变序列。"""
        if self.randomizer == "iid":
            return int(self.rng.integers(7))
        if not self._bag:
            self._bag = list(self.rng.permutation(7))
        return int(self._bag.pop())

    def _spawn(self):
        self.piece = self.next_piece
        self.next_piece = self._draw()
        self.rot = 0
        self.x = (self.width - WIDTHS[self.piece][0]) // 2
        self.y = 0
        if self.rules == PROJECT_RULES:
            self.y = -len(MASKS[self.piece][0])
        if not self.fits(self.piece, 0, self.y, self.x):
            self.game_over = True
            self.end_reason = "spawn_failure"
        elif self.rules == PROJECT_RULES and self.fits(self.piece, 0, self.y + 1, self.x):
            self.y += 1

    def fits(self, piece: int, rot: int, y: int, x: int, rows=None) -> bool:
        rows = self.rows if rows is None else rows
        masks = MASKS[piece][rot]
        top = -HIDDEN_ROWS if self.rules == PROJECT_RULES else 0
        if x < 0 or x + WIDTHS[piece][rot] > self.width or y < top or y + len(masks) > self.height:
            return False
        for i, m in enumerate(masks):
            if y + i >= 0 and rows[y + i] & (m << x):
                return False
        return True

    def num_rotations(self, piece: int | None = None) -> int:
        return len(ROTATIONS[self.piece if piece is None else piece])

    # ------------------------------------------------------------- 落点级接口
    def drop_row(self, rot: int, x: int, rows=None, tops=None) -> int | None:
        """当前方块以 rot 朝向从第 x 列顶部直落，返回落定的行；放不进去返回 None。

        不逐格下落：方块第 c 列最低格在 bottom[c] 行，它最多下降到该列列顶的上一格，
        所以落定行 = min_c(tops[x+c] - bottom[c] - 1)。结果 < 0 说明顶部已经放不下。
        这个公式假设方块出生位置之上没有格子；快堆满时（某列列顶在方块该列最高格之上）
        方块可能是"从格子下面出生"的，此时退回逐格下落。
        """
        p = self.piece
        if not 0 <= rot < len(MASKS[p]) or x < 0 or x + WIDTHS[p][rot] > self.width:
            return None
        rows = self.rows if rows is None else rows
        if tops is None:
            tops = column_tops(rows, self.width)
        if self.rules == PROJECT_RULES:
            return min(tops[x + c] - b - 1 for c, _, b in DROP_PROFILES[p][rot])
        # 一次扫描同时检查出生边界和求最小落差，避免每个候选创建两个生成器。
        y = len(rows)
        for c, t, b in DROP_PROFILES[p][rot]:
            top = tops[x + c]
            if top <= t:
                break
            candidate = top - b - 1
            if candidate < y:
                y = candidate
        else:
            return y if y >= 0 else None
        if not self.fits(p, rot, 0, x, rows):  # 罕见情况：逐格下落
            return None
        y = 0
        while self.fits(p, rot, y + 1, x, rows):
            y += 1
        return y

    def legal_placements(self) -> list[tuple[int, int]]:
        """当前方块所有合法的 (rot, x)。只考虑从顶部直落，不考虑横移塞缝（AI 文献的常见简化）。"""
        if self.game_over:
            return []
        tops = column_tops(self.rows, self.width)
        out = []
        for rot in range(len(MASKS[self.piece])):
            for x in range(self.width - WIDTHS[self.piece][rot] + 1):
                if self.drop_row(rot, x, tops=tops) is not None:
                    out.append((rot, x))
        return out

    def preview_place(self, rot: int, x: int, tops=None) -> tuple[list[int], int]:
        """不修改游戏状态，返回放下后的 (位行列表, 消行数)。启发式和价值网络都要用它。
        需要数组时用 rows_to_array() 转换。"""
        if self.game_over:
            raise RuntimeError("game is over; call reset() before placing a piece")
        y = self.drop_row(rot, x, tops=tops)
        if y is None:
            raise ValueError(f"illegal placement rot={rot} x={x}")
        result = lock_rows(self.rows, self.width, MASKS[self.piece][rot], x, y)
        return Candidate((result.rows, len(result.cleared)), result.terminal)

    def afterstates(self) -> list[tuple[int, int, list[int], int]]:
        """一次性枚举所有合法落点及放下后的结果：[(rot, x, 位行列表, 消行数), ...]。
        等价于对 legal_placements() 逐个调用 preview_place()，但列顶只算一次、落点只算一次。"""
        if self.game_over:
            return []
        p, width, base = self.piece, self.width, self.rows
        tops = column_tops(base, width)
        out = []
        for rot, masks in enumerate(MASKS[p]):
            for x in range(width - WIDTHS[p][rot] + 1):
                y = self.drop_row(rot, x, tops=tops)
                if y is None:
                    continue
                result = lock_rows(base, width, masks, x, y)
                out.append(Candidate((rot, x, result.rows, len(result.cleared)), result.terminal))
        return out

    def place(self, rot: int, x: int) -> int:
        """放下当前方块，返回本次消行数。"""
        if self.game_over:
            raise RuntimeError("game is over; call reset() before placing a piece")
        y = self.drop_row(rot, x)
        if y is None:
            raise ValueError(f"illegal placement rot={rot} x={x}")
        self.rot, self.x, self.y = rot, x, y
        return self._lock()

    # ------------------------------------------------------------- 按键级接口
    def move(self, dx: int) -> bool:
        if not self.game_over and self.fits(self.piece, self.rot, self.y, self.x + dx):
            self.x += dx
            return True
        return False

    def rotate(self, d: int = 1) -> bool:
        if self.game_over:
            return False
        new_rot = (self.rot + d) % self.num_rotations()
        for kick in (0, -1, 1, -2, 2):  # 简单的左右踢墙，不是完整 SRS
            if self.fits(self.piece, new_rot, self.y, self.x + kick):
                self.rot, self.x = new_rot, self.x + kick
                return True
        return False

    def soft_drop(self) -> int | None:
        """下移一格；落到底则锁定并返回消行数，否则返回 None。"""
        if self.game_over:
            return None
        if self.fits(self.piece, self.rot, self.y + 1, self.x):
            self.y += 1
            return None
        return self._lock()

    def hard_drop(self) -> int:
        if self.game_over:
            raise RuntimeError("game is over; call reset() before dropping a piece")
        self.y = self.ghost_row()
        return self._lock()

    def ghost_row(self) -> int:
        y = self.y
        while self.fits(self.piece, self.rot, y + 1, self.x):
            y += 1
        return y

    # ------------------------------------------------------------------ 内部
    def _lock(self) -> int:
        p, rot, x, y = self.piece, self.rot, self.x, self.y
        result = lock_rows(self.rows, self.width, MASKS[p][rot], x, y)
        n = len(result.cleared)
        self.last_placement = {"piece": p, "rot": rot, "x": x, "y": y}
        if y >= 0:
            for r, c in CELL_COORDS[p][rot]:
                self.colors[r + y, c + x] = p + 1
            if n:
                keep = np.ones(self.height, dtype=bool)
                keep[list(result.cleared)] = False
                self.colors = np.vstack([np.zeros((n, self.width), np.int8), self.colors[keep]])
        else:
            colors = np.vstack([np.zeros((HIDDEN_ROWS, self.width), np.int8), self.colors])
            for r, c in CELL_COORDS[p][rot]:
                colors[r + y + HIDDEN_ROWS, c + x] = p + 1
            keep = np.ones(self.height + HIDDEN_ROWS, dtype=bool)
            keep[[r + HIDDEN_ROWS for r in result.cleared]] = False
            colors = np.vstack([np.zeros((n, self.width), np.int8), colors[keep]])
            self.colors = colors[HIDDEN_ROWS:]
        self.rows = result.rows
        self.overflow_rows = result.overflow
        self.lines += n
        self.pieces += 1
        self.score += (0, 100, 300, 500, 800)[n]
        if result.terminal:
            self.game_over = True
            self.end_reason = "overflow"
        else:
            self._spawn()
        return n
