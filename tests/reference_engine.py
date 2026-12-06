# 旧的 numpy 实现，仅作为测试里的对照（参考实现），不要在主代码中使用。
"""纯 numpy 的俄罗斯方块引擎，不依赖任何渲染。

坐标约定：board[row, col]，row 0 在最上面。0 表示空格，1..7 表示方块种类（方便上色）。

提供两套接口：
- 落点级（给 AI 用）：legal_placements() 列出当前方块所有 (旋转, 列) 落点，place(rot, x) 直接放下。
- 按键级（给人玩）：move / rotate / soft_drop / hard_drop。
"""

from __future__ import annotations

import numpy as np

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


ROTATIONS = _build_rotations()  # ROTATIONS[piece_id][rot] -> (4, 2) 数组

# 每个朝向每一列最低格子的行号，用于直接算落点：BOTTOMS[piece][rot] = (b0, b1, ...)
BOTTOMS = [
    [tuple(int(s[s[:, 1] == c, 0].max()) for c in range(s[:, 1].max() + 1)) for s in rots]
    for rots in ROTATIONS
]
# 每个朝向每一列最高格子的行号
TOPS = [
    [tuple(int(s[s[:, 1] == c, 0].min()) for c in range(s[:, 1].max() + 1)) for s in rots]
    for rots in ROTATIONS
]


def column_tops(board: np.ndarray) -> list[int]:
    """每列最上面那个已占格子的行号；空列为 height。"""
    filled = board != 0
    return np.where(filled.any(axis=0), filled.argmax(axis=0), board.shape[0]).tolist()


class Tetris:
    def __init__(self, height: int = 20, width: int = 10, seed: int | None = None,
                 randomizer: str = "7bag", rules="legacy_visible_spawn_v1"):
        self.height = height
        self.width = width
        self.randomizer = randomizer
        self.rules = rules
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ 基础
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = np.zeros((self.height, self.width), dtype=np.int8)
        self._bag: list[int] = []
        self.next_piece = self._draw()
        self.lines = 0
        self.pieces = 0
        self.score = 0
        self.game_over = False
        self._spawn()

    def _draw(self) -> int:
        """7-bag 随机器：每 7 块里每种恰好出现一次（现代俄罗斯方块的标准做法）。"""
        if self.randomizer == "iid":
            return int(self.rng.integers(7))
        if not self._bag:
            self._bag = list(self.rng.permutation(7))
        return int(self._bag.pop())

    def _spawn(self):
        self.piece = self.next_piece
        self.next_piece = self._draw()
        self.rot = 0
        shape = ROTATIONS[self.piece][0]
        self.x = (self.width - (shape[:, 1].max() + 1)) // 2
        self.y = -int(shape[:, 0].max()) - 1 if self.rules == "project_rules_v2" else 0
        if not self.fits(self.piece, 0, self.y, self.x):
            self.game_over = True
        elif self.rules == "project_rules_v2" and self.fits(self.piece, 0, self.y + 1, self.x):
            self.y += 1

    def fits(self, piece: int, rot: int, y: int, x: int, board=None) -> bool:
        board = self.board if board is None else board
        cells = ROTATIONS[piece][rot]
        rows = cells[:, 0] + y
        cols = cells[:, 1] + x
        top = -4 if self.rules == "project_rules_v2" else 0
        if rows.min() < top or rows.max() >= self.height or cols.min() < 0 or cols.max() >= self.width:
            return False
        visible = rows >= 0
        return not board[rows[visible], cols[visible]].any()

    def num_rotations(self, piece: int | None = None) -> int:
        return len(ROTATIONS[self.piece if piece is None else piece])

    # ------------------------------------------------------------- 落点级接口
    def drop_row(self, rot: int, x: int, board=None, tops=None) -> int | None:
        """当前方块以 rot 朝向从第 x 列顶部直落，返回落定的行；放不进去返回 None。

        不逐格下落：方块的第 c 列最低格在 bottom[c] 行，它最多下降到该列列顶的上一格，
        所以落定行 = min_c(tops[x+c] - bottom[c] - 1)。结果 < 0 说明顶部已经放不下。
        这个公式假设方块出生位置之上没有格子；快堆满时（某列列顶在方块该列最高格之上）
        方块可能是"从格子下面出生"的，此时退回逐格下落。
        """
        if not 0 <= rot < self.num_rotations():
            return None
        bottom = BOTTOMS[self.piece][rot]
        if x < 0 or x + len(bottom) > self.width:
            return None
        board = self.board if board is None else board
        if self.rules == "project_rules_v2":
            y = -4
            if not self.fits(self.piece, rot, y, x, board):
                return None
            while self.fits(self.piece, rot, y + 1, x, board):
                y += 1
            return y
        if tops is None:
            tops = column_tops(board)
        ptop = TOPS[self.piece][rot]
        if all(tops[x + c] > t for c, t in enumerate(ptop)):
            y = min(tops[x + c] - b for c, b in enumerate(bottom)) - 1
            return y if y >= 0 else None
        if not self.fits(self.piece, rot, 0, x, board):  # 罕见情况：逐格下落
            return None
        y = 0
        while self.fits(self.piece, rot, y + 1, x, board):
            y += 1
        return y

    def legal_placements(self) -> list[tuple[int, int]]:
        """当前方块所有合法的 (rot, x)。只考虑从顶部直落，不考虑横移塞缝（AI 文献的常见简化）。"""
        if self.game_over:
            return []
        tops = column_tops(self.board)
        out = []
        for rot, bottom in enumerate(BOTTOMS[self.piece]):
            for x in range(self.width - len(bottom) + 1):
                if self.drop_row(rot, x, tops=tops) is not None:
                    out.append((rot, x))
        return out

    def preview_place(self, rot: int, x: int):
        """不修改游戏状态，返回放下后的 (新棋盘, 消行数)。启发式和价值网络都要用它。"""
        y = self.drop_row(rot, x)
        if y is None:
            raise ValueError(f"illegal placement rot={rot} x={x}")
        if self.rules == "project_rules_v2":
            board, n, _ = self._settle(rot, x, y)
            return board, n
        board = self.board.copy()
        cells = ROTATIONS[self.piece][rot]
        board[cells[:, 0] + y, cells[:, 1] + x] = self.piece + 1
        return _clear_lines(board)

    def place(self, rot: int, x: int) -> int:
        """放下当前方块，返回本次消行数。"""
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
        while self.fits(self.piece, self.rot, self.y + 1, self.x):
            self.y += 1
        return self._lock()

    def ghost_row(self) -> int:
        y = self.y
        while self.fits(self.piece, self.rot, y + 1, self.x):
            y += 1
        return y

    # ------------------------------------------------------------------ 内部
    def _lock(self) -> int:
        if self.rules == "project_rules_v2":
            self.board, n, terminal = self._settle(self.rot, self.x, self.y)
            self.lines += n
            self.pieces += 1
            self.score += (0, 100, 300, 500, 800)[n]
            if terminal:
                self.game_over = True
            else:
                self._spawn()
            return n
        cells = ROTATIONS[self.piece][self.rot]
        self.board[cells[:, 0] + self.y, cells[:, 1] + self.x] = self.piece + 1
        self.board, n = _clear_lines(self.board)
        self.lines += n
        self.pieces += 1
        self.score += (0, 100, 300, 500, 800)[n]
        self._spawn()
        return n

    def _settle(self, rot, x, y):
        """独立逐格参考：保存所有坐标，删可见满行，再逐格计算下移。"""
        cells = {(r, c): int(self.board[r, c]) for r in range(self.height)
                 for c in range(self.width) if self.board[r, c]}
        for r, c in ROTATIONS[self.piece][rot]:
            cells[int(r + y), int(c + x)] = self.piece + 1
        cleared = [r for r in range(self.height) if all((r, c) in cells for c in range(self.width))]
        result = np.zeros_like(self.board)
        terminal = False
        for (r, c), color in cells.items():
            if r in cleared:
                continue
            dest = r + sum(line > r for line in cleared)
            if dest < 0:
                terminal = True
            else:
                result[dest, c] = color
        return result, len(cleared), terminal


def _clear_lines(board: np.ndarray):
    full = board.all(axis=1)
    n = int(full.sum())
    if n:
        kept = board[~full]
        board = np.vstack([np.zeros((n, board.shape[1]), dtype=board.dtype), kept])
    return board, n
