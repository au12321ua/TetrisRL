"""批量生成原始棋盘候选：多个局面一次调用，返回扁平数组。

backend="native" 用 cpp/candidates.cpp，首次使用时编译到 out/cache/native/candidates/；
backend="python" 逐局调用 learning.fvi.candidates.board_candidates，保留逐项相同的参考实现。
只读取棋盘和当前块，不读取下一块、袋子或 RNG。
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from tetrisrl.learning.fvi.candidates import board_candidates
from tetrisrl.game.engine import MASKS, PIECE_NAMES, Tetris, WIDTHS
from tetrisrl.experiments.paths import OUT
from tetrisrl.game.rules import PROJECT_RULES

FLAGS = ("-O3", "-std=c++17", "-shared", "-fPIC", "-march=native")
MAX_HEIGHT, MAX_WIDTH = 32, 16
MAX_PER_BOARD = 4 * MAX_WIDTH


@lru_cache(maxsize=1)
def load_native():
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("native candidates require g++; use backend='python' otherwise")
    source = Path(__file__).parent / "cpp" / "candidates.cpp"
    version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    digest = hashlib.sha256(source.read_bytes() + repr((FLAGS, version, os.uname().machine)).encode()).hexdigest()
    directory = OUT / "cache" / "native" / "candidates" / digest
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "candidates.so"
    if not target.exists():
        temporary = target.with_suffix(f".tmp-{os.getpid()}.so")
        try:
            subprocess.run([compiler, *FLAGS, str(source), "-o", str(temporary)], check=True,
                           capture_output=True, text=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    library = ctypes.CDLL(str(target))
    counts = np.asarray([len(rotations) for rotations in MASKS], dtype=np.int32)
    data = np.zeros((7, 4, 6), dtype=np.int32)
    for piece, rotations in enumerate(MASKS):
        for rot, masks in enumerate(rotations):
            data[piece, rot, :2] = len(masks), WIDTHS[piece][rot]
            data[piece, rot, 2:2 + len(masks)] = masks
    library.initialize_candidate_shapes.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.initialize_candidate_shapes.restype = None
    library.initialize_candidate_shapes(counts.ctypes.data, data.ctypes.data)
    library.board_candidates_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *([ctypes.c_int] * 5),
                                               *([ctypes.c_void_p] * 5)]
    library.board_candidates_batch.restype = ctypes.c_int
    return library


def native_available():
    try:
        load_native()
        return True
    except (RuntimeError, subprocess.CalledProcessError, OSError):
        return False


def generate_candidates(games, backend="native", *, with_terminal=False):
    """games 为同尺寸的 Tetris 列表。返回 (planes (N,3,H) uint16, actions (N,2) int32, lines (N,) int32,
    counts (len(games),) int64)；第 g 局的候选是第 sum(counts[:g]) 起的 counts[g] 个。已结束的局没有候选。"""
    if not games:
        raise ValueError("at least one game is required")
    height, width = games[0].height, games[0].width
    if any(g.height != height or g.width != width for g in games):
        raise ValueError("games must share the board size")
    if len({g.rules for g in games}) != 1:
        raise ValueError("games must share the rules")
    if any(len(g.rows) != height or any(r < 0 or r >= 1 << width for r in g.rows) for g in games):
        raise ValueError("board must contain only visible rows within width")
    if backend == "python":
        result = _generate_python(games, height)
    elif backend == "native":
        rows = np.array([g.rows for g in games], dtype=np.uint16)
        pieces = np.array([-1 if g.game_over else g.piece for g in games], dtype=np.int32)
        result = _generate_native(rows, pieces, width, games[0].rules, len(games) * MAX_PER_BOARD)
    else:
        raise ValueError("backend must be native or python")
    if not with_terminal and result[-1].any():
        raise ValueError("terminal candidates require with_terminal=True")
    return result if with_terminal else result[:-1]


def _generate_python(games, height):
    groups = [board_candidates(g) for g in games]
    flat = [c for group in groups for c in group]
    planes = np.array([(c[2], c[3], c[4]) for c in flat], dtype=np.uint16).reshape(-1, 3, height)
    actions = np.array([c[:2] for c in flat], dtype=np.int32).reshape(-1, 2)
    lines = np.array([c[5] for c in flat], dtype=np.int32)
    counts = np.array([len(g) for g in groups], dtype=np.int64)
    terminal = np.array([c.terminal for c in flat], dtype=bool)
    return planes, actions, lines, counts, terminal


def _generate_native(rows, pieces, width, rules, capacity):
    count, height = rows.shape
    if not 1 <= height <= MAX_HEIGHT or not 1 <= width <= MAX_WIDTH:
        raise ValueError("native candidates support height 1..32 and width 1..16")
    library = load_native()
    planes = np.empty((capacity, 3, height), dtype=np.uint16)
    actions = np.empty((capacity, 2), dtype=np.int32)
    lines = np.empty(capacity, dtype=np.int32)
    counts = np.empty(count, dtype=np.int32)
    terminal = np.empty(capacity, dtype=np.int32)
    total = library.board_candidates_batch(rows.ctypes.data, pieces.ctypes.data, count, height, width,
                                           capacity, int(rules == PROJECT_RULES), planes.ctypes.data,
                                           actions.ctypes.data, lines.ctypes.data, counts.ctypes.data,
                                           terminal.ctypes.data)
    if total < 0:
        raise RuntimeError(f"native candidate generation failed: {total}")
    return planes[:total], actions[:total], lines[:total], counts.astype(np.int64), terminal[:total].astype(bool)


def generate_iid_candidates(rows, width, backend="native"):
    """v2 的七块候选，按方块、棋盘、动作排列。每块每盘的动作数只由宽度决定。"""
    if rows.ndim != 2 or not 1 <= rows.shape[1] <= MAX_HEIGHT or not 4 <= width <= MAX_WIDTH:
        raise ValueError("iid candidate generation requires height 1..32 and width 4..16")
    if rows.dtype != np.uint16 or (rows.size and rows.max() >= 1 << width):
        raise ValueError("iid candidate rows must be uint16 bitmasks within width")
    boards, height = rows.shape
    per_piece = tuple(sum(width - rotation_width + 1 for rotation_width in widths) for widths in WIDTHS)
    if backend == "native":
        expanded = np.tile(rows, (len(PIECE_NAMES), 1))
        pieces = np.repeat(np.arange(len(PIECE_NAMES), dtype=np.int32), boards)
        planes, _, lines, _, terminal = _generate_native(expanded, pieces, width, PROJECT_RULES,
                                                         boards * sum(per_piece))
    elif backend == "python":
        def games():
            game = Tetris(height, width, seed=0, randomizer="iid", rules=PROJECT_RULES)
            board_rows = rows.tolist()
            for piece in range(len(PIECE_NAMES)):
                game.piece = piece
                for board in board_rows:
                    game.rows = board
                    yield game

        planes, _, lines, _, terminal = _generate_python(games(), height)
    else:
        raise ValueError("backend must be native or python")
    return planes, lines, terminal, per_piece
