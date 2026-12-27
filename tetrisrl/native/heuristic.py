"""tetr-ai 原生推理及可延长的 iid 对局。发块统一由 NumPy 完成。"""

from __future__ import annotations

import ctypes
import copy
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from tetrisrl.baselines.tetrai import Components, ORIGINAL_MIN_X, ScoredPlacement, TetrAiPolicy, top8_reference, validate_game
from tetrisrl.experiments.config import EpisodeResult, GameConfig
from tetrisrl.experiments.paths import OUT
from tetrisrl.game.engine import MASKS, TOPS, BOTTOMS, PIECE_NAMES, WIDTHS
from tetrisrl.game.rules import LEGACY_RULES, PROJECT_RULES, validate_rules

FLAGS = ("-O3", "-std=c++17", "-shared", "-fPIC", "-march=native", "-ffp-contract=off")
CPP = Path(__file__).parent / "cpp"
SOURCES = (CPP / "heuristic.cpp", CPP / "tetrai.cpp")
HEADERS = (CPP / "heuristic.hpp",)


@lru_cache(maxsize=1)
def load_native():
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("native heuristic policies require g++")
    version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    digest = hashlib.sha256(repr((FLAGS, version, os.uname().machine)).encode())
    for path in (*SOURCES, *HEADERS):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    target = OUT / "cache" / "native" / "heuristic" / digest.hexdigest() / "heuristic.so"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(f".tmp-{os.getpid()}.so")
        try:
            subprocess.run([compiler, *FLAGS, *map(str, SOURCES), "-o", str(temporary)], check=True,
                           capture_output=True, text=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(target))
    counts = np.array([len(r) for r in MASKS], dtype=np.int32)
    data = np.zeros((7, 4, 14), dtype=np.int32)
    for p, rots in enumerate(MASKS):
        for r, masks in enumerate(rots):
            data[p,r,:2] = len(masks), WIDTHS[p][r]
            data[p,r,2:2+len(masks)] = masks
            data[p,r,6:6+len(TOPS[p][r])] = TOPS[p][r]
            data[p,r,10:10+len(BOTTOMS[p][r])] = BOTTOMS[p][r]
    lib.initialize_heuristic_shapes.argtypes = [ctypes.c_void_p]*2
    lib.initialize_heuristic_shapes.restype = None
    lib.initialize_heuristic_shapes(counts.ctypes.data, data.ctypes.data)
    original_min_x = np.zeros((7, 4), dtype=np.int32)
    for p, name in enumerate(PIECE_NAMES):
        offsets = ORIGINAL_MIN_X[name]
        original_min_x[p, :len(offsets)] = offsets
    lib.initialize_tetrai.argtypes = [ctypes.c_void_p]
    lib.initialize_tetrai.restype = None
    lib.initialize_tetrai(original_min_x.ctypes.data)
    lib.tetrai_top8.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.tetrai_top8.restype = ctypes.c_int
    lib.tetrai_piece_order.argtypes = lib.tetrai_top8.argtypes
    lib.tetrai_piece_order.restype = ctypes.c_int
    lib.tetrai_candidates.argtypes = [ctypes.c_void_p, *([ctypes.c_int] * 3), *([ctypes.c_void_p] * 4)]
    lib.tetrai_candidates.restype = ctypes.c_int
    lib.tetrai_pattern_mask.argtypes = [ctypes.c_int] * 3
    lib.tetrai_pattern_mask.restype = ctypes.c_uint
    lib.tetrai_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                              ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
    lib.tetrai_run.restype = ctypes.c_int
    lib.tetrai_step_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_void_p]
    lib.tetrai_step_batch.restype = ctypes.c_int
    return lib


def _size(height, width):
    if type(height) is not int or type(width) is not int or not 1 <= height <= 32 or not 1 <= width <= 16:
        raise ValueError("native heuristic supports height 1..32, width 1..16")


def tetrai_piece_order(rows):
    """Rank current pieces by their best surviving tetr-ai scores. Break ties by piece ID."""
    rows = np.asarray(rows)
    if (rows.ndim != 2 or rows.dtype.kind not in "iu" or not 1 <= rows.shape[1] <= 32
            or np.any(rows < 0) or np.any(rows >= 1024)):
        raise ValueError("expected width-10 row masks")
    rows = np.ascontiguousarray(rows, dtype=np.uint16)
    order = np.empty((len(rows), 7), dtype=np.uint8)
    if load_native().tetrai_piece_order(rows.ctypes.data, len(rows), rows.shape[1], order.ctypes.data):
        raise RuntimeError("piece ranking failed")
    return order


def tetrai_top8(rows, backend="native"):
    """Return eight placement indices for each piece on each width-10 v2 board."""
    rows = np.ascontiguousarray(rows, dtype=np.uint16)
    if rows.ndim != 2 or not 1 <= rows.shape[1] <= 32 or np.any(rows >= 1024):
        raise ValueError("tetr-ai expects visible width-10 row masks")
    if backend == "python":
        return np.asarray(top8_reference(rows), dtype=np.uint8).reshape(len(rows), 7, 8)
    if backend != "native":
        raise ValueError("backend must be native or python")
    out = np.empty((len(rows), 7, 8), dtype=np.uint8)
    if load_native().tetrai_top8(rows.ctypes.data, len(rows), rows.shape[1], out.ctypes.data) != 0:
        raise RuntimeError("native tetr-ai ranking failed")
    return out


def tetrai_candidates(game):
    """导出原生落点、结算及整数评分，供参照和诊断逐项比较。"""
    validate_game(game.rules, game.width)
    _size(game.height, game.width)
    if game.game_over:
        return []
    rows = np.asarray(game.rows, dtype=np.uint16)
    capacity = 4 * game.width
    coordinates = np.empty((capacity, 3), dtype=np.int32)
    posts = np.empty((capacity, game.height), dtype=np.uint16)
    outcomes = np.empty((capacity, 2), dtype=np.int32)
    scores = np.empty((capacity, len(Components._fields) + 1), dtype=np.int64)
    n = load_native().tetrai_candidates(
        rows.ctypes.data, game.height, game.width, game.piece, coordinates.ctypes.data,
        posts.ctypes.data, outcomes.ctypes.data, scores.ctypes.data,
    )
    if n < 0:
        raise RuntimeError("native tetr-ai candidates failed")
    return [
        ScoredPlacement(*coords.tolist(), post.tolist(), int(outcome[0]), bool(outcome[1]),
                       Components(*values[:-1].tolist()), int(values[-1]))
        for coords, post, outcome, values in zip(coordinates[:n], posts[:n], outcomes[:n], scores[:n], strict=True)
    ]


def tetrai_step_batch(rows, pieces):
    """Settle one tetr-ai v2 move per visible width-10 board."""
    rows, pieces = np.asarray(rows), np.asarray(pieces)
    if (rows.ndim != 2 or not 1 <= rows.shape[1] <= 32 or pieces.shape != (len(rows),)
            or rows.dtype.kind not in "iu" or pieces.dtype.kind not in "iu"
            or np.any(rows < 0) or np.any(rows >= 1024)
            or np.any(pieces < 0) or np.any(pieces >= len(PIECE_NAMES))):
        raise ValueError("tetr-ai requires width-10 row masks and a current piece per board")
    after = np.array(rows, dtype=np.uint16, order="C", copy=True)
    pieces = np.ascontiguousarray(pieces, dtype=np.int32)
    terminal = np.empty(len(rows), dtype=np.uint8)
    if load_native().tetrai_step_batch(after.ctypes.data, pieces.ctypes.data, len(rows),
                                      rows.shape[1], terminal.ctypes.data):
        raise RuntimeError("native tetr-ai batch step failed")
    return after, terminal.astype(bool)


class NativeEpisode:
    """保存棋盘、当前块与 NumPy RNG，可精确延长同一局。只支持显式 iid。"""
    def __init__(self, seed, height, width=10, rules=LEGACY_RULES, *, track_peak=False):
        self.rules = validate_rules(rules)
        _size(height, width)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed, self.height, self.width = seed, height, width
        self.rows = np.zeros(height, dtype=np.uint16)
        self.rng = np.random.default_rng(seed)
        self.current = int(self.rng.integers(7))
        self.pieces = self.lines = 0
        self.terminated = False
        self.last_placement = None
        self.overflow_rows = ()
        self.end_reason = None
        self.track_peak = track_peak
        self.peak_height = None

    def advance(self, policy: TetrAiPolicy, max_pieces, *, chunk=65536, trace=False):
        if policy.rules != self.rules:
            raise ValueError("policy rules differ from episode rules")
        if type(max_pieces) is not int or max_pieces < self.pieces or type(chunk) is not int or chunk < 1:
            raise ValueError("cap must be an integer >= progress; chunk must be positive")
        if not isinstance(policy, TetrAiPolicy):
            raise TypeError("native episode requires TetrAiPolicy")
        validate_game(self.rules, self.width)
        actions = []
        if self.terminated or self.pieces == max_pieces:
            return (self.result(), actions) if trace else self.result()
        run = load_native().tetrai_run
        while not self.terminated and self.pieces < max_pieces:
            count = min(chunk, max_pieces - self.pieces)
            # int64 bounded generation matches repeated rng.integers(7) in the engine.
            stream = np.empty(count+1, dtype=np.int32)
            stream[0] = self.current
            previous_rng = copy.deepcopy(self.rng.bit_generator.state) if self.rules == PROJECT_RULES else None
            stream[1:] = self.rng.integers(7, size=count)
            stats = np.zeros(9, dtype=np.int64)
            moves = np.empty((count, 3), dtype=np.int32) if trace else None
            peak = ctypes.c_int64() if self.track_peak else None
            status = run(self.rows.ctypes.data, self.height, self.width, stream.ctypes.data,
                         count, stats.ctypes.data, moves.ctypes.data if trace else None,
                         ctypes.byref(peak) if peak is not None else None)
            if status != 0:
                raise RuntimeError(f"native heuristic rollout failed: {status}")
            if peak is not None and peak.value >= 0:
                self.peak_height = max(self.peak_height or 0, peak.value)
            steps, lines, terminated = map(int, stats[:3])
            self.pieces += steps; self.lines += lines
            self.terminated = bool(terminated)
            self.current = int(stream[steps])
            if steps:
                rot, x, y, piece, reward = (int(stats[i]) for i in (3, 4, 5, 6, 8))
                self.last_placement = {"piece": piece, "rot": rot, "x": x, "y": y}
                self.overflow_rows = tuple((y+i+reward, mask << x) for i, mask in enumerate(MASKS[piece][rot])
                                           if y+i < 0 and y+i+reward < 0)
            self.end_reason = {0: None, 1: "spawn_failure", 2: "overflow"}[int(stats[7])]
            if self.rules == PROJECT_RULES and (steps < count or stats[7] == 2):
                # 未执行的来块不消耗 RNG；越界终局也不再启用下一块。
                used = max(0, steps - int(stats[7] == 2))
                self.rng.bit_generator.state = previous_rng
                self.rng.integers(7, size=used)
                if stats[7] == 2:
                    self.current = int(stream[steps - 1])
            if trace:
                actions.extend(moves[:steps].tolist())
            if not steps and not self.terminated:
                raise RuntimeError("native rollout made no progress")
        return (self.result(), actions) if trace else self.result()

    def result(self):
        return EpisodeResult(self.seed, self.lines, self.pieces, self.terminated, not self.terminated)

    def document(self):
        document = {"seed": self.seed, "height": self.height, "width": self.width, "rules": self.rules,
                "rows": self.rows.tolist(), "current": self.current, "lines": self.lines,
                "pieces": self.pieces, "terminated": self.terminated, "rng": self.rng.bit_generator.state,
                "last_placement": self.last_placement, "overflow_rows": self.overflow_rows,
                "end_reason": self.end_reason}
        if self.track_peak:
            document["peak_height"] = self.peak_height
        return document

    @classmethod
    def restore(cls, document):
        obj = cls(document["seed"], document["height"], document["width"],
                  document.get("rules", LEGACY_RULES), track_peak="peak_height" in document)
        if (len(document["rows"]) != obj.height or any(type(r) is not int or not 0 <= r < 1 << obj.width
                for r in document["rows"]) or type(document["current"]) is not int or
                not 0 <= document["current"] < 7 or type(document["terminated"]) is not bool or
                any(type(document[k]) is not int or document[k]<0 for k in ("pieces","lines"))):
            raise ValueError("invalid episode state")
        obj.rows = np.array(document["rows"], dtype=np.uint16)
        for key in ("current", "lines", "pieces", "terminated"):
            setattr(obj, key, document[key])
        obj.rng.bit_generator.state = document["rng"]
        obj.last_placement = document.get("last_placement")
        obj.overflow_rows = tuple(tuple(row) for row in document.get("overflow_rows", ()))
        obj.end_reason = document.get("end_reason")
        obj.peak_height = document.get("peak_height")
        if obj.track_peak and ((obj.peak_height is None) != (obj.pieces == 0) or
                obj.peak_height is not None and (type(obj.peak_height) is not int or
                                                not 0 <= obj.peak_height <= obj.height)):
            raise ValueError("invalid episode peak")
        if obj.rules == PROJECT_RULES and obj.overflow_rows and not obj.terminated:
            raise ValueError("live project-rule states cannot contain hidden locked cells")
        return obj


def play_episode_native(policy, seed, config: GameConfig):
    if config.randomizer != "iid" or config.max_pieces is None:
        raise ValueError("native heuristic rollout requires iid and a finite cap")
    return NativeEpisode(seed, config.height, config.width, config.rules).advance(policy, config.max_pieces)
