"""在线生成和复用危险起点。起点只携带可见棋盘。"""

from collections import deque
from copy import deepcopy

import numpy as np

from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import PROJECT_RULES


START_SOURCES = ("empty", "random", "perturbed", "rewind", "replay")
PREFIX_STEPS = 64
REWIND_STEPS = (1, 16, 32, 64)


class DangerStarts:
    def __init__(self, config, policy_seed, settings, state=None):
        if config.rules != PROJECT_RULES or config.randomizer != "iid":
            raise ValueError("danger starts require project_rules_v2 and iid pieces")
        self.config, self.settings = config, settings
        self.capacity = settings.danger_start_capacity
        self.headroom = settings.danger_headroom
        self.rng = np.random.default_rng(np.random.SeedSequence(
            [policy_seed, config.height, config.width], spawn_key=(4,)))
        self.boards = {}  # 保留插入顺序，用于轮换复测
        self.pending = deque(maxlen=self.capacity)
        self.starts = dict.fromkeys(START_SOURCES, 0)
        self.used_boards = set()
        self.rounds = self.prefix_steps = self.probes = self.probe_steps = self.replacements = 0
        self.last_probe = None
        if state is not None:
            self.boards.update((tuple(rows), source) for rows, source in state["boards"])
            self.pending.extend(tuple(rows) for rows in state["pending"])
            self.rng.bit_generator.state = deepcopy(state["rng"])
            self.starts.update(state["starts"])
            self.used_boards.update(tuple(rows) for rows in state.get("used_boards", ()))
            self.rounds = state["rounds"]
            self.prefix_steps = state["prefix_steps"]
            self.probes = state["probes"]
            self.probe_steps = state["probe_steps"]
            self.replacements = state["replacements"]
            self.last_probe = deepcopy(state["last_probe"])

    @property
    def available(self):
        return bool(self.boards)

    def state_dict(self):
        return {"boards": list(self.boards.items()), "pending": list(self.pending),
                "rng": deepcopy(self.rng.bit_generator.state), "starts": self.starts.copy(),
                "used_boards": sorted(self.used_boards),
                "rounds": self.rounds, "prefix_steps": self.prefix_steps, "probes": self.probes,
                "probe_steps": self.probe_steps, "replacements": self.replacements,
                "last_probe": deepcopy(self.last_probe)}

    def add(self, source, rows):
        if not any(rows[:self.headroom + 1]):
            return False
        board = tuple(rows)
        if board in self.boards or board in self.pending:
            return False
        if len(self.boards) < self.capacity:
            self.boards[board] = source
        elif source == "rewind":
            self.pending.append(board)
        else:
            return False
        return True

    def rewind(self, history):
        for steps in REWIND_STEPS:
            if len(history) >= steps:
                self.add("rewind", history[-steps])

    def _generate(self, source, rows=None):
        # 与续玩用的整数 seed 分属不同的 SeedSequence 子流。
        seed = np.random.SeedSequence(int(self.rng.integers(1 << 63)), spawn_key=(5,))
        game = Tetris(self.config.height, self.config.width, seed, "iid", self.config.rules, rows=rows)
        for _ in range(PREFIX_STEPS):
            actions = game.legal_placements()
            game.place(*actions[int(self.rng.integers(len(actions)))])
            self.prefix_steps += 1
            if game.game_over or self.add(source, game.rows):
                break

    def replenish(self, ordinary_boards):
        """初始化时尝试填满，后续只补空位。满池后由真实失败局提供候补。"""
        pairs = self.capacity if self.rounds == 0 and ordinary_boards else 1
        self.rounds += 1
        for _ in range(pairs):
            if len(self.boards) >= self.capacity:
                break
            # 有普通棋盘时交替使用两种生成方式，再用真实自玩更新。
            if ordinary_boards and len(self.boards) < self.capacity:
                board = ordinary_boards[int(self.rng.integers(len(ordinary_boards)))]
                self._generate("perturbed", board)
            if len(self.boards) < self.capacity:
                self._generate("random")

    def probe_board(self):
        if self.pending and self.rounds % self.settings.danger_probe_every == 0:
            return next(iter(self.boards))
        return None

    def record_probe(self, board, episodes):
        if len(episodes) != self.settings.danger_probe_trials or len({e.seed for e in episodes}) != len(episodes):
            raise ValueError("each danger probe requires a complete batch from one snapshot")
        # 同一快照在所有复测种子上活到上限，才有资格让位。普通续玩结果不进入此判据。
        mastered = all(e.truncated and e.pieces == self.settings.danger_probe_pieces for e in episodes)
        source = self.boards.pop(board)
        self.probes += 1
        self.probe_steps += sum(e.pieces for e in episodes)
        replaced = bool(mastered and self.pending)
        if replaced:
            self.boards[self.pending.popleft()] = "rewind"
            self.replacements += 1
        else:
            self.boards[board] = source
        self.last_probe = {"source": source, "trials": len(episodes), "terminated": sum(e.terminated for e in episodes),
                           "steps": self.settings.danger_probe_pieces, "replaced": replaced}

    def draw(self):
        if not self.boards:
            self.starts["empty"] += 1
            return "empty", None
        board = tuple(self.boards)[int(self.rng.integers(len(self.boards)))]
        source = self.boards[board]
        self.starts[source] += 1
        self.used_boards.add(board)
        return source, board

    def metrics(self):
        counts = dict.fromkeys(START_SOURCES[1:], 0)
        for source in self.boards.values():
            counts[source] += 1
        return {"pool_sizes": counts, "capacity": self.capacity, "pending": len(self.pending),
                "starts": self.starts.copy(), "unique_starts": len(self.used_boards),
                "prefix_steps": self.prefix_steps, "probes": self.probes,
                "probe_steps": self.probe_steps, "replacements": self.replacements,
                "last_probe": deepcopy(self.last_probe)}
