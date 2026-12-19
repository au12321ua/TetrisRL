"""P-020 高 20 专项自玩入口与独立发块种子。"""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from tetrisrl.game.engine import column_tops
from tetrisrl.game.rules import PROJECT_RULES


GATE_LEVELS = (12, 14, 16)
GATE_PURPOSE = "p020-training-v1"
GATE_COLLECTION_SEED = 220300000
GATE_BRANCH_SEED = 220300001
GATE_DRAW_SEED = 220300002
GATE_GAME_SEEDS = range(221000000, 222000000)


def gate_end_reason(game, cap):
    if game.game_over:
        return "terminated"
    if sum(column_tops(game.rows, game.width)) > game.width * (game.height - 8):
        return "recovered"
    if game.pieces >= cap:
        return "capped"
    return None


class GateStarts:
    def __init__(self, config, path, slots, cap, state=None):
        if (config.width, config.height, config.randomizer, config.rules) != (10, 20, "iid", PROJECT_RULES):
            raise ValueError("gate starts require 10x20, iid and project_rules_v2")
        if type(cap) is not int or cap < 1:
            raise ValueError("gate cap must be a positive integer")
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("gate starts path must be absolute")
        contents = path.read_bytes()
        self.sha256 = sha256(contents).hexdigest()
        self.slots, self.cap = slots, cap
        if state is not None and (state["sha256"], state["slots"], state["cap"]) != (self.sha256, slots, cap):
            raise ValueError("gate starts file hash, slot count or cap differs from checkpoint")
        self.rows, self.roots = {}, {}
        with np.load(BytesIO(contents), allow_pickle=False) as library:
            metadata = {"purpose": GATE_PURPOSE, "collection_seed": GATE_COLLECTION_SEED,
                        "branch_seed": GATE_BRANCH_SEED}
            simple = "restart_level" in library
            if simple:
                if "branch_seed" in library:
                    raise ValueError("ambiguous gate starts library")
                del metadata["branch_seed"]
                metadata["restart_level"] = 8
            levels = (8,) if simple else GATE_LEVELS
            upper = 9 if simple else 18
            for key, expected in metadata.items():
                if key not in library:
                    raise ValueError(f"gate starts missing {key}")
                value = library[key]
                if value.ndim != 0 or type(value.item()) is not type(expected) or value.item() != expected:
                    raise ValueError(f"gate starts invalid {key}")
            for level in levels:
                if f"rows_{level}" not in library or f"roots_{level}" not in library:
                    raise ValueError(f"gate starts missing rows or roots at level {level}")
                rows, roots = library[f"rows_{level}"], library[f"roots_{level}"]
                if (rows.dtype != np.uint16 or rows.ndim != 2 or rows.shape[1] != config.height or not len(rows)
                        or np.any(rows >= (1 << config.width) - 1)
                        or roots.dtype != np.int64 or roots.shape != (len(rows),) or np.any(roots < 0)):
                    raise ValueError(f"invalid gate starts at level {level}")
                for board in rows.tolist():
                    total = config.width * config.height - sum(column_tops(board, config.width))
                    if not level * config.width <= total < upper * config.width:
                        raise ValueError(f"gate starts average height outside [{level}, {upper})")
                self.rows[level], self.roots[level] = rows, roots
        self.rng = np.random.default_rng(GATE_DRAW_SEED)
        self.started = 0
        self.pending_starts = dict.fromkeys(map(str, levels), 0)
        if state is not None:
            self.started = state["started"]
            if type(self.started) is not int or not slots <= self.started <= len(GATE_GAME_SEEDS):
                raise ValueError("invalid gate rollout seed cursor in checkpoint")
            self.rng.bit_generator.state = deepcopy(state["rng"])
            self.pending_starts.update(state["pending_starts"])

    def spawn(self):
        if self.started >= len(GATE_GAME_SEEDS):
            raise RuntimeError("gate rollout seeds exhausted")
        # Both protocols consume a layer draw before the board draw.
        draw = int(self.rng.integers(4))
        level = 8 if 8 in self.rows else (12, 14, 14, 16)[draw]
        index = int(self.rng.integers(len(self.rows[level])))
        seed = GATE_GAME_SEEDS[self.started]
        self.started += 1
        self.pending_starts[str(level)] += 1
        source = {"gate_source": level, "gate_index": index, "gate_root": int(self.roots[level][index])}
        return seed, self.rows[level][index].tolist(), source

    def restore_source(self, saved):
        level, index, root = saved["gate_source"], saved["gate_index"], saved["gate_root"]
        if (level not in self.roots or not 0 <= index < len(self.roots[level])
                or root != int(self.roots[level][index]) or saved["seed"] not in GATE_GAME_SEEDS[:self.started]):
            raise ValueError("invalid gate slot source in checkpoint")
        return {"gate_source": level, "gate_index": index, "gate_root": root}

    def take_start_counts(self):
        counts = self.pending_starts.copy()
        self.pending_starts = dict.fromkeys(counts, 0)
        return counts

    def state_dict(self):
        return {"sha256": self.sha256, "slots": self.slots, "cap": self.cap, "started": self.started,
                "rng": deepcopy(self.rng.bit_generator.state), "pending_starts": self.pending_starts.copy()}
