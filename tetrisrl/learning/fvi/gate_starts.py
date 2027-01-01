"""Training-only restart pools and independent piece streams."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from tetrisrl.experiments.lifetime_streams import P013_SHA256
from tetrisrl.game.engine import column_tops
from tetrisrl.learning.fvi import gate_plan
from tetrisrl.game.rules import PROJECT_RULES


GATE_LEVELS = (12, 14, 16)
GATE_PURPOSE = "p020-training-v1"
GATE_COLLECTION_SEED = 220300000
GATE_BRANCH_SEED = 220300001
GATE_DRAW_SEED = 220300002
GATE_GAME_SEEDS = range(221000000, 222000000)
MID_GAME_SEEDS = range(271000000, 272000000)
MID_LEVELS = (8, 10)


def gate_low(height, level, mid=False):
    if mid and height == 20 and level in MID_LEVELS:
        return 6
    return gate_plan.LOW.get(height, 8)


def gate_end_reason(game, cap, *, level=None, mid=False):
    if game.game_over:
        return "terminated"
    low = gate_low(game.height, level, mid)
    if sum(column_tops(game.rows, game.width)) > game.width * (game.height - low):
        return "recovered"
    if game.pieces >= cap:
        return "capped"
    return None


class GateStarts:
    def __init__(self, config, path, slots, cap, state=None, *, mid_path=None):
        self.height = config.height
        if ((config.width, config.randomizer, config.rules) != (10, "iid", PROJECT_RULES)
                or self.height not in (*gate_plan.LEVELS, 20)):
            raise ValueError("gate starts require a supported height, width 10, iid and project_rules_v2")
        self.slot_levels = gate_plan.LEVELS.get(self.height)
        if self.height == 16 and slots == 4:
            self.slot_levels = gate_plan.WIDE_LEVELS[16]
        elif self.height != 20 and slots != gate_plan.SLOTS[self.height]:
            raise ValueError("invalid gate slot assignment")
        self.seeds = gate_plan.GAME_SEEDS.get(self.height, GATE_GAME_SEEDS)
        if type(cap) is not int or cap < 1:
            raise ValueError("gate cap must be a positive integer")
        self.rows, self.roots = {}, {}
        self.sha256, self.levels, version = self._load(config, path)
        self.slots, self.cap = slots, cap
        if state is not None and (state["sha256"], state["slots"], state["cap"]) != (self.sha256, slots, cap):
            raise ValueError("gate starts file hash, slot count or cap differs from checkpoint")
        self.mid_sha256 = None
        saved_mid = state.get("mid") if state is not None else None
        if mid_path is not None:
            if self.height != 20 or slots != 6 or self.levels != GATE_LEVELS:
                raise ValueError("middle starts require four deep and two middle slots at height 20")
            self.mid_sha256, _, mid_version = self._load(config, mid_path, middle=True)
            if not version or version != mid_version:
                raise ValueError("middle starts require the same training collection")
            self.mid_rng = np.random.default_rng(np.random.SeedSequence(GATE_DRAW_SEED, spawn_key=(27,)))
            self.mid_started = 0
            if state is not None:
                if not saved_mid or saved_mid["sha256"] != self.mid_sha256:
                    raise ValueError("middle starts file hash differs from checkpoint")
                self.mid_started = saved_mid["started"]
                if type(self.mid_started) is not int or not len(MID_LEVELS) <= self.mid_started <= len(MID_GAME_SEEDS):
                    raise ValueError("invalid middle rollout seed cursor")
                self.mid_rng.bit_generator.state = deepcopy(saved_mid["rng"])
        elif saved_mid is not None:
            raise ValueError("middle starts must stay enabled")
        draw_seed = (GATE_DRAW_SEED if self.height == 20 else
                     np.random.SeedSequence(gate_plan.DRAW_SEED, spawn_key=(self.height,)))
        self.rng = np.random.default_rng(draw_seed)
        if self.height == 10:
            self.steps = dict.fromkeys(self.levels, 0) if state is None else state["steps"].copy()
            if set(self.steps) != set(self.levels) or any(type(n) is not int or n < 0 for n in self.steps.values()):
                raise ValueError("invalid height 10 gate step counts")
        self.started = 0
        self.pending_starts = dict.fromkeys(map(str, self.rows), 0)
        if state is not None:
            self.started = state["started"]
            original_slots = slots - (len(MID_LEVELS) if self.mid_sha256 else 0)
            if type(self.started) is not int or not original_slots <= self.started <= len(self.seeds):
                raise ValueError("invalid gate rollout seed cursor in checkpoint")
            self.rng.bit_generator.state = deepcopy(state["rng"])
            self.pending_starts.update(state["pending_starts"])

    def _load(self, config, path, *, middle=False):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("gate starts path must be absolute")
        contents = path.read_bytes()
        with np.load(BytesIO(contents), allow_pickle=False) as library:
            metadata = {"purpose": GATE_PURPOSE, "collection_seed": GATE_COLLECTION_SEED,
                        "branch_seed": GATE_BRANCH_SEED}
            simple = "restart_level" in library
            if self.height != 20:
                if simple:
                    raise ValueError("simple restarts require height 20")
                metadata = dict(purpose=gate_plan.PURPOSE, height=self.height, source_version=P013_SHA256,
                                collection_seed=gate_plan.COLLECTION_SEED, branch_seed=gate_plan.BRANCH_SEED,
                                root_count=gate_plan.ROOT_COUNT, root_steps=gate_plan.ROOT_STEPS)
            elif simple:
                if "branch_seed" in library:
                    raise ValueError("ambiguous gate starts library")
                del metadata["branch_seed"]
                metadata["restart_level"] = 8
            if middle and simple:
                raise ValueError("middle gates require a separate two-level collection")
            levels = MID_LEVELS if middle else (8,) if simple else gate_plan.LEVELS.get(self.height, GATE_LEVELS)
            upper = 9 if simple else min(self.height, 18)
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
                if self.height != 20 and np.any(roots >= gate_plan.ROOT_COUNT):
                    raise ValueError("invalid gate root index")
                for board in rows.tolist():
                    total = config.width * config.height - sum(column_tops(board, config.width))
                    if not level * config.width <= total < upper * config.width:
                        raise ValueError(f"gate starts average height outside [{level}, {upper})")
                self.rows[level], self.roots[level] = rows, roots
            version = library["source_version"].item() if "source_version" in library else None
        return sha256(contents).hexdigest(), levels, version

    def _original_draw(self, slot):
        if self.started >= len(self.seeds):
            raise RuntimeError("gate rollout seeds exhausted")
        if self.height == 10:
            # Balance steps, not the number of starts. Preserve ties in level order.
            level = min(self.levels, key=self.steps.get)
        elif self.height == 20:
            # Both high-board protocols consume a layer draw before the board draw.
            draw = int(self.rng.integers(4))
            level = 8 if self.levels == (8,) else (12, 14, 14, 16)[draw]
        else:
            level = self.slot_levels[slot]
        index = int(self.rng.integers(len(self.rows[level])))
        seed = self.seeds[self.started]
        self.started += 1
        return seed, level, index

    def spawn(self, slot=0):
        if self.mid_sha256 and slot >= 4:
            if self.mid_started >= len(MID_GAME_SEEDS):
                raise RuntimeError("middle rollout seeds exhausted")
            level = MID_LEVELS[slot - 4]
            index = int(self.mid_rng.integers(len(self.rows[level])))
            seed = MID_GAME_SEEDS[self.mid_started]
            self.mid_started += 1
        else:
            seed, level, index = self._original_draw(slot)
        self.pending_starts[str(level)] += 1
        source = {"gate_source": level, "gate_index": index, "gate_root": int(self.roots[level][index])}
        return seed, self.rows[level][index].tolist(), source

    def record_step(self, level):
        if self.height == 10:
            self.steps[level] += 1

    def restore_source(self, saved, slot=0):
        level, index, root = saved["gate_source"], saved["gate_index"], saved["gate_root"]
        seeds = self.seeds[:self.started]
        if self.mid_sha256 and slot >= 4:
            if level != MID_LEVELS[slot - 4]:
                raise ValueError("invalid middle slot source in checkpoint")
            seeds = MID_GAME_SEEDS[:self.mid_started]
        elif level not in self.levels:
            raise ValueError("invalid gate slot source in checkpoint")
        if (level not in self.roots or (self.height in (12, 16) and level != self.slot_levels[slot])
                or not 0 <= index < len(self.roots[level])
                or root != int(self.roots[level][index]) or saved["seed"] not in seeds):
            raise ValueError("invalid gate slot source in checkpoint")
        return {"gate_source": level, "gate_index": index, "gate_root": root}

    def take_start_counts(self):
        counts = self.pending_starts.copy()
        self.pending_starts = dict.fromkeys(counts, 0)
        return counts

    def state_dict(self):
        state = {"sha256": self.sha256, "slots": self.slots, "cap": self.cap, "started": self.started,
                 "rng": deepcopy(self.rng.bit_generator.state), "pending_starts": self.pending_starts.copy()}
        if self.height == 10:
            state["steps"] = self.steps.copy()
        if self.mid_sha256:
            state["mid"] = {"sha256": self.mid_sha256, "started": self.mid_started,
                            "rng": deepcopy(self.mid_rng.bit_generator.state)}
        return state
