"""拟合价值迭代配置与按轮调度。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from pathlib import Path
from tetrisrl.learning.fvi import gate_plan
from tetrisrl.learning.fvi.gate_starts import (
    GATE_BRANCH_SEED, GATE_COLLECTION_SEED, GATE_DRAW_SEED, GATE_GAME_SEEDS, MID_GAME_SEEDS,
)
from tetrisrl.learning.fvi.model import (
    GEOMETRY_ARCHES, PLANE_SETS, MULTIHEIGHT_ARCHES, SPATIAL_ARCHES, validate_token_width,
)
from tetrisrl.experiments.seeds import check_learning_seeds


@dataclass(frozen=True)
class FVIConfig:
    arch: str = "small"
    plane_set: str = "e3"
    gamma: float = 1.0
    epsilon: float = 0.05
    epsilon_final: float | None = None  # 若设置，按轮线性衰减到该值（在 epsilon_decay_rounds 内）
    epsilon_decay_rounds: int = 200
    epsilon_points: str | None = None  # 若设置，按 "轮:值,轮:值,..." 分段线性（覆盖上面两项），例如 "0:0.1,300:0.01,600:0"
    learning_rate: float = 1e-3
    batch_size: int = 1024
    updates_per_round: int = 500
    rollout_mode: str = "steps"  # steps：每槽每轮固定步数；games：每轮打完 games_per_round 局
    rollout_slots: int = 256
    train_heights: str | None = None  # 例如 "7,8,10,12,16,20"；常驻槽位均分，各高度按真实尺寸算网络
    slot_steps: int = 128  # steps 模式每轮每个槽位推进的步数；每轮约 rollout_slots × slot_steps 次落子
    games_per_round: int = 64
    buffer_capacity: int = 1_000_000
    rounds: int = 100_000
    max_seconds: float | None = None
    rescale: bool = True
    target_ema: float | None = None  # 若设置，目标由参数平滑的目标网络计算；每轮按该比例向在线网络靠拢
    n_step: int = 1
    target_mode: str = "sampled"  # sampled：只为本轮抽到的转移计算目标；full：每轮重算回放池全部目标（旧做法）
    full_stats_every: int = 0  # 抽样模式每隔几轮对照一次全池目标；0 关闭
    compile: bool = False  # 用 torch.compile 计算目标与更新的损失；要求 target_mode sampled
    learning_rate_final: float | None = None  # 若设置，从 lr_decay_start 轮起在 lr_decay_rounds 轮内线性降到该值
    lr_decay_start: int = 0
    lr_decay_rounds: int = 1
    average_tau: float | None = None  # 若设置，另存一份每轮按该比例跟随在线网络的参数平均网络，只用于评估
    snapshots: bool = False  # 每次验证另存在线（及平均）网络
    loss: str = "mse"
    validate_every: int = 10
    average_every_round: bool = False
    recovery_window: int = 0
    validation: str = "external"  # external：只按间隔存快照，由独立评估进程验证（1.5）；inline：训练进程内验证（旧做法）
    validation_games: int = 512
    validation_seed: int = 700_000
    validation_cap: int = 300_000
    rollout_seed: int = 1_000_000
    rollout_seed_span: int = 1_000_000
    seed: int = 101
    gate_starts: str | None = None  # P-020 训练入口库；仅替换高 20 的部分开局
    gate_multi_starts: str | None = None
    gate_slots: int = 0
    gate_cap: int = 256
    danger_slots: str | None = None  # 高度:槽数，例如 "10:8,12:8,16:13,20:13"
    danger_headroom: int = 3
    danger_start_capacity: int = 64  # 每高度的起点总数
    danger_probe_every: int = 8
    danger_probe_trials: int = 32
    danger_probe_pieces: int = 64
    danger_replay_fraction: float = 0.25
    danger_replay_capacity_fraction: float = 0.25
    danger_replay_max_reuse: int = 16  # 每轮危险样本的期望复用上限
    lr_batch_stages: str | None = None  # 累计轮:学习率:batch，首轮编号为 1
    piece_target: str = "observed"  # 收集时实际抽到的块，或对独立均匀的七种块逐块取最优后平均
    target_forward: str = "standard"  # 空间目标网络可选 readout_fp32 或 readout_fp16
    token_width: int = 64
    gate_mid_starts: str | None = None

    def __post_init__(self):
        validate_token_width(self.arch, self.token_width)
        if self.arch not in ("small", "large", *MULTIHEIGHT_ARCHES) or self.plane_set not in PLANE_SETS or self.loss not in ("mse", "huber"):
            raise ValueError("invalid arch, plane set, or loss")
        if self.validation not in ("external", "inline"):
            raise ValueError("validation must be external or inline")
        if self.rollout_mode not in ("steps", "games"):
            raise ValueError("rollout_mode must be steps or games")
        if self.train_heights is not None:
            heights = self.heights()
            if (not heights or heights != sorted(set(heights)) or min(heights) < 4 or max(heights) > 32
                    or self.arch not in MULTIHEIGHT_ARCHES or self.plane_set != "e3"
                    or self.rollout_mode != "steps" or self.n_step != 1 or self.full_stats_every
                    or self.rollout_slots % len(heights) or self.rollout_slots < len(heights)
                    or self.batch_size < len(heights) or (self.arch == "canvas" and max(heights) > 20)):
                raise ValueError("invalid multiheight configuration (sorted heights, equal slots, e3, steps, n_step=1)")
        if self.target_mode not in ("sampled", "full") or (self.target_mode == "sampled" and self.n_step != 1):
            raise ValueError("target_mode must be full or sampled; sampled requires n_step == 1")
        if self.piece_target not in ("observed", "iid_mean", "iid_tetrai8") or (self.piece_target != "observed" and self.n_step != 1):
            raise ValueError("piece_target must be observed, iid_mean or iid_tetrai8; iid targets require n_step == 1")
        if self.compile and self.target_mode != "sampled":
            raise ValueError("compile requires target_mode sampled")
        if self.target_forward not in ("standard", "readout_fp32", "readout_fp16"):
            raise ValueError("target_forward must be standard, readout_fp32 or readout_fp16")
        if self.target_forward != "standard" and (self.arch not in SPATIAL_ARCHES or self.target_mode != "sampled"):
            raise ValueError("optimized target_forward requires spatial architecture and sampled targets")
        if type(self.full_stats_every) is not int or self.full_stats_every < 0:
            raise ValueError("invalid full_stats_every")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("invalid gamma or epsilon")
        if self.target_ema is not None and not 0 < self.target_ema <= 1:
            raise ValueError("target_ema must be in (0, 1]")
        if self.epsilon_final is not None and not 0 <= self.epsilon_final <= 1:
            raise ValueError("invalid epsilon_final")
        if self.epsilon_points is not None:
            points = self.epsilon_schedule()
            rounds = [r for r, _ in points]
            if (not points or rounds != sorted(set(rounds)) or rounds[0] < 0
                    or any(not 0 <= e <= 1 for _, e in points)):
                raise ValueError("epsilon_points must be increasing round:value pairs with values in [0, 1]")
        if self.average_tau is not None and not 0 < self.average_tau <= 1:
            raise ValueError("average_tau must be in (0, 1]")
        if self.average_every_round and (self.average_tau is None or self.validation != "external"):
            raise ValueError("average_every_round requires external validation and average_tau")
        if type(self.recovery_window) is not int or self.recovery_window < 0 or (
            self.recovery_window and (self.arch not in GEOMETRY_ARCHES or not self.train_heights
                                      or self.danger_slots is not None)):
            raise ValueError("recovery_window requires ordinary or gate multiheight geometry training")
        if self.danger_slots is not None:
            heights, counts = self.heights(), self.danger_slot_counts()
            if not counts or not set(counts) <= set(heights) or self.target_mode != "sampled":
                raise ValueError("danger_slots requires configured training heights and sampled targets")
            if any(not 0 < slots < self.rollout_slots // len(heights) for slots in counts.values()):
                raise ValueError("each enabled height needs both ordinary and danger slots")
            if type(self.danger_headroom) is not int or not 0 <= self.danger_headroom < min(counts):
                raise ValueError("danger_headroom must be smaller than every enabled height")
            for name, minimum in (("danger_start_capacity", 1), ("danger_probe_every", 1),
                                  ("danger_probe_trials", 2), ("danger_probe_pieces", 1)):
                value = getattr(self, name)
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{name} must be an integer >= {minimum}")
            if (not 0 < self.danger_replay_fraction < 1 or not 0 < self.danger_replay_capacity_fraction < 1
                    or type(self.danger_replay_max_reuse) is not int or self.danger_replay_max_reuse < 1
                    or self.buffer_capacity < 2 * len(heights)):
                raise ValueError("invalid danger replay capacity, sampling fraction or reuse limit")
        if self.learning_rate_final is not None and not self.learning_rate_final > 0:
            raise ValueError("learning_rate_final must be positive")
        if self.lr_batch_stages is not None:
            stages = self.lr_batch_schedule
            rounds = [start for start, _, _ in stages]
            minimum_batch = len(self.heights()) or 1
            if (rounds != sorted(set(rounds)) or rounds[0] < 1
                    or any(not isfinite(rate) or rate <= 0 or batch < minimum_batch
                           for _, rate, batch in stages)):
                raise ValueError("lr_batch_stages requires increasing positive rounds, finite positive rates, "
                                 f"and batch sizes >= {minimum_batch}")
        if type(self.lr_decay_start) is not int or self.lr_decay_start < 0:
            raise ValueError("invalid lr_decay_start")
        for key in ("batch_size", "updates_per_round", "games_per_round", "buffer_capacity", "rounds",
                    "validate_every", "n_step", "validation_games", "validation_cap", "epsilon_decay_rounds",
                    "lr_decay_rounds", "rollout_slots", "slot_steps"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"invalid {key}")
        if self.rollout_mode == "games" and self.rounds * self.games_per_round > self.rollout_seed_span:
            raise ValueError("rollout seeds exceed the assigned span")
        if type(self.gate_cap) is not int or self.gate_cap < 1 or type(self.gate_slots) is not int:
            raise ValueError("gate_cap must be positive and gate_slots must be an integer")
        if self.gate_mid_starts is not None:
            if not self.gate_mid_starts or not self.gate_multi_starts:
                raise ValueError("gate_mid_starts requires the twelve-slot recovery pools")
            object.__setattr__(self, "gate_mid_starts", str(Path(self.gate_mid_starts).resolve()))
            for seeds in (self.rollout_seeds(), self.validation_seeds()):
                if max(seeds.start, MID_GAME_SEEDS.start) < min(seeds.stop, MID_GAME_SEEDS.stop):
                    raise ValueError("middle gate seeds overlap with rollout or validation seeds")
        if self.gate_multi_starts is not None:
            expected_slots = 6 if self.gate_mid_starts else 4
            if (not self.gate_multi_starts or self.gate_slots != expected_slots
                    or self.heights() != [7, 8, 10, 12, 16, 20]):
                raise ValueError(f"gate_multi_starts requires six heights and {expected_slots} height-20 slots")
            object.__setattr__(self, "gate_multi_starts", str(Path(self.gate_multi_starts).resolve()))
            for seeds in (self.rollout_seeds(), self.validation_seeds()):
                if max(seeds.start, gate_plan.COLLECTION_SEED) < min(seeds.stop, gate_plan.GAME_SEEDS[16].stop):
                    raise ValueError("multiheight gate seeds overlap with rollout or validation seeds")
        if self.gate_starts is not None or self.gate_slots:
            if (not self.gate_starts or self.arch not in GEOMETRY_ARCHES or self.piece_target != "iid_tetrai8"
                    or self.target_mode != "sampled" or self.danger_slots is not None
                    or 20 not in self.heights() or not 0 < self.gate_slots < self.rollout_slots // len(self.heights())):
                raise ValueError("gate_starts requires P-013 sampled targets, equal height quotas, ordinary replay "
                                 "and both gate and ordinary slots at height 20")
            object.__setattr__(self, "gate_starts", str(Path(self.gate_starts).resolve()))
            for seeds in (self.rollout_seeds(), self.validation_seeds()):
                if (any(s in seeds for s in (GATE_COLLECTION_SEED, GATE_BRANCH_SEED, GATE_DRAW_SEED))
                        or max(seeds.start, GATE_GAME_SEEDS.start) < min(seeds.stop, GATE_GAME_SEEDS.stop)):
                    raise ValueError("gate seeds overlap with rollout or validation seeds")
        check_learning_seeds(self.rollout_seeds(), self.validation_seeds())

    def rollout_seeds(self):
        if self.rollout_mode == "steps":  # 局数事先未知：整段按顺序分配给新开的局，用尽时报错
            return range(self.rollout_seed, self.rollout_seed + self.rollout_seed_span)
        return range(self.rollout_seed, self.rollout_seed + self.rounds * self.games_per_round)

    def heights(self):
        return [int(value) for value in self.train_heights.split(",")] if self.train_heights else []

    def danger_slot_counts(self):
        if self.danger_slots is None:
            return {}
        pairs = [tuple(map(int, item.split(":"))) for item in self.danger_slots.split(",")]
        counts = dict(pairs)
        if len(counts) != len(pairs):
            raise ValueError("danger_slots contains duplicate heights")
        return counts

    def validation_seeds(self):
        return range(self.validation_seed, self.validation_seed + self.validation_games)

    def epsilon_schedule(self):
        points = [tuple(float(v) for v in item.split(":")) for item in self.epsilon_points.split(",")]
        return [(int(r), e) for r, e in points]

    def epsilon_at(self, round_index):
        if self.epsilon_points is not None:
            points = self.epsilon_schedule()
            if round_index <= points[0][0]:
                return points[0][1]
            for (r0, e0), (r1, e1) in zip(points, points[1:]):
                if round_index <= r1:
                    return e0 + (e1 - e0) * (round_index - r0) / (r1 - r0)
            return points[-1][1]
        if self.epsilon_final is None:
            return self.epsilon
        fraction = min(round_index / self.epsilon_decay_rounds, 1.0)
        return self.epsilon + (self.epsilon_final - self.epsilon) * fraction

    @cached_property
    def lr_batch_schedule(self):
        if self.lr_batch_stages is None:
            return ()
        try:
            return tuple((int(start), float(rate), int(batch))
                         for start, rate, batch in (stage.split(":") for stage in self.lr_batch_stages.split(",")))
        except (AttributeError, ValueError) as error:
            raise ValueError("lr_batch_stages must use round:rate:batch entries separated by commas") from error

    def update_parameters_at(self, round_index):
        """第 round_index 轮（从 0 计）使用的学习率和 batch 大小。"""
        for start, rate, batch in reversed(self.lr_batch_schedule):
            if round_index + 1 >= start:
                return rate, batch
        if self.learning_rate_final is None:
            return self.learning_rate, self.batch_size
        fraction = min(max(round_index - self.lr_decay_start, 0) / self.lr_decay_rounds, 1.0)
        rate = self.learning_rate + (self.learning_rate_final - self.learning_rate) * fraction
        return rate, self.batch_size

    def learning_rate_at(self, round_index):
        """第 round_index 轮（从 0 计）使用的学习率。"""
        return self.update_parameters_at(round_index)[0]
