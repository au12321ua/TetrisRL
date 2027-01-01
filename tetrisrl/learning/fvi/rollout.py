"""批量自玩、常驻槽位与轨迹整理。"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from time import perf_counter
from itertools import islice
import copy
import numpy as np
import torch
from tetrisrl.learning.fvi.model import predict_values
from tetrisrl.learning.fvi.danger import DangerStarts, REWIND_STEPS, START_SOURCES
from tetrisrl.learning.fvi.gate_starts import GateStarts, gate_end_reason
from tetrisrl.native.candidates import generate_candidates, native_available
from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import LEGACY_RULES
from tetrisrl.experiments.seeds import EVALUATION_SEEDS, CONFIRMATION_SEEDS
from tetrisrl.experiments.config import EpisodeResult, GameConfig


class Predictor:
    """把多局的候选平面合并成一次 GPU 推理；记录次数与耗时。"""

    def __init__(self, network, device, chunk=65536, *, forward=None, pad_multiple=None):
        self.network, self.device, self.chunk = network, torch.device(device), chunk
        self.forward = network if forward is None else forward
        self.pad_multiple = pad_multiple
        self.calls = self.boards = 0
        self.seconds = 0.0

    @torch.inference_mode()
    def values(self, planes):
        start = perf_counter()
        tensor = torch.as_tensor(planes.astype(np.int16), device=self.device)
        result = predict_values(self.forward, tensor, pad_multiple=self.pad_multiple).float().cpu().numpy()
        self.calls += 1
        self.boards += len(planes)
        self.seconds += perf_counter() - start
        return result


def default_backend():
    return "native" if native_available() else "python"


def candidate_values(predictor, planes, terminal):
    """终局未来价值由程序精确给零，不让裁剪后的棋盘进入网络。"""
    result = np.zeros(len(planes), dtype=np.float32)
    live = ~terminal
    if live.any():
        result[live] = predictor.values(planes[live])
    return result


def policy_rng(seed, policy_seed):
    """策略 RNG（epsilon 探索）与发块 RNG 分开，每局按 (发块种子, 策略种子) 初始化。"""
    return np.random.default_rng(np.random.SeedSequence([seed, policy_seed], spawn_key=(3,)))


def afterstate_value_errors(predictions, rewards, gamma):
    """一局中每步所选落点的预测价值减去此后实际折扣回报：V_t − G_t，G_t = Σ_{k≥1} γ^{k−1} r_{t+k}。
    只用于自然终止的局（之后回报为 0）。"""
    errors = np.empty(len(predictions))
    following = 0.0
    for t in range(len(predictions) - 1, -1, -1):
        errors[t] = predictions[t] - following
        following = rewards[t] + gamma * following
    return errors


def summarize_value_errors(per_episode):
    """按步加权：高估量 = 全部计入步的 (V − G) 的平均；截断局不计入（尾部回报未知）。"""
    used = [e for e in per_episode if not e["truncated"]]
    steps = sum(e["steps"] for e in used)
    return {"overestimation": sum(e["error_sum"] for e in used) / steps if steps else None,
            "rmse": (sum(e["error_sq_sum"] for e in used) / steps) ** 0.5 if steps else None,
            "steps": steps, "episodes_used": len(used), "episodes_excluded": len(per_episode) - len(used)}


def play_games(predictor, seeds, config: GameConfig, *, epsilon=0.0, policy_seed=0, collect=False,
               batch_games=None, backend=None, value_errors=False, start_rows=None, seed_namespace=(), on_step=None):
    """多局同步推进。collect=True 时返回扁平化的转移数据（numpy）。
    value_errors=True 时在 timing["value_errors"] 中按局记录所选落点预测价值与此后实际折扣回报之差。
    on_step 在每次结算后接收 (seed, game, reward, value, score)，终局候选的 value 为 None。
    回调同步读取当前 game，如需保存棋盘，应复制可见行。"""
    backend = backend or default_backend()
    if getattr(predictor.network, "rules", LEGACY_RULES) != config.rules:
        raise ValueError("network rules differ from game config; do not silently migrate weights")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("distinct seeds are required")
    if collect and set(seeds) & (set(EVALUATION_SEEDS) | set(CONFIRMATION_SEEDS)):
        raise ValueError("reserved evaluation seeds cannot be used for learning")
    gamma = predictor.network.gamma
    height = config.height
    remaining = iter(seeds)
    batch_games = len(seeds) if batch_games is None else batch_games
    results = {}
    trajectories = {}  # seed -> {"sets": [(planes, rewards)], "chosen": [idx], "terminal": bool}
    errors = {}
    start = perf_counter()
    generation = 0.0
    steps = 0

    def spawn():
        seed = next(remaining, None)
        if seed is None:
            return None
        piece_seed = np.random.SeedSequence(seed, spawn_key=seed_namespace) if seed_namespace else seed
        actor = {"game": Tetris(height, config.width, seed=piece_seed, randomizer=config.randomizer,
                                rules=config.rules, rows=start_rows), "seed": seed,
                 "rng": policy_rng(seed, policy_seed), "predicted": [], "rewards": []}
        if collect:
            trajectories[seed] = {"sets": [], "chosen": [], "terminal": False}
        return actor

    def finish(actor):
        game = actor["game"]
        results[actor["seed"]] = EpisodeResult(actor["seed"], game.lines, game.pieces, game.game_over,
                                               not game.game_over)
        if collect:
            trajectories[actor["seed"]]["terminal"] = game.game_over
        if value_errors:
            e = afterstate_value_errors(actor["predicted"], actor["rewards"], gamma)
            errors[actor["seed"]] = {"seed": actor["seed"], "steps": len(e), "truncated": not game.game_over,
                                     "error_sum": float(e.sum()), "error_sq_sum": float(np.square(e).sum())}

    actors = [a for a in (spawn() for _ in range(min(batch_games, len(seeds)))) if a is not None]
    while actors:
        live = []
        for actor in actors:
            while actor is not None and actor["game"].game_over:
                finish(actor)
                actor = spawn()
            if actor is not None:
                live.append(actor)
        actors = live
        if not actors:
            break
        t0 = perf_counter()
        planes, actions, lines, counts, terminal = generate_candidates(
            [actor["game"] for actor in actors], backend, with_terminal=True)
        rewards_all = lines.astype(np.float32)
        generation += perf_counter() - t0
        values = candidate_values(predictor, planes, terminal)
        offset, following = 0, []
        for actor, n in zip(actors, counts.tolist()):
            rewards = rewards_all[offset:offset + n]
            scores = rewards + gamma * values[offset:offset + n]
            if not n or not np.isfinite(scores).all():
                raise ValueError("live game requires finite legal action scores")
            game = actor["game"]
            if collect:
                trajectories[actor["seed"]]["sets"].append(
                    (planes[offset:offset + n], rewards, terminal[offset:offset + n]))
            offset += n
            if config.max_pieces is not None and game.pieces >= config.max_pieces:
                finish(actor)  # 候选集合已记录，供截断 bootstrap；不再落子
                replacement = spawn()
                if replacement is not None:
                    following.append(replacement)
                continue
            rng = actor["rng"]
            index = int(rng.integers(n)) if rng.random() < epsilon else int(scores.argmax())
            if collect:
                trajectories[actor["seed"]]["chosen"].append(index)
            chosen = offset - n + index
            if value_errors:
                actor["predicted"].append(float(values[chosen]))
                actor["rewards"].append(float(rewards[index]))
            rot, x = actions[chosen]
            reward = game.place(int(rot), int(x))
            if on_step is not None:
                value = None if terminal[chosen] else float(values[chosen])
                on_step(actor["seed"], game, reward, value, float(scores[index]))
            steps += 1
            if game.game_over:
                finish(actor)
                replacement = spawn()
                if replacement is not None:
                    following.append(replacement)
            else:
                following.append(actor)
        actors = following
    episodes = [results[s] for s in seeds]
    timing = {"elapsed_seconds": perf_counter() - start, "steps": steps, "candidate_generation_seconds": generation}
    if value_errors:
        per_episode = [errors[s] for s in seeds]
        timing["value_errors"] = {"summary": summarize_value_errors(per_episode), "episodes": per_episode}
    data = flatten(trajectories, seeds, height) if collect else None
    return episodes, data, timing


def flatten(trajectories, seeds, height):
    return flatten_segments([trajectories[seed] for seed in seeds], height)


def flatten_segments(segments, height):
    """每段为一局（或一局在一轮内的一段）：{"sets", "chosen", "terminal"}。
    转移 t：x = sets[t][chosen[t]]；next_set = t+1（若存在），否则 -1（自然终止）。
    非自然终止的段末多一个候选集合，用于 bootstrap（达到块数上限，或常驻自玩的轮末）。"""
    x, x_reward, last, next_set, cand, rewards, set_id, terminals, x_terminal = [], [], [], [], [], [], [], [], []
    set_count = 0
    for tr in segments:
        sets, chosen = tr["sets"], tr["chosen"]
        # 截断局比落子数多一个候选集合；自然终止局集合数等于落子数。
        if len(sets) != len(chosen) + (0 if tr["terminal"] else 1):
            raise AssertionError("trajectory bookkeeping mismatch")
        end = len(x) + len(chosen) - 1  # 本局最后一个转移的全局下标
        for t, index in enumerate(chosen):
            x.append(sets[t][0][index])
            x_reward.append(sets[t][1][index])
            x_terminal.append(bool(sets[t][2][index]) if len(sets[t]) == 3 else False)
            last.append(end)
            next_set.append(set_count + t + 1 if t + 1 < len(sets) else -1)
        for i, candidate_set in enumerate(sets):
            p, r = candidate_set[:2]
            terminal = candidate_set[2] if len(candidate_set) == 3 else np.zeros(len(r), bool)
            cand.append(p)
            rewards.append(r)
            terminals.append(terminal)
            set_id.append(np.full(len(r), set_count + i, dtype=np.int64))
        set_count += len(sets)
    empty = np.zeros((0, 3, height), dtype=np.uint16)
    return {"x": np.asarray(x, dtype=np.uint16).reshape(-1, 3, height),
            "x_reward": np.asarray(x_reward, dtype=np.float32),
            "x_terminal": np.asarray(x_terminal, dtype=bool),
            "last": np.asarray(last, dtype=np.int64),
            "next_set": np.asarray(next_set, dtype=np.int64),
            "cand": np.concatenate(cand) if cand else empty,
            "cand_reward": np.concatenate(rewards).astype(np.float32) if rewards else np.zeros(0, np.float32),
            "cand_terminal": np.concatenate(terminals) if terminals else np.zeros(0, bool),
            "cand_set": np.concatenate(set_id) if set_id else np.zeros(0, np.int64),
            "sets": set_count}


class ResidentRollout:
    """常驻槽位自玩：rollout_slots 局同时进行，每次 collect 每个槽位推进 steps 步。

    一局结束（自然终止或达到块数上限）立即在同一槽位按顺序取下一个种子重开；轮末仍在进行的局
    记下当前局面的候选集合作为本段最后一条转移的 bootstrap，下一轮从同一局面继续。
    策略 RNG 每局按 (种子, policy_seed) 初始化、跨轮延续，所以每局的转移链与一次打完相同。
    """

    def __init__(self, config: GameConfig, slots, seeds, policy_seed, backend=None, *,
                 danger_slots=0, danger_settings=None, gate_slots=0, gate_starts=None, gate_cap=256, mid_path=None):
        self.config, self.policy_seed = config, policy_seed
        self.backend = backend or default_backend()
        self.seeds = iter(seeds)
        self.reserved = set(EVALUATION_SEEDS) | set(CONFIRMATION_SEEDS)
        self.started = 0
        self.danger_slots = danger_slots
        self.danger = DangerStarts(config, policy_seed, danger_settings) if danger_slots else None
        self.danger_pending = self.danger is not None
        self.gate = self._gate_starts(slots, gate_slots, gate_starts, gate_cap, mid_path=mid_path)
        self.slots = [self._spawn(i) for i in range(slots)]

    def _gate_starts(self, slots, gate_slots, path, cap, state=None, *, mid_path=None):
        if not gate_slots:
            if state is not None:
                raise ValueError("gate starts must stay enabled when resuming a gate checkpoint")
            return None
        if self.danger_slots or not 0 < gate_slots < slots or path is None:
            raise ValueError("gate starts require a library and both ordinary and gate slots, without danger slots")
        return GateStarts(self.config, path, gate_slots, cap, state, mid_path=mid_path)

    def _spawn(self, slot):
        source, origin = "empty", {}
        if self.gate is not None and slot < self.gate.slots:
            seed, rows, origin = self.gate.spawn(slot)
        else:
            seed = next(self.seeds, None)
            if seed is None:
                raise RuntimeError("rollout seeds exhausted; enlarge rollout_seed_span")
            if seed in self.reserved:
                raise ValueError("reserved evaluation seeds cannot be used for learning")
            self.started += 1
            rows = None
            if slot < self.danger_slots and not self.danger_pending:
                source, rows = self.danger.draw()
        game = Tetris(self.config.height, self.config.width, seed=seed, randomizer=self.config.randomizer,
                      rules=self.config.rules, rows=rows)
        actor = {"game": game, "seed": seed, "rng": policy_rng(seed, self.policy_seed),
                 "sets": [], "chosen": [], **origin}
        if self.danger is not None:
            actor.update(source=source, history=deque(maxlen=max(REWIND_STEPS)))
        return actor

    def state_dict(self):
        """仅在 collect 完成后的轮边界导出；环境隐藏状态不提供给策略。"""
        slots = []
        for actor in self.slots:
            if actor["sets"] or actor["chosen"]:
                raise ValueError("resident state can only be saved at round boundaries")
            game = actor["game"]
            fields = ("rows", "_bag", "piece", "next_piece", "rot", "x", "y",
                      "lines", "pieces", "score", "game_over", "end_reason", "last_placement", "overflow_rows")
            slots.append({"seed": actor["seed"], "game": {k: copy.deepcopy(getattr(game, k)) for k in fields},
                          "colors": game.colors.tolist(), "game_rng": copy.deepcopy(game.rng.bit_generator.state),
                          "policy_rng": copy.deepcopy(actor["rng"].bit_generator.state)})
            if self.danger is not None:
                slots[-1].update(source=actor["source"], history=list(actor["history"]))
            if "gate_source" in actor:
                slots[-1].update(gate_source=actor["gate_source"], gate_index=actor["gate_index"],
                                 gate_root=actor["gate_root"])
        state = {"started": self.started, "backend": self.backend, "slots": slots, "rules": self.config.rules}
        if self.danger is not None:
            state.update(danger=self.danger.state_dict(), danger_pending=self.danger_pending)
        if self.gate is not None:
            state["gate"] = self.gate.state_dict()
        return state

    @classmethod
    def from_state_dict(cls, config, seeds, policy_seed, state, *, danger_slots=0, danger_settings=None,
                        gate_slots=0, gate_starts=None, gate_cap=256, mid_path=None):
        if state.get("rules", LEGACY_RULES) != config.rules:
            raise ValueError("resident rules differ from checkpoint")
        resident = cls.__new__(cls)
        resident.config, resident.policy_seed = config, policy_seed
        resident.backend = default_backend()
        if resident.backend != state["backend"]:
            raise ValueError("resident candidate backend differs from checkpoint")
        resident.started = state["started"]
        remaining = seeds[resident.started:] if isinstance(seeds, range) else islice(seeds, resident.started, None)
        resident.seeds = iter(remaining)
        resident.reserved = set(EVALUATION_SEEDS) | set(CONFIRMATION_SEEDS)
        resident.danger_slots = danger_slots
        resident.danger = (DangerStarts(config, policy_seed, danger_settings, state.get("danger"))
                           if danger_slots else None)
        resident.danger_pending = bool(danger_slots) and state.get("danger_pending", True)
        if gate_slots and "danger" in state:
            raise ValueError("cannot fork gate starts from a danger checkpoint")
        gate_state = state.get("gate")
        resident.gate = resident._gate_starts(len(state["slots"]), gate_slots, gate_starts, gate_cap, gate_state,
                                             mid_path=mid_path)
        resident.slots = []
        for i, saved in enumerate(state["slots"]):
            if i < gate_slots and gate_state is None:
                # 父轮已保存原槽位的 bootstrap；分叉直接用专项种子替换，不占普通种子游标。
                resident.slots.append(resident._spawn(i))
                continue
            game = Tetris(config.height, config.width, seed=saved["seed"], randomizer=config.randomizer,
                          rules=config.rules)
            for key, value in saved["game"].items():
                setattr(game, key, copy.deepcopy(value))
            game.colors = np.asarray(saved["colors"], dtype=np.int8)
            game.rng.bit_generator.state = saved["game_rng"]
            rng = policy_rng(saved["seed"], policy_seed)
            rng.bit_generator.state = saved["policy_rng"]
            actor = {"game": game, "seed": saved["seed"], "rng": rng, "sets": [], "chosen": []}
            if resident.danger is not None:
                actor.update(source=saved.get("source", "empty"),
                             history=deque(saved.get("history", ()), maxlen=max(REWIND_STEPS)))
            if i < gate_slots:
                actor.update(resident.gate.restore_source(saved, i))
            resident.slots.append(actor)
        return resident

    @staticmethod
    def _segment(actor, terminal):
        return {"seed": actor["seed"], "sets": actor["sets"], "chosen": actor["chosen"], "terminal": terminal,
                "source": actor.get("source", "empty"), "gate_source": actor.get("gate_source", 0)}

    def _append_bootstrap(self, actors):
        if not actors:
            return 0.
        t0 = perf_counter()
        planes, _, lines, counts, terminal = generate_candidates(
            [a["game"] for a in actors], self.backend, with_terminal=True)
        generation = perf_counter() - t0
        offset = 0
        for actor, n in zip(actors, counts.tolist()):
            if actor["chosen"]:
                group = slice(offset, offset + n)
                actor["sets"].append((planes[group], lines[group].astype(np.float32), terminal[group]))
            offset += n
        return generation

    def collect(self, predictor, steps, epsilon=0.0):
        """返回 (本轮结束的局, 扁平化转移数据, 计时)。"""
        if getattr(predictor.network, "rules", LEGACY_RULES) != self.config.rules:
            raise ValueError("network rules differ from resident config")
        gamma, cap = predictor.network.gamma, self.config.max_pieces
        segments, finished = [], []
        start, generation, placements = perf_counter(), 0.0, 0

        gate_ends = dict.fromkeys(("terminated", "recovered", "capped"), 0)
        prefix_seconds = probe_seconds = 0.0
        if self.danger is not None:
            self.danger.replenish([actor["game"].rows for actor in self.slots[self.danger_slots:]
                                   if actor["game"].pieces])
            prefix_seconds = perf_counter() - start
            probe = self.danger.probe_board()
            if probe is not None:
                t0 = perf_counter()
                settings = self.danger.settings
                probe_config = replace(self.config, max_pieces=settings.danger_probe_pieces)
                episodes, _, _ = play_games(
                    predictor, range(settings.danger_probe_trials), probe_config,
                    backend=self.backend, start_rows=probe,
                    seed_namespace=(6, self.policy_seed, self.config.height, self.danger.probes),
                )
                self.danger.record_probe(probe, episodes)
                probe_seconds = perf_counter() - t0
            if self.danger_pending and self.danger.available:
                # 启用机制时一次性切换指定槽位。上一轮的已有轨迹已在轮尾保留 bootstrap。
                self.danger_pending = False
                for slot in range(self.danger_slots):
                    self.slots[slot] = self._spawn(slot)

        def end(i, terminal):
            actor = self.slots[i]
            game = actor["game"]
            segments.append(self._segment(actor, terminal))
            finished.append(EpisodeResult(actor["seed"], game.lines, game.pieces, game.game_over, not game.game_over))
            if self.danger is not None and terminal and actor["source"] == "empty":
                self.danger.rewind(actor["history"])
            self.slots[i] = self._spawn(i)

        for _ in range(steps):
            ending_gates = []
            t0 = perf_counter()
            planes, actions, lines, counts, terminal = generate_candidates(
                [a["game"] for a in self.slots], self.backend, with_terminal=True)
            rewards_all = lines.astype(np.float32)
            generation += perf_counter() - t0
            values = candidate_values(predictor, planes, terminal)
            offset = 0
            for i, n in enumerate(counts.tolist()):
                actor = self.slots[i]
                rewards = rewards_all[offset:offset + n]
                scores = rewards + gamma * values[offset:offset + n]
                if not n or not np.isfinite(scores).all():
                    raise ValueError("live game requires finite legal action scores")
                actor["sets"].append((planes[offset:offset + n], rewards, terminal[offset:offset + n]))
                game = actor["game"]
                gate = "gate_source" in actor
                if not gate and cap is not None and game.pieces >= cap:
                    end(i, terminal=False)  # 候选集合已记录，供截断 bootstrap；不再落子
                else:
                    rng = actor["rng"]
                    index = int(rng.integers(n)) if rng.random() < epsilon else int(scores.argmax())
                    actor["chosen"].append(index)
                    rot, x = actions[offset + index]
                    game.place(int(rot), int(x))
                    placements += 1
                    if gate:
                        self.gate.record_step(actor["gate_source"])
                        reason = gate_end_reason(game, self.gate.cap, level=actor["gate_source"],
                                                 mid=bool(self.gate.mid_sha256))
                        if reason is not None:
                            ending_gates.append((i, reason))
                    elif game.game_over:
                        end(i, terminal=True)
                    elif self.danger is not None and actor["source"] == "empty":
                        actor["history"].append(tuple(game.rows))
                offset += n
            if ending_gates:
                # 仅对本步截断的专项盘生成候选，不做预测，也不占下一轮落子名额。
                generation += self._append_bootstrap([self.slots[i] for i, reason in ending_gates
                                                      if reason != "terminated"])
                for i, reason in ending_gates:
                    gate_ends[reason] += 1
                    end(i, terminal=reason == "terminated")
        # 轮末：仍在进行的局记下当前候选集合作为 bootstrap，下一轮接着走
        generation += self._append_bootstrap(self.slots)
        for actor in self.slots:
            if actor["chosen"]:
                segments.append(self._segment(actor, False))
            actor["sets"], actor["chosen"] = [], []
        data = flatten_segments(segments, self.config.height)
        data["segments"] = [(seg["seed"], len(seg["chosen"]), seg["terminal"]) for seg in segments if seg["chosen"]]
        timing = {"elapsed_seconds": perf_counter() - start, "steps": placements,
                  "candidate_generation_seconds": generation}
        if self.danger is not None:
            data["x_start_source"] = np.repeat(
                np.asarray([START_SOURCES.index(seg["source"]) for seg in segments], dtype=np.uint8),
                np.asarray([len(seg["chosen"]) for seg in segments], dtype=np.intp))
            timing["danger_starts"] = self.danger.metrics() | {
                "generation_seconds": prefix_seconds, "probe_seconds": probe_seconds}
        if self.gate is not None:
            sources = np.repeat(np.asarray([seg["gate_source"] for seg in segments], dtype=np.uint8),
                                np.asarray([len(seg["chosen"]) for seg in segments], dtype=np.intp))
            data["x_start_source"] = sources
            timing["gate_steps_by_start"] = {str(h): int(np.count_nonzero(sources == h)) for h in self.gate.rows}
            timing["gate_starts"] = {"starts": self.gate.take_start_counts(), "ends": gate_ends,
                                     "steps": int(np.count_nonzero(sources))}
        return finished, data, timing
