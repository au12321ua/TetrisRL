"""按真实高度分组的自玩、回放抽样与更新；P/Q 共用，Q 的卷积和池化不接触补齐行。"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from tetrisrl.learning.fvi.rollout import ResidentRollout
from tetrisrl.learning.fvi.recovery_metrics import recovery_counts
from tetrisrl.learning.fvi import gate_plan
from tetrisrl.learning.fvi.gate_starts import GATE_GAME_SEEDS
from tetrisrl.learning.fvi.replay import keep_recent
from tetrisrl.learning.fvi.targets import learnable_indices, one_step_batch_targets
from tetrisrl.learning.fvi.updates import make_loss
from tetrisrl.learning.runtime import synchronize


class MultiHeightRollout:
    def __init__(self, config, heights, slots, seeds, policy_seed, state=None, *,
                 danger_settings=None):
        self.heights = tuple(heights)
        if state is not None and tuple(state["heights"]) != self.heights:
            raise ValueError("resident heights differ from checkpoint")
        danger_slots = danger_settings.danger_slot_counts() if danger_settings is not None else {}
        gate_slots = getattr(danger_settings, "gate_slots", 0)
        multi = getattr(danger_settings, "gate_multi_starts", None)
        mid = getattr(danger_settings, "gate_mid_starts", None)
        allocations = gate_plan.WIDE_SLOTS if mid else gate_plan.SLOTS
        if gate_slots and (danger_slots or 20 not in self.heights):
            raise ValueError("gate starts require height 20 and no danger slots")
        if gate_slots and any(seed in GATE_GAME_SEEDS for seed in seeds):
            raise ValueError("ordinary rollout seeds overlap gate rollout seeds")
        self.groups = {}
        self.monitor = bool(getattr(danger_settings, "recovery_window", 0))
        self.pending = {h: dict(state.get("recovery_pending", {}).get(h, {})) if state else {}
                        for h in heights}
        for i, height in enumerate(self.heights):
            game = replace(config, height=height)
            assigned = seeds[i::len(self.heights)]
            options = {"danger_slots": danger_slots.get(height, 0), "danger_settings": danger_settings}
            if height == 20 and gate_slots:
                options.update(gate_slots=gate_slots, gate_starts=danger_settings.gate_starts,
                               gate_cap=danger_settings.gate_cap, mid_path=mid)
            if multi and height in allocations:
                options.update(gate_slots=allocations[height], gate_starts=Path(multi) / f"h{height}.npz",
                               gate_cap=danger_settings.gate_cap)
            if state is not None and len(state["groups"][height]["slots"]) != slots // len(self.heights):
                raise ValueError(f"resident slot count at height {height} differs from checkpoint")
            self.groups[height] = (ResidentRollout.from_state_dict(game, assigned, policy_seed, state["groups"][height],
                                                                  **options)
                                   if state is not None else
                                   ResidentRollout(game, slots // len(self.heights), assigned, policy_seed, **options))

    def state_dict(self):
        state = {"heights": self.heights, "groups": {h: r.state_dict() for h, r in self.groups.items()}}
        if self.monitor:
            state["recovery_pending"] = {h: dict(p) for h, p in self.pending.items()}
        return state

    def collect(self, predictor, steps, epsilon=0.0):
        start = perf_counter()
        episodes, chunks, by_height = [], [], {}
        for height, resident in self.groups.items():
            finished, data, timing = resident.collect(predictor, steps, epsilon)
            if self.monitor:
                timing["recovery"] = recovery_counts(data, finished, self.pending[height],
                                                     mid=bool(resident.gate and resident.gate.mid_sha256))
            episodes.extend(finished)
            chunks.append(data)
            by_height[str(height)] = {"transitions": len(data["x"]), "games_finished": len(finished),
                                      "lines_per_piece": float(data["x_reward"].sum()) / max(len(data["x"]), 1),
                                      **timing}
        return episodes, chunks, {"elapsed_seconds": perf_counter() - start,
            "candidate_generation_seconds": sum(t["candidate_generation_seconds"] for t in by_height.values()),
            "steps": sum(t["steps"] for t in by_height.values()), "heights": by_height}


def grouped_buffer(buffer):
    groups = {}
    for chunk in buffer:
        groups.setdefault(chunk["x"].shape[-1], []).append(chunk)
    return groups


def trim_danger_buffer(buffer, settings):
    result = []
    group_capacity = settings.buffer_capacity // len(settings.heights())
    danger_capacity = min(group_capacity - 1, max(1, int(group_capacity * settings.danger_replay_capacity_fraction)))
    active = settings.danger_slot_counts()
    for h, blocks in grouped_buffer(buffer).items():
        if h not in active:
            result.extend(keep_recent(blocks, group_capacity))
            continue
        danger = keep_recent([block for block in blocks if block["danger"]], danger_capacity)
        ordinary_capacity = group_capacity - sum(len(block["x"]) for block in danger)
        result.extend(keep_recent([block for block in blocks if not block["danger"]], ordinary_capacity))
        result.extend(danger)
    return result


def sample_danger_batches(blocks, settings, generator, device, count):
    # Compacted blocks already contain only learnable afterstates.
    strata = {False: [], True: []}
    offset = 0
    for block in blocks:
        end = offset + len(block["x"])
        strata[block["danger"]].append(torch.arange(offset, end, device=device))
        offset = end
    ordinary_count, danger_count = (sum(len(part) for part in strata[key]) for key in (False, True))
    updates = settings.updates_per_round
    total = count * updates
    wanted = round(total * settings.danger_replay_fraction)
    danger_draws = min(wanted, danger_count * settings.danger_replay_max_reuse) if ordinary_count else total
    base, extra = divmod(danger_draws, updates)
    n = base + (torch.arange(updates, device=device) < extra)
    select_danger = torch.arange(count, device=device)[None, :] < n[:, None]
    batches = torch.empty((updates, count), dtype=torch.long, device=device)
    for key, mask, draws in ((False, ~select_danger, total - danger_draws),
                             (True, select_danger, danger_draws)):
        if draws:
            rows = torch.cat(strata[key])
            batches[mask] = rows[torch.randint(len(rows), (draws,), device=device, generator=generator)]
    return batches, {"ordinary_in_replay": ordinary_count, "danger_in_replay": danger_count,
                     "danger_draws_requested": wanted, "danger_draws": danger_draws, "draws": total}


def sample_height_batches(buffer, settings, generator, device, round_index, *, danger_stats=None, batch_size=None):
    """每次更新在高度间均分 batch；除不尽的余数按轮轮换，各组损失按样本数加权。"""
    groups = grouped_buffer(buffer)
    heights = settings.heights() or sorted(groups)
    batch_size = settings.batch_size if batch_size is None else batch_size
    base, extra = divmod(batch_size, len(heights))
    result = {}
    active = settings.danger_slot_counts()
    for i, h in enumerate(heights):
        count = base + int((i - round_index) % len(heights) < extra)
        if h not in groups:
            raise ValueError(f"height {h} replay has no nonterminal afterstates")
        if h in active:
            result[h], stats = sample_danger_batches(groups[h], settings, generator, device, count)
            if danger_stats is not None:
                danger_stats[str(h)] = stats
            continue
        indices = learnable_indices(groups[h])
        if not len(indices):
            raise ValueError(f"height {h} replay has no nonterminal afterstates")
        result[h] = indices[torch.stack([torch.randint(len(indices), (count,), device=device, generator=generator)
                                        for _ in range(settings.updates_per_round)])]
    return result


def mixed_targets(network, buffer, batches, mode, forward=None, *, piece_target="observed"):
    groups = grouped_buffer(buffer)
    batch_targets, tables, x, stats = {}, [], {}, {}
    for h, blocks in groups.items():
        x[h] = torch.cat([b["x"] for b in blocks])
        batch_targets[h], table = one_step_batch_targets(network, blocks, batches[h], mode, forward,
                                                        piece_target=piece_target)
        tables.append(table[learnable_indices(blocks)] if mode == "full" else table)
        stats[str(h)] = {"target_mean": float(table.mean()),
                          "target_std": float(table.std()) if len(table) > 1 else 0.0,
                          "targets_computed": len(table)}
    targets = torch.cat(tables)
    synchronize(targets.device)
    return batch_targets, targets, x, stats


def mixed_updates(network, optimizer, x, batches, targets, settings, loss_fn=None):
    """每次更新合并各高度的梯度，只做一次裁剪和 Adam；等价于全批加权损失。"""
    network.train()
    loss_fn = loss_fn or make_loss(network, settings.loss)
    loss_sum = torch.zeros((), device=next(iter(x.values())).device)
    batch_size = sum(indices.shape[1] for indices in batches.values())
    for update in range(settings.updates_per_round):
        optimizer.zero_grad(set_to_none=True)
        for h, data in x.items():
            index = batches[h][update]
            loss = loss_fn(data[index], targets[h][update]) * (len(index) / batch_size)
            loss.backward()
            loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
        optimizer.step()
    synchronize(loss_sum.device)
    return float(loss_sum) / settings.updates_per_round
