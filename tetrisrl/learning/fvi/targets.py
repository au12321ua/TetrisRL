"""全池及抽样 TD 目标；保留全池参考和编译选项。"""

from __future__ import annotations

import numpy as np
import torch
from tetrisrl.learning.fvi.model import SPATIAL_ARCHES
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.runtime import synchronize
from tetrisrl.native.candidates import generate_iid_candidates, native_available


TARGET_BLOCK = 65536


def target_block(network):
    """空间注意力的中间激活更大；限制候选块，旧模型保持原计算分块。"""
    return 2048 if getattr(network, "arch", None) in SPATIAL_ARCHES else TARGET_BLOCK


@torch.inference_mode()
def compute_targets(network, chunk_data, n_step=1, chunk=65536):
    """chunk_data 为设备上的张量字典；返回每个转移的 n 步 TD 目标（float32）。

    n=1：max_a'(r' + gamma V(x'))。n>1：先累加之后实际所选动作的消行 r_{t+1..t+n-1}（按 gamma 折扣），
    再在第 n 步对候选取 max；中途自然终止则不 bootstrap，截断处提前 bootstrap。
    """
    cand = chunk_data["cand"]
    values = torch.cat([network(cand[i:i + chunk]) for i in range(0, len(cand), chunk)]) if len(cand) else \
        torch.zeros(0, device=cand.device)
    if "cand_terminal" in chunk_data:
        values = torch.where(chunk_data["cand_terminal"], 0., values)
    scores = chunk_data["cand_reward"] + network.gamma * values
    best = torch.full((chunk_data["sets"],), float("-inf"), device=cand.device)
    best.scatter_reduce_(0, chunk_data["cand_set"], scores, "amax", include_self=True)
    next_set, last, x_reward = chunk_data["next_set"], chunk_data["last"], chunk_data["x_reward"]
    count = len(next_set)
    j = torch.arange(count, device=cand.device)
    acc = torch.zeros(count, device=cand.device)
    discount = torch.ones(count, device=cand.device)
    done = torch.zeros(count, dtype=torch.bool, device=cand.device)
    targets = torch.zeros(count, device=cand.device)
    for k in range(n_step):  # 全部用 where，避免布尔索引触发 GPU 同步
        ns = next_set[j]
        terminal = ~done & (ns < 0)
        boot = ~done & ~terminal & ((j == last) | (k == n_step - 1))
        targets = torch.where(terminal, acc, targets)
        targets = torch.where(boot, acc + discount * best[ns.clamp(min=0)], targets)
        done = done | terminal | boot
        following = (j + 1).clamp(max=count - 1)
        acc = torch.where(done, acc, acc + discount * x_reward[following])
        discount = torch.where(done, discount, discount * network.gamma)
        j = torch.where(done, j, j + 1)
    return targets


def buffer_targets(network, buffer, n_step=1, *, piece_target="observed"):
    """对回放池全部转移重算目标；返回 (targets, x)，返回前同步设备以便计时。"""
    x = torch.cat([b["x"] for b in buffer])
    if piece_target in ("iid_mean", "iid_tetrai8"):
        if n_step != 1:
            raise ValueError("iid_mean requires n_step == 1")
        indices = torch.arange(len(x), device=x.device)
        targets = _replay_iid_mean_targets(network, buffer, indices, shortlisted=piece_target == "iid_tetrai8")
    else:
        targets = torch.cat([compute_targets(network, b, n_step, chunk=target_block(network)) for b in buffer])
    synchronize(targets.device)
    return targets, x


def evaluate_blocks(forward, planes, block=TARGET_BLOCK, pad=False):
    """按 block 分块前向；pad=True 时最后一块补零到整块，使编译图只有一个固定形状。"""
    if not len(planes):
        return torch.zeros(0, device=planes.device)
    out = []
    for start in range(0, len(planes), block):
        chunk = planes[start:start + block]
        count = len(chunk)
        if pad and count < block:
            chunk = torch.cat([chunk, chunk.new_zeros((block - count,) + tuple(chunk.shape[1:]))])
        out.append(forward(chunk)[:count])
    return torch.cat(out)


def compile_forward(network):
    """FP32 下用 torch.compile 融合编码、偏置与 ReLU。
    参数与刻度缓冲区按引用读取，原地更新（EMA、刻度重定）后无需重新编译。"""
    return torch.compile(network, dynamic=False)


def spatial_target_forward(network, mode):
    """仅读取末层价值 token。还原目标刻度、动作打分与七块归约使用 FP32。"""
    mixed = mode == "readout_fp16"
    if mixed and network.target_mean.device.type != "cuda":
        raise ValueError("readout_fp16 requires a CUDA target network")

    def forward(planes):
        if mixed:
            with torch.autocast("cuda", dtype=torch.float16):
                value = network.normalized(planes, readout_only=True)
        else:
            value = network.normalized(planes, readout_only=True)
        return value.float() * network.target_scale + network.target_mean

    return forward


def _iid_scores(network, planes, lines, terminal, device, forward, chunk, pad):
    scores = torch.as_tensor(lines, dtype=torch.float32, device=device)
    if not terminal.any():
        data = torch.as_tensor(planes.view(np.int16), device=device)
        scores += network.gamma * evaluate_blocks(forward, data, chunk, pad)
    elif not terminal.all():
        live = np.flatnonzero(~terminal)
        data = torch.as_tensor(planes[live].view(np.int16), device=device)
        values = evaluate_blocks(forward, data, chunk, pad)
        scores[torch.as_tensor(live, device=device)] += network.gamma * values
    return scores


@torch.inference_mode()
def iid_mean_targets(network, rows, *, forward=None, pad=False, chunk=None, board_chunk=1024, backend=None, shortlist=None):
    """从非终局 afterstate 的 int16 占用位行 (N,H)，计算七种均匀 iid 方块的平均最优一步回报。"""
    if network.rules != PROJECT_RULES:
        raise ValueError("iid_mean requires project_rules_v2")
    if board_chunk < 1:
        raise ValueError("board_chunk must be positive")
    if rows.ndim != 2 or rows.dtype != torch.int16:
        raise ValueError("iid_mean rows must be an int16 (N,H) tensor")
    if not len(rows):
        return torch.zeros(0, device=rows.device)
    chunk = target_block(network) if chunk is None else chunk
    backend = backend or ("native" if native_available() else "python")
    forward = network if forward is None else forward
    device = rows.device
    # 同一消行后盘面可能出现在多个回放条目。以整行字节串去重，不比较落定前状态和所选动作。
    cpu_rows = rows.contiguous().cpu().numpy().view(np.uint16)
    keys = cpu_rows.view(np.dtype((np.void, cpu_rows.shape[1] * cpu_rows.itemsize))).reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    unique_rows = cpu_rows[first]
    targets = []
    for start in range(0, len(unique_rows), board_chunk):
        boards = unique_rows[start:start + board_chunk]
        planes, lines, terminal, per_piece = generate_iid_candidates(boards, network.width, backend)
        if shortlist is not None:
            ranks = shortlist[first[start:start + len(boards)]]
            base = np.arange(len(boards))[:, None]
            offset = 0
            picks = []
            for piece, count in enumerate(per_piece):
                picks.append((offset + base * count + ranks[:, piece]).ravel())
                offset += len(boards) * count
            selected = np.concatenate(picks)
            planes, lines, terminal = planes[selected], lines[selected], terminal[selected]
            per_piece = [ranks.shape[2]] * len(per_piece)
        scores = _iid_scores(network, planes, lines, terminal, device, forward, chunk, pad)
        by_piece = scores.split([len(boards) * count for count in per_piece])
        targets.append(torch.stack([scores.reshape(len(boards), count).amax(dim=1)
                                    for scores, count in zip(by_piece, per_piece)]).mean(dim=0))
    return torch.cat(targets)[torch.as_tensor(inverse, device=device)]


@torch.inference_mode()
def _replay_iid_mean_targets(network, buffer, indices, *, forward=None, pad=False, shortlisted=False):
    if not len(indices):
        return torch.zeros(0, device=indices.device)
    starts = np.concatenate([[0], np.cumsum([len(block["x"]) for block in buffer])])
    bounds = torch.searchsorted(indices, torch.as_tensor(starts, device=indices.device)).tolist()
    rows, live_parts, orders = [], [], []
    for start, block, lo, hi in zip(starts, buffer, bounds, bounds[1:]):
        if lo == hi:
            continue
        local = indices[lo:hi] - int(start)
        rows.append(block["x"][local, 0])
        if shortlisted:
            orders.append(block["tetrai_top8"][local])
        live_parts.append(~block["x_terminal"][local] if "x_terminal" in block else block["next_set"][local] >= 0)
    live = torch.cat(live_parts)
    targets = torch.zeros(len(indices), device=indices.device)
    shortlist = torch.cat(orders)[live].cpu().numpy() if shortlisted else None
    targets[live] = iid_mean_targets(network, torch.cat(rows)[live], forward=forward, pad=pad, shortlist=shortlist)
    return targets


@torch.inference_mode()
def sampled_targets(network, buffer, indices, chunk=None, forward=None, pad=False):
    """一步目标，只算 indices（回放池全局下标，升序、不重复）指向的转移；与 compute_targets(n_step=1) 的定义相同：
    自然终止为 0，否则为下一候选集合上的 max(r' + gamma V(x'))。
    先从各数据块按集合偏移取出全部所需候选，再统一分块前向（forward 默认为 network）。"""
    device = indices.device
    chunk = target_block(network) if chunk is None else chunk
    forward = network if forward is None else forward
    sizes = [len(b["x"]) for b in buffer]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    bounds = torch.searchsorted(indices, torch.as_tensor(starts, device=device)).tolist()
    cands, rewards, owners, live_parts, terminals = [], [], [], [], []
    for c, b in enumerate(buffer):
        lo, hi = bounds[c], bounds[c + 1]
        if lo == hi or not b["sets"]:
            continue
        local = indices[lo:hi] - int(starts[c])
        following = b["next_set"][local]
        live = following >= 0
        safe = following.clamp(min=0)
        count = torch.where(live, b["set_len"][safe], 0)
        total = int(count.sum())
        owners.append(torch.repeat_interleave(torch.arange(lo, hi, device=device), count, output_size=total))
        first = torch.repeat_interleave(b["set_start"][safe] - (torch.cumsum(count, 0) - count), count,
                                        output_size=total)
        rows = first + torch.arange(total, device=device)
        cands.append(b["cand"][rows])
        rewards.append(b["cand_reward"][rows])
        terminals.append(b.get("cand_terminal", torch.zeros(len(b["cand"]), device=device, dtype=torch.bool))[rows])
        live_parts.append(live)
    out = torch.zeros(len(indices), device=device)
    if not cands:
        return out
    values = evaluate_blocks(forward, torch.cat(cands), chunk, pad)
    values = torch.where(torch.cat(terminals), 0., values)
    scores = torch.cat(rewards) + network.gamma * values
    best = torch.full((len(indices),), float("-inf"), device=device)
    best.scatter_reduce_(0, torch.cat(owners), scores, "amax", include_self=True)
    return torch.where(torch.cat(live_parts), best, out)


def learnable_indices(buffer):
    """死亡局面的未来值已知，保留轨迹但不拿裁剪后的终局图像训练网络。"""
    terminal = torch.cat([b.get("x_terminal", torch.zeros(len(b["x"]), dtype=torch.bool,
                                                          device=b["x"].device)) for b in buffer])
    return torch.where(~terminal)[0]


def sample_batches(size, settings, generator, device, indices=None, *, batch_size=None):
    """本轮全部更新的下标；逐批调用 randint，与旧代码在更新循环里逐次抽取的序列相同。"""
    count = size if indices is None else len(indices)
    if not count:
        raise ValueError("replay requires at least one nonterminal afterstate to learn")
    batch_size = settings.batch_size if batch_size is None else batch_size
    batches = torch.stack([torch.randint(count, (batch_size,), device=device, generator=generator)
                           for _ in range(settings.updates_per_round)])
    return batches if indices is None else indices[batches]


def one_step_batch_targets(network, buffer, batches, mode, forward=None, *, piece_target="observed"):
    """返回每批目标及对应的去重目标表。"""
    if mode == "full":
        table, _ = buffer_targets(network, buffer, piece_target=piece_target)
        return table[batches], table
    unique, inverse = torch.unique(batches, return_inverse=True)
    if piece_target in ("iid_mean", "iid_tetrai8"):
        table = _replay_iid_mean_targets(network, buffer, unique, forward=forward, pad=forward is not None,
                                         shortlisted=piece_target == "iid_tetrai8")
    else:
        table = sampled_targets(network, buffer, unique, forward=forward, pad=forward is not None)
    return table[inverse], table


def round_targets(network, buffer, batches, mode, forward=None, *, piece_target="observed"):
    """返回 (每批目标 (U,B), 用于刻度重定的目标集合, x)。full：全池；sampled：只算抽到的不重复转移。
    forward 为编译后的前向时（仅 sampled），候选按固定块补零后计算。"""
    x = torch.cat([b["x"] for b in buffer])
    batch_targets, table = one_step_batch_targets(network, buffer, batches, mode, forward, piece_target=piece_target)
    if mode == "full":
        table = table[learnable_indices(buffer)]
    synchronize(table.device)
    return batch_targets, table, x


@torch.inference_mode()
def audit_tetrai_targets(network, chunks, forward, round_index, *, backend="native"):
    """Compare both maxima on identical scores from recent nonterminal self-play, without using training RNG."""
    rng = np.random.default_rng(27138000 + round_index)
    by_height = {}
    device = network.target_mean.device
    for data in chunks:
        eligible = np.flatnonzero(~data["x_terminal"])
        if not len(eligible):
            continue
        sample = rng.choice(eligible, min(128, len(eligible)), replace=False)
        rows = np.ascontiguousarray(data["x"][sample, 0], dtype=np.uint16)
        rank = data["tetrai_top8"][sample]
        planes, lines, terminal, counts = generate_iid_candidates(rows, 10, backend)
        scores = _iid_scores(network, planes, lines, terminal, device, forward or network, target_block(network),
                             forward is not None).cpu().numpy()
        gaps = []
        for p, group in enumerate(np.split(scores, len(rows) * np.cumsum(counts)[:-1])):
            full = group.reshape(len(rows), counts[p])
            top = np.take_along_axis(full, rank[:, p], axis=1)
            gaps.append(full.max(axis=1) - top.max(axis=1))
        gaps = np.stack(gaps, axis=1)
        by_height[str(rows.shape[1])] = {"boards": len(rows), "piece_decisions": int(gaps.size),
                                         "best_retained": int(np.count_nonzero(gaps == 0)),
                                         "mean_label_gap": float(gaps.mean()), "max_label_gap": float(gaps.mean(1).max())}
    return by_height
