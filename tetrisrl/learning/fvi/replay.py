"""轨迹数据转换为回放池的设备张量。"""

from __future__ import annotations

import numpy as np
import torch


def to_device(data, device):
    set_len = np.bincount(data["cand_set"], minlength=int(data["sets"])).astype(np.int64)
    set_start = np.cumsum(set_len) - set_len
    block = {"set_start": torch.as_tensor(set_start, device=device), "set_len": torch.as_tensor(set_len, device=device),
            "x": torch.as_tensor(data["x"].astype(np.int16), device=device),
            "x_reward": torch.as_tensor(data["x_reward"], device=device),
            "x_terminal": torch.as_tensor(data.get("x_terminal", np.zeros(len(data["x"]), bool)), device=device),
            "last": torch.as_tensor(data["last"], device=device),
            "next_set": torch.as_tensor(data["next_set"], device=device),
            "cand": torch.as_tensor(data["cand"].astype(np.int16), device=device),
            "cand_reward": torch.as_tensor(data["cand_reward"], device=device),
            "cand_terminal": torch.as_tensor(data.get("cand_terminal", np.zeros(len(data["cand"]), bool)),
                                               device=device),
            "cand_set": torch.as_tensor(data["cand_set"], device=device),
            "sets": int(data["sets"])}
    if "tetrai_top8" in data:
        block["tetrai_top8"] = torch.as_tensor(data["tetrai_top8"], device=device)
    if "x_start_source" in data:
        block["x_start_source"] = torch.as_tensor(data["x_start_source"], device=device)
    return block


def take_one_step(block, indices):
    """给选中的 afterstate 只保留所引用的下一块候选集合，并重编集合编号。"""
    next_set = block["next_set"][indices]
    live = next_set >= 0
    sets = torch.zeros_like(block["set_len"], dtype=torch.bool)
    sets[next_set[live]] = True
    remap = sets.cumsum(0) - 1
    keep_candidates = sets[block["cand_set"]]
    next_set[live] = remap[next_set[live]]
    set_len = block["set_len"][sets]
    return {
        **{key: block[key][indices] for key in ("x", "x_reward", "x_terminal", "x_start_source", "tetrai_top8") if key in block},
        **{key: block[key][keep_candidates] for key in ("cand", "cand_reward", "cand_terminal") if key in block},
        "next_set": next_set,
        "last": torch.arange(len(indices), device=indices.device),
        "cand_set": remap[block["cand_set"][keep_candidates]],
        "set_len": set_len,
        "set_start": set_len.cumsum(0) - set_len,
        "sets": len(set_len),
    }


def partition_danger_replay(block, headroom):
    # x 的第 0 平面是落定并消行后的棋盘。分层只用它，不依赖已抽到的下一块。
    danger = (block["x"][:, 0, :headroom + 1] != 0).any(dim=1)
    live = ~block["x_terminal"]
    result = []
    for value, mask in ((False, live & ~danger), (True, live & danger)):
        indices = torch.where(mask)[0]
        if len(indices):
            shard = take_one_step(block, indices)
            if "x_start_source" not in shard:
                shard["x_start_source"] = torch.zeros(len(indices), dtype=torch.uint8, device=indices.device)
            result.append(shard | {"danger": value})
    return result


def recent_real_starts(danger_block, limit):
    """父回放中确实遇到过终局落点的低余量棋盘。只取打完上一步后的占用行。"""
    ends = torch.zeros_like(danger_block["set_len"], dtype=torch.bool)
    ends[danger_block["cand_set"][danger_block["cand_terminal"]]] = True
    following = danger_block["next_set"]
    indices = torch.where(following >= 0)[0]
    hits = indices[ends[following[indices]]][-limit:]
    return [tuple(rows) for rows in danger_block["x"][hits, 0].tolist()]


def keep_recent(blocks, capacity):
    """按时间保留最后 capacity 条，必要时只保留最早那一块的后缀。"""
    kept = []
    for block in reversed(blocks):
        if capacity <= 0:
            break
        count = len(block["x"])
        if count > capacity:
            indices = torch.arange(count - capacity, count, device=block["x"].device)
            subset = take_one_step(block, indices)
            if "danger" in block:
                subset["danger"] = block["danger"]
            kept.append(subset)
        else:
            kept.append(block)
        capacity -= count
    return kept[::-1]
