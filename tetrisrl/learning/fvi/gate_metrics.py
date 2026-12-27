"""Recovery coverage and pre-update value errors by board height."""

import numpy as np
import torch

from tetrisrl.experiments.lifetime_library import height_sums
from tetrisrl.learning.fvi.gate_starts import GATE_LEVELS
from tetrisrl.learning.fvi.targets import target_block


# 按均高左闭右开分箱，记录落子、消行后的盘面。
EDGES = {10: (6, 7, 8, 9), 12: (6, 7, 8, 9, 10, 11), 16: (8, 10, 12, 14), 20: (8, 10, 12, 14, 16, 18)}


def band_names(height):
    edges = EDGES[height]
    return tuple(f"{a}-{b}" for a, b in zip((0, *edges), edges)) + (f"{edges[-1]}+",)


BANDS = band_names(20)


def _bands(rows):
    return np.searchsorted(np.array(EDGES[rows.shape[1]]) * 10, height_sums(rows), side="right")


@torch.inference_mode()
def gate_metrics(network, blocks, x, indices, targets, *, levels=GATE_LEVELS):
    """逐次抽样计数（含重复），目标取实际用于这次更新的七块期望。单位为消行数。"""
    # 分叉前的普通回放块没有来源字段。新块一律沿用原分组顺序。
    source = torch.cat([b["x_start_source"] if "x_start_source" in b
                        else b["x"].new_zeros(len(b["x"]), dtype=torch.uint8) for b in blocks])
    latest = blocks[-1]
    live = ~latest["x_terminal"].cpu().numpy()
    collected = _bands(latest["x"][:, 0].cpu().numpy()[live])
    special = latest["x_start_source"].cpu().numpy()[live] != 0
    flat = indices.flatten()
    draws = source[flat].cpu().numpy()
    rows = x[flat]
    sampled = _bands(rows[:, 0].cpu().numpy())
    pred = torch.cat([network(batch) for batch in rows.split(target_block(network))])
    error = (pred - targets.flatten()).double().cpu().numpy()
    if not np.isfinite(error).all():
        raise ValueError("non-finite error in training samples")
    names = band_names(x.shape[-1])
    count = np.bincount(sampled, minlength=len(names))
    squared = np.bincount(sampled, weights=error**2, minlength=len(names))
    return {
        "replay_steps": len(source),
        "replay_special": int(torch.count_nonzero(source)),
        "draws_by_start": {str(h): int((draws == h).sum()) for h in (0, *levels)},
        "bands": {key: {
            "collected_live": int((collected == i).sum()),
            "special_live": int(((collected == i) & special).sum()),
            "draws": int(count[i]),
            "special_draws": int(((sampled == i) & (draws != 0)).sum()),
            "pre_update_rmse": float(np.sqrt(squared[i] / count[i])) if count[i] else None,
        } for i, key in enumerate(names)},
    }
