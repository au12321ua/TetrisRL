"""P-020 高 20 普通回放的覆盖与更新前价值误差。"""

import numpy as np
import torch

from tetrisrl.experiments.lifetime_library import height_sums
from tetrisrl.learning.fvi.gate_starts import GATE_LEVELS
from tetrisrl.learning.fvi.targets import target_block


# 按均高左闭右开分箱，记录落子、消行后的盘面。
BANDS = ("0-8", "8-10", "10-12", "12-14", "14-16", "16-18", "18+")


def _bands(rows):
    return np.searchsorted((80, 100, 120, 140, 160, 180), height_sums(rows), side="right")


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
        raise ValueError("non-finite error in high-20 training samples")
    count = np.bincount(sampled, minlength=len(BANDS))
    squared = np.bincount(sampled, weights=error**2, minlength=len(BANDS))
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
        } for i, key in enumerate(BANDS)},
    }
