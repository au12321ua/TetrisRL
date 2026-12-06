"""冻结策略的逐局消行与截断统计。"""

import numpy as np

from tetrisrl.experiments.config import EpisodeResult


def summarize(episodes: list[EpisodeResult]) -> dict:
    if not episodes:
        raise ValueError("at least one episode is required")
    lines = np.array([r.lines for r in episodes], dtype=float)
    return {
        "episodes": len(episodes),
        "lines_mean": float(lines.mean()),
        # 用样本标准差估计标准误；单局无法估计，JSON 中记为 null。
        "lines_se": float(lines.std(ddof=1) / np.sqrt(len(lines))) if len(lines) > 1 else None,
        "lines_median": float(np.median(lines)),
        "lines_min": int(lines.min()),
        "lines_max": int(lines.max()),
        "pieces_mean": float(np.mean([r.pieces for r in episodes])),
        "truncated_count": sum(r.truncated for r in episodes),
        "truncated_fraction": sum(r.truncated for r in episodes) / len(episodes),
    }
