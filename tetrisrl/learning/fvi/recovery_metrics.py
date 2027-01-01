"""P-024 普通自玩和专项的分高度计数。只读取本轮已执行的动作。"""

import numpy as np

from tetrisrl.experiments.lifetime_library import height_sums
from tetrisrl.learning.fvi.gate_starts import gate_low


def recovery_counts(data, finished, pending, *, mid=False):
    """pending 按专项种子保存已走步数及首次判定，随常驻槽一起恢复。"""
    x, dead = data["x"], data["x_terminal"]
    height = x.shape[-1]
    low = 60 if height <= 12 else 80
    before, after = height_sums(x[:, 1] ^ x[:, 2]), height_sums(x[:, 0])
    sources = data.get("x_start_source", np.zeros(len(x), dtype=np.uint8))
    ordinary = sources == 0
    danger = (dead | (after >= low)) & ordinary
    active = after[ordinary & ~dead]
    ended = {e.seed for e in finished}
    out = dict(steps=int(ordinary.sum()), deaths=int(dead[ordinary].sum()),
               truncated=sum(int(e.truncated) for e in finished),
               height_hist=np.bincount(active, minlength=10*height+1).tolist(), gates={})
    if height >= 10:
        out.update(entrances=int(((before < low) & danger).sum()), danger_steps=int(danger.sum()))
    start = 0
    for seed, length, _ in data["segments"]:
        span = slice(start, start+length)
        level = int(sources[start])
        start += length
        if not level:
            continue
        bucket = out["gates"].setdefault(str(level), dict(steps=0, recovered=0, worsened=0,
            unresolved=0, already_high=0, recovery_steps=0, ended=0, deaths=0, pending=0))
        bucket["steps"] += length
        high = (level+2)*10
        steps, decided = pending.pop(seed, (0, False))
        if not steps and high < height*10 and before[span.start] >= high:
            bucket["already_high"] += 1
            decided = True
        if not decided:
            bad = dead[span] | ((high < height*10) & (after[span] >= high))
            crossed = np.flatnonzero(bad | (after[span] < 10 * gate_low(height, level, mid)))
            if len(crossed):
                first = int(crossed[0])
                if bad[first]:
                    bucket["worsened"] += 1
                else:
                    bucket["recovered"] += 1
                    bucket["recovery_steps"] += steps + first + 1
                decided = True
        if seed in ended:
            bucket["ended"] += 1
            bucket["deaths"] += int(dead[start-1])
            bucket["unresolved"] += int(not decided)
            out["truncated"] -= int(not dead[start-1])
        else:
            bucket["pending"] += int(not decided)
            pending[seed] = (steps+length, decided)
    return out


def summarize_recovery(counts):
    """按整窗求和再算率和活盘均高分位数。无分母返回 None。"""
    def ratio(a, b):
        return a / b if b else None

    steps, deaths = (sum(c[key] for c in counts) for key in ("steps", "deaths"))
    hist = np.sum([c["height_hist"] for c in counts], axis=0)
    total = int(hist.sum())
    out = dict(steps=steps, deaths=deaths, deaths_per_10k=ratio(deaths*10000, steps),
               truncated=sum(c["truncated"] for c in counts),
               mean_height=ratio(int(hist @ np.arange(len(hist))), 10*total))
    for p in (90, 99):
        out[f"p{p}"] = float(np.searchsorted(hist.cumsum(), (total*p+99)//100)/10) if total else None
    if "entrances" in counts[0]:
        out["entrances_per_10k"] = ratio(10000*sum(c["entrances"] for c in counts), steps)
        out["danger_fraction"] = ratio(sum(c["danger_steps"] for c in counts), steps)
    out["gates"] = {}
    for level in sorted(set().union(*(c["gates"] for c in counts))):
        rows = [c["gates"][level] for c in counts if level in c["gates"]]
        sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "pending"}
        n = sums["recovered"] + sums["worsened"] + sums["unresolved"]
        out["gates"][level] = dict(sums, pending=counts[-1]["gates"].get(level, {}).get("pending", 0),
            recovered_rate=ratio(sums["recovered"], n), worsened_rate=ratio(sums["worsened"], n),
            unresolved_rate=ratio(sums["unresolved"], n), death_rate=ratio(sums["deaths"], sums["ended"]),
            mean_recovery_steps=ratio(sums["recovery_steps"], sums["recovered"]))
    return out
