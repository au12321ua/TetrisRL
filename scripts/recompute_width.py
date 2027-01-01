"""Rebuild the two width trajectories and the six-candidate comparison from group rates."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "results" / "network-width"
WIDTHS = (128, 256)
HEIGHTS = (7, 8, 10, 12, 16, 20)


def read_panel(directory, protocol, stage):
    """Read rows in fixed (height, group) order to retain bootstrap pairing."""
    path = directory / f"{stage}.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != protocol["sha256"][path.name]:
        raise ValueError(f"checksum mismatch for {path.name}")
    config = protocol["fine" if stage == "late" else stage]
    first = config["first_group"]
    panel = {}
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        header = next(rows)
        if header[:3] != ["height", "group", "old4"] or len(set(header)) != len(header):
            raise ValueError(f"invalid column labels in {path.name}")
        for h, groups in zip(HEIGHTS, config["groups"], strict=True):
            if stage == "late" and h > 12:
                continue
            x = np.empty((groups, len(header) - 2))
            for g in range(groups):
                row = next(rows, [])
                if row[:2] != [str(h), str(first + g)] or len(row) != len(header):
                    raise ValueError(f"missing or misordered group in {path.name} at {h}/{first + g}")
                x[g] = row[2:]
            if not np.all((0 < x) & (x <= 1)):
                raise ValueError(f"invalid group rate at height {h}")
            panel[h] = x
        if next(rows, None) is not None:
            raise ValueError(f"unexpected rows in {path.name}")
    return header[3:], panel


def aggregate(panel, config):
    """Return pooled scores, height ratios and H20 lifetimes, point first then paired draws."""
    if tuple(panel) != HEIGHTS:
        raise ValueError("bootstrap requires all six heights in order")
    seed, draws = config["bootstrap_seed"], config["draws"]
    gen = np.random.default_rng(seed)
    models = panel[HEIGHTS[0]].shape[1] - 1
    by_height = np.empty((draws + 1, len(HEIGHTS), models))
    log_score = np.zeros((draws + 1, models))
    for k, (h, x) in enumerate(panel.items()):
        if "bootstrap_spawn_key" in config:
            key = config["bootstrap_spawn_key"][0], h
            gen = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
        n = len(x)
        ids = gen.integers(n, size=(draws, n))
        # Bound peak memory for the 94-checkpoint screen. Keep every column paired.
        means = np.empty((draws + 1, x.shape[1]))
        means[0] = x.mean(axis=0)
        batch = 512
        for i in range(0, draws, batch):
            means[1 + i:1 + i + batch] = x[ids[i:i + batch]].mean(axis=1)
        by_height[:, k] = means[:, :1] / means[:, 1:]
        log_score += np.log(by_height[:, k])
    # H20 is the last panel. Invert its pooled rate separately on every draw.
    return np.exp(log_score / len(HEIGHTS)), by_height, 1 / means[:, 1:]


def interval(values):
    return np.quantile(values[1:], [.025, .975], axis=0).tolist()


def describe(scores, ratios):
    low = np.exp(np.log(ratios[:, :4]).mean(axis=1))
    return dict(estimate=float(scores[0]), ci95=interval(scores),
                low_four=float(low[0]), low_four_ci95=interval(low),
                by_height=dict(zip(map(str, HEIGHTS), ratios[0].tolist(), strict=True)),
                by_height_ci95={str(h): interval(ratios[:, k]) for k, h in enumerate(HEIGHTS)})


def candidates(names, stats, digests, *, fine=False):
    scores, ratios, lifetimes = stats
    rows = []
    for i, name in enumerate(names):
        width, epoch = map(int, name.split("-"))
        info = describe(scores[:, i], ratios[:, :, i])
        row = dict(width=width, round=epoch, sha256=digests[name], score=info.pop("estimate"), **info)
        if fine:
            row.update(lifetime=float(lifetimes[0, i]), lifetime_ci95=interval(lifetimes[:, i]))
        rows.append(row)
    return rows


def coarse_selection(rows):
    """Select the original regular peak plus the two best scores in its denser window."""
    shortlist = []
    for width in WIDTHS:
        points = {r["round"]: r["score"] for r in rows if r["width"] == width}
        regular = range(0, 1201, 30)
        if not set(regular).issubset(points):
            raise ValueError(f"missing regular checkpoints for {width}")
        peak = max(regular, key=points.get)
        window = range(peak - 30, min(peak + 30, 1200) + 1, 6)
        if set(points) != set(regular).union(window):
            raise ValueError(f"incomplete coarse trajectory for {width}")
        best = sorted(window, key=points.get, reverse=True)[:2]
        shortlist.extend(f"{width}-{r}" for r in [*best, peak])
    return shortlist


def matched_rounds(names, stats):
    """Geometric mean of paired 256/128 ratios on common, regularly spaced checkpoints."""
    scores, ratios, _ = stats
    periods = {}
    for start, stop in [(630, 1200), (630, 900), (930, 1200)]:
        columns = {w: [names.index(f"{w}-{r}") for r in range(start, stop + 1, 30)] for w in WIDTHS}

        def compare(values):
            pairs = values[:, columns[256]] / values[:, columns[128]]
            ratio = np.exp(np.log(pairs).mean(1))
            return dict(estimate=float(ratio[0]), ci95=interval(ratio))

        periods[f"{start}-{stop}"] = dict(overall=compare(scores), h20=compare(ratios[:, -1]))
    return periods


def comparisons(names, stats, pairs):
    scores, ratios, _ = stats
    result = {}
    for left, right in pairs:
        i, j = names.index(left), names.index(right)
        result[f"{left}/{right}"] = describe(scores[:, i] / scores[:, j], ratios[:, :, i] / ratios[:, :, j])
    return result


def half_leaders(panel, names, window):
    """For the densified 256D window, split each height separately by group order."""
    leaders = []
    for side in range(2):
        means = np.stack([np.split(x, 2)[side].mean(0) for x in panel.values()])
        scores = np.log(means[:, :1] / means[:, 1:]).mean(axis=0)
        leaders.append(max(window, key=lambda name: scores[names.index(name)]))
    return leaders


def sensitivity(panel, late, names):
    def leaders(groups):
        means = np.stack([x.mean(0) for x in groups.values()])
        score = np.log(means[:, :1] / means[:, 1:]).mean(0)
        return [max((n for n in names if n.startswith(f"{w}-")), key=lambda n: score[names.index(n)])
                for w in WIDTHS]

    omitted = Counter()
    for h, x in panel.items():
        for g in range(len(x)):
            omitted.update(leaders({**panel, h: np.delete(x, g, axis=0)}))
    return dict(half1=leaders({h: x[:len(x)//2] for h, x in panel.items()}),
                half2=leaders({h: x[len(x)//2:] for h, x in panel.items()}),
                warm256=leaders({**panel, **late}), leave_one=dict(omitted))


def recompute(directory=DATA):
    directory = Path(directory)
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    digests = protocol["model_sha256"]
    names, screen = read_panel(directory, protocol, "coarse")
    if set(names) != set(digests) - {"old4"} or protocol["heights"] != list(HEIGHTS):
        raise ValueError("unexpected model or height list")
    stats = aggregate(screen, protocol["coarse"])
    coarse = candidates(names, stats, digests)
    periods = matched_rounds(names, stats)
    changes = comparisons(names, stats, [(f"256-{a}", f"256-{b}") for a, b in
                                         [(600, 300), (1200, 600), (1200, 300), (1092, 1080)]])
    halves = half_leaders(screen, names, [f"256-{r}" for r in range(1050, 1111, 6)])
    del stats
    finalists, panel = read_panel(directory, protocol, "fine")
    other, late = read_panel(directory, protocol, "late")
    if coarse_selection(coarse) != finalists or finalists != other:
        raise ValueError("the fine panel must match the coarse shortlist")
    stats = aggregate(panel, protocol["fine"])
    fine = sorted(candidates(finalists, stats, digests, fine=True), key=lambda row: -row["score"])
    winners = {}
    for row in fine:
        width = row["width"]
        row["selected"] = width not in winners
        winners.setdefault(width, f"{width}-{row['round']}")
    pairs = comparisons(finalists, stats, permutations(finalists, 2))
    return dict(heights=list(HEIGHTS), coarse=coarse, fine=fine, pairs=pairs,
                comparison=pairs[f"{winners[256]}/{winners[128]}"], matched_rounds=periods,
                coarse_comparisons=changes, coarse_256_peak_halves=halves,
                sensitivity=sensitivity(panel, late, finalists))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include all coarse scores, intervals and comparisons")
    args = parser.parse_args()
    data = recompute()
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("Six-height score relative to the deep-restart model. H20 lifetime in pieces (estimate).")
    for row in data["fine"]:
        lo, hi = row["ci95"]
        print(f"{row['width']}D round {row['round']}: {row['score']:.4f} [{lo:.4f}, {hi:.4f}], "
              f"H20 {row['lifetime']:,.0f} pieces")
    comp = data["comparison"]
    lo, hi = comp["ci95"]
    print(f"Selected 256D / 128D: {comp['estimate']:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
