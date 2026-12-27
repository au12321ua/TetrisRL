"""Recompute the P-024 development screen and checkpoint choice using only NumPy."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results" / "p024"


def read_panels(directory, protocol):
    """Return one group × model matrix per height. Keep the same row across models."""
    files = {"screen.csv": {}, "fine.csv": {}}
    for name, records in files.items():
        path = directory / name
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != protocol["sha256"][name]:
            raise ValueError(f"checksum mismatch for {name}")
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = row.get("stage", "fine"), int(row["height"]), int(row["group"]), row["model"]
                if key in records:
                    raise ValueError(f"duplicate group {key}")
                records[key] = row

    panels = {"warm256": {}, "root_share": {}}
    for stage, config in protocol["stages"].items():
        fine = stage == "fine"
        records = files["fine.csv" if fine else "screen.csv"]
        panel = panels[stage] = {}
        names = config["models"]
        if names[:2] != ["old4", "old10"] or len(set(names)) != len(names):
            raise ValueError("expected two controls followed by distinct checkpoints")
        for i, h in enumerate(protocol["heights"]):
            start = config["first_group"]
            groups = range(start, start + config["groups"][i])
            keys = [(stage, h, g, name) for g in groups for name in names]
            try:
                rows = [records.pop(key) for key in keys]
            except KeyError as exc:
                raise ValueError(f"missing group {exc}") from exc
            shape = (len(groups), len(names))
            if not fine:
                panel[h] = np.array([float(r["rate"]) for r in rows]).reshape(shape)
                continue
            # Each recorded block is a rate over 128 consecutive moves, including warm-up.
            blocks = protocol["steps"][i] // 128
            curve = np.array([[float(r[f"rate{j+1}"]) for j in range(blocks)] for r in rows])
            panel[h] = curve[:, config["warmup"][i] // 128:].mean(1).reshape(shape)
            later = config["warmup_sensitivity"][i] // 128
            panels["warm256"][h] = curve[:, later:].mean(1).reshape(shape)
            panels["root_share"][h] = np.array([float(r["root_share"]) for r in rows]).reshape(shape)

    if any(files.values()):
        raise ValueError("unexpected rows in archive")
    for panel in panels.values():
        for x in panel.values():
            if not np.all((x > 0) & (x <= 1)):
                raise ValueError("invalid group rate or share, cannot rank")
    return panels


def metrics(rates):
    """Input axes end in (height, model). Form ratios after pooling groups."""
    ratios = rates[..., :1] / rates
    return ratios, ratios.min(axis=-2), np.exp(np.log(ratios).mean(axis=-2))


def point(panel):
    return metrics(np.stack([x.mean(0) for x in panel.values()]))


def halves(panel):
    for side in range(2):
        yield {h: np.split(x, 2)[side] for h, x in panel.items()}


def deletions(panel):
    for h, x in panel.items():
        for i in range(len(x)):
            yield point({**panel, h: np.delete(x, i, axis=0)})


def rank(scores, names):
    return sorted(names[2:], key=dict(zip(names, scores, strict=True)).get, reverse=True)


def screening(initial, retest, stages):
    all_names = stages["initial"]["models"]
    names = stages["retest"]["models"]
    _, _, scores = point(initial)
    shortlist = rank(scores, all_names)[:6]
    if shortlist != names[2:]:
        raise ValueError("shortlist differs from retested checkpoints")
    locked = {h: x[:, [all_names.index(n) for n in names]] for h, x in initial.items()}
    combined = {h: np.vstack([x, retest[h]]) for h, x in locked.items()}

    def describe(panel):
        ratios, _, scores = point(panel)
        order = rank(scores, names)
        changed = sum(set(rank(s, names)[:3]) != set(order[:3]) for _, _, s in deletions(panel))
        return {
            "scores": dict(zip(names, scores.tolist(), strict=True)),
            "ratios": dict(zip(names, ratios.T.tolist(), strict=True)),
            "order": order,
            "halves": [rank(point(part)[2], names)[:3] for part in halves(panel)],
            "top_three_changes": changed,
            "deletions": sum(map(len, panel.values())),
        }

    # Revisit *all* 1.5x flags among the six, including the comparisons that shrank.
    gaps = []
    for h, x in locked.items():
        first, fresh = x.mean(0), retest[h].mean(0)
        for i, j in permutations(range(2, len(names)), 2):
            if first[j] / first[i] >= 1.5:
                gaps.append({"height": h, "pair": f"{names[i]}/{names[j]}", "initial": first[j] / first[i],
                             "retest": fresh[j] / fresh[i], "wins": int((retest[h][:, i] < retest[h][:, j]).sum())})
    retested = describe(retest)
    finalists = retested["order"][:3]
    if finalists != stages["fine"]["models"][2:]:
        raise ValueError("retest leaders differ from finalists")
    return {
        "initial_scores": dict(zip(all_names, scores.tolist(), strict=True)),
        "shortlist": shortlist, "initial": describe(locked), "retest": retested, "combined": describe(combined),
        "flags": gaps, "finalists": finalists,
    }


def bootstrap(panel, seed, draws):
    """Draw independent groups within each height, pairing the five columns."""
    samples = []
    for h, x in panel.items():
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, h)))
        indices = rng.integers(len(x), size=(draws, len(x)))
        samples.append(x[indices].mean(axis=1))
    return metrics(np.stack(samples, axis=1))


def interval(value, draws):
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return np.stack([value, lo, hi], axis=-1).tolist()


def compare(panel, config):
    names = config["models"]
    heights = list(panel)
    ratios, floors, scores = point(panel)
    r, f, s = bootstrap(panel, config["seed"], config["bootstrap_draws"])

    # Recompute each floor across heights in every draw. Fix the comparator to the
    # best *observed* candidate floor. Neither control can win checkpoint selection.
    best = 2 + int(floors[2:].argmax())
    models = {}
    eligible = []
    for i, name in enumerate(names):
        relative = interval(floors[i] / floors[best], f[:, i] / f[:, best])
        if i >= 2 and relative[1] <= 1 <= relative[2]:
            eligible.append(name)
        models[name] = {
            "by_height": interval(ratios[:, i], r[:, :, i]),
            "score": interval(scores[i], s[:, i]),
            "floor": interval(floors[i], f[:, i]),
            "weakest_height": heights[ratios[:, i].argmin()],
            "relative_floor": relative,
        }

    pairs = {}
    for i, j in combinations(range(len(names)), 2):
        a, b = (j, i) if i < 2 else (i, j)
        pairs[f"{names[a]}/{names[b]}"] = {
            "by_height": interval(ratios[:, a] / ratios[:, b], r[:, :, a] / r[:, :, b]),
            "score": interval(scores[a] / scores[b], s[:, a] / s[:, b]),
        }
    return {
        "heights": heights, "groups": list(map(len, panel.values())), "models": models, "pairs": pairs,
        "top_floor": names[best], "eligible": eligible,
        "choice": max(eligible, key=lambda name: models[name]["score"][0]),
    }


def recompute(directory=DATA):
    protocol = json.loads((directory / "protocol.json").read_bytes())
    panels = read_panels(directory, protocol)
    stages = protocol["stages"]
    screen = screening(panels["initial"], panels["retest"], stages)
    config = stages["fine"]
    names = config["models"]
    primary = panels["fine"]
    cut = config["initial_h20_groups"]
    base = {**primary, 20: primary[20][:cut]}
    extra = {**primary, 20: primary[20][cut:]}
    lower = {h: x for h, x in primary.items() if h != 20}
    first = compare(base, config)
    without = compare(lower, config)
    pick = first["choice"]
    trigger = {"weakest_is_20": first["models"][pick]["weakest_height"] == 20,
               "changes_without_20": pick != without["choice"]}
    if not any(trigger.values()):
        raise ValueError("height-20 supplement was not triggered")
    leave_one = {"top_score": Counter(), "top_floor": Counter()}
    for _, floors, scores in deletions(primary):
        leave_one["top_score"][rank(scores, names)[0]] += 1
        leave_one["top_floor"][rank(floors, names)[0]] += 1
    concentration = {}
    for h, x in primary.items():
        shares = x / x.sum(0)
        by_root = shares * panels["root_share"][h]
        concentration[h] = {n: {"largest_group": shares[:, i].max(), "largest_root": by_root[:, i].max()}
                            for i, n in enumerate(names)}
    return {
        "screen": screen, "primary": compare(primary, config), "warm256": compare(panels["warm256"], config),
        "without20": without, "first8": first, "extra8": compare(extra, config), "trigger": trigger,
        "base_halves": [compare(part, config) for part in halves(base)],
        "final_halves": [compare(part, config) for part in halves(primary)],
        "leave_one": leave_one, "concentration": concentration,
    }


def summary(result):
    screen, primary = result["screen"], result["primary"]
    print("Six highest initial scores:", ", ".join(screen["shortlist"]))
    print("Three highest on fresh groups:", ", ".join(screen["finalists"]))
    print("Fine screen   " + " ".join(f"H{h:<5}" for h in primary["heights"]) + "  Score [95% interval]")
    for name, model in primary["models"].items():
        cells = " ".join(f"{x[0]:6.3f}" for x in model["by_height"])
        point, lo, hi = model["score"]
        print(f"{name:<13} {cells}   {point:.4f} [{lo:.4f}, {hi:.4f}]")
    print("With / without the first eight height-20 groups:", result["first8"]["choice"], "/", result["without20"]["choice"])
    print("Eligible after supplement:", ", ".join(primary["eligible"]))
    print("Selected round:", primary["choice"])
    for key in ("primary", "warm256"):
        for pair in ("1326/1314", "1326/old10"):
            point, lo, hi = result[key]["pairs"][pair]["score"]
            print(f"{key} {pair}  {point:.4f} [{lo:.4f}, {hi:.4f}]")
    print("Development scores compare weighted top-out rates. They do not measure game lifetime.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include all comparisons and sensitivity checks")
    args = parser.parse_args()
    result = recompute()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        summary(result)
