"""Recompute the preprint's three-arm comparisons from trial counts with NumPy."""

import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results" / "paper"
STAGES = ("10", "12", "14", "16", "18", "_death")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def trials(row):
    values = np.array([int(row["trials" + s]) for s in STAGES])
    if np.any((values < 64) | (values > 16384)):
        raise ValueError("invalid trial count")
    return values


def totals(x):
    """Full sum followed by all 32 leave-one-group-out sums."""
    return np.concatenate(([x.sum()], x.sum() - x))


def interval(x):
    half = 2.0395134463964 * np.sqrt(31) * np.std(np.log(x[1:]))
    return {"estimate": float(x[0]), "ci95": (x[0] * np.exp([-half, half])).tolist()}


def recompute(directory=DATA):
    records = read(directory / "lifetime.csv")
    keys = [(a, str(g), str(r)) for a in "ABC" for g in range(32) for r in range(4)]
    if [(x["arm"], x["group"], x["repeat"]) for x in records] != keys:
        raise ValueError("missing or unordered lifetime trials")
    counts = np.array([trials(x) for x in records]).reshape(3, 32, 4, 6)
    roots = np.array([[int(x["pieces"]), int(x["entries8"])] for x in records]).reshape(3, 32, 4, 2)
    if np.any(roots != roots[:, :, :1]) or np.any(roots <= 0):
        raise ValueError("inconsistent collection totals")
    mass = roots[..., 1, None] * np.cumprod(63 / (counts - 1), axis=-1)
    h20, life = {}, {}
    for i, arm in enumerate("ABC"):
        steps = totals(roots[i, :, 0, 0])
        crossings = totals(mass[i, :, :, 1].mean(axis=1))
        deaths = totals(mass[i, :, :, -1].mean(axis=1))
        life[arm] = steps / deaths
        h20[arm] = {"pieces": interval(life[arm]), "crossings12_per_million": interval(1e6 * crossings / steps),
                    "loss_given_12": interval(deaths / crossings)}
    for a, b in ("BA", "CB", "CA"):
        h20[a + "/" + b] = interval(life[a] / life[b])

    # The first two stages belong to the source, the last four to the incoming controller.
    risk = {}
    cells = read(directory / "counts.csv")
    for source in "AC":
        i = "ABC".index(source)
        weights = mass[i, :, :, 1] / 4
        for arm in "ABC":
            rows = [x for x in cells if x["source"] == source and x["controller"] == arm]
            if [(source, x["group"], x["repeat"]) for x in rows] != [k for k in keys if k[0] == source]:
                raise ValueError("missing or unordered handoffs")
            t = np.array([trials(x) for x in rows]).reshape(32, 4, 6)
            n = 6 if source == arm else 2
            if not np.array_equal(t[..., :n], counts[i, ..., :n]):
                raise ValueError("source trials differ")
            tail = np.cumprod(63 / (t[..., 2:] - 1), axis=-1)
            if not np.allclose(np.array([[float(x[k]) for k in ("pool_weight", "p18", "pDeath")] for x in rows]),
                               np.column_stack((weights.ravel(), tail[..., -2:].reshape(-1, 2))), atol=0, rtol=1e-10):
                raise ValueError("inconsistent handoff probabilities")
            risk[source + arm] = totals((weights * tail[..., -1]).sum(axis=1)) / totals(weights.sum(axis=1))
    for a, b in ("AB", "BC", "AC"):
        risk[a + "/" + b] = np.sqrt((risk["A" + a] / risk["A" + b]) * (risk["C" + a] / risk["C" + b]))
    handoff = {k: interval(x) for k, x in risk.items()}
    bc = handoff["B/C"]
    handoff["reduction_pct"] = {"estimate": 100 * (1 - 1 / bc["estimate"]),
                                "ci95": [100 * (1 - 1 / x) for x in bc["ci95"]]}

    games = read(directory / "high10-by-seed.csv")
    if [int(x["seed"]) for x in games] != list(range(251001000, 251001128)):
        raise ValueError("unexpected game seeds")
    lines = {a: np.array([int(x["lines_" + a]) for x in games]) for a in "ABC"}
    h10 = {a: {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(128)),
               "median": float(np.median(x))} for a, x in lines.items()}
    draws = np.random.default_rng(251003000).integers(128, size=(10000, 128))
    means = {a: x[draws].mean(axis=1) for a, x in lines.items()}
    for a, b in ("BA", "CB"):
        h10[a + "/" + b] = {"estimate": float(lines[a].mean() / lines[b].mean()),
                            "ci95": np.percentile(means[a] / means[b], [2.5, 97.5]).tolist()}

    training = {}
    logs = read(directory / "training.csv")
    for arm in "BC":
        rows = [x for x in logs if x["arm"] == arm and x["band"] in ("12-14", "14-16", "16-18")]
        if len(rows) != 900:
            raise ValueError("missing training bands")
        training[arm] = {k: sum(int(x[k]) for x in rows) for k in ("special_live", "special_draws")}
    return {"h20": h20, "handoff": handoff, "h10": h10, "training_12_to_18": training}


if __name__ == "__main__":
    print(json.dumps(recompute(), indent=2, allow_nan=False))
