"""Recompute the four P-024 linear policy tests, separate from the neural screen."""

import csv
import json
import math
from pathlib import Path
import sys

# Import the shared statistics without importing the game or PyTorch.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tetrisrl" / "experiments"))

from lifetime_statistics import grouped_ratio, paired_lifetime_ratio
from scripts.recompute_results import load_episodes, paired_bootstrap, summarize

DATA = ROOT / "results" / "p024" / "controls"
POLICIES = ("A0", "A1", "A2", "A3")
TARGETS = (10, 12, 14, 16, 18, "_death")
PAIRS = (("A1", "A0"), ("A3", "A2"), ("A2", "A0"), ("A3", "A0"))


def load_groups(path):
    groups = {name: [] for name in POLICIES}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = row["policy"]
            group, roots, pieces, entries = (int(row[k]) for k in ("group", "roots", "pieces", "entries"))
            attempts = [int(row[f"attempts{target}"]) for target in TARGETS]
            if (name not in groups or group != len(groups[name]) or roots != 128 or pieces < roots
                    or not 0 < entries <= pieces or not all(64 <= n <= 100000 for n in attempts)):
                raise ValueError(f"invalid splitting counts for {name} group {group}")
            stages = [{"successes": 64, "attempts": n} for n in attempts]
            groups[name].append({"group": group, "pieces": pieces, "entries": entries, "repeats": [stages]})
    if any(len(rows) != 32 for rows in groups.values()):
        raise ValueError("expected 32 source groups per policy")
    return groups


def split_summary(groups):
    pieces = [g["pieces"] for g in groups]
    entries = [g["entries"] for g in groups]
    deaths = [g["entries"] * math.prod(63 / (s["attempts"] - 1) for s in g["repeats"][0]) for g in groups]
    return {
        "entries": sum(entries),
        "pieces_per_entry": grouped_ratio(pieces, entries),
        "loss_given_entry": grouped_ratio(deaths, entries, probability=True),
        "lifetime_pieces": grouped_ratio(pieces, deaths),
    }


def recompute(directory=DATA):
    spec = {"seed_start": 241500000, "episode_count": 256, "max_pieces": None, "policies": POLICIES}
    games = load_episodes(directory / "episodes.csv", {"controls": spec})["controls"]
    groups = load_groups(directory / "stages.csv")
    return {
        "h10": {name: summarize(games[name], []) for name in POLICIES},
        "h20": {name: split_summary(groups[name]) for name in POLICIES},
        "pairs": {
            f"{a}/{b}": {
                "h10_lines": paired_bootstrap(games[a], games[b], "lines", 10000, 241800000),
                "h20_lifetime_ratio": paired_lifetime_ratio(groups[a], groups[b], TARGETS),
            }
            for a, b in PAIRS
        },
    }


if __name__ == "__main__":
    print(json.dumps(recompute(), indent=2, allow_nan=False))
