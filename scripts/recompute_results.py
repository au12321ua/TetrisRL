"""Recompute the published statistics from the archived episode records."""

import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np


def load_episodes(path, groups):
    data = {
        group: {policy: {} for policy in specification["policies"]}
        for group, specification in groups.items()
    }
    with path.open(newline="", encoding="utf-8") as csv_file:
        for line_number, row in enumerate(csv.DictReader(csv_file), start=2):
            group, policy = row["group"], row["policy"]
            seed, pieces, lines = (int(row[key]) for key in ("seed", "pieces", "lines"))
            ending = row["ending"]
            cap = groups[group]["max_pieces"]
            episodes = data[group][policy]
            if (
                seed in episodes
                or pieces <= 0 or (cap is not None and pieces > cap)
                or not 0 <= 10 * lines <= 4 * pieces
                or ending not in {"terminated", "truncated"}
                or (ending == "truncated" and pieces != cap)
            ):
                raise ValueError(f"Invalid episode on CSV line {line_number}")
            episodes[seed] = {
                "pieces": pieces,
                "lines": lines,
                "reached_cap_alive": ending == "truncated",
            }

    for group, specification in groups.items():
        first_seed = specification["seed_start"]
        expected = set(range(first_seed, first_seed + specification["episode_count"]))
        for policy, episodes in data[group].items():
            if episodes.keys() != expected:
                raise ValueError(f"Missing or unexpected seeds for {group} / {policy}")
    return data


def summarize(episodes, milestones):
    lines = [episode["lines"] for episode in episodes.values()]
    pieces = [episode["pieces"] for episode in episodes.values()]
    truncated = sum(episode["reached_cap_alive"] for episode in episodes.values())
    return {
        "episodes": len(episodes),
        "lines_mean": statistics.mean(lines),
        "lines_se": statistics.stdev(lines) / math.sqrt(len(lines)),
        "lines_median": statistics.median(lines),
        "pieces_median": statistics.median(pieces),
        "pieces_total": sum(pieces),
        "truncated_count": truncated,
        "truncated_fraction": truncated / len(episodes),
        "games_reaching_pieces": {
            milestone: sum(count >= milestone for count in pieces) for milestone in milestones
        },
    }


def paired_bootstrap(first, second, field, repeats, rng_seed):
    if first.keys() != second.keys():
        raise ValueError("paired results must use identical seed sets")
    seeds = sorted(first)
    first_values = np.array([first[seed][field] for seed in seeds], dtype=np.float64)
    second_values = np.array([second[seed][field] for seed in seeds], dtype=np.float64)
    differences = first_values - second_values
    indices = np.random.default_rng(rng_seed).integers(len(seeds), size=(repeats, len(seeds)))
    sample_means = differences[indices].mean(axis=1)
    result = {
        "difference": float(differences.mean()),
        "ci95": np.quantile(sample_means, [0.025, 0.975]).tolist(),
    }
    if np.all(second_values > 0):
        samples = first_values[indices].sum(axis=1) / second_values[indices].sum(axis=1)
        result.update(ratio=float(first_values.mean() / second_values.mean()),
                      ratio_ci95=np.quantile(samples, [0.025, 0.975]).tolist())
    return result


def complete_games(directory):
    """Recompute the uncensored 10×10 table. Only the four networks share piece streams."""
    protocol = json.loads((directory / "protocol.json").read_bytes())
    reference = json.loads((directory / "tetr-ai.json").read_bytes())
    seeds = protocol["seeds"]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))) or protocol["game"]["max_pieces"] is not None:
        raise ValueError("expected consecutive 10×10 seeds without a piece limit")
    specs = {
        "networks": {"policies": ["r" + key for key in protocol["snapshots"]], "max_pieces": None,
                     "episode_count": len(seeds), "seed_start": seeds[0]},
        "independent": {**reference, "policies": ["tetr-ai"]},
    }
    games = load_episodes(directory / "episodes.csv", specs)
    results = {key: summarize(episodes, []) for group in games.values() for key, episodes in group.items()}
    if any(summary["truncated_count"] for summary in results.values()):
        raise ValueError("a censored game cannot enter the complete-game comparison")
    paired = {
        f"{later}_over_{earlier}": paired_bootstrap(
            games["networks"][later], games["networks"][earlier], "lines",
            protocol["bootstrap_draws"], protocol["bootstrap_seed"])
        for earlier, later in combinations(games["networks"], 2)
    }
    return {"summary": results, "paired": paired}


def main():
    directory = Path(__file__).resolve().parents[1] / "results"
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    groups = protocol["groups"]
    episodes = load_episodes(directory / "episodes.csv", groups)
    summary = {
        group: {
            policy: summarize(records, groups[group]["survival_milestones"])
            for policy, records in policies.items()
        }
        for group, policies in episodes.items()
    }
    paired = []
    for comparison in protocol["bootstrap_comparisons"]:
        policies = episodes[comparison["group"]]
        interval = paired_bootstrap(
            policies[comparison["first"]],
            policies[comparison["second"]],
            comparison["field"],
            protocol["bootstrap_repeats"],
            comparison["rng_seed"],
        )
        paired.append({**comparison, **interval})

    h10 = summary["p013-h10"]
    ratio = h10["p013-s101-r1200-avg"]["lines_mean"] / h10["tetr-ai-v2"]["lines_mean"]
    long_games = episodes["p014-h20-long"]
    paired_cap_disagreements = [
        seed
        for seed, network in sorted(long_games["p013-s101-r1200-avg"].items())
        if network["reached_cap_alive"] != long_games["tetr-ai-v2"][seed]["reached_cap_alive"]
    ]
    print(json.dumps({
        "h10_mean_lines_ratio": ratio,
        "summary": summary,
        "paired_bootstrap": paired,
        "long_games_cap_disagreement_seeds": paired_cap_disagreements,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
