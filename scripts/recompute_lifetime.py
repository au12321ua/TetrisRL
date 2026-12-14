"""Recompute the height-20 lifetime results from the published counts."""

import argparse
import csv
import json
from itertools import combinations
import math
import sys
from pathlib import Path

# This command only uses the standard library, including the shared statistics module.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tetrisrl" / "experiments"))

from lifetime_statistics import (
    direct_lifetime,
    direct_mean,
    independent_ratio,
    observed_survival,
    paired_lifetime_ratio,
    passage_summary,
    summarize_splitting,
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_groups(directory, specifications):
    groups = {policy: {} for policy in specifications}
    for row in read_csv(directory / "groups.csv"):
        policy = row["policy"]
        spec = specifications[policy]
        integers = ("group", "roots", "pieces", "entries", "root_deaths", "root_families")
        group = {key: int(row[key]) for key in integers}
        group_id = group["group"]
        if (
            group_id in groups[policy]
            or group["roots"] != spec["roots_per_group"]
            or not group["roots"] <= group["pieces"]
            or not 0 <= group["root_deaths"] <= group["roots"]
            or not 0 <= group["root_families"] <= min(group["roots"], group["entries"])
            or bool(group["root_families"]) != bool(group["entries"])
        ):
            raise ValueError(f"Invalid root counts for {policy} group {group_id}")
        group["repeats"] = [{} for _ in range(spec["branch_repeats"])]
        groups[policy][group_id] = group

    for row in read_csv(directory / "stages.csv"):
        policy = row["policy"]
        group_id, repeat, level = (int(row[key]) for key in ("group", "repeat", "stage"))
        spec, group = specifications[policy], groups[policy][group_id]
        label = f"{policy} group {group_id}, repeat {repeat}, stage {level}"
        if not 0 <= repeat < spec["branch_repeats"] or not 0 <= level < len(spec["successes"]):
            raise ValueError(f"Unexpected stage for {label}")
        integers = ("attempts", "successes", "started_attempts", "pieces", "accepted_pieces",
                    "root_families", "family_size_squares")
        stage = {key: int(row[key]) for key in integers}
        target = spec["successes"][level]
        families, squares = stage["root_families"], stage.pop("family_size_squares")
        runs = group["repeats"][repeat]
        if (
            not group["entries"]
            or level in runs
            or stage["successes"] != target
            or not target <= stage["attempts"] <= stage["started_attempts"] <= spec["attempt_caps"][level]
            or not 0 <= stage["accepted_pieces"] <= stage["pieces"]
            or not 1 <= families <= min(target, group["root_families"])
            or not target <= squares <= target ** 2
            or squares * families < target ** 2
            or (squares - target) % 2 != 0
        ):
            raise ValueError(f"Invalid fixed-success counts for {label}")
        stage["family_ess"] = target ** 2 / squares
        runs[level] = stage

    for policy, spec in specifications.items():
        policy_groups = groups[policy]
        if policy_groups.keys() != set(spec["groups"]):
            raise ValueError(f"Group coverage does not match the protocol for {policy}")
        for group in policy_groups.values():
            levels = range(len(spec["successes"])) if group["entries"] else ()
            for repeat, runs in enumerate(group["repeats"]):
                if runs.keys() != set(levels):
                    raise ValueError(f"Incomplete {policy} group {group['group']} repeat {repeat}")
                group["repeats"][repeat] = [runs[level] for level in levels]
    return {policy: [rows[group] for group in sorted(rows)] for policy, rows in groups.items()}


def load_direct(path, spec):
    games = {}
    for row in read_csv(path):
        seed, pieces, lines = (int(row[key]) for key in ("seed", "pieces", "lines"))
        if (
            seed in games
            or row["ending"] != "terminated"
            or not 0 < pieces <= spec["max_pieces"]
            or lines < 0 or not 0 < pieces * 4 - lines * 10 <= 204
        ):
            raise ValueError(f"Invalid direct game for seed {seed}")
        games[seed] = pieces, lines
    if games.keys() != set(range(spec["seed_start"], spec["seed_start"] + spec["episodes"])):
        raise ValueError("Direct seed coverage does not match the protocol")
    return tuple(zip(*games.values()))


def estimated_lines(lifetime):
    """10×20, empty start. At most 200 visible cells plus the last four remain."""
    lo, hi = lifetime["ci95"]
    # The point approximation ignores the residual. Widen the lower endpoint
    # to include every possible residual, even when the last move clears rows.
    return {"estimate": 0.4 * lifetime["estimate"], "max_residual_lines": 20.4,
            "ci95": [max(0, 0.4 * lo - 20.4), 0.4 * hi]}


def p014_survival(path, spec):
    """Reuse the previously published P-014 episode records."""
    episodes = {}
    for row in read_csv(path):
        if (row["group"], row["policy"]) != (spec["group"], spec["policy"]):
            continue
        seed, pieces = int(row["seed"]), int(row["pieces"])
        ending = row["ending"]
        if (
            seed in episodes or not 0 < pieces <= spec["horizon"]
            or ending not in ("terminated", "truncated")
            or (ending == "truncated" and pieces != spec["horizon"])
        ):
            raise ValueError(f"Invalid P-014 episode for seed {seed}")
        episodes[seed] = ending == "truncated"
    if episodes.keys() != set(range(spec["seed_start"], spec["seed_start"] + spec["episodes"])):
        raise ValueError("P-014 seed coverage does not match the protocol")
    return observed_survival(sum(episodes.values()), len(episodes), spec["horizon"])


def recompute(directory):
    metadata = read_json(directory / "metadata.json")
    protocol = read_json(directory / "protocol.json")
    recovery = {f"r{rnd}": read_json(directory / f"r{rnd}.json") for rnd in (1300, 1400, 1500)}
    shared = ("stream_key", "groups", "collection_seed", "branch_seed", "roots_per_group",
              "branch_repeats", "gates", "successes", "attempt_caps", "boundary", "rules", "randomizer")
    if any(spec[key] != recovery["r1300"][key] for spec in recovery.values() for key in shared):
        raise ValueError("recovery protocols must use paired streams and identical gates")
    specs = {"network": protocol, "tetr-ai": metadata["tetr-ai_splitting"], **recovery}
    groups = load_groups(directory, specs)
    targets = [*protocol["gates"], "death"]
    summaries = {}
    for policy, group_list in groups.items():
        horizon = protocol["survival_time"] if policy == "network" else None
        summary = summarize_splitting(group_list, targets, survival_time=horizon)
        summary["mean_lines"] = estimated_lines(summary["lifetime"])
        summary["p12_18"] = passage_summary(group_list, targets, targets.index(12) + 1, targets.index(18) + 1)
        summaries[policy] = summary
        stages = [stage for group in groups[policy] for run in group["repeats"] for stage in run]
        summary["branch_accepted_pieces"] = sum(stage["accepted_pieces"] for stage in stages)
        summary["branch_started_attempts"] = sum(stage["started_attempts"] for stage in stages)
    network, tetrai = summaries["network"], summaries["tetr-ai"]

    def compare(first, second):
        return {
            "network": {key: first[key] for key in ("estimate", "ci95")},
            "tetr-ai": {key: second[key] for key in ("estimate", "ci95")},
            "network_over_tetr-ai": independent_ratio(first, second, network["groups"], tetrai["groups"]),
        }

    comparisons = [
        {"from": start, "to": target, **compare(network_stage, tetrai_stage)}
        for start, target, network_stage, tetrai_stage in zip(
            [protocol["boundary"], *protocol["gates"]], targets, network["stages"], tetrai["stages"], strict=True
        )
    ]
    comparisons.append({
        "from": 12, "to": 18,
        **compare(network["p12_18"], tetrai["p12_18"]),
    })
    pieces, lines = load_direct(directory / "tetr-ai-direct.csv", metadata["tetr-ai_direct"])
    direct = direct_lifetime(pieces)
    direct["mean_lines"] = direct_mean(lines)
    direct["truncated_count"] = 0
    survival = network["survival_exponential_approximation"]
    survival["lifetime_interval_transformed"] = [
        math.exp(-survival["t"] / bound) for bound in network["lifetime"]["ci95"]
    ]
    contrasts = {}
    for key in recovery:
        result = summaries[key]
        contrasts[f"{key}_over_r1200"] = independent_ratio(
            result["lifetime"], network["lifetime"], result["groups"], network["groups"])
        contrasts[f"{key}_over_tetr-ai_direct"] = independent_ratio(
            result["lifetime"], direct, result["groups"], direct["episodes"])
        result["stage_ratios_over_r1200"] = [
            independent_ratio(a, b, result["groups"], network["groups"])
            for a, b in zip(result["stages"], network["stages"], strict=True)
        ]
    for earlier, later in combinations(recovery, 2):
        contrasts[f"{later}_over_{earlier}"] = paired_lifetime_ratio(groups[later], groups[earlier], targets)
    return {
        "network": network,
        "recovery": {key: summaries[key] for key in recovery},
        "lifetime_ratios": contrasts,
        "tetr-ai_splitting": tetrai,
        "tetr-ai_direct": direct,
        "tetr-ai_splitting_over_direct": independent_ratio(
            tetrai["lifetime"], direct, tetrai["groups"], direct["episodes"]
        ),
        "passage_comparisons": comparisons,
        "p014_network_direct_survival": p014_survival(directory.parent / "episodes.csv", metadata["p014"]),
    }


def pilot(directory):
    """Keep the exploratory 8-group runs separate from the independent 32-group comparison."""
    specs = {f"r{rnd}": read_json(directory / f"r{rnd}.json") for rnd in (1300, 1400)}
    if any(spec["stream_key"] != "p020-mixed4-lifetime-v1" or len(spec["groups"]) != 8
           or spec["branch_repeats"] != 2 for spec in specs.values()):
        raise ValueError("expected the original 8-group pilot protocols")
    groups = load_groups(directory, specs)
    targets = [*specs["r1300"]["gates"], "death"]
    return {"exploratory": {name: summarize_splitting(rows, targets) for name, rows in groups.items()},
            "r1400_over_r1300": paired_lifetime_ratio(groups["r1400"], groups["r1300"], targets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO / "results" / "h20-lifetime")
    parser.add_argument("--pilot", action="store_true", help="only the separate exploratory 8-group comparison")
    args = parser.parse_args()
    data = pilot(args.data_dir / "pilot") if args.pilot else recompute(args.data_dir)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
