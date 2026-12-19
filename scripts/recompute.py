"""Rebuild the current results from local records. Requires NumPy, no models or GPU."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recompute_lifetime import recompute as lifetime_results
from scripts.recompute_paper import recompute as paper_results
from scripts.recompute_recovery import continuations, training
from scripts.recompute_results import complete_games


def recompute(directory):
    short = directory / "h10-complete"
    long = directory / "h20-lifetime"
    recovery = directory / "recovery"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    weights = read(short / "protocol.json")["snapshots"]
    paired = read(recovery / "protocol.json")["snapshots"]
    if weights != read(directory / "training" / "run.json")["average_snapshots"]:
        raise ValueError("training and height-10 model fingerprints disagree")
    for rnd, sha in weights.items():
        first = rnd == "1200"
        spec = read(long / ("protocol.json" if first else f"r{rnd}.json"))
        if sha != spec["policy"]["sha256"] or sha != paired["p013" if first else "mixed" + rnd]:
            raise ValueError(f"evaluation protocols identify different models at round {rnd}")

    return {"paper": paper_results(directory / "paper"), "h10": complete_games(short), "h20": lifetime_results(long),
            "continuations": continuations(recovery), "training": training(directory / "training")}


def display(data):
    high = data["h20"]
    models = {"r1200": high["network"]["lifetime"],
              **{key: d["lifetime"] for key, d in high["recovery"].items()},
              "tetr-ai": high["tetr-ai_direct"]}
    print("                 10x10 complete games                10x20 mean lifetime (pieces)")
    print("Player     Games      Lines +/- SE   Median        Estimate     95% interval")
    for name, lifetime in models.items():
        lines = data["h10"]["summary"][name]
        lo, hi = lifetime["ci95"]
        print(f"{name:10} {lines['episodes']:5,}   {lines['lines_mean']:7,.0f} +/- {lines['lines_se']:5,.0f}"
              f"  {lines['lines_median']:8,.1f}   {lifetime['estimate']:13,.0f}   [{lo:,.0f}, {hi:,.0f}]")
    print("\n10x20 mean lines per game (95% interval)")
    for name, row in {"r1200": high["network"], **high["recovery"], "tetr-ai": high["tetr-ai_direct"]}.items():
        lines = row["mean_lines"]
        lo, hi = lines["ci95"]
        print(f"{name:10} {lines['estimate']:15,.0f}   [{lo:,.0f}, {hi:,.0f}]")
    print("Networks: splitting estimates × 0.4 (at most 20.4 lines left on the board).")
    print("tetr-ai: recorded lines in 250 complete games. Ratios below compare lifetimes in pieces.")
    for name in ("r1500_over_r1200", "r1500_over_tetr-ai_direct"):
        ratio = high["lifetime_ratios"][name]
        lo, hi = ratio["ci95"]
        print(f"{name}: {ratio['estimate']:.2f}x (95% CI {lo:.2f} to {hi:.2f})")
    trials = data["continuations"]
    counts = trials["reached_14_16_18"]
    effect = trials["same_round"]["1500"]["reduction"]
    lo, hi = effect["ci95"]
    print(f"Round 1500, fixed entries: {counts['baseline1500'][2]} vs {counts['mixed1500'][2]} reached height 18"
          f" in {trials['attempts_per_arm']:,} continuations per arm (reduction {effect['estimate']:.1%},"
          f" 95% CI {lo:.1%} to {hi:.1%}).")

    paper = data["paper"]
    print("\nPreprint · round 1500, independent evaluation")
    for name in ("B/A", "C/B", "C/A"):
        ratio = paper["h20"][name]
        lo, hi = ratio["ci95"]
        print(f"Lifetime {name}: {ratio['estimate']:.2f}x (95% CI {lo:.2f} to {hi:.2f})")
    reduction = paper["handoff"]["reduction_pct"]
    print(f"Loss risk reduction for C vs B on A and C crossings: {reduction['estimate']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include individual stages and supporting comparisons")
    args = parser.parse_args()
    data = recompute(ROOT / "results")
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        display(data)


if __name__ == "__main__":
    main()
