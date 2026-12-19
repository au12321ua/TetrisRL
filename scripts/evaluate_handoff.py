"""Replay the paper's paired continuations from archived height-12 crossings on CUDA."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recompute_paper import DATA, read, trials
from tetrisrl.experiments.lifetime_branches import run_excursions
from tetrisrl.experiments.lifetime_policy import FrozenBoardStepper
from tetrisrl.experiments.lifetime_streams import Streams, make_streams
from tetrisrl.release import frozen_checkpoint


class TailStreams(Streams):
    def key(self, purpose, level, index=0):
        # The source already consumed the stages ending at heights 10 and 12.
        return super().key(purpose, level + 2, index)


def replay(step, protocol, source, arm, smoke):
    expected = [row for row in read(DATA / "counts.csv")
                if row["source"] == source and row["controller"] == arm]
    with np.load(DATA / f"pool12-{source}.npz", allow_pickle=False) as pool:
        rows, roots, dead = (pool[k] for k in ("rows", "roots", "dead"))
    for row in expected[:1] if smoke else expected:
        g, r = int(row["group"]), int(row["repeat"])
        stream = make_streams(protocol, "branch", g, r)
        result = run_excursions(step, g, rows[g, r], roots[g, r], dead[g, r],
                                streams=TailStreams(**vars(stream)), successes=(64,) * 4,
                                caps=(16384,) * 4, batch_size=64, gates=(14, 16, 18))
        if result["status"] != "complete":
            raise RuntimeError(f"incomplete splitting run for group {g}, repeat {r}")
        counts = [s["cost"]["attempts"] for s in result["stages"]]
        yield [source, arm, g, r, *counts, counts == trials(row)[2:].tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list("AC"), required=True)
    parser.add_argument("--controller", choices=list("ABC"), required=True)
    parser.add_argument("--smoke", action="store_true", help="only the first pool of 64 crossings")
    args = parser.parse_args()
    protocol = json.loads((DATA / f"{args.controller}.json").read_bytes())
    digest = protocol["policy"]["sha256"]
    step = FrozenBoardStepper(frozen_checkpoint(digest), expected_sha256=digest)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("source controller group repeat trials14 trials16 trials18 trials_death match".split())
    for row in replay(step, protocol, args.source, args.controller, args.smoke):
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
