"""Replay recorded positions with the original continuation streams and check every outcome."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recompute_recovery import checked_archive, read_json
from tetrisrl.experiments.lifetime_library import height_sums
from tetrisrl.experiments.lifetime_policy import FrozenBoardStepper
from tetrisrl.experiments.lifetime_streams import PIECES, Streams, configuration_key
from tetrisrl.native.heuristic import tetrai_step_batch
from tetrisrl.release import frozen_checkpoint, positive_int

DATA = ROOT / "results" / "recovery"


def replay(boards, attempt_ids, streams, step, *, switch_at=None, after=None):
    """Track each attempt until it recovers, reaches 18, or tops out. A handoff is permanent."""
    n = len(boards)
    rngs = np.array([streams.rng(PIECES, 0, int(i)) for i in attempt_ids], dtype=object)
    active = np.arange(n)
    reached, pieces = np.zeros(n, np.uint8), np.zeros(n, np.int64)
    died, switch = np.zeros(n, bool), np.full(n, -1, np.int64)
    while len(active):
        current = np.fromiter((rng.integers(7) for rng in rngs), dtype=np.int32, count=len(active))
        if after is None:
            boards, dead = step(boards, current)
        else:
            swapped = switch[active] >= 0
            new_boards, dead = np.empty_like(boards), np.empty(len(boards), bool)
            for mask, policy in ((~swapped, step), (swapped, after)):
                if mask.any():
                    new_boards[mask], dead[mask] = policy(boards[mask], current[mask])
            boards = new_boards
        pieces[active] += 1
        died[active] = dead
        total = height_sums(boards)
        for threshold in (14, 16, 18):
            hit = active[dead | (total >= threshold * 10)]
            reached[hit] = np.maximum(reached[hit], threshold)
        keep = ~dead & (total >= 80) & (total < 180)
        if switch_at is not None:
            new = active[keep & (total >= switch_at * 10) & (switch[active] < 0)]
            switch[new] = pieces[new]
        active, boards, rngs = active[keep], boards[keep], rngs[keep]
    return {"": reached, "_pieces": pieces, "_died": died, "_switch": switch}


def verify(spec, label, limit, model):
    arm = spec["outcomes"][label]
    origin = arm["entries"]
    source = spec["entries_files"][origin]
    if limit > spec["entries"]:
        raise ValueError("entry count exceeds the archive")
    with checked_archive(DATA / source["file"], source["sha256"]) as entries:
        rows = entries["rows"][:limit]
        totals = height_sums(rows)
        if entries["dead"][:limit].any() or np.any((totals < 120) | (totals >= 140)):
            raise ValueError("expected live entries in [12, 14)")
    streams = Streams(spec["continuation_seed"], configuration_key({"p020": "crossplay", "entries": origin}))
    policies = {"tetrai": tetrai_step_batch}
    for policy in (arm["policy"], arm.get("switch_to")):
        if policy and policy not in policies:
            digest = spec["snapshots"][policy]
            policies[policy] = FrozenBoardStepper(frozen_checkpoint(digest, model), expected_sha256=digest)
    if model is not None and len(policies) == 1:
        raise ValueError("the selected policy does not use a network")
    n = limit * spec["repeats"]
    with checked_archive(DATA / "outcomes.npz", spec["outcomes_sha256"]) as data:
        expected = {key: data[label + key][:limit].ravel() for key in ("", "_pieces", "_died", "_switch")
                    if label + key in data}
        for start in range(0, n, 1024):
            ids = np.arange(start, min(n, start + 1024))
            results = replay(rows[ids // spec["repeats"]], ids, streams, policies[arm["policy"]],
                             switch_at=arm.get("switch_at"), after=policies.get(arm.get("switch_to")))
            for key, recorded in expected.items():
                differences = np.flatnonzero(results[key] != recorded[ids])
                if len(differences):
                    raise ValueError(f"{label}{key} mismatch at attempt {ids[differences[0]]}")
    print(f"{label}: matched {limit} entries, {n:,} continuations.")


def main(argv=None):
    spec = read_json(DATA / "protocol.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(spec["outcomes"]), required=True)
    parser.add_argument("--model", type=Path, help="path to an exact snapshot if not bundled")
    parser.add_argument("--entries", type=positive_int, default=spec["entries"], help="verify the first N entries")
    args = parser.parse_args(argv)
    try:
        verify(spec, args.arm, args.entries, args.model)
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
