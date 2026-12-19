"""Replay the registered uncapped 10x10 games on CUDA, or verify their opening moves."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetrisrl.experiments.config import EpisodeResult
from tetrisrl.experiments.evaluation import summarize
from tetrisrl.experiments.io import atomic_write, write_json
from tetrisrl.experiments.lifetime_policy import FrozenBoardStepper
from tetrisrl.learning.fvi.checkpoints import run_lock
from tetrisrl.release import frozen_checkpoint, release_config

DATA = ROOT / "results" / "h10-complete"


def read_protocol():
    raw = (DATA / "protocol.json").read_bytes()
    spec = json.loads(raw)
    if (spec["game"] != asdict(release_config(10, None)) or spec["inference"] != "graph_fp32"
            or spec["gamma"] != 0.99 or spec["height_bonus"] != 0 or spec["block"] != 16384
            or spec["seeds"] != list(range(220360000, 220360128))):
        raise ValueError("unexpected height-10 protocol")
    return spec, sha256(raw).hexdigest()


def advance(place, rows, generators, alive, pieces, lines, length, *, trace=None):
    """Only pass the current piece to the player. Ended games leave the batch immediately."""
    ids = np.flatnonzero(alive)
    stream = np.empty((length, len(ids)), np.uint8)
    for j, index in enumerate(ids):
        # Drawing uint8 directly would change the sequence produced by the scalar engine.
        stream[:, j] = generators[index].integers(7, size=length)
    local = np.arange(len(ids))
    for turn, current in enumerate(stream):
        active = ids[local]
        now = current[local].astype(np.int32)
        moves = place(rows[active], now)
        if trace is not None:
            trace[turn, active] = (moves.actions[:, 0] * 10 + moves.actions[:, 1]
                                   + 40 * (now + 7 * (moves.lines + 5 * moves.terminal)))
        rows[active] = moves.rows
        lines[active] += moves.lines
        pieces[active] += 1
        alive[active] = ~moves.terminal
        local = local[~moves.terminal]
        if not len(local):
            break


def opening_digest(place, seeds, length):
    n = len(seeds)
    trace = np.full((length, n), 65535, dtype="<u2")
    advance(place, np.zeros((n, 10), np.uint16), [np.random.default_rng(s) for s in seeds],
            np.ones(n, bool), np.zeros(n, np.int64), np.zeros(n, np.int64), length, trace=trace)
    return sha256(trace.tobytes()).hexdigest()


def play(place, seeds, folder, identity, *, block=16384, on_block=None):
    """Resume only at a block boundary. A block never truncates a game."""
    if not seeds or len(set(seeds)) != len(seeds) or block < 1:
        raise ValueError("distinct seeds and a positive block length are required")
    generators = [np.random.default_rng(seed) for seed in seeds]
    n = len(seeds)
    path = folder / "progress.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (saved["identity"].item() != identity or saved["block"].item() != block
                    or not np.array_equal(saved["seeds"], seeds)):
                raise ValueError("progress belongs to another protocol or model")
            lines, pieces, rows, alive = (saved[k] for k in ("lines", "pieces", "rows", "alive"))
            for gen, state in zip(generators, json.loads(saved["rng"].item()), strict=True):
                gen.bit_generator.state = state
    else:
        lines, pieces = np.zeros(n, np.int64), np.zeros(n, np.int64)
        rows, alive = np.zeros((n, 10), np.uint16), np.ones(n, bool)
    while alive.any():
        advance(place, rows, generators, alive, pieces, lines, block)
        states = json.dumps([r.bit_generator.state for r in generators])
        atomic_write(path, lambda f: np.savez_compressed(
            f, identity=identity, block=block, seeds=seeds, lines=lines, pieces=pieces,
            rows=rows, alive=alive, rng=states))
        if on_block:
            on_block(int(pieces.sum()), int(alive.sum()))
    return [EpisodeResult(s, int(l), int(p), True, False)
            for s, l, p in zip(seeds, lines, pieces, strict=True)]


def main(argv=None):
    spec, protocol_id = read_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--round", choices=tuple(spec["snapshots"]))
    target.add_argument("--paper", choices=list("ABC"), help="use the preprint's 128 seeds and round-1500 policy")
    parser.add_argument("--model", type=Path, help="path to the exact registered snapshot if not bundled")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="directory to create or resume")
    mode.add_argument("--verify-prefix", action="store_true", help="check the first 64 moves of all 128 games")
    args = parser.parse_args(argv)
    if args.paper:
        raw = (ROOT / "results" / "paper" / f"h10-{args.paper}.json").read_bytes()
        spec, protocol_id = json.loads(raw), sha256(raw).hexdigest()
        args.round = "1500"
    digest = spec["snapshots"][args.round]
    try:
        model = frozen_checkpoint(digest, args.model)
        step = FrozenBoardStepper(model, expected_sha256=digest)
        if args.verify_prefix:
            prefix = spec["prefix"] if args.paper else json.loads((DATA / "prefix.json").read_bytes())
            actual = opening_digest(step.place, spec["seeds"], prefix["moves"])
            if actual != prefix["sha256"][args.round]:
                raise ValueError(f"opening trace differs from archived games: {actual}")
            print(f"Round {args.round}: 128 openings matched ({prefix['moves']} moves each).")
            return
        identity = f"{protocol_id}:{digest}"
        with run_lock(args.output / "games", "evaluate"):
            games = play(step.place, spec["seeds"], args.output, identity, block=spec["block"],
                         on_block=lambda n, k: print(f"{n:,} total pieces, {k} active games", flush=True))
            report = {"identity": identity, "round": int(args.round), "summary": summarize(games),
                      "episodes": [asdict(game) for game in games]}
            write_json(args.output / "report.json", report)
            print(json.dumps(report["summary"], indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
