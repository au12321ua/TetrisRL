"""Evaluate the release checkpoint and tetr-ai on matching iid piece seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import multiprocessing
import os
from pathlib import Path
from subprocess import CalledProcessError
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tetrisrl.release import (
    TETRAI, add_policy_argument, load_policy, policy_sources, positive_int, release_config, seed_int,
)
from tetrisrl.experiments.config import play_episode
from tetrisrl.experiments.evaluation import summarize
from tetrisrl.experiments.io import write_json


@dataclass(frozen=True)
class Preset:
    height: int
    seed: int
    episodes: int
    max_pieces: int
    batch_games: int
    workers: int
    comparison_model: str | None = None


RELEASE_MODEL = "p013-s101-r1200-avg"  # checkpoint behind the published results
PRESETS = {
    "quick": Preset(10, 900100, 2, 128, 2, 1),
    "h10": Preset(10, 140000000, 128, 300_000, 128, 5, RELEASE_MODEL),
    "h20": Preset(20, 140001000, 100, 100_000, 100, 5, RELEASE_MODEL),
    "h20-long": Preset(20, 140001000, 10, 30_000_000, 10, 5, RELEASE_MODEL),
}


def evaluate_baseline(policy, seeds, config, workers):
    from tetrisrl.native.heuristic import load_native, play_episode_native

    try:
        native = os.name == "posix" and load_native() is not None
    except (RuntimeError, CalledProcessError, OSError):
        native = False
    play = play_episode_native if native else play_episode
    backend = "native" if native else "python"

    policies = [policy] * len(seeds)
    configs = [config] * len(seeds)
    if workers == 1 or len(seeds) == 1:
        return list(map(play, policies, seeds, configs)), backend
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(seeds)), mp_context=context) as executor:
        return list(executor.map(play, policies, seeds, configs)), backend


def evaluate_policy(name, seeds, config, *, device, batch_games, workers, checkpoint=None):
    policy, details = load_policy(name, device, checkpoint=checkpoint)
    started = perf_counter()
    if name == TETRAI:
        episodes, backend = evaluate_baseline(policy, seeds, config, workers)
        details["backend"] = backend
        details["device"] = "cpu"
        rollout = {"steps": sum(episode.pieces for episode in episodes)}
    else:
        from tetrisrl.learning.fvi.rollout import play_games

        episodes, _, rollout = play_games(
            policy.predictor, seeds, config, batch_games=batch_games, backend=policy.backend,
        )
    rollout["elapsed_seconds"] = perf_counter() - started
    return {
        "policy": details,
        "summary": summarize(episodes),
        "episodes": [asdict(episode) for episode in episodes],
        "rollout": rollout,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With --policy both, h10, h20 and h20-long use round 1200. The quick preset uses the recommended model.",
    )
    add_policy_argument(parser, default="both")
    parser.add_argument("--preset", choices=PRESETS, default="quick",
                        help="Use a short CPU run or a protocol from a published result.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Checkpoint inference device (default: cpu).")
    parser.add_argument("--height", type=positive_int, help="Override the preset board height.")
    parser.add_argument("--seed", type=seed_int, help="Override the first piece seed.")
    parser.add_argument("--episodes", type=positive_int, help="Override the number of consecutive seeds.")
    parser.add_argument("--max-pieces", type=positive_int, help="Override the piece limit per episode.")
    parser.add_argument("--batch-games", type=positive_int, help="Override simultaneous checkpoint episodes.")
    parser.add_argument("--workers", type=positive_int, help="Override CPU workers for tetr-ai.")
    parser.add_argument("--output", type=Path, help="Write the JSON report with per-seed outcomes.")
    args = parser.parse_args(argv)

    preset = PRESETS[args.preset]
    height = args.height or preset.height
    max_pieces = args.max_pieces or preset.max_pieces
    try:
        config = release_config(height, max_pieces)
    except ValueError as exc:
        parser.error(str(exc))
    first_seed = preset.seed if args.seed is None else args.seed
    seeds = list(range(first_seed, first_seed + (args.episodes or preset.episodes)))
    batch_games = args.batch_games or preset.batch_games
    workers = args.workers or preset.workers
    report = {
        "schema_version": 1,
        "preset": args.preset,
        "config": asdict(config),
        "information": "visible_board_and_current_piece_only",
        "actions": "top_drop",
        "seeds": seeds,
        "batch_games": batch_games,
        "workers": workers,
        "policies": {},
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Board {config.width}x{height}, {config.rules}, {config.randomizer}, "
          f"{len(seeds):,} episodes per policy, up to {max_pieces:,} pieces each.")
    for name, checkpoint in policy_sources(args, comparison_model=preset.comparison_model):
        print(f"Running {name}...", flush=True)
        try:
            result = evaluate_policy(
                name, seeds, config, device=args.device, batch_games=batch_games, workers=workers,
                checkpoint=checkpoint,
            )
        except (ValueError, FileNotFoundError) as exc:
            parser.exit(2, f"{parser.prog}: {exc}\n")
        report["policies"][name] = result
        summary = result["summary"]
        standard_error = summary["lines_se"]
        error = f" ± {standard_error:,.2f} SE" if standard_error is not None else " (SE unavailable)"
        print(f"  Mean lines {summary['lines_mean']:,.2f}{error}, "
              f"median {summary['lines_median']:,.1f}, "
              f"truncated {summary['truncated_count']}/{summary['episodes']} "
              f"({summary['truncated_fraction']:.1%}), "
              f"{result['rollout']['elapsed_seconds']:,.2f} s.", flush=True)
    if args.output:
        write_json(args.output, report)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
