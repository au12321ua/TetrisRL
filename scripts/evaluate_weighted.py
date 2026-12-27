"""Run one batch of independent groups for the P-024 development screen."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetrisrl.experiments.io import write_json
from tetrisrl.experiments.weighted import BLOCK, HEIGHTS, STREAM, ScreeningPolicy, simulate
from tetrisrl.native.heuristic import tetrai_step_batch
from tetrisrl.release import MODEL_DIR, TETRAI, model_index, positive_int, seed_int


def main(argv=None):
    models = model_index()["models"]
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--policy", choices=(*models, TETRAI), default="p024-s101-r1326-avg")
    policy.add_argument("--checkpoint", type=Path, help="Local spatial value network, gamma 0.99")
    parser.add_argument("--height", type=int, choices=HEIGHTS, default=7)
    parser.add_argument("--groups", type=positive_int, help="Independent groups in this batch")
    parser.add_argument("--size", type=positive_int, help="Slots per group")
    parser.add_argument("--steps", type=positive_int, help="Total turns including warm-up")
    parser.add_argument("--warmup", type=seed_int, help="Turns excluded from scoring")
    parser.add_argument("--start", type=seed_int, default=0, help="First group ID")
    parser.add_argument("--seed", type=seed_int, default=242330000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    h = args.height
    groups = args.groups or (1 if h == 20 else 8 if h == 16 else 6)
    size = args.size or (768 if h == 20 else 96)
    steps = args.steps or (768 if h >= 16 else 512)
    warmup = (256 if h >= 16 else 128) if args.warmup is None else args.warmup
    if size < h + 2 or steps % BLOCK or steps <= warmup:
        parser.error("need size >= height + 2, steps divisible by four and 0 <= warmup < steps")
    options = dict(height=h, groups=groups, size=size, steps=steps, seed=args.seed, start=args.start)
    if args.checkpoint is None and args.policy == TETRAI:
        step = tetrai_step_batch
        player = dict(policy=TETRAI, device="cpu")
    else:
        import torch
        torch.set_num_threads(1)
        if args.checkpoint is not None:
            path = args.checkpoint
            digest = sha256(path.read_bytes()).hexdigest()
        else:
            entry = models[args.policy]
            path = MODEL_DIR / entry["file"]
            digest = entry["sha256"]
        step = ScreeningPolicy(path, expected_sha256=digest, device=args.device)
        player = dict(policy="custom" if args.checkpoint else args.policy, sha256=digest,
                      device=str(step.predictor.device), inference="packed_fp32")
    losses = simulate(step, **options)
    rates = losses[warmup:].mean(axis=0)
    report = dict(method="p024-weighted-v1", rules="project_rules_v2", stream_key=STREAM,
                  **player, **options, warmup=warmup, group_rates=rates.tolist(),
                  mean_rate=float(rates.mean()), unresolved=bool((rates == 0).any()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
