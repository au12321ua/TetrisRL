"""Train the value network, fork a recovery run, or resume a full training checkpoint."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetrisrl.experiments.config import GameConfig
from tetrisrl.learning.fvi.checkpoints import checkpoint_metadata, sha256_file
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.model import OPPORTUNITY_ARCH
from tetrisrl.learning.fvi.trainer import train_fvi
from tetrisrl.learning.runtime import resolve_device
from tetrisrl.native.candidates import native_available


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--config", type=Path, help="JSON training settings (default: configs/p013.json)")
    run.add_argument("--smoke", action="store_true", help="train for two tiny rounds on the CPU using separate seeds")
    run.add_argument("--resume", type=Path, help="resume a full checkpoint, latest.json, or run.checkpoints directory")
    run.add_argument("--fork-from", type=Path, help="fork an ordinary full checkpoint into a new recovery run")
    parser.add_argument("--restart", choices=("ordinary", "simple", "deep", "p024", "wide"),
                        help="protocol for --fork-from (default: deep, p024 uses ten recovery slots, wide uses twelve)")
    parser.add_argument("--gate-starts", type=Path, help="override the bundled training-only NPZ for a fork")
    parser.add_argument("--gate-slots", type=int, help="number of recovery slots at height 20 (wide: 6, others: 4)")
    parser.add_argument("--gate-cap", type=int, help="maximum moves in a recovery segment (default: 256)")
    parser.add_argument("--output-dir", type=Path, help="directory for the report, checkpoints, and model snapshots")
    parser.add_argument("--rounds", type=int, help="cumulative round limit (wide fork: 900 more rounds, others: 300)")
    parser.add_argument("--device", help="override the configured device (cpu, cuda, cuda:N, or auto)")
    parser.add_argument("--tensorboard", action="store_true", help="write TensorBoard logs under the output directory")
    parser.add_argument("--checkpoint-seconds", type=float, default=300,
                        help="minimum time between full checkpoints; 0 saves only on exit (default: 300)")
    args = parser.parse_args(argv)

    try:
        if args.restart and not args.fork_from:
            raise ValueError("--restart requires --fork-from")
        if args.restart == "ordinary" and any(x is not None for x in (args.gate_starts, args.gate_slots, args.gate_cap)):
            raise ValueError("ordinary training does not use gate settings")
        if not args.fork_from and any(x is not None for x in (args.gate_starts, args.gate_slots, args.gate_cap)):
            raise ValueError("--gate-starts, --gate-slots and --gate-cap require --fork-from")
        if args.resume or args.fork_from:
            checkpoint, saved = checkpoint_metadata(args.resume or args.fork_from)
            training = saved["training"].copy()
            if args.fork_from:
                args.fork_from = checkpoint
                if args.output_dir is None or args.output_dir.resolve() == Path(saved["output"]).parent:
                    raise ValueError("a fork requires a new --output-dir")
                output = args.output_dir / "run.json"
                filename = {"simple": "simple.json", "ordinary": "ordinary.json",
                            "p024": "p024-mixed.json", "wide": "wide-mixed.json"}.get(args.restart, "p020.json")
                recovery = json.loads((ROOT / "configs" / filename).read_text(encoding="utf-8"))
                training["rounds"] = saved["round"] + recovery["rounds"] - recovery["parent_round"]
                if args.restart == "wide":
                    if str(training.get("token_width")) not in recovery["parent_configs"]:
                        raise ValueError("--restart wide requires a 128D or 256D checkpoint")
                    mid = ROOT / recovery["gate_mid_starts"]
                    if sha256_file(mid) != recovery["gate_mid_starts_sha256"]:
                        raise ValueError("bundled middle gate starts SHA-256 mismatch")
                    training["gate_mid_starts"] = str(mid.resolve())
                if args.restart in ("p024", "wide"):
                    if training["arch"] != OPPORTUNITY_ARCH:
                        raise ValueError(f"--restart {args.restart} requires an ordinary spatial_geom10q checkpoint")
                    pools = ROOT / recovery["gate_multi_starts"]
                    for height, expected in recovery["gate_multi_starts_sha256"].items():
                        if sha256_file(pools / f"h{height}.npz") != expected:
                            raise ValueError(f"bundled height-{height} gate starts SHA-256 mismatch")
                    training["gate_multi_starts"] = str(pools.resolve())
                if args.restart != "ordinary":
                    starts = args.gate_starts or ROOT / recovery["gate_starts"]
                    if not args.gate_starts and sha256_file(starts) != recovery["gate_starts_sha256"]:
                        raise ValueError("bundled gate starts SHA-256 mismatch")
                    if args.gate_starts and args.restart:
                        import numpy as np
                        with np.load(starts, allow_pickle=False) as library:
                            if ("restart_level" in library) != (args.restart == "simple"):
                                raise ValueError("gate starts do not match --restart")
                    training["gate_starts"] = str(starts.resolve())
                    for key in ("gate_slots", "gate_cap"):
                        override = getattr(args, key)
                        training[key] = recovery[key] if override is None else override
                if (args.rounds if args.rounds is not None else training["rounds"]) <= saved["round"]:
                    raise ValueError("a fork must advance beyond the parent round")
            else:
                args.resume = checkpoint
                output = Path(saved["output"])
                if args.output_dir is not None and args.output_dir.resolve() != output.parent:
                    raise ValueError("resume must use the original output directory")
            settings = FVIConfig(**training)
            game = GameConfig(**saved["config"])
            configured_device = saved.get("device", "cuda")
        else:
            name = "p013-smoke" if args.smoke else "p013"
            config = args.config or ROOT / "configs" / f"{name}.json"
            document = json.loads(config.read_text(encoding="utf-8"))
            if "parent_round" in document or "gate_starts" in document:
                raise ValueError("use --fork-from with the full parent checkpoint to start recovery training")
            settings = FVIConfig(**document["training"])
            game = GameConfig(**document["game"])
            configured_device = document["device"]
            directory = args.output_dir or Path("out") / "train" / ("smoke" if args.smoke else config.stem)
            output = directory / "run.json"
        if args.rounds is not None and args.rounds != settings.rounds:
            settings = replace(settings, rounds=args.rounds)
        args.device = resolve_device(args.device or configured_device)
        if settings.target_forward == "readout_fp16" and args.device.type != "cuda":
            raise ValueError("readout_fp16 requires CUDA; use --smoke for a CPU test")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    return args, settings, game, output.resolve()


def main(argv=None):
    args, settings, game, output = parse_args(argv)
    if args.device.type == "cuda" and settings.piece_target == "iid_tetrai8" and not native_available():
        raise SystemExit("CUDA training with iid_tetrai8 requires a working g++ compiler for native candidate scoring")
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise SystemExit("--tensorboard requires the tensorboard package") from error
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    def start(completed):
        nonlocal writer
        if args.tensorboard:
            writer = SummaryWriter(output.parent / "tensorboard",
                                   purge_step=completed + 1 if args.resume else None)

    def progress(entry):
        if writer is not None:
            for key in ("epsilon", "learning_rate", "batch_size", "lines_per_piece",
                        "games_finished", "train_lines_mean", "target_mean", "target_std", "loss",
                        "buffer", "transitions", "targets_computed", "rollout_seconds"):
                if entry.get(key) is not None:
                    writer.add_scalar(f"train/{key}", entry[key], entry["round"])
            for key, value in entry["seconds"].items():
                writer.add_scalar(f"seconds/{key}", value, entry["round"])
        print(f"round {entry['round']:5d}  loss={entry['loss']:.4f}  "
              f"buffer={entry['buffer']}  lines/piece={entry['lines_per_piece']:.4f}", flush=True)

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        report = train_fvi(settings, game, output, device=args.device, on_round=progress,
                           resume=args.resume, fork_from=args.fork_from, checkpoint_seconds=args.checkpoint_seconds,
                           on_start=start, stop_requested=lambda: stopped)
    finally:
        if writer is not None:
            writer.close()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    print(f"Report: {output}")
    print(f"Checkpoint: {report['checkpoint']['path']}", flush=True)
    return report


if __name__ == "__main__":
    main()
