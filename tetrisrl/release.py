"""Policy discovery and scoring shared by the public play and evaluation commands."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from tetrisrl.baselines.tetrai import TetrAiPolicy
from tetrisrl.experiments.config import GameConfig
from tetrisrl.game.rules import PROJECT_RULES

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
TETRAI = "tetr-ai-v2"
CUSTOM_CHECKPOINT = "custom-checkpoint"
CPU_BLOCK = 64


def model_index():
    return json.loads((MODEL_DIR / "index.json").read_text(encoding="utf-8"))


def frozen_checkpoint(expected_sha256, path=None):
    """Resolve an evaluation by digest, independently of the current recommendation."""
    if path is None:
        for entry in model_index()["models"].values():
            if entry["sha256"] == expected_sha256:
                path = MODEL_DIR / entry["file"]
                break
        else:
            raise ValueError(f"checkpoint {expected_sha256} is not bundled. Supply its path with --model")
    if sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch for {path.name}")
    return path


def add_policy_argument(parser, *, default):
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--policy",
        choices=(*model_index()["models"], TETRAI, "both"),
        default=default,
        help="A registered checkpoint, tetr-ai-v2, or a head-to-head comparison (both).",
    )
    source.add_argument("--checkpoint", type=Path, help="Load a local FVI checkpoint produced by training.")


def selected_policies(selection, *, comparison_model=None):
    if selection == "both":
        return comparison_model or model_index()["recommended"], TETRAI
    return (selection,)


def policy_sources(args, *, comparison_model=None):
    if args.checkpoint is not None:
        return ((CUSTOM_CHECKPOINT, args.checkpoint),)
    return tuple((name, None) for name in selected_policies(args.policy, comparison_model=comparison_model))


def positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def seed_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from None
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def release_config(height, max_pieces):
    if not 1 <= height <= 32:
        raise ValueError("height must be in 1..32")
    return GameConfig(height=height, width=10, randomizer="iid", max_pieces=max_pieces, rules=PROJECT_RULES)


@dataclass(frozen=True)
class NetworkPolicy:
    predictor: object
    backend: str

    def act(self, game):
        from tetrisrl.learning.fvi.rollout import candidate_values
        from tetrisrl.native.candidates import generate_candidates

        planes, actions, lines, _, terminal = generate_candidates([game], self.backend, with_terminal=True)
        values = candidate_values(self.predictor, planes, terminal)
        scores = lines.astype(values.dtype) + self.predictor.network.gamma * values
        if not len(scores) or not np.isfinite(scores).all():
            raise ValueError("live game requires finite legal action scores")
        return tuple(map(int, actions[scores.argmax()]))


def load_policy(name, device, *, checkpoint=None):
    if name == TETRAI:
        policy = TetrAiPolicy()
        return policy, policy.document()

    import torch
    from tetrisrl.learning.fvi.model import load_board_value, predict_values
    from tetrisrl.learning.fvi.rollout import Predictor, default_backend
    from tetrisrl.learning.runtime import configure_precision, resolve_device

    selected_device = resolve_device(device)
    if checkpoint is None:
        entry = model_index()["models"][name]
        path = MODEL_DIR / entry["file"]
        display_path = path.relative_to(ROOT)
    else:
        path = checkpoint.resolve()
        display_path = path
    digest = sha256(path.read_bytes()).hexdigest()
    if checkpoint is None and digest != entry["sha256"]:
        raise ValueError(f"checkpoint SHA-256 mismatch for {path.name}")
    configure_precision()
    if selected_device.type == "cpu":
        torch.set_num_threads(1)
    network = load_board_value(path, selected_device)
    if network.rules != PROJECT_RULES or network.width != 10:
        raise ValueError(f"{name} must use width 10 and {PROJECT_RULES}")

    class CpuPredictor:
        # Compact fixed blocks use the same forward pass and tie-breaking as rollout.
        # Holding the shape fixed also keeps CPU watch and batch evaluation comparable.
        def __init__(self, network):
            self.network = network

        def values(self, planes):
            tensor = torch.from_numpy(planes.astype("int16"))
            return predict_values(self.network, tensor, block=CPU_BLOCK).float().numpy()

    cpu = selected_device.type == "cpu"
    predictor = CpuPredictor(network) if cpu else Predictor(network, selected_device)
    backend = default_backend() if os.name == "posix" else "python"
    return NetworkPolicy(predictor, backend), {
        "model_file": str(display_path),
        "model_sha256": digest,
        "network": network.spec(),
        "inference": "cpu-fp32-block64" if cpu else "reference-fp32-block1024",
        "device": str(selected_device),
        "candidate_backend": backend,
    }
