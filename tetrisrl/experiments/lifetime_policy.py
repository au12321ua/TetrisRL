"""One-step policy adapters for the frozen evaluations."""

from hashlib import sha256
from typing import NamedTuple

import numpy as np

from tetrisrl.experiments.lifetime_library import HEIGHT, WIDTH
from tetrisrl.experiments.lifetime_streams import P013_SHA256
from tetrisrl.game.engine import PIECE_NAMES
from tetrisrl.game.rules import PROJECT_RULES


class Placements(NamedTuple):
    rows: np.ndarray
    terminal: np.ndarray
    actions: np.ndarray
    lines: np.ndarray


def _step_inputs(rows, pieces, heights):
    rows, pieces = np.asarray(rows), np.asarray(pieces)
    if rows.ndim != 2 or rows.shape[1] not in heights or pieces.shape != (len(rows),):
        raise ValueError(f"expected board heights in {heights} and one current piece per board")
    if rows.dtype.kind not in "iu" or pieces.dtype.kind not in "iu":
        raise ValueError("rows and pieces must contain integers")
    if (np.any(rows < 0) or np.any(rows >= 1 << WIDTH)
            or np.any(pieces < 0) or np.any(pieces >= len(PIECE_NAMES))):
        raise ValueError("rows or pieces are outside the width-10 board encoding")
    return np.ascontiguousarray(rows, dtype=np.uint16), np.ascontiguousarray(pieces, dtype=np.int32)


def _first_maxima(scores, counts):
    """Pick the first largest score within each candidate group."""
    starts = counts.cumsum() - counts
    maxima = np.maximum.reduceat(scores, starts)
    indices = np.arange(len(scores))
    return np.minimum.reduceat(np.where(scores == np.repeat(maxima, counts), indices, len(scores)),
                               starts)


class FrozenBoardStepper:
    """Batch the frozen policy's greedy actions using only the board and current piece."""

    heights = (10, HEIGHT)

    def __init__(self, model_path, *, expected_sha256, device="cuda"):
        if sha256(model_path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("checkpoint SHA-256 does not match the evaluation protocol")
        from tetrisrl.learning.fvi.model import load_board_value
        from tetrisrl.learning.runtime import configure_precision, resolve_device

        device = resolve_device(device)
        configure_precision()
        network = load_board_value(model_path, device)
        if (network.rules, network.width, network.gamma) != (PROJECT_RULES, WIDTH, 0.99):
            raise ValueError("checkpoint settings differ from the evaluation protocol")
        self.predictor = self._predictor(network, device)

    @staticmethod
    def _predictor(network, device):
        from tetrisrl.learning.fvi.evaluation import GraphEvaluationPredictor
        return GraphEvaluationPredictor(network, device)

    def __call__(self, rows, pieces):
        result = self.place(rows, pieces)
        return result.rows, result.terminal

    def place(self, rows, pieces):
        from tetrisrl.learning.fvi.rollout import candidate_values
        from tetrisrl.native.candidates import MAX_PER_BOARD, _generate_native

        rows, pieces = _step_inputs(rows, pieces, self.heights)
        if not len(rows):
            return Placements(rows, np.empty(0, bool), np.empty((0, 2), np.int32),
                              np.empty(0, np.int32))

        planes, actions, lines, counts, terminal = _generate_native(
            rows, pieces, WIDTH, PROJECT_RULES, len(rows) * MAX_PER_BOARD
        )
        rewards = lines.astype(np.float32)
        values = candidate_values(self.predictor, planes, terminal)
        self.predictor.correct_roundoff(values, planes, terminal, rewards, counts)
        scores = rewards + self.predictor.network.gamma * values
        if not np.isfinite(scores).all():
            raise ValueError("live game requires finite legal action scores")
        # In v2, hidden spawns yield legal straight-drop candidates on every board.
        index = _first_maxima(scores, counts)
        return Placements(planes[index, 0], terminal[index], actions[index], lines[index])


class P013Stepper(FrozenBoardStepper):
    """The original frozen network supplies the independent recovery training positions."""

    def __init__(self, model_path):
        super().__init__(model_path, expected_sha256=P013_SHA256)
