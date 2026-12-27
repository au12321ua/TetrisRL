"""冻结 FVI 模型的批量游戏评估。"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import torch

from tetrisrl.learning.fvi.rollout import Predictor, candidate_values, play_games
from tetrisrl.learning.fvi.targets import spatial_target_forward
from tetrisrl.learning.runtime import configure_precision
from tetrisrl.experiments.evaluation import summarize


class CudaGraphForward:
    """Capture the frozen forward pass once per padded input shape."""

    def __init__(self, forward):
        self.forward = forward
        self.graphs = {}

    def __call__(self, *tensors):
        shape = tuple((t.shape, t.dtype) for t in tensors)
        if shape not in self.graphs:
            with torch.cuda.device(tensors[0].device):
                inputs = tuple(torch.zeros_like(t) for t in tensors)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.forward(*inputs)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = self.forward(*inputs)
                self.graphs[shape] = (graph, inputs, outputs)
        graph, inputs, outputs = self.graphs[shape]
        for destination, source in zip(inputs, tensors, strict=True):
            destination.copy_(source)
        graph.replay()
        # The next replay overwrites the graph output.
        return outputs.clone()


class PackedEvaluationPredictor(Predictor):
    """Packed FP32 inference with fixed-block tie correction."""

    def __init__(self, network, device, *, graph=False):
        forward = spatial_target_forward(network, "readout_fp32")
        if graph:
            if torch.device(device).type != "cuda":
                raise ValueError("graph_fp32 requires a CUDA device")
            forward = CudaGraphForward(forward)
        super().__init__(network, device, forward=forward, pad_multiple=64)
        self.reference = Predictor(network, device)
        self.scale = max(1., abs(float(network.target_scale)))

    def correct_roundoff(self, values, planes, terminal, decision_reward, counts):
        counts = counts[counts > 0]
        if not len(counts):
            return
        starts = counts.cumsum() - counts
        scores = decision_reward + self.network.gamma * values
        best = np.maximum.reduceat(scores, starts)
        # Fast readout can reorder near ties through FP32 roundoff.
        # Re-score every candidate on those boards with the fixed-block reference.
        tolerance = 16 * np.finfo(np.float32).eps * np.maximum(self.scale, np.abs(best))
        close = scores >= np.repeat(best - tolerance, counts)
        ambiguous = (np.add.reduceat(close, starts) > 1) & np.logical_or.reduceat(close & ~terminal, starts)
        if ambiguous.any():
            selected = np.repeat(ambiguous, counts)
            values[selected] = candidate_values(self.reference, planes[selected], terminal[selected])


class GraphEvaluationPredictor(PackedEvaluationPredictor):
    def __init__(self, network, device):
        super().__init__(network, device, graph=True)


def evaluate_network(path, seeds, config, device="cuda", batch_games=200, value_errors=False):
    from tetrisrl.learning.fvi.model import load_board_value

    configure_precision()
    network = load_board_value(path, device)
    predictor = Predictor(network, device)
    episodes, _, timing = play_games(predictor, seeds, config, batch_games=batch_games, value_errors=value_errors)
    return {"model_file": str(path), "model_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "network": network.spec(), "summary": summarize(episodes),
            "episodes": [asdict(e) for e in episodes], "rollout": timing}
