"""冻结 FVI 模型的批量游戏评估。"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
from tetrisrl.learning.fvi.rollout import Predictor, play_games
from tetrisrl.learning.runtime import configure_precision
from tetrisrl.experiments.evaluation import summarize


def evaluate_network(path, seeds, config, device="cuda", batch_games=200, value_errors=False):
    from tetrisrl.learning.fvi.model import load_board_value

    configure_precision()
    network = load_board_value(path, device)
    predictor = Predictor(network, device)
    episodes, _, timing = play_games(predictor, seeds, config, batch_games=batch_games, value_errors=value_errors)
    return {"model_file": str(path), "model_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "network": network.spec(), "summary": summarize(episodes),
            "episodes": [asdict(e) for e in episodes], "rollout": timing}
