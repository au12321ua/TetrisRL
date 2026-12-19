import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from scripts import evaluate, play
from tetrisrl import release as _release_policies
from tetrisrl.experiments.config import EpisodeResult
from tetrisrl.game.engine import Tetris
from tetrisrl.learning.fvi.rollout import play_games
from tetrisrl.native.candidates import generate_candidates


P013 = "p013-s101-r1200-avg"
P020 = "p020-s101-r1500-avg"
TETRAI = "tetr-ai-v2"


def trajectories(games, policies, limit):
    frames = [[] for _ in games]
    while any(play.active(game, limit) for game in games):
        advance = [play.active(game, limit) for game in games]
        play.advance(games, policies, limit)
        for frame, game, advanced in zip(frames, games, advance, strict=True):
            if advanced:
                frame.append((game.rows.copy(), game.last_placement.copy(), game.lines, game.game_over))
    return frames


@pytest.mark.parametrize("name", list(_release_policies.model_index()["models"]))
def test_watch_and_batched_evaluation_agree(name):
    config = _release_policies.release_config(10, 21)
    seeds = (900100, 900101)
    model = _release_policies.load_policy(name, "cpu")[0]
    displayed = {seed: trajectories(play.new_games(config, seed, 1), [model], config.max_pieces)[0]
                 for seed in seeds}
    evaluated = {seed: [] for seed in seeds}

    def capture(seed, game, *_):
        evaluated[seed].append((game.rows.copy(), game.last_placement.copy(), game.lines, game.game_over))

    play_games(model.predictor, seeds, config, batch_games=2, backend=model.backend, on_step=capture)
    assert displayed == evaluated


@pytest.mark.parametrize("name", [P013, P020, TETRAI])
def test_policies_ignore_game_preview_and_rng(name):
    config = _release_policies.release_config(10, 3)
    game = play.new_games(config, 900100, 1)[0]
    policy = _release_policies.load_policy(name, "cpu")[0]

    class PositionOnly:
        def __getattr__(self, key):
            if key in {"next_piece", "_bag", "rng"}:
                pytest.fail(f"{name} queried private game information: {key}")
            return getattr(game, key)

    assert policy.act(PositionOnly()) == policy.act(game)


def test_all_terminal_candidates_use_only_immediate_reward_in_watch_and_evaluation():
    rows = [1022] * 10
    config = _release_policies.release_config(10, 1)
    seed = 1
    game = Tetris(10, 10, seed, config.randomizer, config.rules, rows=rows)
    _, actions, lines, _, terminal = generate_candidates([game], "python", with_terminal=True)
    assert np.all(terminal)

    class NoFuturePrediction:
        network = SimpleNamespace(rules=config.rules, gamma=0.99)

        def values(self, planes):
            pytest.fail("a terminating candidate has no future value")

    predictor = NoFuturePrediction()
    watched = _release_policies.NetworkPolicy(predictor, "python").act(game)
    chosen = []

    def capture(_seed, state, *_):
        chosen.append((state.last_placement["rot"], state.last_placement["x"]))

    episodes, _, _ = play_games(predictor, [seed], config, backend="python", start_rows=rows, on_step=capture)
    assert chosen == [watched]
    assert watched == tuple(actions[lines.argmax()])
    assert episodes == [EpisodeResult(seed, int(lines.max()), 1, True, False)]


def test_evaluation_cli_fixes_historical_model_when_recommendation_changes(monkeypatch, tmp_path):
    registry = {"recommended": "future-model", "models": {P013: {}, "future-model": {}}}
    monkeypatch.setattr(_release_policies, "model_index", lambda: registry)

    def fake_evaluate(name, seeds, config, **kwargs):
        return {"summary": {"lines_mean": 0, "lines_se": None, "lines_median": 0,
                            "truncated_fraction": 1, "truncated_count": 1, "episodes": 1},
                "rollout": {"elapsed_seconds": 0}}

    monkeypatch.setattr(evaluate, "evaluate_policy", fake_evaluate)
    for preset in evaluate.PRESETS:
        output = tmp_path / preset / "new" / "report.json"
        evaluate.main(["--preset", preset, "--episodes", "1", "--output", str(output)])
        report = json.loads(output.read_text(encoding="utf-8"))
        assert list(report["policies"]) == ["future-model" if preset == "quick" else P013, TETRAI]
        assert report["config"]["rules"] == "project_rules_v2"
        assert report["config"]["randomizer"] == "iid"
        assert report["information"] == "visible_board_and_current_piece_only"


def test_paired_gif_preserves_seed_and_continues_after_one_early_top_out(tmp_path):
    config = _release_policies.release_config(10, 12)
    seed = 900100
    games = play.new_games(config, seed, 2)
    baseline = _release_policies.load_policy(TETRAI, "cpu")[0]
    prior = []

    class EarlyTopOut:
        def act(self, game):
            prior.append(game.piece)
            return 0, 0

    below_cap = []

    class KeepPlaying:
        def act(self, game):
            below_cap.append(game.piece)
            return baseline.act(game)

    display = play.GameDisplay((P013, TETRAI), config.height, seed, config.max_pieces)
    output = tmp_path / "new" / "game.gif"
    play.save_gif(output, display, games, (EarlyTopOut(), KeepPlaying()), config.max_pieces, 10)
    assert games[0].game_over
    assert (games[1].pieces, games[1].game_over) == (12, False)
    assert prior == below_cap[:len(prior)]
    assert len(prior) < len(below_cap)
    with Image.open(output) as gif:
        assert gif.n_frames == 13
        gif.seek(gif.n_frames - 1)
        assert gif.info["duration"] == 1600


def test_evaluate_and_play_custom_checkpoint(tmp_path):
    checkpoint = tmp_path / "average-000001.pt"
    shutil.copyfile(_release_policies.MODEL_DIR / f"{P013}.pt", checkpoint)
    eval_path = tmp_path / "eval" / "summary.json"
    evaluate.main(["--checkpoint", str(checkpoint), "--episodes", "1",
                   "--max-pieces", "2", "--output", str(eval_path)])
    document = json.loads(eval_path.read_text(encoding="utf-8"))
    result = document["policies"]["custom-checkpoint"]
    assert result["policy"]["model_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert result["episodes"][0]["pieces"] == 2
    assert result["summary"]["lines_se"] is None
    gif_path = tmp_path / "play" / "game.gif"
    play.main(["--checkpoint", str(checkpoint), "--max-pieces", "2", "--gif", str(gif_path)])
    assert gif_path.is_file()
    with pytest.raises(SystemExit, match="2"):
        play.main(["--checkpoint", str(checkpoint), "--policy", TETRAI])
