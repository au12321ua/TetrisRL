"""共享实验设定与直接调用引擎的单局循环；不要求智能体经过 Gym。"""

from __future__ import annotations

from dataclasses import dataclass

from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import LEGACY_RULES, RULES, validate_rules


@dataclass(frozen=True)
class GameConfig:
    height: int = 10
    width: int = 10
    randomizer: str = "iid"
    max_pieces: int | None = 300_000
    rules: str = LEGACY_RULES

    def __post_init__(self):
        validate_rules(self.rules)
        for name in ("height", "width", "max_pieces"):
            value = getattr(self, name)
            if name == "max_pieces" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.randomizer not in ("iid", "7bag"):
            raise ValueError("randomizer must be 'iid' or '7bag'")


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    lines: int
    pieces: int
    terminated: bool
    truncated: bool


def play_episode(agent, seed: int, config: GameConfig, on_step=None) -> EpisodeResult:
    """agent.act(game) -> (rot, x)。智能体应遵守实验的信息限制，不读取 next_piece/RNG。"""
    game = Tetris(config.height, config.width, seed=seed, randomizer=config.randomizer, rules=config.rules)
    while not game.game_over and (config.max_pieces is None or game.pieces < config.max_pieces):
        game.place(*agent.act(game))
        if on_step:
            on_step(game)
    return EpisodeResult(seed, game.lines, game.pieces, game.game_over, not game.game_over)


def add_game_arguments(parser):
    """统计、观看和评估脚本共用开发设定；引擎本身仍保留传统 20×10/7bag 默认值。"""
    defaults = GameConfig()
    parser.add_argument("--height", type=int, default=defaults.height)
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--randomizer", choices=("iid", "7bag"), default=defaults.randomizer)
    parser.add_argument("--max-pieces", type=int, default=defaults.max_pieces)
    parser.add_argument("--rules", choices=RULES, default=defaults.rules)


def config_from_args(args) -> GameConfig:
    return GameConfig(args.height, args.width, args.randomizer, args.max_pieces,
                      getattr(args, "rules", LEGACY_RULES))
