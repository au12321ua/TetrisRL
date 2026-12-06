"""引擎的 Gymnasium 适配层；自写训练也可以直接调用引擎。

- 动作：落点级。action = rot * width + x，共 4 * width 个；不合法的动作用 info["action_mask"] 标出。
- 观测：{"board": 0/1 棋盘, "piece": 当前方块}；仅 preview=True 时包含 "next"。
- 奖励：本步消行数（0~4）。之后可以在外面包一层改奖励，这里保持最朴素。
- 结束：新方块出不来 -> terminated；达到 max_pieces -> truncated（防止强 AI 一局跑不完）。
- reset 前及一局结束后禁止 step；类型/范围错误报 ValueError，mask 标为非法的落点结束本局。
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tetrisrl.game.engine import Tetris
from tetrisrl.game.rules import LEGACY_RULES


class TetrisEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, height=20, width=10, max_pieces: int | None = None, render_mode=None,
                 randomizer="7bag", preview: bool = False, rules=LEGACY_RULES):
        if max_pieces is not None and (isinstance(max_pieces, bool) or
                                      not isinstance(max_pieces, (int, np.integer)) or max_pieces <= 0):
            raise ValueError("max_pieces must be a positive integer or None")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")
        self.game = Tetris(height, width, randomizer=randomizer, rules=rules)
        self.max_pieces = int(max_pieces) if max_pieces is not None else None
        self.render_mode = render_mode
        self.preview = preview
        self.action_space = spaces.Discrete(4 * width)
        self.observation_space = spaces.Dict(
            {
                "board": spaces.MultiBinary((height, width)),
                "piece": spaces.Discrete(7),
            }
        )
        if preview:
            self.observation_space["next"] = spaces.Discrete(7)
        self._viewer = None
        self._needs_reset = True
        self._terminated = False

    # ------------------------------------------------------------------
    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self._terminated:
            return mask
        for rot, x in self.game.legal_placements():
            mask[rot * self.game.width + x] = True
        return mask

    def decode(self, action: int) -> tuple[int, int]:
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"action must be an integer in [0, {self.action_space.n})")
        return divmod(int(action), self.game.width)

    def _obs(self):
        g = self.game
        obs = {"board": (g.board > 0).astype(np.int8), "piece": g.piece}
        if self.preview:
            obs["next"] = g.next_piece
        return obs

    def _info(self):
        g = self.game
        return {"lines": g.lines, "pieces": g.pieces, "score": g.score, "action_mask": self.action_mask(),
                "rules": g.rules, "end_reason": g.end_reason,
                "last_placement": dict(g.last_placement) if g.last_placement else None,
                "overflow_rows": [list(row) for row in g.overflow_rows]}

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # 显式种子直接传给引擎，使两种接口看到相同的方块序列；None 延续引擎 RNG。
        self.game.reset(seed=seed)
        self._terminated = self.game.game_over
        self._needs_reset = self._terminated
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("call reset() before step(), and after an episode ends")
        rot, x = self.decode(action)
        if self.game.drop_row(rot, x) is None:
            # 不合法动作：直接结束本局，并在 info 里标记。正常的智能体应当用 action_mask 避开。
            self._terminated = self._needs_reset = True
            info = self._info() | {"illegal_action": True}
            return self._obs(), 0.0, True, False, info
        n = self.game.place(rot, x)
        terminated = self.game.game_over
        truncated = self.max_pieces is not None and self.game.pieces >= self.max_pieces and not terminated
        self._terminated = terminated
        self._needs_reset = terminated or truncated
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(n), terminated, truncated, self._info()

    def render(self):
        from tetrisrl.game.render import PygameViewer, render_rgb

        if self.render_mode == "rgb_array":
            return render_rgb(self.game, show_current=False)
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = PygameViewer(self.game)
            self._viewer.pg.event.pump()
            self._viewer.draw(self.game)
            self._viewer.pg.time.wait(1000 // self.metadata["render_fps"])

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
