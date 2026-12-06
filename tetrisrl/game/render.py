"""渲染：rgb_array 用纯 numpy 画（快，可录 GIF），human 模式用 pygame 显示同一张图。"""

from __future__ import annotations

import numpy as np

from tetrisrl.game.engine import ROTATIONS, Tetris

CELL = 24
SIDE = 6 * CELL  # 右侧信息栏宽度

COLORS = np.array(
    [
        (20, 20, 28),  # 空
        (0, 200, 220),  # I
        (230, 200, 0),  # O
        (160, 60, 200),  # T
        (60, 200, 80),  # S
        (220, 60, 60),  # Z
        (50, 90, 220),  # J
        (240, 140, 30),  # L
    ],
    dtype=np.uint8,
)


def render_rgb(game: Tetris, show_current: bool = True) -> np.ndarray:
    h, w = game.height, game.width
    grid = game.board.astype(np.int64)
    ghost = np.zeros_like(grid, dtype=bool)
    if show_current and not game.game_over:
        cells = ROTATIONS[game.piece][game.rot]
        gy = game.ghost_row()
        for r, c in cells:
            if 0 <= r + gy < h and 0 <= c + game.x < w:
                ghost[r + gy, c + game.x] = True
        grid = grid.copy()
        for r, c in cells:
            if 0 <= r + game.y < h and 0 <= c + game.x < w:
                grid[r + game.y, c + game.x] = game.piece + 1

    img = COLORS[grid]  # (h, w, 3)
    img[ghost & (grid == 0)] = (70, 70, 90)
    img = img.repeat(CELL, 0).repeat(CELL, 1)
    img[::CELL, :] = img[::CELL, :] // 2  # 网格线
    img[:, ::CELL] = img[:, ::CELL] // 2

    side = np.full((h * CELL, SIDE, 3), 40, dtype=np.uint8)
    # 预览下一块
    for r, c in ROTATIONS[game.next_piece][0]:
        y0, x0 = (1 + r) * CELL, (1 + c) * CELL
        side[y0 + 1 : y0 + CELL, x0 + 1 : x0 + CELL] = COLORS[game.next_piece + 1]
    return np.concatenate([img, side], axis=1)


class PygameViewer:
    def __init__(self, game: Tetris, title: str = "Tetris"):
        import pygame

        self.pg = pygame
        pygame.init()
        self.size = (game.width * CELL + SIDE, game.height * CELL)
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont(None, 24)

    def draw(self, game: Tetris, extra: str = ""):
        pg = self.pg
        frame = render_rgb(game)
        surf = pg.surfarray.make_surface(frame.swapaxes(0, 1))
        self.screen.blit(surf, (0, 0))
        x0 = game.width * CELL + 8
        lines = ["NEXT", "", "", "", f"lines  {game.lines}", f"pieces {game.pieces}", f"score  {game.score}"]
        lines += extra.split("\n") if extra else []
        if game.game_over:
            lines += ["", "GAME OVER", "R: restart"]
        for i, t in enumerate(lines):
            if t:
                self.screen.blit(self.font.render(t, True, (230, 230, 230)), (x0, 4 + i * 22))
        pg.display.flip()

    def close(self):
        self.pg.quit()
