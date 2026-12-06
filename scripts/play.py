"""Watch an AI play in a window or export a GIF with no display server."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont

from tetrisrl.release import (
    CUSTOM_CHECKPOINT, TETRAI, add_policy_argument, load_policy, model_index, policy_sources,
    positive_int, release_config, seed_int,
)
from tetrisrl.game.engine import ROTATIONS, Tetris
from tetrisrl.game.render import COLORS

BACKGROUND = "#0c1520"
PANEL = "#172434"
WELL = "#0e1926"
GRID = "#18283a"
TEXT = "#f0f5fa"
MUTED = "#aebdce"
MODEL_ACCENT = "#71dfd0"
BASELINE_ACCENT = "#f3be7b"
PIECE_COLORS = [tuple(map(int, color)) for color in COLORS]
CELL = 22
PANEL_WIDTH = 266
GAP = 14
MARGIN = 22


def new_games(config, seed, count):
    return [
        Tetris(config.height, config.width, seed, config.randomizer, config.rules)
        for _ in range(count)
    ]


def active(game, limit):
    return not game.game_over and game.pieces < limit


def advance(games, policies, limit):
    for game, policy in zip(games, policies, strict=True):
        if active(game, limit):
            game.place(*policy.act(game))


class GameDisplay:
    def __init__(self, names, height, seed, limit):
        self.names = names
        self.seed = seed
        self.limit = limit
        self.board_height = height * CELL
        self.width = 2 * MARGIN + len(names) * PANEL_WIDTH + (len(names) - 1) * GAP
        self.height = 130 + self.board_height + 93
        self.title_font = ImageFont.load_default(size=30)
        self.label_font = ImageFont.load_default(size=18)
        self.caption_font = ImageFont.load_default(size=13)

    def frame(self, games):
        frame = Image.new("RGB", (self.width, self.height), BACKGROUND)
        draw = ImageDraw.Draw(frame)
        draw.text((MARGIN, 12), "TetrisRL", font=self.title_font, fill=TEXT)
        seed_text = f"Same iid sequence   /   Seed {self.seed}" if len(games) == 2 else f"iid   /   Seed {self.seed}"
        draw.text((MARGIN, 52), seed_text, font=self.caption_font, fill=MUTED)
        board = games[0]
        draw.text((MARGIN, 70), f"{board.width} x {board.height}   /   current piece only, straight drop",
                  font=self.caption_font, fill=MUTED)

        current = next((game.piece for game in games if active(game, self.limit)), None)
        if current is not None:
            x = self.width - MARGIN
            draw.text((x, 25), "Current piece", font=self.caption_font, fill=MUTED, anchor="ra")
            for row, col in ROTATIONS[current][0]:
                box_x, box_y = x - 38 + col * 10, 46 + row * 10
                draw.rectangle((box_x, box_y, box_x + 8, box_y + 8), fill=PIECE_COLORS[current + 1])

        for index, (name, game) in enumerate(zip(self.names, games, strict=True)):
            self.draw_panel(draw, index, name, game)
        return frame

    def draw_panel(self, draw, index, name, game):
        x = MARGIN + index * (PANEL_WIDTH + GAP)
        y = 94
        panel_bottom = self.height - 16
        draw.rounded_rectangle((x, y, x + PANEL_WIDTH - 1, panel_bottom), radius=12, fill=PANEL)
        is_baseline = name == TETRAI
        color = BASELINE_ACCENT if is_baseline else MODEL_ACCENT
        label = {TETRAI: "tetr-ai V2.0", CUSTOM_CHECKPOINT: "Custom checkpoint"}.get(name)
        label = label or model_index()["models"].get(name, {}).get("name", name)
        board_x = x + (PANEL_WIDTH - game.width * CELL) // 2
        board_y = y + 40
        draw.text((board_x, y + 10), label, font=self.label_font, fill=color)
        draw.rectangle((board_x, board_y, board_x + game.width * CELL, board_y + self.board_height),
                       fill=GRID)
        for row in range(game.height):
            for col in range(game.width):
                piece = int(game.board[row, col])
                x0, y0 = board_x + col * CELL, board_y + row * CELL
                fill = PIECE_COLORS[piece] if piece else WELL
                draw.rectangle((x0 + 1, y0 + 1, x0 + CELL - 1, y0 + CELL - 1), fill=fill)
        summary_y = board_y + self.board_height + 10
        draw.text((board_x, summary_y), f"Lines  {game.lines:,}", font=self.label_font, fill=TEXT)
        draw.text((board_x + game.width * CELL, summary_y + 3), f"Pieces  {game.pieces:,}",
                  font=self.caption_font, fill=MUTED, anchor="ra")
        status = "Top out" if game.game_over else ("Piece limit" if game.pieces >= self.limit else "")
        if status:
            draw.text((board_x, summary_y + 26), status, font=self.caption_font, fill=color)


def save_gif(path, display, games, policies, limit, fps):
    frames = [display.frame(games).convert("P", palette=Image.Palette.ADAPTIVE)]
    while any(active(game, limit) for game in games):
        advance(games, policies, limit)
        frames.append(display.frame(games).convert("P", palette=Image.Palette.ADAPTIVE))
    path.parent.mkdir(parents=True, exist_ok=True)
    durations = [max(10, round(100 / fps) * 10)] * len(frames)
    durations[0] = max(durations[0], 500)
    durations[-1] = max(durations[-1], 1600)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def watch(display, config, seed, policies, fps):
    import pygame

    pygame.display.init()
    try:
        screen = pygame.display.set_mode((display.width, display.height))
        pygame.display.set_caption("TetrisRL  |  Space: pause  R: replay seed  Esc: exit")
        clock = pygame.time.Clock()
        games = new_games(config, seed, len(policies))
        paused = False
        elapsed = 0
        redraw = True
        while True:
            tick = clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key == pygame.K_r:
                    games = new_games(config, seed, len(policies))
                    elapsed = 0
                    redraw = True
            if not paused and any(active(game, config.max_pieces) for game in games):
                elapsed += tick
                interval = 1000 / fps
                if elapsed >= interval:
                    advance(games, policies, config.max_pieces)
                    elapsed -= interval
                    redraw = True
            if redraw:
                frame = display.frame(games)
                screen.blit(pygame.image.frombytes(frame.tobytes(), frame.size, "RGB"), (0, 0))
                pygame.display.flip()
                redraw = False
    finally:
        pygame.display.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_argument(parser, default=model_index()["recommended"])
    parser.add_argument("--seed", type=seed_int, default=900100)
    parser.add_argument("--height", type=positive_int, default=10)
    parser.add_argument("--max-pieces", type=positive_int, default=180)
    parser.add_argument("--fps", type=positive_int, default=8, help="Placement frames per second.")
    parser.add_argument("--gif", type=Path, help="Save a looping GIF instead of opening a window.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.fps > 60:
        parser.error("--fps must be in 1..60")
    try:
        config = release_config(args.height, args.max_pieces)
        sources = policy_sources(args)
        names = tuple(name for name, _ in sources)
        policies = [load_policy(name, args.device, checkpoint=checkpoint)[0] for name, checkpoint in sources]
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    display = GameDisplay(names, args.height, args.seed, args.max_pieces)
    if args.gif:
        games = new_games(config, args.seed, len(policies))
        save_gif(args.gif, display, games, policies, args.max_pieces, args.fps)
        for name, game in zip(names, games, strict=True):
            print(f"{name}  |  {game.lines:,} lines after {game.pieces:,} pieces")
        print(f"Saved {args.gif}")
    else:
        watch(display, config, args.seed, policies, args.fps)


if __name__ == "__main__":
    main()
