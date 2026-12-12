"""从公开计数重绘报告中的两幅寿命分解图。需要 Pillow 和 Noto Sans CJK SC。"""

import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recompute_lifetime import recompute

INK, MUTED, GRID = "#142e43", "#486175", "#dce5eb"
OLD, NEW = "#385b99", "#027667"


def render(data, fonts):
    image = Image.new("RGB", (2400, 880), "#ffffff")
    draw = ImageDraw.Draw(image)

    def text(x, y, content, size, color=INK, *, bold=False, anchor="lm"):
        face = "Bold" if bold else "Regular"
        font = ImageFont.truetype(fonts / f"NotoSansCJK-{face}.ttc", 2 * size, index=2)
        draw.text((2 * x, 2 * y), content, font=font, fill=color, anchor=anchor)

    def line(x, y, u, v, color=GRID, width=1):
        draw.line((2*x, 2*y, 2*u, 2*v), fill=color, width=2*width)

    def panel(x, title, subtitle, key, scale, ticks, multiplier, fmt):
        text(x, 39, title, 25, bold=True)
        text(x, 78, subtitle, 18, MUTED)

        def pos(value):
            return round(x + 448 * value / scale)

        for tick in ticks:
            u = pos(tick)
            line(u, 115, u, 305)
            text(u, 326, f"{tick:,}", 16, MUTED, anchor="mm")
        line(x, 305, x+448, 305, "#a2b7c7")
        for y, color, sample in ((164, OLD, data["network"]), (267, NEW, data["recovery"]["r1500"])):
            measure = sample[key]
            point = multiplier * measure["estimate"]
            lo, hi = [multiplier * bound for bound in measure["ci95"]]
            u, m, v = map(pos, (lo, point, hi))
            line(u, y, v, y, color, 4)
            for end in (u, v):
                line(end, y-9, end, y+9, color, 2)
            draw.ellipse((2*m-15, 2*y-15, 2*m+15, 2*y+15), fill=color, outline="#ffffff", width=2)
            note = f"{point:{fmt}}  ({lo:{fmt}}–{hi:{fmt}})"
            text(min(max(m, x + 96), x + 350), y-32, note, 18, color, bold=True, anchor="mm")

    panel(170, "平均多少块遇险一次？", "两版遇险间隔接近", "pieces_per_entry",
          11000, range(0, 11000, 2000), 1, ",.0f")
    panel(694, "每百万次遇险，估计出局几次？", "第 1500 轮更常脱险", "conditional_death",
          50, range(0, 51, 10), 1_000_000, ".2f")
    text(30, 164, "第 1200 轮", 21, OLD, bold=True)
    text(30, 267, "第 1500 轮", 21, NEW, bold=True)
    line(30, 360, 1170, 360)
    text(30, 396, "10×20 棋盘 · 平均列高从 8 以下升至至少 8 即算遇险，回落至 8 以下即脱险。", 18, MUTED)
    text(1170, 396, "横线和括号表示 95% 置信区间", 18, MUTED, anchor="rm")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/noto"),
                        help="directory containing NotoSansCJK-Regular.ttc and NotoSansCJK-Bold.ttc")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/media/lifetime.png")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(recompute(ROOT / "results/h20-lifetime"), args.fonts).save(args.output, optimize=True)


if __name__ == "__main__":
    main()
