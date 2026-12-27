"""Render the P-024 paired intervals from archived group measurements."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.recompute_p024 import DATA, recompute


def render(results):
    pair = results["primary"]["pairs"]["1326/old10"]
    labels = [f"10×{h}" for h in results["primary"]["heights"]] + ["All · 129", "All · 257"]
    intervals = [*pair["by_height"], pair["score"], results["warm256"]["pairs"]["1326/old10"]["score"]]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 408" width="760" height="408">',
        '<title>Round 1326 relative to the earlier ten-slot network</title>',
        '<desc>Ratios of screening scores with paired 95% bootstrap intervals. '
        'The last two rows change the start of scoring at heights 7 to 12.</desc>',
        '<rect width="760" height="408" fill="#fffcf3" rx="10"/>',
        '<g font-family="Arial, sans-serif" font-size="17" fill="#201a28">',
        '<g font-size="16" font-weight="bold"><text x="15" y="28">Board</text>'
        '<text x="306" y="28" text-anchor="middle">1326 / old10</text>'
        '<text x="642" y="28" text-anchor="middle">Ratio [95% interval]</text></g>',
        '<rect x="4" y="277" width="752" height="80" rx="6" fill="#fff0b5"/>',
    ]

    def x(rate):
        return round(306 + (rate-1)*995, 2)

    for tick in (0.8, 0.9, 1, 1.1, 1.2):
        color = "#423c44" if tick == 1 else "#d7d1c2"
        svg.append(f'<path d="M{x(tick)} 42 V362" stroke="{color}"/>'
                   f'<text x="{x(tick)}" y="388" text-anchor="middle">{tick:.1f}</text>')
    for i, (label, (point, lo, hi)) in enumerate(zip(labels, intervals, strict=True)):
        y = 57 + i*40
        color = "#086965" if i < 6 else "#a6350b"
        svg.append(f'<g transform="translate(0 {y})"><text x="15" y="6">{label}</text>'
                   f'<path d="M{x(lo)} -6 v12 M{x(lo)} 0 H{x(hi)} M{x(hi)} -6 v12" '
                   f'stroke="{color}" stroke-width="3"/><circle cx="{x(point)}" r="6" fill="{color}"/>'
                   f'<text x="642" y="6" text-anchor="middle" font-family="monospace" font-size="16">'
                   f'{point:.4f} [{lo:.4f}, {hi:.4f}]</text></g>')
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (DATA / "ratios.svg").write_text(render(recompute()), encoding="utf-8")
