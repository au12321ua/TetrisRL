"""Build the bilingual Pages site from the released evaluation archives."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys
import tomllib
from xml.etree import ElementTree as ET

import markdown
from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recompute import recompute
from scripts.recompute_width import recompute as width_results
from scripts.recompute_p024 import recompute as screening_results
from scripts.plot_p024 import render as screening_plot
from scripts.recompute_recovery import checked_archive, read_json
from tetrisrl.experiments.lifetime_streams import PIECES, Streams, configuration_key
from tetrisrl.game.engine import MASKS, lock_rows, PIECE_NAMES, ROTATIONS, Tetris, column_tops

SITE = ROOT / "site"
RESULTS = ROOT / "results"
BASE = "https://au12321ua.github.io/TetrisRL/"
REPO = "https://github.com/au12321ua/TetrisRL"
ROUTES = {"en": "", "zh-CN": "zh/"}


def build_pieces(env, assets):
    """Project the engine's four-cell shapes onto the poster's isometric grid."""
    template = env.get_template("piece.svg")
    colors = {"I": "#56c9cc", "O": "#ffcb2f", "T": "#ff822d", "S": "#5ab887",
              "Z": "#ff6250", "J": "#5269e8", "L": "#ffaf22"}
    for name, color in colors.items():
        rotation = 1 if name in "IL" else 0
        cells = ROTATIONS[PIECE_NAMES.index(name)][rotation].tolist()
        # Paint from the back row to the front, rightmost cube first.
        cells.sort(key=lambda cell: (cell[0], -cell[1]))
        right = max(col for row, col in cells)
        offsets = [(18 * col, 10 * (right - col + 1) + 20 * row) for row, col in cells]
        svg = template.render(color=color, offsets=offsets, width=18 * right + 38,
                              height=max(y for x, y in offsets) + 32)
        filename = "mark.svg" if name == "T" else f"piece-{name.lower()}.svg"
        (assets / filename).write_text(svg, encoding="utf-8")


def recovery_replay(check_policy=False):
    """Reconstruct the documented 17-piece example without running PyTorch on Pages.

    moves.json stores (rotation, column) from the CPU release policies. The
    test suite runs those policies again and checks every placement.
    """
    archive = RESULTS / "recovery"
    spec = read_json(archive / "protocol.json")
    moves = read_json(SITE / "moves.json")
    source = spec["entries_files"]["p013"]
    with checked_archive(archive / source["file"], source["sha256"]) as entries:
        start = entries["rows"][moves["entry"]]
    streams = Streams(spec["continuation_seed"], configuration_key({"p020": "crossplay", "entries": "p013"}))
    attempt = moves["entry"] * spec["repeats"] + moves["repeat"]
    rng = streams.rng(PIECES, 0, attempt)
    pieces = [int(rng.integers(7)) for _ in moves["p013"]]
    sides = []
    for arm in ("p013", "mixed1500"):
        if check_policy:
            from tetrisrl.release import load_policy, model_index
            model = next(k for k, v in model_index()["models"].items() if v["sha256"] == spec["snapshots"][arm])
            policy = load_policy(model, "cpu")[0]
        game = Tetris(seed=0, rows=start, rules=spec["rules"], randomizer=spec["randomizer"])
        game.colors[game.colors != 0] = 8  # archived start stores occupancy only

        def frame():
            height = sum(20 - top for top in column_tops(game.rows, 10)) / 10
            return {"cells": "".join(map(str, game.board.flat)), "lines": game.lines, "height": height}

        frames = [frame()]
        for step, (piece, action) in enumerate(zip(pieces, moves[arm], strict=True), 1):
            game.piece = piece
            if check_policy and policy.act(game) != tuple(action):
                raise ValueError(f"Replay differs from {arm} on piece {step}")
            game.place(*action)
            frames.append(frame())
        sides.append(frames)
    return {"pieces": "".join(PIECE_NAMES[i] for i in pieces), "sides": sides}


def example_boards():
    """Find an immediate surviving clear if it exists. Show the same T on both boards."""
    boards = []
    for rows in read_json(SITE / "boards.json"):
        game = Tetris(seed=900107, rows=rows, rules="project_rules_v2", randomizer="iid")
        choices = {}
        for piece, name in enumerate(PIECE_NAMES):
            game.piece = piece
            moves = {}
            for rot, x in game.legal_placements():
                result = lock_rows(rows, 10, MASKS[piece][rot], x, game.drop_row(rot, x))
                if not result.terminal:
                    moves[rot, x] = result
            def key(action):
                move = moves[action]
                return len(move.cleared), sum(i * m.bit_count() for i, m in enumerate(move.placed))
            best = max(moves, key=key)
            chosen = (3, 6) if name == "T" else best
            result = moves[chosen]
            if bool(result.cleared) != bool(moves[best].cleared):
                raise ValueError("The T example must show a clear whenever one is available")
            def cell(r, c):
                if (result.placed[r] >> c) & 1:
                    return "p"
                if (rows[r] >> c) & 1:
                    return "c" if r in result.cleared else "b"
                return "g" if name == "T" and (r, c) == (11, 4) else "e"
            choices[name] = {"lines": len(result.cleared),
                             "cells": "".join(cell(r, c) for r in range(20) for c in range(10))}
        boards.append(choices)
    return boards


def read_articles(assets):
    articles = read_json(SITE / "articles.json")
    slugs = {a["slug"] for a in articles}
    if len(slugs) != len(articles):
        raise ValueError("Duplicate article slug")

    def href(match):
        path = match[1]
        if path.startswith(BASE + "zh/"):
            return 'href="../' + path.removeprefix(BASE + "zh/") + '"'
        if path.startswith(("https:", "#")):
            return match[0]
        name, _, anchor = path.partition("#")
        if name.endswith(".md") and name[:-3] in slugs and not anchor:
            return f'href="../{name[:-3]}/"'
        path = path[3:] if path.startswith("../") else "docs/" + path
        return f'href="{REPO}/blob/master/{path}"'

    for a in articles:
        source = (ROOT / "docs" / (a["slug"] + ".md")).read_text(encoding="utf-8")
        heading, body = source.split("\n", 1)
        a["heading"] = heading.removeprefix("# ")
        body = markdown.markdown(body, extensions=["extra", "sane_lists"])
        body = re.sub(r'href="([^"]+)"', href, body)
        for src in re.findall(r'src="(media/[^"]+)"', body):
            shutil.copyfile(ROOT / "docs" / src, assets / Path(src).name)
        a["body"] = body.replace('src="media/', 'src="../../assets/')
    return articles


def featured_run(width, models):
    """Use the article's frozen comparison, independent of the CLI default."""
    rows = [r for r in width["coarse"] if r["width"] == 256]
    rounds = sorted(set(range(0, 1201, 30)) | set(range(1050, 1111, 6)))
    if [r["round"] for r in rows] != rounds:
        raise ValueError("Incomplete 256D curve")
    chosen = width["fine"][0]
    for row in width["fine"]:
        if row["selected"]:
            key = f"p0{29 if row['width'] == 128 else 30}-s101-r{row['round']}-avg"
            if models["models"][key]["sha256"] != row["sha256"]:
                raise ValueError("Model differs from the reported selection")
    if (chosen["width"], chosen["round"], max(rows, key=lambda r: r["score"])["round"]) != (256, 1104, 1092):
        raise ValueError("Review the selected model and article before changing data")
    return rows, chosen


def build(output):
    data = recompute(RESULTS)
    data["p024"] = screening_results(RESULTS / "p024")
    data["width"] = width_results()
    high = data["h20"]
    players = {"r1200": high["network"], **high["recovery"], "tetr-ai": high["tetr-ai_direct"]}
    table = {name: {"lines": row["mean_lines"], "n": row["episodes"] if name == "tetr-ai" else row["groups"]}
             for name, row in players.items()}
    models = read_json(ROOT / "models/index.json")
    trajectory, chosen = featured_run(data["width"], models)
    current = models["models"][models["recommended"]]
    if current["round"] != 1500:
        raise ValueError("Review the narrative and replay before changing the featured model")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "ratios.svg").write_text(screening_plot(data["p024"]), encoding="utf-8")
    for filename in ("site.css", "site.js"):
        shutil.copyfile(SITE / "assets" / filename, assets / filename)
    for model in models["models"].values():
        path = ROOT / "models" / model["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
            raise ValueError(f"Unexpected weights for {path.name}")
        shutil.copyfile(path, assets / path.name)
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    env = Environment(loader=FileSystemLoader(SITE), autoescape=True, undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    build_pieces(env, assets)
    env.filters["number"] = lambda n: f"{n:,.0f}"
    articles = read_articles(assets)
    citations = re.findall(r"@misc\{.*?\n\}", (ROOT / "papers/README.md").read_text(encoding="utf-8"), re.S)
    env.globals.update(citations=citations, articles=articles, trajectory=trajectory, chosen=chosen, width=data["width"],
                       base_url=BASE, repo=REPO, release=f"{REPO}/blob/v{version}/", version=version, models=models,
                       current=current, boards=example_boards(), shapes={
                           name: ROTATIONS[i][0].tolist() for i, name in enumerate(PIECE_NAMES)},
                       p024=data["p024"], paper=data["paper"], replay=recovery_replay(), high=high, table=table, low=data["h10"]["summary"],
                       trials=data["continuations"], ratio=high["lifetime_ratios"]["r1500_over_tetr-ai_direct"])
    sitemap = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    sections = ["research", "models", "benchmark", "papers"]
    for lang, prefix in ROUTES.items():
        zh = lang == "zh-CN"
        pages = [("home", "", {})] + [(name, name + "/", {}) for name in sections]
        if zh:
            for i, article in enumerate(articles):
                pages.append(("story", article["slug"] + "/", dict(
                    story=article, following=articles[(i + 1) % len(articles)])))
        for page, suffix, extra in pages:
            directory = output / (prefix + suffix)
            directory.mkdir(parents=True, exist_ok=True)
            root = "../" * (prefix + suffix).count("/") or "./"
            urls = {code: BASE + path + suffix for code, path in ROUTES.items()}
            if page == "story":
                urls = {lang: urls[lang]}
            ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = urls[lang]
            html = env.get_template(page + ".html").render(
                page=page, lang=lang, zh=zh, t=lambda en, cn: cn if zh else en, urls=urls,
                root=root, home=root + prefix, **extra,
                switch=root + ("research/#" + extra["story"]["slug"] if page == "story"
                               else ("" if zh else "zh/") + suffix),
                unit=1e8 if zh else 1e9)
            (directory / "index.html").write_text(html, encoding="utf-8")
    ET.ElementTree(sitemap).write(output / "sitemap.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/pages/TetrisRL")
    args = parser.parse_args()
    build(args.output)
    print(f"Built {args.output}")
