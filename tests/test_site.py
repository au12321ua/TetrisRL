"""Validate the static publication, including the real inference behind the example."""

from hashlib import sha256
from html.parser import HTMLParser
import json
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import pytest

from scripts.build_site import BASE, ROOT, build, example_boards, recovery_replay


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links, self.ids, self.static, self.json = [], set(), [], []
        self.canonical = self.language = self.script = None
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "html":
            self.language = attrs["lang"]
        if tag == "script":
            self.script = attrs.get("type", "js")
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical = attrs["href"]
        for name in ("href", "src"):
            if name in attrs:
                self.links.append(attrs[name])

    def handle_endtag(self, tag):
        if tag == "script":
            self.script = None

    def handle_data(self, text):
        if self.script == "application/ld+json":
            self.json.append(json.loads(text))
        elif not self.script:
            self.static.append(text)


def test_bilingual_pages(tmp_path):
    build(tmp_path)
    articles = json.loads((ROOT / "site/articles.json").read_text(encoding="utf-8"))
    paths = [prefix + suffix for prefix in ("", "zh/") for suffix in
             ("", "models/", "benchmark/", "papers/", "research/")]
    paths.extend(f"zh/{a['slug']}/" for a in articles)
    assert len(paths) == 17
    urls = {node.text for node in ET.parse(tmp_path / "sitemap.xml").iterfind(".//{*}loc")}
    assert urls == {BASE + path for path in paths}
    pages = {tmp_path / path: Page(tmp_path / path / "index.html") for path in paths}
    for directory, page in pages.items():
        assert page.canonical in urls
        assert page.language == ("zh-CN" if "zh" in directory.relative_to(tmp_path).parts else "en")
        assert page.json[0]["url"] == page.canonical
        static = "".join(page.static)
        assert "P-024" not in static
        if directory.name == "benchmark":
            for term in ("IID", "10×20", "tetr-ai", "6.53", "1,817,439,800", "278,427,021"):
                assert term in static
            assert {"width", "trajectory", "replay"} <= page.ids
            for term in ("2.6695", "2.1730", "22.9%", "19.4%", "26.3%", "2.5519", "2.5133"):
                assert term in static
        elif directory.name == "research":
            for article in articles:
                assert any(link.endswith("zh/" + article["slug"] + "/") for link in page.links)
        elif directory.name == "papers":
            for doi in ("25405006", "25839722"):
                assert "https://doi.org/10.5281/zenodo." + doi in page.links
                assert "10.5281/zenodo." + doi in static
        elif directory.name == "models":
            for key, entry in json.loads((ROOT / "models/index.json").read_bytes())["models"].items():
                assert any(link.endswith("assets/" + entry["file"]) for link in page.links)
                assert entry["sha256"] in static and "--policy " + key in static
        elif directory.name == "network-width":
            assert "10×20 压力分" in static and "1.687" in static
        elif directory.name == "checkpoint-selection":
            assert "逐轮数据" in static and "1104" in static
        elif directory.name == "weighted-pressure":
            assert "324" in static and "91%" in static and "1.0076" in static
        elif directory.name == "clear-opportunities":
            assert "21254" in static and "5.36" in static and "43.4243" in static
        if directory in (tmp_path, tmp_path / "zh"):
            for term in ("256D", "1104", "1092", "10×20", "2.6695", "1326", "1.1201", "1.7033", "1.0174", "12.0%", "41.3%"):
                assert term in static
            assert {"boards", "research", "downloads", "replay", "height-comparison"} <= page.ids
            key = "435.3" if page.language == "zh-CN" else "43.53"
            assert static.index(key) < static.index("1.7033")
            assert "1422" not in static
            for slug in ("clear-opportunities", "weighted-pressure", "network-width", "occupancy-measures"):
                assert any(link.endswith(f"zh/{slug}/") for link in page.links)
        for link in page.links:
            url = urlsplit(link)
            if url.scheme:
                assert url.scheme == "https"
                if link.startswith(BASE):
                    assert link in urls
                continue
            dest = (directory / url.path).resolve()
            assert dest.is_relative_to(tmp_path)
            assert dest.is_file() or dest in pages
            if url.fragment:
                assert url.fragment in pages[dest].ids
    weights = json.loads((ROOT / "models/index.json").read_bytes())["models"]
    for model in weights.values():
        assert sha256((tmp_path / "assets" / model["file"]).read_bytes()).hexdigest() == model["sha256"]
    results = json.loads((tmp_path / "results.json").read_bytes())
    assert results["p024"]["primary"]["choice"] == "1326"
    comparison = results["p024"]["primary"]["pairs"]["1326/old4"]
    width = results["width"]
    rows = [r for r in width["coarse"] if r["width"] == 256]
    assert len(rows) == 49
    assert max(rows, key=lambda r: r["score"])["round"] == 1092
    assert width["fine"][0]["round"] == 1104
    assert width["fine"][0]["lifetime"] / 1e8 == pytest.approx(435.3, abs=.05)
    for readme in ("README.md", "README.zh-CN.md"):
        text = (ROOT / readme).read_text(encoding="utf-8")
        assert "22.9%" in text and "p030-s101-r1104-avg" in text
        assert "papers/README.md" in text and "results/p024/" in text
    for doc in ("docs/weighted-pressure.md",
                "results/p024/README.md", "results/p024/README.zh-CN.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        for mean, low, high in [*comparison["by_height"], comparison["score"]]:
            assert f"{mean:.4f}" in text and f"{low:.4f}–{high:.4f}" in text
    data = results["h20"]
    series = data["recovery"]["r1500"]
    assert series["mean_lines"]["estimate"] == pytest.approx(1817439800, abs=0.5)
    lo, hi = series["lifetime"]["ci95"]
    assert series["mean_lines"]["ci95"] == pytest.approx([lo * .4 - 20.4, hi * .4], abs=.001)
    direct = data["tetr-ai_direct"]
    assert direct["mean_lines"]["estimate"] == pytest.approx(278427020.64, abs=.001)
    assert direct["mean_lines"]["ci95"] == pytest.approx([245812545, 311041497], abs=.5)


def test_replay_matches_both_published_models():
    replay = recovery_replay(check_policy=True)
    assert replay["pieces"] == "SSISZJTOLZIOZZILI"
    original, recovery = replay["sides"]
    assert original[:6] == recovery[:6] and original[6] != recovery[6]
    for side in (original, recovery):
        assert len(side) == 18
        assert all(len(frame["cells"]) == 200 for frame in side)
    assert original[-1]["height"] == 13.5
    assert recovery[-1]["height"] == 7.5
    assert recovery[-1]["lines"] - recovery[-2]["lines"] == 4


def test_same_geometry_distinct_clear_opportunities():
    from tetrisrl.game.engine import PIECE_NAMES, Tetris
    from tetrisrl.learning.fvi.geometry_features import geometry_features_reference

    rows = json.loads((ROOT / "site/boards.json").read_text())
    assert len(rows) == 2
    for board, demo, expected in zip(rows, example_boards(), ("ITSJL", "IL"), strict=True):
        assert tuple(geometry_features_reference(board)) == (44, 18, 4, 4, 20, 4, 11, 21254, 36, 0)
        game = Tetris(rows=board, seed=900107, randomizer="iid", rules="project_rules_v2")
        for game.piece, name in enumerate(PIECE_NAMES):
            possible = any(a[3] and not a.terminal for a in game.afterstates())
            assert possible == bool(demo[name]["lines"]) == (name in expected)
            assert demo[name]["cells"].count("p") == 4
        assert demo["T"]["cells"][117] == "p"
    assert example_boards()[1]["T"]["cells"][114] == "g"
