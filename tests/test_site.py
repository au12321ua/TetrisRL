"""Validate the static publication, including the real inference behind the example."""

from hashlib import sha256
from html.parser import HTMLParser
import json
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import pytest

from scripts.build_site import BASE, ROOT, build, recovery_replay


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
    paths = ("", "zh/", "benchmark/", "zh/benchmark/")
    urls = {node.text for node in ET.parse(tmp_path / "sitemap.xml").iterfind(".//{*}loc")}
    assert urls == {BASE + path for path in paths}
    pages = {tmp_path / path: Page(tmp_path / path / "index.html") for path in paths}
    for directory, page in pages.items():
        assert page.canonical in urls
        assert page.language == ("zh-CN" if "zh" in directory.relative_to(tmp_path).parts else "en")
        assert page.json[0]["url"] == page.canonical
        static = "".join(page.static)
        for term in ("IID", "10×20", "tetr-ai", "6.53", "1,817,439,800", "278,427,021"):
            assert term in static
        if directory in (tmp_path, tmp_path / "zh"):
            assert "13.61" in static and "1.58" in static
            assert "1326" in static and "p024" in page.ids
            assert any(link.endswith("assets/ratios.svg") for link in page.links)
            for entry in json.loads((ROOT / "models/index.json").read_bytes())["models"].values():
                assert any(link.endswith(entry["file"]) for link in page.links)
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
