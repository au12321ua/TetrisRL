import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def test_model_index_identifies_published_files():
    index = json.loads((ROOT / "models/index.json").read_text())
    assert index["recommended"] in index["models"]
    for model_id, entry in index["models"].items():
        weights = ROOT / "models" / entry["file"]
        assert weights.stem == model_id
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == entry["sha256"]
        assert (ROOT / entry["report"]).is_file()
        assert (ROOT / entry["config"]).is_file()


def test_p013_snapshot_matches_the_documented_network():
    index = json.loads((ROOT / "models/index.json").read_text())
    entry = index["models"]["p013-s101-r1200-avg"]
    snapshot = torch.load(ROOT / "models" / entry["file"], map_location="cpu", weights_only=True)
    spec = snapshot["spec"]
    assert spec["arch"] == entry["architecture"]
    assert spec["parameters"] == entry["parameters"]
    assert spec["rules"] == entry["rules"]
    assert spec["width"] == entry["board_width"]
    assert spec["encoding_version"] == entry["encoding_version"]
