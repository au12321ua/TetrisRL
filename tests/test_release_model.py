import hashlib
import json
from pathlib import Path
import tomllib

import pytest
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
        if model_id == "p024-s101-r1326-avg":
            assert entry["evaluation_status"] == "development_screen_only"
            assert (ROOT / entry["screening_protocol"]).is_file()
            assert "lifetime_evaluation" not in entry
            continue
        assert (ROOT / entry["lifetime_evaluation"]).is_file()
        if entry["token_width"] > 64:
            assert entry["evaluation_status"] == "paired_development_screen"
            assert entry["report"] == entry["lifetime_evaluation"] == "results/network-width/README.md"
            continue
        assert (ROOT / entry["h10_protocol"]).is_file()
        assert (ROOT / entry["h20_protocol"]).is_file()
        assert (ROOT / entry["recovery_protocol"]).is_file()


@pytest.mark.parametrize("name", list(json.loads((ROOT / "models/index.json").read_bytes())["models"]))
def test_snapshot_matches_the_documented_network(name):
    index = json.loads((ROOT / "models/index.json").read_text())
    entry = index["models"][name]
    snapshot = torch.load(ROOT / "models" / entry["file"], map_location="cpu", weights_only=True)
    assert set(snapshot) == {"spec", "state_dict"}
    spec = snapshot["spec"]
    assert spec["arch"] == entry["architecture"]
    assert spec["parameters"] == entry["parameters"]
    assert spec["rules"] == entry["rules"]
    assert spec["width"] == entry["board_width"]
    assert spec["encoding_version"] == entry["encoding_version"]
    assert spec["gamma"] == 0.99
    assert entry["weights"] == "parameter_average"
    assert entry["training_seed"] == 101
    assert entry["token_width"] == spec["token_width"]
    assert entry["bytes"] == (ROOT / "models" / entry["file"]).stat().st_size
    if entry["token_width"] > 64:
        references = {
            "p029-s101-r1200-avg": (128, 1200, 292849, "def8923b752734f6613f8bb91b816666c75632bff9bafe2fba29c81980132d3e"),
            "p030-s101-r1104-avg": (256, 1104, 1137521, "62a0e8592836bbe5bbf6458c0b2ed2aa02a54a57c03d5c0020da64a408e19527"),
        }
        assert (entry["token_width"], entry["round"], entry["parameters"], entry["sha256"]) == references[name]
        assert spec["board_features"]["encoding_version"] == entry["board_features_encoding_version"] == 2
        protocol = json.loads((ROOT / entry["screening_protocol"]).read_bytes())
        assert protocol["model_sha256"][f"{entry['token_width']}-{entry['round']}"] == entry["sha256"]
        return
    if name == "p024-s101-r1326-avg":
        assert entry["round"] == 1326
        assert entry["sha256"] == "01269f3a360ed19bf46c2b8feb33f99bfeff4bdd66812ca7eb2a9cff4d81a931"
        protocol = json.loads((ROOT / entry["screening_protocol"]).read_bytes())
        assert protocol["models"]["1326"] == name
        assert protocol["snapshots"]["1326"] == entry["sha256"]
        assert spec["board_features"]["encoding_version"] == entry["board_features_encoding_version"] == 2
        assert spec["board_features"]["names"][-1] == "clear_surviving_piece_count"
        return
    assert json.loads((ROOT / entry["h10_protocol"]).read_bytes())["snapshots"][str(entry["round"])] == entry["sha256"]
    assert json.loads((ROOT / entry["h20_protocol"]).read_bytes())["policy"]["sha256"] == entry["sha256"]


def test_round_1500_is_the_averaged_recovery_model():
    index = json.loads((ROOT / "models/index.json").read_bytes())
    assert index["recommended"] == "p020-s101-r1500-avg"
    entry = index["models"][index["recommended"]]
    parent = index["models"][entry["parent_model"]]
    assert entry["parent_model"] == "p013-s101-r1200-avg"
    assert entry["bytes"] == (ROOT / "models" / entry["file"]).stat().st_size == 331511
    assert entry["sha256"] == "5f09ca4b79f27fa89b1bc3addc82889f20234d748f2964286d9efd80d63d9340"
    run = json.loads((ROOT / entry["training_record"]).read_bytes())
    settings = json.loads((ROOT / entry["config"]).read_bytes())
    trials = json.loads((ROOT / entry["recovery_protocol"]).read_bytes())["snapshots"]
    assert run["parent_snapshot_sha256"] == parent["sha256"] == trials["p013"]
    assert settings["parent_config"] == parent["config"]
    assert settings["parent_round"] == parent["round"] == 1200
    assert settings["rounds"] == entry["round"] == 1500
    assert settings["gate_slots"] == 4
    assert run["average_snapshots"]["1500"] == trials["mixed1500"] == entry["sha256"]
    assert entry["sha256"] != trials["baseline1500"]


def test_package_lock_and_citations_agree():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    assert [p["version"] for p in packages if p["name"] == "tetrisrl"] == [version]
    assert f"version: {version}" in (ROOT / "CITATION.cff").read_text()
    for name in ("README.md", "README.zh-CN.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert f"version = {{{version}}}" in text
