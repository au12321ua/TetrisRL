import hashlib
import json

import numpy as np
import pytest

from scripts.evaluate_handoff import TailStreams
from scripts.evaluate_lifetime import validate
from scripts.recompute_paper import DATA, recompute
from tetrisrl.experiments.lifetime_streams import make_streams
from tetrisrl.learning.fvi.gate_starts import GateStarts
from tetrisrl.release import ROOT, frozen_checkpoint, release_config


def test_paper_comparisons():
    data = recompute()
    for pair, point, lo, hi in [("B/A", 13.61, 10.02, 18.47), ("C/B", 1.58, 1.20, 2.09),
                                ("C/A", 21.52, 15.69, 29.52)]:
        result = data["h20"][pair]
        assert [result["estimate"], *result["ci95"]] == pytest.approx([point, lo, hi], abs=.005)
    reduction = data["handoff"]["reduction_pct"]
    assert reduction["estimate"] == pytest.approx(60.7, abs=.05)
    assert reduction["ci95"] == pytest.approx([58, 63.2], abs=.05)
    assert data["h10"]["C/B"]["ci95"] == pytest.approx([.807, 1.341], abs=.0005)
    assert data["training_12_to_18"]["B"] == {"special_live": 2699, "special_draws": 75617}
    assert data["training_12_to_18"]["C"] == {"special_live": 74023, "special_draws": 1967119}


def test_paired_streams_and_snapshots():
    identities = json.loads((DATA / "models.json").read_bytes())
    streams = []
    for arm in "ABC":
        spec = json.loads((DATA / f"{arm}.json").read_bytes())
        validate(spec)
        digest = spec["policy"]["sha256"]
        assert digest == identities["snapshots"][arm]
        assert frozen_checkpoint(digest).stem == identities["models"][arm]
        short = json.loads((DATA / f"h10-{arm}.json").read_bytes())
        assert short["snapshots"]["1500"] == digest
        streams.append(make_streams(spec, "branch", 12, 1))
        with pytest.raises(ValueError):
            validate(dict(spec, branch_seed=123))
    assert streams[0] == streams[1] == streams[2]
    tail = TailStreams(**vars(streams[0]))
    for level in range(4):
        assert tail.key(0, level) == streams[1].key(0, level + 2)
    for arm in "AC":
        with np.load(DATA / f"pool12-{arm}.npz") as pool:
            assert pool["rows"].shape == (32, 4, 64, 20)
            assert pool["roots"].shape == pool["dead"].shape == (32, 4, 64)


def test_simple_restart_draws_and_resume():
    path = DATA / "starts.npz"
    settings = json.loads((ROOT / "configs/simple.json").read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == settings["gate_starts_sha256"]
    config = release_config(20, None)
    gate = GateStarts(config, path, 4, 256)
    rng = np.random.default_rng(220300002)
    assert len(gate.rows[8]) == 611
    assert len(np.unique(gate.roots[8])) == 277
    for n in range(256):
        rng.integers(4)
        i = rng.integers(611)
        seed, rows, source = gate.spawn()
        assert seed == 221000000 + n
        assert source["gate_source"] == 8 and source["gate_index"] == i
        assert rows == gate.rows[8][i].tolist()
        if n == 100:
            gate = GateStarts(config, path, 4, 256, gate.state_dict())
    assert gate.take_start_counts() == {"8": 256}
