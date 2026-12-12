import json
import sqlite3

import numpy as np
import pytest

from scripts import build_starts as cli
from tetrisrl.learning.fvi.checkpoints import sha256_file as file_sha256
from tetrisrl.experiments.lifetime_streams import PIECES, SELECT, Streams
from tetrisrl.experiments.lifetime_branches import _Pool
from tetrisrl.experiments.lifetime_library import EntryLibrary
from tetrisrl.experiments.lifetime_streams import P013_SHA256 as P013_MODEL_SHA256


def _board(score):
    rows = np.zeros(20, dtype=np.uint16)
    # 最右列留空，盘面不会出现未消的整行。
    for column in range(9):
        height = min(20, score)
        if height:
            rows[-height:] |= 1 << column
        score -= height
    return rows


def _height(rows):
    return sum(next((20 - i for i, row in enumerate(rows) if int(row) & (1 << column)), 0)
               for column in range(10))


def _transition(row, piece):
    score = max(0, min(180, _height(row) + (-48, 33, 42, 0, 8, 17, 29)[piece]))
    after = _board(score)
    if piece == 2:
        after[-1] = 1023
    return after, piece == 1


def _batch_step(rows, pieces):
    after, terminal = zip(*(_transition(row, piece) for row, piece in zip(rows, pieces, strict=True)))
    return np.array(after), np.array(terminal)


def _reference(starts, roots, streams, count):
    result = {}
    attempts = []
    for level, gate in enumerate(cli.GATES):
        selection = streams.rng(SELECT, level)
        next_starts, next_roots = [], []
        attempt_id = 0
        while len(next_starts) < count:
            parent = int(selection.integers(len(starts)))
            row = starts[parent]
            pieces = streams.rng(PIECES, level, attempt_id)
            while 80 <= _height(row) < gate * 10:
                row, dead = _transition(row, pieces.integers(7))
                if dead or any(int(mask) >= 1023 for mask in row):
                    break
            else:
                if _height(row) >= gate * 10:
                    next_starts.append(row)
                    next_roots.append(roots[parent])
            attempt_id += 1
        starts, roots = next_starts, next_roots
        result[gate] = (starts, roots)
        attempts.append(attempt_id)
    return result, attempts


@pytest.mark.parametrize("batch_size", [1, 9, 31])
def test_training_split_matches_scalar_reference_on_random_pools(batch_size):
    random = np.random.default_rng(220301010)
    for seed in range(6):
        count = 20
        rows = np.stack([_board(int(score)) for score in random.integers(80, 129, size=18)])
        roots = random.integers(0, 12, size=len(rows), dtype=np.int64)
        pool = _Pool(rows, roots, np.zeros(len(rows), dtype=bool))
        streams = Streams(220301011 + seed, ())
        expected, attempts = _reference(list(rows), list(roots), streams, count)
        arrays, stages = cli.split_starts(_batch_step, pool, streams, count=count, cap=5000,
                                         batch_size=batch_size)
        assert [stage["cost"]["attempts"] for stage in stages] == attempts
        assert any(stage["rejected_in_simulation"]["terminal"] for stage in stages)
        assert any(stage["rejected_in_simulation"]["invalid_board"] for stage in stages)
        for stage in stages:
            gate = stage["target"]
            expected_rows, expected_roots = expected[gate]
            assert stage["unique_boards"] == len({tuple(row) for row in expected_rows})
            assert stage["unique_roots"] == len(set(expected_roots))
            if gate != cli.GATES[0]:
                np.testing.assert_array_equal(arrays[f"rows_{gate}"], expected_rows)
                np.testing.assert_array_equal(arrays[f"roots_{gate}"], expected_roots)


@pytest.fixture
def collection(tmp_path):
    folder = tmp_path / "collection"
    folder.mkdir()
    protocol = {"policy": {"name": "P-013 seed101 average-001200", "sha256": P013_MODEL_SHA256,
                           "inference": "graph_fp32", "height_bonus": 0.0, "gamma": 0.99},
                "width": 10, "height": 20, "rules": "project_rules_v2", "randomizer": "iid",
                "boundary": 8, "gates": [10, 12, 14, 16, 18], "groups": list(range(16)),
                "roots_per_group": 128, "collection_seed": 220300000, "branch_seed": 220300001,
                "branch_repeats": 1, "successes": [64] * 6, "attempt_caps": [16384] * 6,
                "collect_batch_size": 128, "branch_batch_size": 64, "wall_budget_seconds": 5400,
                "purpose": "p020-training-v1"}

    def step(rows, pieces):
        empty = ~np.any(rows, axis=1)
        dead = empty & (pieces == 0)
        after = np.zeros_like(rows)
        after[empty & ~dead] = _board(80)
        return after, dead

    with EntryLibrary(folder / "library.sqlite") as library:
        for group in protocol["groups"]:
            library.collect_group(step, group=group, roots=128, batch_size=128,
                                  streams=cli.make_streams(protocol, "collection", group),
                                  policy=protocol["policy"])
        version = library.snapshot(protocol["groups"])
    (folder / "protocol.json").write_text(json.dumps(protocol))
    (folder / "library-version.json").write_text(json.dumps({"version": version}))
    return folder, version


def test_build_writes_contract_provenance_and_fixed_size(collection, monkeypatch, tmp_path):
    folder, version = collection
    database = folder / "library.sqlite"
    digest = file_sha256(database)

    def reach_top(rows, pieces):
        after = np.broadcast_to(_board(163), rows.shape)
        return after, np.zeros(len(pieces), dtype=bool)

    monkeypatch.setattr(cli, "P013Stepper", lambda path: reach_top)
    output = tmp_path / "starts.npz"
    cli.build_starts(folder, tmp_path / "unused-model", output)
    assert file_sha256(database) == digest
    with np.load(output, allow_pickle=False) as data:
        assert data["purpose"].item() == "p020-training-v1"
        assert data["collection_seed"].item() == 220300000
        assert data["branch_seed"].item() == 220300001
        assert data["source_version"].item() == version
        for gate in (12, 14, 16):
            assert data[f"rows_{gate}"].shape == (4096, 20)
            assert data[f"rows_{gate}"].dtype == np.uint16
            assert data[f"roots_{gate}"].shape == (4096,)
            assert data[f"roots_{gate}"].dtype == np.int64
            assert np.all((data[f"roots_{gate}"] >= 0) & (data[f"roots_{gate}"] < 16 * 128))
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["source"]["sqlite_sha256"] == digest
    assert report["source"]["version"] == version
    assert report["source"]["discarded_terminals"] > 0
    assert report["source"]["discarded_invalid_boards"] == 0
    assert report["npz"]["sha256"] == file_sha256(output)
    assert report["branch"]["batch_size"] == 512
    assert report["branch"]["attempt_cap_per_gate"] == 200000
    assert [stage["unique_boards"] for stage in report["branch"]["stages"]] == [1] * 4


@pytest.mark.parametrize("field, value", [("purpose", "p019-formal"), ("collection_seed", 220200000),
                                         ("branch_seed", 220200001), ("roots_per_group", 127)])
def test_collection_rejects_other_protocols(collection, field, value):
    folder, _ = collection
    path = folder / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol[field] = value
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="独立训练采集"):
        cli.load_collection(folder)


def test_collection_rejects_modified_data_after_publishing(collection):
    folder, _ = collection
    with sqlite3.connect(folder / "library.sqlite") as database:
        database.execute("UPDATE roots SET pieces = pieces + 1 WHERE group_id=0 AND root=0")
    with pytest.raises(ValueError, match="内容与发布版本不匹配"):
        cli.load_collection(folder)


def test_collection_rejects_republished_stream_from_other_seed(collection):
    folder, _ = collection
    path = folder / "library.sqlite"
    with sqlite3.connect(path) as database:
        stream = json.loads(database.execute("SELECT stream FROM groups WHERE id=0").fetchone()[0])
        stream["base_seed"] = 220200000
        database.execute("UPDATE groups SET stream=? WHERE id=0", (json.dumps(stream),))
    with EntryLibrary(path) as library:
        version = library.snapshot(cli.GROUPS)
    (folder / "library-version.json").write_text(json.dumps({"version": version}))
    with pytest.raises(ValueError, match="发块流与训练协议不符"):
        cli.load_collection(folder)
