"""Verify the paired resampling, historical reference and selected checkpoints."""

from hashlib import sha256
import json
import math
import statistics

import numpy as np
import pytest

from scripts.recompute_p024 import DATA as BASE
from scripts.recompute_p024 import read_panels
from scripts.recompute_width import DATA, HEIGHTS, aggregate, read_panel, recompute


def scalar_metrics(panel):
    """Pool each model independently with scalar sums in the original row order."""
    means = {h: [statistics.mean(col) for col in zip(*rows, strict=True)] for h, rows in panel.items()}
    ratios = [[row[0] / value for value in row[1:]] for row in means.values()]
    scores = [statistics.geometric_mean(values) for values in zip(*ratios, strict=True)]
    lifetimes = [1 / value for value in means[20][1:]]
    return scores, ratios, lifetimes


@pytest.mark.parametrize("stage", ["coarse", "fine"])
def test_paired_draws_match_scalar_calculation(stage):
    rng = np.random.default_rng(93240)
    # Exercise the chunk boundary and both historical random stream conventions.
    config = json.loads((DATA / "protocol.json").read_text())[stage]
    config["draws"] = 514
    seed = config["bootstrap_seed"]
    panel = {h: rng.uniform(0.1, 1, (int(rng.integers(3, 9)), 4)) / 10**(h//2) for h in HEIGHTS}
    common = np.random.default_rng(seed)
    draws = {}
    for h, x in panel.items():
        gen = common if stage == "coarse" else np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, h)))
        draws[h] = gen.integers(len(x), size=(config["draws"], len(x)))
    expected = [scalar_metrics(panel)]
    for i in range(config["draws"]):
        expected.append(scalar_metrics({h: [x[j] for j in draws[h][i]] for h, x in panel.items()}))
    for actual, wanted in zip(aggregate(panel, config), zip(*expected, strict=True), strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=1e-12, atol=0)


def test_reference_matches_archived_deep_restart_groups():
    reference = read_panels(BASE, json.loads((BASE / "protocol.json").read_text()))
    protocol = json.loads((DATA / "protocol.json").read_text())
    for stage, old in [("coarse", "initial"), ("fine", "fine"), ("late", "warm256")]:
        _, panel = read_panel(DATA, protocol, stage)
        for h, x in panel.items():
            # Width screening used only groups 0–7 of the 16 published H20 fine groups.
            np.testing.assert_allclose(x[:, 0], reference[old][h][:len(x), 0], rtol=1e-12, atol=0)


def test_reject_corrupt_group_file(tmp_path):
    protocol = json.loads((DATA / "protocol.json").read_text())
    path = tmp_path / "fine.csv"
    rows = (DATA / path.name).read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(rows[:2] + rows[1:]))
    with pytest.raises(ValueError, match="checksum"):
        read_panel(tmp_path, protocol, "fine")
    protocol["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="misordered group"):
        read_panel(tmp_path, protocol, "fine")


def test_published_comparison():
    data = recompute()
    json.dumps(data, allow_nan=False)
    curves = data["coarse"]
    for width, count, regular, dense in [(128, 45, 1200, 1194), (256, 49, 1080, 1092)]:
        points = {r["round"]: r["score"] for r in curves if r["width"] == width}
        assert len(points) == count
        assert max(range(0, 1201, 30), key=points.get) == regular
        assert max(points, key=points.get) == dense
    assert [x["round"] for x in data["fine"]] == [1104, 1092, 1080, 1200, 1194, 1176]
    np.testing.assert_allclose([r["score"] for r in data["fine"]],
                               [2.6695, 2.6079, 2.5950, 2.1730, 2.0792, 2.0586], atol=5e-5, rtol=0)
    chosen = [r for r in data["fine"] if r["selected"]]
    assert [(r["width"], r["round"]) for r in chosen] == [(256, 1104), (128, 1200)]
    for row, route, target in zip(chosen, ["p030", "p029"], [[435.3, 390.4, 482.0], [307.9, 294.5, 322.6]], strict=True):
        file = DATA.parents[1] / "models" / f"{route}-s101-r{row['round']}-avg.pt"
        assert sha256(file.read_bytes()).hexdigest() == row["sha256"]
        np.testing.assert_allclose(np.array([row["lifetime"], *row["lifetime_ci95"]]) / 1e8, target, atol=.05, rtol=0)
    pair = data["comparison"]
    np.testing.assert_allclose([pair["estimate"], *pair["ci95"]], [1.2285, 1.1943, 1.2633], atol=5e-5, rtol=0)
    lo, hi = data["pairs"]["256-1104/256-1092"]["ci95"]
    assert lo < 1 < hi
    assert data["coarse_256_peak_halves"] == ["256-1092", "256-1080"]
    changes = data["coarse_comparisons"]
    for label, low, high in [("256-600/256-300", 1.343, .614), ("256-1200/256-600", 1.446, 6.603)]:
        assert round(changes[label]["low_four"], 3) == low
        assert round(changes[label]["by_height"]["20"], 3) == high
    for key in ("half1", "half2", "warm256"):
        assert data["sensitivity"][key] == ["128-1200", "256-1104"]
    assert data["sensitivity"]["leave_one"] == {"256-1104": 488, "128-1200": 488}
    at_height = {(r["width"], r["round"]): r["by_height"]["20"] for r in curves}
    for segment, published in zip(["630-1200", "630-900", "930-1200"], [1.229, .894, 1.687], strict=True):
        start, stop = map(int, segment.split("-"))
        mean = statistics.geometric_mean(at_height[256, r] / at_height[128, r] for r in range(start, stop+1, 30))
        assert math.isclose(data["matched_rounds"][segment]["h20"]["estimate"], mean, rel_tol=1e-12)
        assert round(mean, 3) == published
