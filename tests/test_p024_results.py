"""Independent checks of the weighted P-024 screening tables."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.recompute_p024 import DATA, bootstrap, point, read_panels, recompute


def scalar_scores(panel):
    """Pool one model and height at a time before forming each risk ratio."""
    ratios = []
    for rows in panel.values():
        totals = [math.fsum(values) for values in zip(*rows, strict=True)]
        ratios.append([totals[0] / value for value in totals])
    columns = list(zip(*ratios, strict=True))
    return ratios, [min(row) for row in columns], [math.prod(row) ** (1 / len(row)) for row in columns]


def test_bootstrap_matches_paired_row_draws():
    rng = np.random.default_rng(2400960)
    for heights in [(7, 20), (7, 8, 10, 12, 16, 20)]:
        panel = {h: rng.random((int(rng.integers(4, 12)), 5)) / 10 ** (h // 2) for h in heights}
        for vector, reference in zip(point(panel), scalar_scores(panel), strict=True):
            np.testing.assert_allclose(vector, reference, rtol=1e-13)
        seed, draws = 2400961, 101
        streams = {h: np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, h))) for h in heights}
        expected = []
        for _ in range(draws):
            sample = {h: [x[j] for j in streams[h].integers(len(x), size=len(x))] for h, x in panel.items()}
            expected.append(scalar_scores(sample))
        for vector, reference in zip(bootstrap(panel, seed, draws), zip(*expected, strict=True), strict=True):
            np.testing.assert_allclose(vector, reference, rtol=1e-13)


def test_locked_development_choice():
    result = recompute()
    screen = result["screen"]
    assert screen["shortlist"] == ["1326", "1290", "1350", "1296", "1314", "1422"]
    assert screen["finalists"] == ["1326", "1290", "1314"]
    a, b = screen["initial"]["halves"]
    assert not set(a).intersection(b)
    assert [screen[k]["top_three_changes"] for k in ("initial", "retest", "combined")] == [17, 0, 0]
    assert all(set(part) == set(screen["finalists"]) for part in screen["retest"]["halves"])
    assert len(screen["flags"]) == 5
    assert all(x["height"] == 20 and 1 < x["retest"] < 1.5 <= x["initial"] for x in screen["flags"])
    assert result["trigger"] == {"weakest_is_20": False, "changes_without_20": True}
    assert result["without20"]["choice"] == "1314"
    assert result["first8"]["choice"] == result["extra8"]["choice"] == "1326"
    assert [panel["choice"] for panel in result["base_halves"]] == ["1314", "1326"]
    assert [panel["choice"] for panel in result["final_halves"]] == ["1326", "1326"]
    assert result["leave_one"] == {"top_score": {"1326": 496}, "top_floor": {"1326": 495, "1314": 1}}
    primary = result["primary"]
    assert primary["choice"] == result["warm256"]["choice"] == "1326"
    assert primary["eligible"] == ["1326", "1314"]
    assert primary["groups"] == [90, 90, 90, 90, 120, 16]
    assert primary["models"]["1326"]["score"] == pytest.approx([1.1201, 1.0946, 1.1465], abs=5e-5)
    assert primary["pairs"]["1326/1314"]["score"] == pytest.approx([1.0076, .9842, 1.0319], abs=5e-5)
    assert primary["pairs"]["1326/old10"]["score"] == pytest.approx([1.0279, 1.0021, 1.0538], abs=5e-5)
    later = result["warm256"]["pairs"]["1326/old10"]["score"]
    assert later == pytest.approx([1.0242, .9960, 1.0529], abs=5e-5)
    assert result["concentration"][20]["1326"]["largest_root"] == pytest.approx(.0425, abs=5e-5)


def test_archive_metadata_and_checksums(tmp_path):
    protocol = json.loads((DATA / "protocol.json").read_bytes())
    directory = Path(__file__).resolve().parents[1] / "models"
    registry = json.loads((directory / "index.json").read_bytes())["models"]
    for name, model in protocol["models"].items():
        assert registry[model]["sha256"] == protocol["snapshots"][name]
    assert set(protocol["snapshots"]) == set(protocol["stages"]["initial"]["models"])
    fine = protocol["stages"]["fine"]
    budget = sum(n * size * steps for n, size, steps in zip(fine["groups"], fine["slots"], protocol["steps"], strict=True))
    assert budget * len(fine["models"]) == protocol["audit"]["fine_moves"] == 179896320
    (tmp_path / "screen.csv").write_bytes((DATA / "screen.csv").read_bytes()[:-50])
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_panels(tmp_path, protocol)
