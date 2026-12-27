"""Check the linear-policy archive independently of P-024's network screen."""

import math

import numpy as np
import pytest

from scripts.recompute_p024_controls import load_groups, recompute, split_summary


def test_four_linear_controls():
    result = recompute()
    for name, mean, se, median, pieces, entries in [
        ("A0", 8703, 498, 6349, 719837769, 4400),
        ("A1", 8155, 491, 5692.5, 1039657713, 3978),
        ("A2", 8156, 515, 5303, 736189211, 4457),
        ("A3", 11105, 672, 8239.5, 602538114, 2265),
    ]:
        low, high = result["h10"][name], result["h20"][name]
        assert low["episodes"] == 256 and low["truncated_count"] == 0
        assert low["lines_mean"] == pytest.approx(mean, abs=.5)
        assert low["lines_se"] == pytest.approx(se, abs=.5)
        assert low["lines_median"] == median
        assert high["lifetime_pieces"]["estimate"] == pytest.approx(pieces, abs=.5)
        assert high["entries"] == entries
    for pair, lines, pieces in [
        ("A1/A0", [.937, .799, 1.096], [1.444, .873, 2.391]),
        ("A3/A2", [1.361, 1.164, 1.592], [.818, .518, 1.294]),
        ("A3/A0", [1.276, 1.088, 1.500], [.837, .510, 1.375]),
    ]:
        lo = result["pairs"][pair]["h10_lines"]
        hi = result["pairs"][pair]["h20_lifetime_ratio"]
        assert [lo["ratio"], *lo["ratio_ci95"]] == pytest.approx(lines, abs=.0005)
        assert [hi["estimate"], *hi["ci95"]] == pytest.approx(pieces, abs=.0005)


def test_loss_weight_matches_explicit_successive_stages():
    rng = np.random.default_rng(241819991)
    groups = []
    pieces = entries = deaths = 0
    for _ in range(32):
        n, k = map(int, rng.integers([100000, 10], [600000, 180]))
        mass = k
        stages = []
        for t in rng.integers(64, 1100, size=6):
            mass = mass * 63 / (int(t) - 1)
            stages.append({"successes": 64, "attempts": int(t)})
        groups.append({"pieces": n, "entries": k, "repeats": [stages]})
        pieces += n
        entries += k
        deaths += mass
    result = split_summary(groups)
    assert math.isclose(result["lifetime_pieces"]["estimate"], pieces / deaths)
    assert math.isclose(result["loss_given_entry"]["estimate"], deaths / entries)
    assert math.isclose(result["pieces_per_entry"]["estimate"], pieces / entries)


def test_incomplete_groups_are_rejected(tmp_path):
    path = tmp_path / "stages.csv"
    path.write_text("policy,group,roots,pieces,entries,attempts10,attempts12,attempts14,"
                    "attempts16,attempts18,attempts_death\nA0,0,128,9000,50,64,64,64,64,64,63\n")
    with pytest.raises(ValueError, match="invalid splitting counts"):
        load_groups(path)
