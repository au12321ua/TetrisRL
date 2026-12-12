"""Independent scalar estimators and consistency checks for the release archives."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluate_lifetime import validate
from scripts.recompute import recompute
from scripts.recompute_lifetime import pilot
from scripts.recompute_recovery import checked_archive, grouped_rates
from scripts.recompute_results import paired_bootstrap
from tetrisrl.experiments.lifetime_statistics import paired_lifetime_ratio, student95
from tetrisrl.experiments.lifetime_streams import make_streams
from tetrisrl.release import frozen_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def read(path):
    return json.loads(path.read_bytes())


def test_paired_lifetime_interval_matches_explicit_deletions():
    rng = np.random.default_rng(233223004)
    for n in (4, 9, 21):
        def sample():
            return [{"group": i, "pieces": int(rng.integers(3000, 10000)), "entries": int(rng.integers(1, 80)),
                     "repeats": [[{"successes": 3, "attempts": int(rng.integers(3, 100))}
                                  for _ in range(3)] for _ in range(4)]} for i in range(n)]

        def estimate(groups, skip=None):
            mass = 0
            length = 0
            for i, group in enumerate(groups):
                if i != skip:
                    length += group["pieces"]
                    for repeat in group["repeats"]:
                        mass += group["entries"] / 4 * math.prod(2 / (stage["attempts"] - 1) for stage in repeat)
            return length / mass

        a, b = sample(), sample()
        result = paired_lifetime_ratio(a, b, [10, 12, "death"])
        point = estimate(a) / estimate(b)
        ratios = [math.log(estimate(a, i) / estimate(b, i)) for i in range(n)]
        width = np.std(ratios) * math.sqrt(n - 1) * student95(n - 1)
        assert result["estimate"] == pytest.approx(point)
        assert result["ci95"] == pytest.approx([point * math.exp(sign * width) for sign in (-1, 1)])
        with pytest.raises(ValueError, match="matching distinct"):
            paired_lifetime_ratio(a, b[::-1], [10, 12, "death"])


@pytest.mark.parametrize("multinomial", [True, False])
def test_family_bootstrap_matches_sampling_whole_families(multinomial):
    rng = np.random.default_rng(239010000)
    counts, roots = rng.integers(11, size=(53, 6)), rng.integers(11, size=53)
    assert len(np.unique(roots)) == 11
    actual = grouped_rates(counts, roots, 10, draws=129, seed=43, multinomial=multinomial)
    expected = [counts.mean(axis=0) / 10]
    stream = np.random.default_rng(43)
    for _ in range(129):
        ids = (np.repeat(np.arange(11), stream.multinomial(11, [1 / 11] * 11))
               if multinomial else stream.integers(11, size=11))
        sample = [row for i in ids for row, root in zip(counts, roots, strict=True) if root == i]
        expected.append(np.mean(sample, axis=0) / 10)
    np.testing.assert_allclose(actual, expected)


def test_paired_complete_game_bootstrap_matches_scalar():
    random = np.random.default_rng(237011155)
    a, b = random.integers(1, 100000, size=(2, 41)).tolist()
    rows = [{seed: {"lines": v} for seed, v in enumerate(games)} for games in (a, b)]
    result = paired_bootstrap(*rows, "lines", 500, 230085611)
    stream = np.random.default_rng(230085611)
    samples = []
    for _ in range(500):
        ids = stream.integers(41, size=41)
        first, second = (sum(side[i] for i in ids) for side in (a, b))
        samples.append([(first-second) / 41, first / second])
    assert result["ratio"] == pytest.approx(sum(a) / sum(b))
    np.testing.assert_allclose([result["ci95"], result["ratio_ci95"]], np.percentile(
        samples, [2.5, 97.5], axis=0).T)


def test_frozen_protocol_streams_and_weights():
    directory = DATA / "h20-lifetime"
    base = read(directory / "protocol.json")
    recovery = [read(directory / f"r{rnd}.json") for rnd in (1300, 1400, 1500)]
    for protocol in [base, *recovery, read(DATA / "training/collection-protocol.json")]:
        validate(protocol)
        for key, value in (("height_bonus", 1), ("gamma", .9), ("sha256", "bad"), ("inference", "cpu")):
            with pytest.raises(ValueError):
                validate({**protocol, "policy": {**protocol["policy"], key: value}})
    for phase in ("collection", "branch"):
        paired = {make_streams(p, phase, 3) for p in recovery}
        assert len(paired) == 1 and make_streams(base, phase, 3) not in paired
    path = frozen_checkpoint(base["policy"]["sha256"])
    with pytest.raises(ValueError, match="SHA-256"):
        frozen_checkpoint(recovery[-1]["policy"]["sha256"], path)
    with pytest.raises(ValueError, match="SHA-256"):
        checked_archive(path, "mislabelled")
    with pytest.raises(ValueError, match="archived protocol"):
        validate({**recovery[0], "collection_seed": 23})


def test_archived_comparisons_are_reproducible():
    data = recompute(DATA)
    high, low = data["h20"], data["h10"]
    assert [round(row["lines_mean"]) for row in low["summary"].values()] == [78546, 61482, 69304, 76951, 8450]
    assert all(row["truncated_fraction"] == 0 for row in low["summary"].values())
    assert low["paired"]["r1500_over_r1200"]["ratio_ci95"] == pytest.approx([.784, 1.234], abs=.0005)
    assert high["network"]["groups"] == 224
    assert [v["groups"] for v in high["recovery"].values()] == [32, 32, 32]
    assert high["tetr-ai_direct"]["episodes"] == 250
    for key, values in (("r1500_over_r1200", [19.22, 14.53, 25.43]),
                        ("r1500_over_tetr-ai_direct", [6.53, 4.87, 8.75]),
                        ("r1500_over_r1300", [.81, .61, 1.09])):
        ratio = high["lifetime_ratios"][key]
        assert [ratio["estimate"], *ratio["ci95"]] == pytest.approx(values, abs=.005)
    fixed = data["continuations"]
    assert fixed["attempts_per_arm"] == 30000
    assert [fixed["reached_14_16_18"][arm][-1] for arm in ("baseline1500", "mixed1500")] == [361, 26]
    assert fixed["same_round"]["1500"]["reduction"]["ci95"] == pytest.approx([.898, .955], abs=.0005)
    assert data["training"]["live_12_to_18"] == {"ordinary": 15, "recovery": 74023}
    assert data["training"]["library"]["evaluation_overlap"] == 0


def test_exploratory_groups_are_kept_separate():
    data = pilot(DATA / "h20-lifetime/pilot")
    assert [v["groups"] for v in data["exploratory"].values()] == [8, 8]
    assert data["r1400_over_r1300"]["estimate"] == pytest.approx(.389, abs=.0005)
