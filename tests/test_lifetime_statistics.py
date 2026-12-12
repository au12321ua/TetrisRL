import pytest

from tetrisrl.experiments.lifetime_statistics import passage_summary, student95, summarize_splitting


def make_stage(attempts):
    return {"attempts": attempts, "successes": 2, "pieces": 10, "root_families": 1, "family_ess": 1}


def make_group(entries, repeats):
    return {"roots": 5, "pieces": 100, "entries": entries, "root_deaths": 0,
            "root_families": int(entries > 0), "repeats": repeats}


def test_fixed_success_weights_use_ordered_attempts_and_average_repeats_within_group():
    groups = [
        make_group(6, [[make_stage(2), make_stage(4)], [make_stage(3), make_stage(3)]]),
        make_group(3, [[make_stage(4), make_stage(2)], [make_stage(4), make_stage(2)]]),
        make_group(0, [[], []]),
    ]
    summary = summarize_splitting(groups, [10, "death"])

    # Group masses across the two gates are (4.5, 1.75), (1, 1), and (0, 0).
    assert summary["groups"] == 3
    assert summary["repeats"] == 2
    assert summary["stages"][0]["estimate"] == pytest.approx(5.5 / 9)
    assert summary["stages"][1]["estimate"] == pytest.approx(2.75 / 5.5)
    assert summary["lifetime"]["estimate"] == pytest.approx(300 / 2.75)
    assert summary["q"]["estimate"] == pytest.approx(2.75 / 15)
    assert passage_summary(groups, [10, "death"], 0, 2)["estimate"] == pytest.approx(2.75 / 9)


def test_incomplete_repeat_preserves_only_the_passage_estimates_before_it():
    groups = [
        make_group(2, [[make_stage(3), make_stage(3)]]),
        make_group(1, [[make_stage(3), {**make_stage(5), "successes": 1, "complete": False}]]),
    ]
    summary = summarize_splitting(groups, [10, "death"])

    assert summary["status"] == "insufficient"
    assert len(summary["stages"]) == 1
    assert summary["lifetime"] is None


def test_student_critical_values():
    assert student95(1) == pytest.approx(12.706204736)
    assert student95(63) == pytest.approx(1.998340542)
