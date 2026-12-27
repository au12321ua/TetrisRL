import csv
from xml.etree import ElementTree

from scripts.plot_p024 import DATA, recompute, render


def test_screening_plot():
    svg = (DATA / "ratios.svg").read_text(encoding="utf-8")
    assert svg == render(recompute())
    assert len(ElementTree.fromstring(svg).findall(".//{*}circle")) == 8


def test_training_steps_and_fork():
    with (DATA / "training.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["round"]) for row in rows] == list(range(1, 1501))
    assert sum(int(row["updates"]) for row in rows) == 750_000
    assert sum(int(row["transitions"]) for row in rows) == 48_384_000
    for i, row in enumerate(rows):
        assert int(row["batch_size"]) == (1020 if i < 1200 else 2040)
        for slots, h in enumerate([10, 12, 16, 20], 1):
            assert int(row[f"restart{h}"]) == (0 if i < 1200 else 128 * slots)
