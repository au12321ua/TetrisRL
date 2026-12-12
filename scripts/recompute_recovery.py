"""Check recorded continuations and recovery training counts with NumPy only."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_archive(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"data SHA-256 mismatch for {path.name}")
    return np.load(path, allow_pickle=False)


def grouped_rates(counts, roots, repeats, *, draws, seed, multinomial):
    """Resample whole root families. All arms in a draw use the same root multiplicities."""
    families, index, size = np.unique(roots, return_inverse=True, return_counts=True)
    n = len(families)
    totals = np.zeros((n, counts.shape[1] + 1), dtype=np.int64)
    np.add.at(totals[:, :-1], index, counts)
    totals[:, -1] = size * repeats
    rng = np.random.default_rng(seed)
    rates = np.empty((draws + 1, counts.shape[1]))
    rates[0] = counts.sum(axis=0) / (len(roots) * repeats)
    # The two historical studies used equivalent resampling schemes with distinct RNG calls.
    for start in range(1, len(rates), 64):
        k = min(64, len(rates) - start)
        if multinomial:
            weights = rng.multinomial(n, np.full(n, 1 / n), size=k)
            sample = weights @ totals
        else:
            sample = totals[rng.integers(n, size=(k, n))].sum(axis=1)
        rates[start:start + k] = sample[:, :-1] / sample[:, -1:]
    return rates


def interval(values):
    draws = values[1:]
    if not np.isfinite(values).all():
        raise ValueError("undefined bootstrap contrast")
    return {"estimate": float(values[0]), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def continuations(directory):
    spec = read_json(directory / "protocol.json")
    n, repeats = spec["entries"], spec["repeats"]
    roots, counts = {}, {}
    for origin, entry in spec["entries_files"].items():
        with checked_archive(directory / entry["file"], entry["sha256"]) as data:
            roots[origin] = data["roots"]
            if roots[origin].shape != (n,) or len(np.unique(roots[origin])) != entry["families"]:
                raise ValueError(f"wrong root count for {origin}")
    with checked_archive(directory / "outcomes.npz", spec["outcomes_sha256"]) as data:
        for label, run in spec["outcomes"].items():
            last, pieces = data[label], data[label + "_pieces"]
            if (last.shape != (n, repeats) or not np.isin(last, [0, *spec["gates"]]).all()
                    or pieces.shape != last.shape or np.any(pieces <= 0)):
                raise ValueError(f"invalid continuation records for {label}")
            if "switch_at" in run:
                position, base = data[label + "_switch"], data[run["policy"]]
                switched = position >= 0
                if (not np.array_equal(switched, base >= run["switch_at"])
                        or np.any(last[~switched] != base[~switched]) or np.any(position[switched] < 1)
                        or np.any(position[switched] >= pieces[switched])):
                    raise ValueError(f"inconsistent handoff for {label}")
            counts[label] = np.stack([(last >= g).sum(axis=1) for g in spec["gates"]], axis=1)

    def rates_for(origin, names, *, multinomial):
        if any(spec["outcomes"][k]["entries"] != origin for k in names):
            raise ValueError("cannot pair different entry sets")
        rates = grouped_rates(np.column_stack([counts[name] for name in names]), roots[origin], repeats,
                              draws=spec["bootstrap_draws"], seed=spec["bootstrap_seed"],
                              multinomial=multinomial)
        return dict(zip(names, np.split(rates, len(names), axis=1), strict=True))

    diagnostic = rates_for("p013", ["p013", "tetrai", "p013_to_14", "p013_to_16",
                                    "tetrai_to_14", "tetrai_to_16"], multinomial=True)
    heuristic = rates_for("tetrai", ["p013_on_tetrai", "tetrai_on_tetrai"], multinomial=True)
    result = {
        "attempts_per_arm": n * repeats,
        "families": {k: len(np.unique(v)) for k, v in roots.items()},
        "reached_14_16_18": {k: v.sum(axis=0).tolist() for k, v in counts.items()},
        "diagnostic_rates": {k: interval(a[:, 2]) for k, a in (diagnostic | heuristic).items()},
        "strategy_ratio_on_p013": interval(diagnostic["p013"][:, 2] / diagnostic["tetrai"][:, 2]),
        "strategy_ratio_on_tetrai": interval(heuristic["p013_on_tetrai"][:, 2] / heuristic["tetrai_on_tetrai"][:, 2]),
        "handoff_fraction_of_gap": {}, "same_round": {},
    }
    for original, other in (("p013", "tetrai"), ("tetrai", "p013")):
        before, after = diagnostic[original][:, 2], diagnostic[other][:, 2]
        for gate in (14, 16):
            label = f"{original}_to_{gate}"
            result["handoff_fraction_of_gap"][label] = interval(
                (before - diagnostic[label][:, 2]) / (before - after))

    for rnd in (1300, 1400, 1500):
        baseline, mixed = rates_for("p013", [f"baseline{rnd}", f"mixed{rnd}"], multinomial=False).values()
        ratio = mixed[:, 2] / baseline[:, 2]
        result["same_round"][str(rnd)] = {
            "baseline": interval(baseline[:, 2]), "mixed": interval(mixed[:, 2]),
            "difference": interval(mixed[:, 2] - baseline[:, 2]),
            "reduction": interval(1 - ratio), "ratio": interval(ratio),
        }
    return result


def check_starts(directory):
    """Check provenance and compare all 20 row masks, including empty rows, against evaluation."""
    spec = read_json(directory / "starts.json")
    source = spec["source"]
    protocol = (directory / "collection-protocol.json").read_bytes()
    if sha256(protocol).hexdigest() != source["protocol_sha256"]:
        raise ValueError("training collection protocol SHA-256 mismatch")
    boards = set()
    sizes = {}
    with checked_archive(directory / "starts.npz", spec["npz"]["sha256"]) as data:
        if (data["source_version"].item() != source["version"]
                or data["purpose"].item() != spec["purpose"]
                or any(data[key].item() != spec[key] for key in ("collection_seed", "branch_seed"))):
            raise ValueError("wrong source for training entries")
        for gate in (12, 14, 16):
            rows, roots = data[f"rows_{gate}"], data[f"roots_{gate}"]
            if rows.shape != (4096, 20) or roots.shape != (4096,) or np.any(rows >= 1023):
                raise ValueError(f"invalid training entries at {gate}")
            boards.update(row.tobytes() for row in rows)
            sizes[str(gate)] = len(rows)
    recovery = directory.parent / "recovery"
    for entry in read_json(recovery / "protocol.json")["entries_files"].values():
        with checked_archive(recovery / entry["file"], entry["sha256"]) as data:
            if any(row.tobytes() in boards for row in data["rows"]):
                raise ValueError("training and evaluation positions overlap")
    return {"rows_per_gate": sizes, "evaluation_overlap": 0}


def training(directory):
    report = read_json(directory / "run.json")
    with (directory / "rounds.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if [int(row["round"]) for row in rows] != list(range(1201, 1501)):
        raise ValueError("incomplete recovery training history")

    def total(*fields):
        return sum(int(row[f]) for row in rows for f in fields)

    bands = ("12-14", "14-16", "16-18")
    live = total(*(b + "_collected_live" for b in bands))
    special = total(*(b + "_special_live" for b in bands))
    starts = total("starts12", "starts14", "starts16")
    finished = total("recovered", "terminated", "capped")
    if (total("transitions") != report["transitions"] or len(rows) * report["updates_per_round"] != report["updates"]
            or starts - finished != 4 or any(int(row["gate_steps"]) != 512 for row in rows)):
        raise ValueError("inconsistent training counts")
    samples = total("draws12", "draws14", "draws16")
    return {"library": check_starts(directory),
            "transitions": total("transitions"), "updates": report["updates"], "gate_steps": total("gate_steps"),
            "starts": starts, "completed": finished, "special_draws": samples,
            "share_of_all_draws": samples / (total("batch_size") * report["updates_per_round"]),
            "live_12_to_18": {"ordinary": live - special, "recovery": special}}


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    print(json.dumps({"continuations": continuations(results / "recovery"),
                      "training": training(results / "training")}, indent=2, allow_nan=False))
