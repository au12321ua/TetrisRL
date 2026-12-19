"""Evaluate high-20 Tetris lifetime with regenerative forward-flux sampling."""

import argparse
from contextlib import contextmanager
import json
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
from threading import Thread
from time import monotonic, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tetrisrl.experiments.io import write_json
from tetrisrl.experiments.lifetime_branches import run_excursions
from tetrisrl.experiments.lifetime_library import BOUNDARY, HEIGHT, WIDTH, EntryLibrary
from tetrisrl.experiments.lifetime_streams import PAPER_STREAM_KEY, PAIRED_STREAM_KEY, P013_SHA256, make_streams
from tetrisrl.experiments.seeds import check_learning_seeds
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.release import ROOT, TETRAI, frozen_checkpoint


GATES = [10, 12, 14, 16, 18]
STOP_REASONS = {"failed": "worker failed", "time_limit": "wall-clock budget exhausted",
                "interrupted": "interrupted"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(path, document):
    if path.exists():
        if read_json(path) != document:
            raise ValueError(f"resume data differs from the registered protocol: {path}")
    else:
        write_json(path, document)


def validate(config):
    dimensions = ("width", "height", "boundary", "gates", "rules", "randomizer")
    if tuple(config.get(key) for key in dimensions) != (WIDTH, HEIGHT, BOUNDARY, GATES, PROJECT_RULES, "iid"):
        raise ValueError("this protocol requires 10×20 iid v2 and mean-height gates 8, 10, 12, 14, 16, 18")
    policy = config["policy"]
    if policy.get("inference") == "graph_fp32":
        if (policy.get("height_bonus"), policy.get("gamma")) != (0.0, 0.99):
            raise ValueError("the archived policies use gamma 0.99 and zero height bonus")
        if config.get("stream_key") == PAPER_STREAM_KEY:
            if not any(config == read_json(ROOT / "results" / "paper" / f"{arm}.json") for arm in "ABC"):
                raise ValueError("expected an archived paper protocol")
        elif "stream_key" in config:
            folder = ROOT / "results" / "h20-lifetime"
            if config["stream_key"] != PAIRED_STREAM_KEY or not any(
                config == read_json(folder / f"r{rnd}.json") for rnd in (1300, 1400, 1500)
            ):
                raise ValueError("recovery weights and paired streams must match an archived protocol")
        elif policy != {"name": "P-013 seed101 average-001200", "sha256": P013_SHA256,
                        "inference": "graph_fp32", "gamma": 0.99, "height_bonus": 0.0}:
            raise ValueError("expected the original frozen policy for the unpaired protocol")
    elif policy != {"name": TETRAI, "inference": "native"} or "stream_key" in config:
        raise ValueError(f"expected a frozen graph_fp32 policy or native {TETRAI}")
    groups = config["groups"]
    if not groups or any(type(group) is not int or group < 0 for group in groups) or groups != sorted(set(groups)):
        raise ValueError("groups must be strictly increasing nonnegative integers")
    targets, caps = config["successes"], config["attempt_caps"]
    if len(targets) != 6 or len(caps) != 6 or any(
        type(n) is not int or type(cap) is not int or not 2 <= n <= cap for n, cap in zip(targets, caps)
    ):
        raise ValueError("each of the six stages must specify 2 <= successes <= attempt cap")
    counts = ("roots_per_group", "branch_repeats", "collect_batch_size", "branch_batch_size")
    counts += tuple(k for k in ("wall_budget_seconds", "survival_time") if k in config)
    if any(type(config[key]) is not int or config[key] < 1 for key in counts):
        raise ValueError("sample counts, survival horizon, batch sizes and time budget must be positive integers")
    check_learning_seeds([config["collection_seed"]], [config["branch_seed"]])


def collect(step, lib, config, output):
    for group in config["groups"]:
        streams = make_streams(config, "collection", group)
        before = lib.group_summary(group)
        if before is not None and before.complete:
            continue
        path = output / f"collection-{group:04d}.json"
        timing = read_json(path) if path.exists() else {"group": group, "wall_seconds": 0., "timed_pieces": 0}
        start = monotonic()
        try:
            summary = lib.collect_group(step, group=group, roots=config["roots_per_group"], streams=streams,
                                        policy=config["policy"], batch_size=config["collect_batch_size"])
        finally:
            timing["wall_seconds"] += monotonic() - start
            now = lib.group_summary(group)
            if now is not None:
                timing["timed_pieces"] += now.pieces - (before.pieces if before else 0)
                timing.update(pieces=now.pieces, roots=now.roots, entries=now.entries)
            write_json(path, timing)
        if not summary.complete:
            raise RuntimeError(f"collection group {group} is incomplete")
        print(f"collect group={group} pieces={summary.pieces} entries={summary.entries}", flush=True)
    return lib.snapshot(config["groups"])


def branch_path(output, group, repeat):
    return output / f"branch-{group:04d}-{repeat:03d}.json"


def branch_signature(version, group, repeat):
    return {"version": version, "group": group, "repeat": repeat}


def read_branch(path, signature):
    raw = read_json(path)
    if raw["signature"] != signature:
        raise ValueError(f"branch file differs from the registered entry library: {path}")
    return raw["result"]


def split(step, lib, config, version, output):
    for group in config["groups"]:
        entries = lib.read_entries(version, group)
        for repeat in range(config["branch_repeats"]):
            path = branch_path(output, group, repeat)
            signature = branch_signature(version, group, repeat)
            if path.exists():
                read_branch(path, signature)
                continue
            result = run_excursions(step, group, entries.rows, entries.roots, entries.dead,
                                    streams=make_streams(config, "branch", group, repeat),
                                    successes=tuple(config["successes"]), caps=tuple(config["attempt_caps"]),
                                    batch_size=config["branch_batch_size"])
            write_json(path, {"signature": signature, "result": result})
            print(f"branch group={group} repeat={repeat} status={result['status']}", flush=True)


def checked_snapshot(lib, config, version):
    snapshot = lib.read_snapshot(version)
    if snapshot.policy != config["policy"] or [g.group for g in snapshot.groups] != config["groups"]:
        raise ValueError("entry library policy or collection groups differ from the protocol")
    for group in snapshot.groups:
        expected = make_streams(config, "collection", group.group)
        saved = lib.read_stream(version, group.group)
        if group.roots != config["roots_per_group"] or (
            saved["base_seed"], saved["config_key"], saved["replicate"], saved["batch"]
        ) != (expected.base_seed, list(expected.config_key), expected.replicate, expected.batch):
            raise ValueError("entry library root counts or seed streams differ from the protocol")
    return snapshot


def collect_and_split(config, output, phase, model):
    from tetrisrl.experiments.lifetime_policy import FrozenBoardStepper
    from tetrisrl.native.heuristic import tetrai_step_batch

    marker = output / "library-version.json"
    library_path = output / "library.sqlite"
    if marker.is_file() and not library_path.is_file():
        raise ValueError("the recorded entry library is missing")
    if phase == "split" and not marker.is_file():
        raise ValueError("split requires completed collection in the output directory")

    def load_step():
        if config["policy"]["inference"] == "native":
            return tetrai_step_batch
        import torch
        torch.set_num_threads(1)
        if "allocator_limit_MiB" in config:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., config["allocator_limit_MiB"] * 2**20 / total))
        return FrozenBoardStepper(model, expected_sha256=config["policy"]["sha256"])

    with EntryLibrary(library_path) as lib:
        step = None
        if marker.exists():
            version = read_json(marker)["version"]
        else:
            step = load_step()
            version = collect(step, lib, config, output)
            record(marker, {"version": version})
        checked_snapshot(lib, config, version)
        if phase in ("split", "all") and any(
            not branch_path(output, group, repeat).exists()
            for group in config["groups"] for repeat in range(config["branch_repeats"])
        ):
            split(step or load_step(), lib, config, version, output)


def report(config, output, *, reason=None):
    marker = output / "library-version.json"
    library_path = output / "library.sqlite"
    if not marker.is_file() or not library_path.is_file():
        groups = []
        if library_path.is_file():
            with EntryLibrary(library_path) as lib:
                groups = [lib.group_summary(group) for group in config["groups"]]
        return {"status": "insufficient", "reason": reason or "collection incomplete",
                "planned_groups": len(config["groups"]),
                "complete_groups": sum(bool(group and group.complete) for group in groups),
                "collection_pieces": sum(group.pieces for group in groups if group),
                "lifetime": None}

    from tetrisrl.experiments.lifetime_statistics import summarize_splitting

    version = read_json(marker)["version"]
    groups, runs = [], []
    with EntryLibrary(library_path) as lib:
        snapshot = checked_snapshot(lib, config, version)
        for group in snapshot.groups:
            repeats = []
            for repeat in range(config["branch_repeats"]):
                path = branch_path(output, group.group, repeat)
                if not path.exists():
                    repeats.append([])
                    continue
                run = read_branch(path, branch_signature(version, group.group, repeat))
                runs.append(run)
                repeats.append([
                    {"attempts": stage["cost"]["attempts"], "successes": stage["successes"],
                     "pieces": stage["cost"]["pieces"], "root_families": stage["output_roots"],
                     "family_ess": stage["family_ess"], "complete": stage["p"] is not None}
                    for stage in run["stages"]
                ])
            groups.append({"group": group.group, "pieces": group.pieces, "entries": group.entries,
                           "roots": group.roots, "root_deaths": group.deaths,
                           "root_families": len(set(lib.read_entries(version, group.group).roots)),
                           "repeats": repeats})

    summary = summarize_splitting(groups, [*config["gates"], "death"], survival_time=config.get("survival_time"))
    expected_runs = len(groups) * config["branch_repeats"]
    summary.update(library_version=version, recorded_branch_repeats=len(runs),
                   expected_branch_repeats=expected_runs,
                   branch_wall_seconds=sum(run["cost"]["wall_seconds"] for run in runs),
                   branch_accepted_pieces=sum(run["cost"]["accepted_pieces"] for run in runs))
    if len(runs) < expected_runs:
        summary.update(status="insufficient", reason=reason or "branch repeats incomplete", lifetime=None)
    elif summary["status"] == "insufficient":
        summary["reason"] = "attempt cap reached"
    timings = [output / f"collection-{group['group']:04d}.json" for group in groups]
    if all(path.is_file() for path in timings):
        logs = [read_json(path) for path in timings]
        if all(log["timed_pieces"] == group["pieces"] for log, group in zip(logs, groups, strict=True)):
            summary["collection_wall_seconds"] = sum(log["wall_seconds"] for log in logs)
    return summary


@contextmanager
def interrupt_on_terminate():
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_worker(config, output, phase, model, seconds):
    parent = multiprocessing.parent_process()

    def stop_if_orphaned():
        # A killed supervisor must not leave an evaluator writing into a later run.
        wait([parent.sentinel])
        os._exit(130)

    Thread(target=stop_if_orphaned, daemon=True).start()

    # The parent enforces the elapsed deadline even if native inference blocks Python.
    def deadline(_signum, _frame):
        raise TimeoutError("wall-clock budget exhausted")

    signal.signal(signal.SIGALRM, deadline)
    if seconds is not None:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        with interrupt_on_terminate():
            collect_and_split(config, output, phase, model)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except TimeoutError:
        raise SystemExit(124) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def run_with_budget(config, output, phase, model):
    path = output / "runtime.json"
    runs = read_json(path) if path.is_file() else []
    budget = config.get("wall_budget_seconds")
    spent = 0.
    for run in runs:
        elapsed = run["wall_seconds"]
        if elapsed is None:
            # Recover the journal after an unclean supervisor exit.
            elapsed = max(0., time() - run["started_at"])
            if budget is not None:
                elapsed = min(elapsed, max(0., budget - spent))
            run.update(wall_seconds=elapsed, status="interrupted")
        spent += elapsed
    remaining = budget - spent if budget is not None else None
    if remaining is not None and remaining <= 0:
        write_json(path, runs)
        return 124

    started = monotonic()
    event = {"phase": phase, "started_at": time(), "wall_seconds": None, "status": "running"}
    runs.append(event)
    write_json(path, runs)
    worker = multiprocessing.get_context("spawn").Process(
        target=run_worker, args=(config, output, phase, model, remaining))
    status = "failed"
    try:
        with interrupt_on_terminate():
            worker.start()
            worker.join(None if remaining is None else max(0., remaining - (monotonic() - started)))
            if worker.is_alive():
                status = "time_limit"
                worker.kill()
                return 124
            if worker.exitcode == 124:
                status = "time_limit"
                return 124
            if worker.exitcode == 130:
                status = "interrupted"
                return 130
            if worker.exitcode != 0:
                return 1
            status = "complete"
            return 0
    except KeyboardInterrupt:
        status = "interrupted"
        return 130
    finally:
        if worker.pid is not None:
            if worker.is_alive():
                worker.terminate()
                worker.join(2)
                if worker.is_alive():
                    worker.kill()
            worker.join()
        elapsed = monotonic() - started
        event.update(wall_seconds=remaining if status == "time_limit" else elapsed, status=status)
        write_json(path, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("collect", "split", "report", "all"), default="all")
    parser.add_argument("--smoke", action="store_true", help="run the first collection group and first branch repeat")
    parser.add_argument("--model", type=Path, help="supply the exact checkpoint named by the protocol")
    args = parser.parse_args()
    config = read_json(args.protocol)
    validate(config)
    if config.get("purpose") == "p020-training-v1" and (args.phase != "collect" or args.smoke):
        parser.error("training data requires --phase collect and all registered groups")
    if args.model and config["policy"]["inference"] == "native":
        parser.error("--model is only used for a network protocol")
    if args.smoke:
        config = {**config, "groups": config["groups"][:1], "branch_repeats": 1}
    args.output.mkdir(parents=True, exist_ok=True)

    from tetrisrl.learning.fvi.checkpoints import run_lock

    with run_lock(args.output / "lifetime", "evaluate"):
        record(args.output / "protocol.json", config)
        code = 0
        collected = ((args.output / "library-version.json").is_file()
                     and (args.output / "library.sqlite").is_file())
        split_done = collected and all(
            branch_path(args.output, group, repeat).is_file()
            for group in config["groups"] for repeat in range(config["branch_repeats"])
        )
        pending = ((args.phase == "collect" and not collected)
                   or (args.phase in ("all", "split") and not split_done))
        if (pending or args.model) and config["policy"]["inference"] == "graph_fp32":
            args.model = frozen_checkpoint(config["policy"]["sha256"], args.model)
        if pending:
            code = run_with_budget(config, args.output, args.phase, args.model)
        if args.phase in ("all", "report") or code:
            runtime = args.output / "runtime.json"
            runs = read_json(runtime) if runtime.is_file() else []
            stopped = {1: "failed", 124: "time_limit", 130: "interrupted"}.get(code)
            if stopped is None and runs:
                stopped = runs[-1]["status"]
            summary = report(config, args.output, reason=STOP_REASONS.get(stopped))
            write_json(args.output / "report.json", summary)
            print(f"report status={summary['status']} path={args.output / 'report.json'}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
