"""扫描训练的快照目录，逐个评估在线与平均网络。

训练进程（validation="external"）只按间隔保存 <run>.snapshots/{online,average}-RRRRRR.pt；
本模块对每个快照在训练配置写定的验证种子与块数上限上打完整批对局（满批补位），
并记录所选落点预测价值相对此后实际折扣回报的高估量；结果按快照文件名记入 <run>.evaluations.json（每评完一个就原子写入），所以中断后重启不漏评、不重评。
最佳检查点按验证成绩在两类网络中分别标记，并复制到 <run>.best.pt / <run>.best-avg.pt。
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import perf_counter, sleep

from tetrisrl.learning.fvi.rollout import Predictor, play_games
from tetrisrl.experiments.io import write_json
from tetrisrl.learning.fvi.model import load_board_value
from tetrisrl.learning.runtime import configure_precision
from tetrisrl.experiments.provenance import provenance
from tetrisrl.experiments.evaluation import summarize
from tetrisrl.experiments.config import GameConfig
from tetrisrl.learning.fvi.checkpoints import run_lock, sha256_file

SNAPSHOT = re.compile(r"^(online|average)-(\d{6})\.pt$")
BEST_SUFFIX = {"online": ".best.pt", "average": ".best-avg.pt"}


def run_paths(run):
    run = Path(run)
    return run.with_suffix(".snapshots"), run.with_suffix(".evaluations.json")


def pending_snapshots(run, results):
    snapshots, _ = run_paths(run)
    if not snapshots.exists():
        return []
    found = []
    for path in snapshots.iterdir():
        match = SNAPSHOT.match(path.name)
        if match and path.name not in results["snapshots"]:
            found.append((int(match.group(2)), match.group(1), path))
    return sorted(found)


def reconcile_evaluations(run, report, before_cleanup=None):
    """训练恢复前调用（持有 evaluator 锁）：撤回超出 checkpoint 的快照和成绩。"""
    run = Path(run)
    snapshots, results_path = run_paths(run)
    allowed = {}
    for entry in report["validations"]:
        for kind, key in (("online", "snapshot"), ("average", "average_snapshot")):
            if key in entry:
                allowed[f"{kind}-{entry['round']:06d}.pt"] = entry[key]
    # 先核对 checkpoint 引用的全部快照，再更改产物。
    for name, sha in allowed.items():
        if not (snapshots / name).exists() or sha256_file(snapshots / name) != sha:
            raise ValueError(f"checkpoint snapshot is missing or damaged: {snapshots / name}")
    if before_cleanup is not None:
        before_cleanup()  # 先发布恢复边界，清理中途崩溃时 latest 仍指向可恢复的状态
    if snapshots.exists():
        for path in snapshots.iterdir():
            if SNAPSHOT.match(path.name) and path.name not in allowed:
                path.unlink()
    if report["training"]["validation"] != "external":
        return
    results = (json.loads(results_path.read_text()) if results_path.exists()
               else {"run": str(run), "provenance": provenance(), "snapshots": {}})
    results["snapshots"] = {name: value for name, value in results["snapshots"].items()
                            if name in allowed and value["sha256"] == allowed[name]}
    results["best"], results["complete"] = {}, False
    for name, entry in sorted(results["snapshots"].items(), key=lambda item: (item[1]["round"], item[0])):
        kind, summary = entry["kind"], entry["summary"]
        best = results["best"].get(kind)
        if best is None or summary["lines_mean"] > best["lines_mean"]:
            results["best"][kind] = {"round": entry["round"], "snapshot": name,
                                     "path": str(run.with_suffix(BEST_SUFFIX[kind])),
                                     "lines_mean": summary["lines_mean"], "lines_se": summary["lines_se"]}
    for kind, suffix in BEST_SUFFIX.items():
        target = run.with_suffix(suffix)
        if kind in results["best"]:
            temporary = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(snapshots / results["best"][kind]["snapshot"], temporary)
            temporary.replace(target)
        else:
            target.unlink(missing_ok=True)
    write_json(results_path, results)


def evaluate_run(run, *, device="cuda", poll_seconds=30.0, once=False, writer=None, log=print):
    with run_lock(Path(run), "evaluator"):
        return _evaluate_run(run, device=device, poll_seconds=poll_seconds, once=once, writer=writer, log=log)


def _evaluate_run(run, *, device="cuda", poll_seconds=30.0, once=False, writer=None, log=print):
    """评估运行 run（训练报告 .json）的全部快照；once=False 时一直等到训练完成且全部评完。返回结果字典。"""
    run = Path(run)
    _, results_path = run_paths(run)
    configure_precision()
    results = (json.loads(results_path.read_text()) if results_path.exists()
               else {"run": str(run), "provenance": provenance(), "snapshots": {}, "best": {}})
    while True:
        report = json.loads(run.read_text()) if run.exists() else None
        if report is None:
            if once:
                return results
            sleep(poll_seconds)
            continue
        training, config = report["training"], report["config"]
        seeds = range(training["validation_seed"], training["validation_seed"] + training["validation_games"])
        cap_config = GameConfig(**{**config, "max_pieces": training["validation_cap"]})
        results["seeds"] = [seeds.start, seeds.stop]
        results["config"] = asdict(cap_config)
        complete = report["complete"]  # 先读完成标记再扫描，避免漏掉最后一批快照
        pending = pending_snapshots(run, results)
        for round_index, kind, path in pending:
            started = perf_counter()
            network = load_board_value(path, device)
            episodes, _, timing = play_games(Predictor(network, device), seeds, cap_config,
                                             batch_games=len(seeds), value_errors=True)
            summary = summarize(episodes)
            entry = {"round": round_index, "kind": kind, "summary": summary,
                     "value_errors": timing["value_errors"]["summary"],
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "lines": [e.lines for e in episodes], "pieces": [e.pieces for e in episodes],
                     "truncated": [e.truncated for e in episodes], "seconds": perf_counter() - started}
            results["snapshots"][path.name] = entry
            best = results["best"].get(kind)
            if best is None or summary["lines_mean"] > best["lines_mean"]:
                target = run.with_suffix(BEST_SUFFIX[kind])
                shutil.copyfile(path, target)
                results["best"][kind] = {"round": round_index, "snapshot": path.name, "path": str(target),
                                         "lines_mean": summary["lines_mean"], "lines_se": summary["lines_se"]}
            write_json(results_path, results)
            if writer is not None:
                writer.add_scalar(f"evaluation/{kind}_lines_mean", summary["lines_mean"], round_index)
                writer.add_scalar(f"evaluation/{kind}_lines_median", summary["lines_median"], round_index)
                writer.add_scalar(f"evaluation/{kind}_truncated_fraction", summary["truncated_fraction"],
                                  round_index)
                if entry["value_errors"]["overestimation"] is not None:
                    writer.add_scalar(f"evaluation/{kind}_overestimation", entry["value_errors"]["overestimation"],
                                      round_index)
                writer.flush()
            log(f"[eval] round {round_index:6d} {kind:7s} lines={summary['lines_mean']:9.2f} "
                f"± {summary['lines_se'] or 0:.2f} median={summary['lines_median']} "
                f"truncated={summary['truncated_fraction']:.1%} "
                f"over={entry['value_errors']['overestimation'] or float('nan'):.2f} ({entry['seconds']:.0f}s)")
        if once or (complete and not pending and not pending_snapshots(run, results)):
            results["complete"] = bool(complete)
            write_json(results_path, results)
            return results
        if not pending:
            sleep(poll_seconds)
