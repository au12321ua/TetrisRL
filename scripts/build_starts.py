"""从 P-020 独立训练入口库分裂起盘，供混合续训使用。"""

import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_lifetime import make_streams, validate, read_json as read_document
from tetrisrl.learning.fvi.checkpoints import sha256_file as file_sha256
from tetrisrl.experiments.lifetime_streams import SEED_VERSION, Streams, configuration_key
from tetrisrl.experiments.lifetime_branches import _Pool, _run_stage
from tetrisrl.experiments.lifetime_library import BOUNDARY, WIDTH, EntryLibrary, _SCHEMA_VERSION, height_sums
from tetrisrl.experiments.lifetime_policy import P013Stepper
from tetrisrl.experiments.io import atomic_write, write_json
from tetrisrl.learning.fvi.checkpoints import run_lock
from tetrisrl.learning.fvi.gate_starts import (
    GATE_PURPOSE as PURPOSE, GATE_COLLECTION_SEED as COLLECTION_SEED, GATE_BRANCH_SEED as BRANCH_SEED,
)


GROUPS = tuple(range(16))
ROOTS_PER_GROUP = 128
GATES = (10, 12, 14, 16)
TARGET_STARTS = 4096
ATTEMPT_CAP = 200000
BATCH_SIZE = 512
FULL_ROW = (1 << WIDTH) - 1


def _settled(rows):
    return np.all(rows < FULL_ROW, axis=1)


def load_collection(directory):
    protocol_path = directory / "protocol.json"
    database = directory / "library.sqlite"
    protocol = read_document(protocol_path)
    validate(protocol)
    if (protocol.get("purpose"), protocol["collection_seed"], protocol["branch_seed"],
            protocol["groups"], protocol["roots_per_group"]) != (
        PURPOSE, COLLECTION_SEED, BRANCH_SEED, list(GROUPS), ROOTS_PER_GROUP
    ):
        raise ValueError("入口协议须为 P-020 独立训练采集（16 组 × 128 根段与登记种子）")
    version = read_document(directory / "library-version.json")["version"]
    if not isinstance(version, str) or re.fullmatch(r"[0-9a-f]{64}", version) is None:
        raise ValueError("入口库缺少有效的发布版本")

    batches = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        if source.execute("PRAGMA user_version").fetchone() != (_SCHEMA_VERSION,):
            raise ValueError("入口库 SQLite 版本不受支持")
        if (source.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or source.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("入口库 SQLite 完整性检查失败")
        row = source.execute("SELECT document FROM versions WHERE id=?", (version,)).fetchone()
        if row is None or sha256(row[0].encode()).hexdigest() != version:
            raise ValueError("入口库发布版本摘要不匹配")
        # snapshot() 会发布版本，在内存中重算以保留输入库原样。
        with EntryLibrary(":memory:") as library:
            source.backup(library._db)
            snapshot = library.read_snapshot(version)
            if (snapshot.policy != protocol["policy"]
                    or tuple(group.group for group in snapshot.groups) != GROUPS
                    or any(not group.complete or group.roots != ROOTS_PER_GROUP for group in snapshot.groups)):
                raise ValueError("入口库需包含协议登记策略的所有完整训练根段")
            if library.snapshot(GROUPS) != version:
                raise ValueError("入口库内容与发布版本不匹配")
            for group in GROUPS:
                expected = make_streams(protocol, "collection", group)
                if library.read_stream(version, group) != {
                    "base_seed": expected.base_seed, "config_key": list(expected.config_key),
                    "replicate": expected.replicate, "batch": expected.batch,
                    "source": "PCG64", "piece_sampling": "integers(7)",
                }:
                    raise ValueError(f"采集组 {group} 的发块流与训练协议不符")
                batch = library.read_entries(version, group)
                if np.any((batch.roots < 0) | (batch.roots >= ROOTS_PER_GROUP)):
                    raise ValueError(f"采集组 {group} 含非法根段编号")
                batches.append(batch)

    rows = np.concatenate([batch.rows for batch in batches])
    roots = np.concatenate([group * ROOTS_PER_GROUP + batch.roots
                            for group, batch in zip(GROUPS, batches, strict=True)])
    dead = np.concatenate([batch.dead for batch in batches])
    invalid = ~dead & ~_settled(rows)
    keep = ~(dead | invalid)
    if not np.any(keep) or np.any(height_sums(rows[keep]) < BOUNDARY * WIDTH):
        raise ValueError("入口库须包含均高至少 8 的活棋盘")
    source_metadata = {
        "version": version, "protocol_sha256": file_sha256(protocol_path),
        "sqlite_sha256": file_sha256(database), "policy": protocol["policy"],
        "groups": list(GROUPS), "roots_per_group": ROOTS_PER_GROUP,
        "entries": len(rows), "discarded_terminals": int(dead.sum()),
        "discarded_invalid_boards": int(invalid.sum()),
    }
    return _Pool(rows[keep], roots[keep], dead[keep]), source_metadata


def _pool_summary(pool):
    heights = height_sums(pool.rows) / WIDTH
    return {
        "starts": len(pool.rows), "unique_boards": len(np.unique(pool.rows, axis=0)),
        "unique_roots": len(np.unique(pool.roots)),
        "mean_height": {"min": float(heights.min()), "max": float(heights.max()),
                        "mean": float(heights.mean())},
    }


def split_starts(step, pool, streams, *, count=TARGET_STARTS, cap=ATTEMPT_CAP, batch_size=BATCH_SIZE):
    """按前向通量的有序尝试规则，只接纳实际到达关口的活盘。"""
    arrays = {}
    stages = []
    for level, gate in enumerate(GATES):
        rejected = {"terminal": 0, "invalid_board": 0}

        def live_step(rows, pieces):
            after, terminal = step(rows, pieces)
            if (after.shape != rows.shape or after.dtype != np.uint16
                    or terminal.shape != pieces.shape or terminal.dtype != np.bool_):
                raise ValueError("落子应返回 10×20 uint16 位行与布尔终局标记")
            invalid = ~terminal & ~_settled(after)
            rejected["invalid_board"] += int(invalid.sum())
            rejected["terminal"] += int(terminal.sum())
            # _run_stage 通常让终局直达后续关口。训练中把它结算为一次失败。
            failed = terminal | invalid
            if np.any(failed):
                after = after.copy()
                after[failed] = 0
            return after, np.zeros_like(terminal)

        pool, stage = _run_stage(live_step, pool, streams, level, count, cap, batch_size, BOUNDARY, gate)
        if stage["successes"] != count:
            raise RuntimeError(f"均高 {gate} 用尽 {cap} 次尝试，只取得 {stage['successes']} 个活棋盘")
        stage.pop("draws_by_entry")
        stage.pop("successes_by_entry")
        stage["events"]["failed"] = stage["events"].pop("return")
        stage["rejected_in_simulation"] = rejected  # 包含提前并行执行的尝试。
        stage.update(_pool_summary(pool))
        stages.append(stage)
        if gate != GATES[0]:
            arrays[f"rows_{gate}"] = pool.rows
            arrays[f"roots_{gate}"] = pool.roots
        print(f"gate={gate} starts={count} unique={stage['unique_boards']} roots={stage['unique_roots']} "
              f"attempts={stage['cost']['attempts']} wall={stage['cost']['wall_seconds']:.1f}s", flush=True)
    return arrays, stages


def build_starts(collection, model, output, *, simple=False):
    if output.suffix != ".npz":
        raise ValueError("训练起盘输出文件需使用 .npz 后缀")
    output.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(output, "starts"):
        pool, source = load_collection(collection)
        if simple:
            arrays = dict(purpose=PURPOSE, collection_seed=np.int64(COLLECTION_SEED), restart_level=np.int64(8),
                          rows_8=pool.rows, roots_8=pool.roots.astype(np.int64))
            atomic_write(output, lambda stream: np.savez_compressed(stream, **arrays))
            write_json(output.with_suffix(".json"), {"source": source, "pool": _pool_summary(pool),
                                                     "sha256": file_sha256(output)})
            return
        stream_key = configuration_key({"purpose": PURPOSE, "phase": "branch", "policy": source["policy"],
                                        "boundary": BOUNDARY, "gates": GATES})
        streams = Streams(BRANCH_SEED, stream_key)
        source["live_pool"] = _pool_summary(pool)
        arrays, stages = split_starts(P013Stepper(model), pool, streams)
        arrays.update(purpose=np.array(PURPOSE), collection_seed=np.array(COLLECTION_SEED, dtype=np.int64),
                      branch_seed=np.array(BRANCH_SEED, dtype=np.int64), source_version=np.array(source["version"]))
        atomic_write(output, lambda stream: np.savez_compressed(stream, **arrays))
        write_json(output.with_suffix(".json"), {
            "purpose": PURPOSE, "collection_seed": COLLECTION_SEED, "branch_seed": BRANCH_SEED,
            "source": source, "npz": {"name": output.name, "sha256": file_sha256(output)},
            "root_encoding": "group * roots_per_group + root",
            "branch": {"seed_version": SEED_VERSION, "stream_key": list(stream_key), "boundary": BOUNDARY,
                       "batch_size": BATCH_SIZE, "attempt_cap_per_gate": ATTEMPT_CAP, "stages": stages},
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path, help="训练采集目录")
    parser.add_argument("--simple", action="store_true", help="仅保留自然上穿均高 8 的活盘")
    parser.add_argument("--model", type=Path, help="P-013 seed101 第 1200 轮参数平均快照")
    parser.add_argument("--output", required=True, type=Path, help="训练起盘 NPZ 路径")
    args = parser.parse_args()
    if not args.simple and args.model is None:
        parser.error("--model is required unless --simple is selected")
    build_starts(args.collection, args.model, args.output, simple=args.simple)


if __name__ == "__main__":
    main()
