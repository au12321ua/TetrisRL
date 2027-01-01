"""轻量模型快照、完整训练状态和原子发布的检查点索引。"""

from __future__ import annotations

import hashlib
import json
import os
import random
import fcntl
from contextlib import contextmanager
from dataclasses import MISSING, fields
from pathlib import Path
import tempfile
from time import perf_counter, time_ns
import numpy as np
import torch

from tetrisrl.learning.fvi.config import FVIConfig

FORMAT_VERSION = 1
RUNTIME_OVERRIDES = {"rounds", "max_seconds"}
FORK_SCHEDULE_OVERRIDES = {"learning_rate", "learning_rate_final", "lr_decay_start", "lr_decay_rounds", "lr_batch_stages"}
TRAINING_DEFAULTS = {field.name: field.default for field in fields(FVIConfig)}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def run_lock(run, role):
    """同一运行只允许一个训练者/评估者；恢复时也要独占评估产物。"""
    path = Path(run).with_suffix(f".{role}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"{role} is already running for {run}; stop it before resuming") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def cpu_tree(value):
    """仅序列化张量、内置容器和标量，允许 weights_only=True 加载。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    if isinstance(value, str):
        return str(value)  # torch.__version__ 在部分版本里是 TorchVersion 子类
    return value


def device_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: device_tree(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(device_tree(v, device) for v in value)
    return value


def rng_state(device):
    legacy = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [legacy[0], legacy[1].tolist(), *legacy[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    legacy = state["numpy"]
    np.random.set_state((legacy[0], np.asarray(legacy[1], dtype=np.uint32), *legacy[2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def environment(device, provenance):
    return {"source_sha256": provenance["source_sha256"], "python": provenance["python"],
            "numpy": provenance["numpy"], "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device_type": device.type,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def validate_resume(state, settings, config, output, runtime):
    if Path(state["output"]).resolve() != Path(output).resolve():
        raise ValueError("resume must use the original output path")
    if state["config"] != config:
        raise ValueError("resume game configuration differs from checkpoint")
    saved_training = TRAINING_DEFAULTS | state["training"]
    changed = [k for k, v in saved_training.items() if k not in RUNTIME_OVERRIDES and settings.get(k, MISSING) != v]
    if changed:
        raise ValueError(f"resume cannot change training settings: {', '.join(changed)}")
    if settings["rounds"] < state["round"]:
        raise ValueError("rounds is the cumulative budget and cannot precede the checkpoint round")
    changed = [k for k, v in state["environment"].items() if runtime[k] != v]
    if changed:
        raise ValueError(f"exact resume requires the same code/runtime: {', '.join(changed)}")


def validate_fork(state, settings, config, output, runtime):
    """从同一个普通多高度训练状态分叉，显式允许调整研究变量。"""
    if Path(state["output"]).resolve() == Path(output).resolve():
        raise ValueError("fork must use a new output path")
    if state["config"] != config or not settings["train_heights"]:
        raise ValueError("fork requires the same multiheight game configuration")
    if state["training"].get("danger_slots") is not None or state["training"].get("gate_slots"):
        raise ValueError("fork requires a baseline checkpoint with ordinary replay")
    # gamma、batch_size 与学习率调度是分叉研究变量。学习率按累计轮次索引计算，Adam 状态原样继承。
    overrides = RUNTIME_OVERRIDES | FORK_SCHEDULE_OVERRIDES | {
        "gamma", "batch_size", "gate_starts", "gate_multi_starts", "gate_mid_starts", "gate_slots", "gate_cap"}
    if state["training"].get("target_ema") is not None and settings["target_ema"] is not None:
        overrides.add("target_ema")
    saved_training = TRAINING_DEFAULTS | state["training"]
    changed = [k for k, v in settings.items()
               if k not in overrides and not k.startswith("danger_") and saved_training.get(k, MISSING) != v]
    if changed:
        raise ValueError(f"fork cannot change training settings: {', '.join(changed)}")
    if settings["rounds"] < state["round"]:
        raise ValueError("rounds is the cumulative budget and cannot precede the parent round")
    changed = [k for k, v in state["environment"].items() if k != "source_sha256" and runtime[k] != v]
    if changed:
        raise ValueError(f"fork requires the same runtime: {', '.join(changed)}")


def _atomic(path, write):
    """同目录临时文件 + fsync + replace；发布失败时保留上一份。"""
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def save_checkpoint(run, state, keep=2):
    start = perf_counter()
    directory = Path(run).with_suffix(".checkpoints")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"round-{state['round']:09d}-{time_ns()}.pt"
    payload = cpu_tree({"kind": "fvi-training", "format_version": FORMAT_VERSION, **state})
    staged = perf_counter() - start
    _atomic(path, lambda stream: torch.save(payload, stream))
    entry = {"path": str(path), "round": state["round"], "bytes": path.stat().st_size,
             "sha256": sha256_file(path), "stage_seconds": staged, "seconds": perf_counter() - start,
             "training": state["training"], "config": state["config"], "output": state["output"]}
    if "report" in state:
        entry["device"] = state["report"]["device"]
    manifest = directory / "latest.json"
    previous = json.loads(manifest.read_text())["entries"] if manifest.exists() else []
    entries = [entry, *(e for e in previous if e["round"] != state["round"])][:keep]
    _atomic(manifest, lambda stream: stream.write(json.dumps({"format_version": FORMAT_VERSION,
                                                            "entries": entries}, indent=1).encode()))
    retained = {Path(e["path"]).name for e in entries}
    for old in directory.glob("round-*.pt"):
        if old.name not in retained:
            old.unlink()
    return entry


def rewind_checkpoints(run, checkpoint):
    """选择较旧检查点时丢弃已撤回的后续分支，避免保留无法恢复的产物。"""
    directory = Path(run).with_suffix(".checkpoints")
    manifest = directory / "latest.json"
    entries = json.loads(manifest.read_text())["entries"]
    index = next(i for i, e in enumerate(entries) if Path(e["path"]).name == Path(checkpoint["path"]).name)
    retained = entries[index:]
    _atomic(manifest, lambda stream: stream.write(json.dumps({"format_version": FORMAT_VERSION,
                                                             "entries": retained}, indent=1).encode()))
    names = {Path(e["path"]).name for e in retained}
    for old in directory.glob("round-*.pt"):
        if old.name not in names:
            old.unlink()


def checkpoint_metadata(path):
    """命令行读配置只需读取小索引；完整 payload 在训练锁内读取一次。"""
    path = Path(path).resolve()
    if path.is_dir():
        path /= "latest.json"
    manifest = path if path.suffix == ".json" else path.parent / "latest.json"
    if not manifest.exists():
        raise ValueError("a published full FVI checkpoint is required; model snapshots cannot resume training")
    document = json.loads(manifest.read_text())
    if document.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint manifest version")
    entries = document["entries"]
    if path.suffix == ".json":
        path = manifest.parent / Path(entries[0]["path"]).name
    entry = next((e for e in entries if Path(e["path"]).name == path.name), None)
    if entry is None:
        raise ValueError("checkpoint is unpublished")
    return path, entry


def load_checkpoint(path):
    path, entry = checkpoint_metadata(path)
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("checkpoint SHA-256 does not match")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != "fvi-training" or state.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported full FVI checkpoint format")
    state["checkpoint"] = entry
    return state


def save_network(network, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"spec": network.spec(), "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()}},
               temporary)
    temporary.replace(path)
    return sha256_file(path)
