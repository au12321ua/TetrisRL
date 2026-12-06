"""完整续训与连续训练对照，包括进程重启、回放淘汰和产物回退。"""

import json
import os
import random
import selectors
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train import parse_args
from tetrisrl.experiments.config import GameConfig
from tetrisrl.learning.fvi import checkpoints
from tetrisrl.learning.fvi.checkpoints import load_checkpoint, run_lock, sha256_file
from tetrisrl.learning.fvi.evaluator import evaluate_run
from tetrisrl.learning.fvi.trainer import train_fvi
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.updates import compiled_loss_cache


def tiny(**changes):
    values = dict(rounds=4, rollout_slots=4, slot_steps=8, games_per_round=3,
                  updates_per_round=3, batch_size=16, buffer_capacity=40, gamma=0.93,
                  epsilon_points="0:0.3,2:0.01", target_ema=0.2, average_tau=0.02,
                  learning_rate=3e-4, learning_rate_final=3e-5, lr_decay_start=1, lr_decay_rounds=2,
                  validate_every=2, validation_games=3, validation_seed=9320000, validation_cap=16,
                  rollout_seed=9330000, rollout_seed_span=1000)
    return FVIConfig(**(values | changes))


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_tree(a, b)
    else:
        assert left == right


def assert_training_equal(a, b):
    timing_keys = {"elapsed_seconds", "rollout_seconds", "seconds", "candidate_generation_seconds"}

    def without_timing(stats):
        return {key: without_timing(value) if isinstance(value, dict) else value
                for key, value in stats.items() if key not in timing_keys}

    assert [without_timing(r) for r in a["report"]["rounds"]] == [without_timing(r) for r in b["report"]["rounds"]]
    for key in ("online", "target", "average", "optimizer", "sampling_rng", "resident", "buffer"):
        equal_tree(a[key], b[key])
    for key in ("games", "transitions", "candidate_boards", "updates"):
        assert a["report"]["totals"][key] == b["report"]["totals"][key]
    equal_tree(a["rng"]["torch"], b["rng"]["torch"])
    equal_tree(a["rng"]["cuda"], b["rng"]["cuda"])


@pytest.mark.parametrize("mode,target_mode,n_step,target,average,device,compiled", [
    ("steps", "sampled", 1, 0.2, 0.02, "cpu", False),
    ("games", "full", 3, None, None, "cpu", False),
    ("steps", "full", 1, 0.2, 0.02, "cpu", False),
    pytest.param("steps", "sampled", 1, 0.2, 0.02, "cuda", False,
                 marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("steps", "sampled", 1, 0.2, 0.02, "cuda", True,
                 marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_resume_matches_continuous(tmp_path, mode, target_mode, n_step, target, average, device, compiled):
    settings = tiny(rollout_mode=mode, target_mode=target_mode, n_step=n_step, target_ema=target,
                    average_tau=average, compile=compiled, validation="inline" if mode == "games" else "external")
    game = GameConfig(6, 6, "iid", 13)
    full = tmp_path / "full.json"
    split = tmp_path / "split.json"
    train_fvi(settings, game, full, device=device, checkpoint_seconds=1e-9)
    train_fvi(replace(settings, rounds=2), game, split, device=device)
    train_fvi(settings, game, split, device=device, resume=split.with_suffix(".checkpoints"))
    a, b = load_checkpoint(full.with_suffix(".checkpoints")), load_checkpoint(split.with_suffix(".checkpoints"))
    assert_training_equal(a, b)
    assert b["round"] == 4 and len(b["report"]["rounds"]) == 4
    assert len(b["buffer"]) < 4  # 确实覆盖 FIFO 淘汰
    assert b["report"]["rounds"][-1]["learning_rate"] == pytest.approx(3e-5)
    assert [entry["batch_size"] for entry in b["report"]["rounds"]] == [settings.batch_size] * 4


def test_two_scheduled_switches_match_continuous_training(tmp_path, monkeypatch):
    from tetrisrl.learning.fvi import trainer

    settings = tiny(arch="pooled", train_heights="7,10", rounds=6, validate_every=1, lr_decay_start=0,
                    lr_batch_stages="3:1.5e-5:23,5:7.5e-6:48")
    game = GameConfig(10, 10, "iid", 13, "project_rules_v2")
    full = tmp_path / "full.json"
    split = tmp_path / "split.json"
    observed = []
    mixed_updates = trainer.mixed_updates

    def record_updates(network, optimizer, x, batches, targets, config, loss_fn):
        observed.append((optimizer.param_groups[0]["lr"], tuple(batch.shape[1] for batch in batches.values())))
        return mixed_updates(network, optimizer, x, batches, targets, config, loss_fn)

    monkeypatch.setattr(trainer, "mixed_updates", record_updates)
    continuous = train_fvi(settings, game, full, device="cpu")
    train_fvi(replace(settings, rounds=2), game, split, device="cpu")
    for rounds in (4, 6):
        args, resumed, restored_game, _ = parse_args(["--resume", str(split.with_suffix(".checkpoints")),
                                                  "--rounds", str(rounds), "--device", "cpu"])
        assert resumed.lr_batch_stages == settings.lr_batch_stages and restored_game == game
        train_fvi(resumed, game, split, device="cpu", resume=args.resume)
    expected_rates = [3e-4, 1.65e-4, 1.5e-5, 1.5e-5, 7.5e-6, 7.5e-6]
    expected_shapes = [(8, 8), (8, 8), (12, 11), (11, 12), (24, 24), (24, 24)]
    assert [rate for rate, _ in observed] == pytest.approx(expected_rates * 2)
    assert [shape for _, shape in observed] == expected_shapes * 2
    assert [row["batch_size"] for row in continuous["rounds"]] == [sum(shape) for shape in expected_shapes]
    a, b = (load_checkpoint(path.with_suffix(".checkpoints")) for path in (full, split))
    assert_training_equal(a, b)
    assert b["optimizer"]["param_groups"][0]["lr"] == 7.5e-6
    assert (split.with_suffix(".snapshots") / "average-000006.pt").is_file()
    with pytest.raises(ValueError, match="resume cannot change training settings: lr_batch_stages"):
        train_fvi(replace(settings, lr_batch_stages=None), game, split, device="cpu",
                  resume=split.with_suffix(".checkpoints"))


@pytest.mark.parametrize("schedule", ["", "2:1e-4", "2.5:1e-4:8", "0:1e-4:8", "2:0:8", "2:nan:8",
                                      "2:inf:8", "2:1e-4:1", "3:1e-4:8,2:1e-4:8", "2:1e-4:8,2:1e-4:8"])
def test_invalid_schedule(schedule):
    with pytest.raises(ValueError, match="lr_batch_stages"):
        tiny(arch="pooled", train_heights="5,6", lr_batch_stages=schedule)


def test_scheduled_compilation_caches_every_height_and_batch_shape():
    settings = tiny(arch="pooled", train_heights="7,8,10,12,16,20", rollout_slots=6, compile=True,
                    batch_size=1020, lr_batch_stages="2:1.5e-5:2040,3:7.5e-6:4080")
    acquired = []

    def backend(graph, inputs):
        acquired.append(tuple(inputs[0].shape))
        return graph.forward

    def batch_sum(batch):
        return batch.sum(dim=0)

    expected = [(settings.update_parameters_at(i)[1] // 6, height)
                for i in range(3) for height in settings.heights()]
    compiled = torch.compile(batch_sum, backend=backend, dynamic=False)
    with torch._dynamo.config.patch(recompile_limit=2, accumulated_recompile_limit=2,
                                    fail_on_recompile_limit_hit=True):
        with compiled_loss_cache(settings):
            for shape in expected * 2:
                torch.testing.assert_close(compiled(torch.ones(shape)), torch.full((shape[1],), float(shape[0])))
        assert torch._dynamo.config.recompile_limit == 2
        assert torch._dynamo.config.accumulated_recompile_limit == 2
    assert acquired == expected


def test_load_checkpoint_written_without_new_training_fields(tmp_path):
    settings = tiny()
    game = GameConfig(6, 6, "iid", 13)
    full, split = tmp_path / "full.json", tmp_path / "split.json"
    train_fvi(settings, game, full, device="cpu")
    report = train_fvi(replace(settings, rounds=2), game, split, device="cpu")
    old = load_checkpoint(report["checkpoint"]["path"])
    old.pop("checkpoint")
    for metadata in (old["training"], old["report"]["training"]):
        metadata.pop("lr_batch_stages")
        metadata.pop("piece_target", None)
    for entry in old["report"]["rounds"]:
        entry.pop("batch_size")
    legacy = checkpoints.save_checkpoint(split, old)["path"]
    args, resumed, restored_game, _ = parse_args(["--resume", legacy, "--rounds", "4"])
    assert resumed == settings and restored_game == game
    with pytest.raises(ValueError, match="resume cannot change training settings: lr_batch_stages"):
        train_fvi(replace(resumed, lr_batch_stages="3:1.5e-5:32"), game, split, device="cpu", resume=args.resume)
    train_fvi(resumed, game, split, device="cpu", resume=args.resume)
    assert_training_equal(load_checkpoint(full.with_suffix(".checkpoints")),
                          load_checkpoint(split.with_suffix(".checkpoints")))


def test_cli_smoke_resume_without_a_compiler_matches_continuous_training(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    full, split = tmp_path / "full", tmp_path / "split"
    env = os.environ.copy()
    env["PATH"] = str(tmp_path / "no-tools")

    def invoke(*args):
        return subprocess.run([sys.executable, str(script), *args], env=env, check=True,
                              capture_output=True, text=True, timeout=30)

    invoke("--smoke", "--output-dir", str(full))
    invoke("--smoke", "--rounds", "1", "--output-dir", str(split))
    result = invoke("--resume", str(split / "run.checkpoints"), "--rounds", "2")
    assert "round     2" in result.stdout and "round     1" not in result.stdout
    first = load_checkpoint(full / "run.checkpoints")
    resumed = load_checkpoint(split / "run.checkpoints")
    assert first["report"]["complete"] and resumed["report"]["complete"]
    assert first["environment"]["candidate_backend"] == "python"
    assert first["training"]["piece_target"] == "iid_tetrai8"
    assert_training_equal(first, resumed)
    assert (split / "run.snapshots" / "average-000002.pt").is_file()


def test_resume_older_checkpoint_rolls_back_reports_evaluations_and_lineage(tmp_path):
    run = tmp_path / "run.json"
    settings = tiny(validate_every=1)
    game = GameConfig(6, 6, "iid", 13)
    train_fvi(settings, game, run, device="cpu", checkpoint_seconds=1e-9, checkpoint_keep=3)
    first = evaluate_run(run, device="cpu", once=True, log=lambda _: None)
    manifest = json.loads((run.with_suffix(".checkpoints") / "latest.json").read_text())
    old = next(e for e in manifest["entries"] if e["round"] == 2)
    # 不推进训练：仅恢复到旧轮数，检查所有派生产物都回退到同一边界。
    resumed = train_fvi(replace(settings, rounds=2), game, run, device="cpu", resume=old["path"],
                        on_start=lambda _: assert_incomplete(run))
    assert [r["round"] for r in resumed["rounds"]] == [1, 2]
    remaining = {p.name for p in run.with_suffix(".snapshots").glob("*.pt")}
    assert len(remaining) == 6 and all(int(name.split("-")[1].split(".")[0]) <= 2 for name in remaining)
    evaluations = json.loads(run.with_suffix(".evaluations.json").read_text())
    assert set(evaluations["snapshots"]) == remaining
    for name, entry in evaluations["snapshots"].items():
        assert entry == first["snapshots"][name]
    for kind, best in evaluations["best"].items():
        assert best["round"] <= 2
        suffix = ".best.pt" if kind == "online" else ".best-avg.pt"
        assert run.with_suffix(suffix).read_bytes() == (run.with_suffix(".snapshots") / best["snapshot"]).read_bytes()
    assert all(e["round"] <= 2 for e in json.loads((run.with_suffix(".checkpoints") / "latest.json").read_text())["entries"])


def assert_incomplete(run):
    assert json.loads(run.read_text())["complete"] is False


def test_atomic_save_failure_retention_and_corruption(tmp_path, monkeypatch):
    run = tmp_path / "run.json"
    state = {"round": 0, "training": {}, "config": {}, "output": str(run), "x": torch.arange(20)}
    first = checkpoints.save_checkpoint(run, state)
    state["round"] = 1
    checkpoints.save_checkpoint(run, state)
    directory = run.with_suffix(".checkpoints")
    original = (directory / "latest.json").read_bytes()
    atomic = checkpoints._atomic

    def fail_publish(path, write):
        if Path(path).suffix == ".json":
            raise OSError("simulated manifest publication failure")
        return atomic(path, write)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "_atomic", fail_publish)
        state["round"] = 2
        with pytest.raises(OSError, match="publication failure"):
            checkpoints.save_checkpoint(run, state)
    assert (directory / "latest.json").read_bytes() == original
    assert load_checkpoint(directory)["round"] == 1 and load_checkpoint(first["path"])["round"] == 0
    with monkeypatch.context() as patch:
        def fail_write(payload, stream):
            stream.write(b"partial")
            raise OSError("simulated interrupted write")
        patch.setattr(torch, "save", fail_write)
        with pytest.raises(OSError, match="interrupted write"):
            checkpoints.save_checkpoint(run, state)
    assert (directory / "latest.json").read_bytes() == original
    assert not list(directory.glob("*.tmp"))
    latest = checkpoints.save_checkpoint(run, state)
    assert len(list(directory.glob("*.pt"))) == 2 and not Path(first["path"]).exists()
    with Path(latest["path"]).open("r+b") as stream:
        stream.seek(100)
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(directory)
    older = json.loads((directory / "latest.json").read_text())["entries"][1]
    assert load_checkpoint(older["path"])["round"] == 1


def test_inline_resume_restores_the_selected_model_bytes(tmp_path):
    run = tmp_path / "run.json"
    settings = tiny(validation="inline", validate_every=1)
    game = GameConfig(6, 6, "iid", 13)
    train_fvi(settings, game, run, device="cpu", checkpoint_seconds=1e-9, checkpoint_keep=3)
    manifest = json.loads((run.with_suffix(".checkpoints") / "latest.json").read_text())
    old = next(e for e in manifest["entries"] if e["round"] == 2)
    saved = load_checkpoint(old["path"])
    for suffix in saved["best_models"]:
        run.with_suffix(suffix).write_bytes(b"a later model that must be rolled back")
    report = train_fvi(replace(settings, rounds=2), game, run, device="cpu", resume=old["path"])
    for suffix, data in saved["best_models"].items():
        assert run.with_suffix(suffix).read_bytes() == data
    assert sha256_file(run.with_suffix(".best.pt")) == report["selection"]["sha256"]
    assert sha256_file(run.with_suffix(".best-avg.pt")) == report["average_selection"]["sha256"]


def test_resume_rejects_changed_configuration_and_active_evaluator(tmp_path, monkeypatch):
    run = tmp_path / "run.json"
    settings, game = tiny(rounds=1), GameConfig(6, 6, "iid", 13)
    train_fvi(settings, game, run, device="cpu")
    resume = run.with_suffix(".checkpoints")
    before = run.read_bytes()
    with pytest.raises(ValueError, match="gamma"):
        train_fvi(replace(settings, gamma=0.99), game, run, device="cpu", resume=resume)
    with pytest.raises(ValueError, match="game configuration"):
        train_fvi(settings, replace(game, max_pieces=14), run, device="cpu", resume=resume)
    with run_lock(run, "evaluator"), pytest.raises(ValueError, match="already running"):
        train_fvi(settings, game, run, device="cpu", resume=resume)
    with run_lock(run, "trainer"), pytest.raises(ValueError, match="already running"):
        train_fvi(settings, game, run, device="cpu", resume=resume)
    from tetrisrl.learning.fvi import trainer

    source = trainer.provenance()
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "provenance", lambda: source | {"source_sha256": "changed"})
        with pytest.raises(ValueError, match="source_sha256"):
            train_fvi(settings, game, run, device="cpu", resume=resume)
    assert run.read_bytes() == before
    with pytest.raises(ValueError, match="already exists"):
        train_fvi(settings, game, run, device="cpu")
    # 索引读取不依赖完整反序列化；格式版本与源码指纹仍严格校验。
    _, parsed, config, _ = parse_args(["--resume", str(resume), "--rounds", "5", "--device", "cpu"])
    assert parsed == replace(settings, rounds=5) and config == game
    with pytest.raises(ValueError, match="model snapshots"):
        load_checkpoint(run.with_suffix(".last.pt"))
    snapshot = run.with_suffix(".snapshots") / "online-000000.pt"
    snapshot.write_bytes(b"damaged")
    manifest = (resume / "latest.json").read_bytes()
    with pytest.raises(ValueError, match="snapshot is missing or damaged"):
        train_fvi(settings, game, run, device="cpu", resume=resume)
    assert run.read_bytes() == before and (resume / "latest.json").read_bytes() == manifest
    document = json.loads(manifest)
    document["format_version"] = 999
    (resume / "latest.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unsupported checkpoint manifest version"):
        load_checkpoint(resume)


def test_cli_signal_and_tensorboard_rollback(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    root = Path(__file__).resolve().parents[1]
    run, logs = tmp_path / "run.json", tmp_path / "tensorboard"
    command = [sys.executable, str(root / "scripts/train.py"), "--smoke", "--output-dir", str(tmp_path),
               "--rounds", "10000", "--tensorboard"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=20), "training did not report its first round"
            assert process.stdout.readline().startswith("round ")
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stderr
        assert "Checkpoint:" in stdout
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    state = load_checkpoint(run.with_suffix(".checkpoints"))
    boundary = state["round"]
    assert 1 <= boundary < 10000 and state["report"]["stop_reason"] == "requested"
    # 模拟旧进程已经写出、但未被检查点接纳的未来曲线。
    with SummaryWriter(str(logs)) as writer:
        writer.add_scalar("train/loss", 999, boundary + 1)
        writer.add_scalar("train/loss", 999, boundary + 5)
    result = subprocess.run([sys.executable, str(root / "scripts/train.py"),
                             "--resume", str(run.with_suffix(".checkpoints")), "--rounds", str(boundary + 2),
                             "--tensorboard"], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    events = EventAccumulator(str(logs)).Reload().Scalars("train/loss")
    assert [e.step for e in events] == list(range(1, boundary + 3))
    assert all(e.value != 999 for e in events)


def test_rng_round_trip():
    device = torch.device("cpu")
    state = checkpoints.rng_state(device)
    expected = (random.random(), np.random.rand(), torch.rand(3))
    checkpoints.restore_rng(state, device)
    actual = (random.random(), np.random.rand(), torch.rand(3))
    equal_tree(expected, actual)


def test_requested_stop_and_time_limit_save_at_boundary(tmp_path):
    run = tmp_path / "stop.json"
    stop = False

    def progress(entry):
        nonlocal stop
        stop = entry["round"] == 1

    report = train_fvi(tiny(), GameConfig(6, 6, "iid", 13), run, device="cpu", on_round=progress,
                       stop_requested=lambda: stop)
    assert report["stop_reason"] == "requested" and load_checkpoint(run.with_suffix(".checkpoints"))["round"] == 1
    limit = tmp_path / "limit.json"
    report = train_fvi(tiny(max_seconds=0), GameConfig(6, 6, "iid", 13), limit, device="cpu")
    state = load_checkpoint(limit.with_suffix(".checkpoints"))
    assert report["stop_reason"] == "time_limit" and state["round"] == 0
    assert len(report["validations"]) == 1 and limit.with_suffix(".last.pt").exists()
