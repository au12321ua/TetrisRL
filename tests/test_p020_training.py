"""四槽混合训练的参数边界、统计、分叉与中断恢复。"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train import parse_args
from tetrisrl.experiments.config import GameConfig
from tetrisrl.game.engine import column_tops
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi.checkpoints import load_checkpoint, sha256_file
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.gate_metrics import BANDS, gate_metrics
from tetrisrl.learning.fvi.trainer import train_fvi
from test_fvi_checkpoints import assert_training_equal, equal_tree


def setup(**overrides):
    config = dict(arch="spatial_geom10", train_heights="10,20", rollout_slots=12, slot_steps=5,
                  rounds=1, batch_size=12, updates_per_round=2, buffer_capacity=180, target_ema=.2,
                  average_tau=.02, piece_target="iid_tetrai8", gamma=.99, validate_every=1,
                  rollout_seed=220320000, rollout_seed_span=500, validation_seed=220321000,
                  validation_games=2, lr_batch_stages="2:1.5e-5:24")
    return FVIConfig(**(config | overrides))


def training_pool(path):
    entries = {}
    for gate in (12, 14, 16):
        rows = np.zeros((2, 20), np.uint16)
        # 每个顶面两行合计覆盖全部十列，无满行。均高为 gate + 0.5。
        rows[:, -gate-1::2] = 341
        rows[:, -gate::2] = 682
        rows[1, -1] = 17
        entries[f"rows_{gate}"] = rows
        entries[f"roots_{gate}"] = np.array([1, 2], dtype=np.int64)
    np.savez(path, **entries, purpose="p020-training-v1", collection_seed=220300000, branch_seed=220300001)


def test_gate_config_rejects_incompatible_sampling(tmp_path):
    opts = dict(gate_slots=4, gate_starts=str(tmp_path / "starts.npz"))
    for changes in (dict(gate_slots=0), dict(gate_slots=6), dict(gate_cap=0),
                    dict(gate_starts=None), dict(danger_slots="20:2"), dict(train_heights="7,10"),
                    dict(piece_target="observed"), dict(target_mode="full"), dict(rollout_seed=221000000),
                    dict(validation_seed=220300001), dict(gate_slots=-1)):
        with pytest.raises(ValueError, match="gate"):
            setup(**(opts | changes))


def test_metrics_against_scalar_random_draws_with_legacy_chunks():
    rng = np.random.default_rng(220322000)

    class Value:
        def __call__(self, x):
            return x[:, 0, -1].float() / 32

    for _ in range(8):
        rows = rng.integers(1023, size=(130, 3, 20), dtype=np.int16)
        for board in rows:
            board[0, :rng.integers(21)] = 0
        rows = torch.from_numpy(rows)
        starts = np.zeros(len(rows), np.uint8)
        starts[60:] = rng.choice([0, 12, 14, 16], size=70)
        dead = rng.random(len(rows)) < .15
        idx = torch.from_numpy(rng.choice(np.flatnonzero(~dead), size=(12, 200)))
        targets = torch.from_numpy(rng.normal(size=idx.shape).astype(np.float32))
        blocks = [{"x": rows[:60]}, {"x": rows[60:], "x_terminal": torch.from_numpy(dead[60:]),
                                    "x_start_source": torch.from_numpy(starts[60:])}]
        got = gate_metrics(Value(), blocks, rows, idx, targets)
        bins = []
        for board in rows:
            total = sum(20 - r for r in column_tops(board[0].tolist(), 10))
            bins.append(sum(total >= k for k in (80, 100, 120, 140, 160, 180)))
        indices = idx.flatten().tolist()
        assert got["replay_steps"] == len(rows)
        assert got["replay_special"] == sum(int(level != 0) for level in starts)
        for k, n in got["draws_by_start"].items():
            assert n == sum(int(starts[i]) == int(k) for i in indices)
        for b, key in enumerate(BANDS):
            stats = got["bands"][key]
            draws = [i for i in indices if bins[i] == b]
            fresh = [i for i in range(60, len(rows)) if not dead[i] and bins[i] == b]
            assert (stats["collected_live"], stats["special_live"]) == (
                len(fresh), sum(bool(starts[i]) for i in fresh))
            assert (stats["draws"], stats["special_draws"]) == (
                len(draws), sum(bool(starts[i]) for i in draws))
            errors = [(float(rows[i, 0, -1])/32 - target)**2
                      for i, target in zip(indices, targets.flatten().tolist()) if bins[i] == b]
            if errors:
                assert stats["pre_update_rmse"] == pytest.approx(np.mean(errors)**.5)
            else:
                assert stats["pre_update_rmse"] is None


@pytest.mark.parametrize("simple", [False, True])
def test_training_from_ordinary_checkpoint_then_resume(tmp_path, monkeypatch, simple):
    # 七块全落点排序核验另有专测，这里只检查真实训练和恢复。
    monkeypatch.setattr("tetrisrl.learning.fvi.trainer.audit_tetrai_targets", lambda *args, **kwargs: None)
    torch.set_num_threads(1)
    pool = tmp_path / "starts.npz"
    if simple:
        pool = Path(__file__).resolve().parents[1] / "results/paper/starts.npz"
    else:
        training_pool(pool)
    cfg = setup()
    game = GameConfig(rules=PROJECT_RULES)
    parent = tmp_path / "parent.json"
    checkpoint = parent.with_suffix(".checkpoints")
    train_fvi(cfg, game, parent, device="cpu")
    before = load_checkpoint(checkpoint)
    full, split = tmp_path / "full.json", tmp_path / "split.json"
    args, mixed, config, output = parse_args(["--fork-from", str(checkpoint), "--output-dir", str(full.parent / "child"),
        *(["--restart", "simple"] if simple else ["--gate-starts", str(pool)]), "--gate-slots", "4", "--gate-cap", "3", "--rounds", "4"])
    assert config == game and str(args.fork_from) == before["checkpoint"]["path"]
    train_fvi(mixed, game, full, device="cpu", fork_from=checkpoint)
    train_fvi(replace(mixed, rounds=2), game, split, device="cpu", fork_from=checkpoint)
    partial = split.with_suffix(".checkpoints")
    first = load_checkpoint(partial)
    equal_tree(before["buffer"], first["buffer"][:2])
    assert first["report"]["parent_checkpoint"]["sha256"] == before["checkpoint"]["sha256"]
    assert first["report"]["gate_starts_sha256"] == sha256_file(pool)
    with pytest.raises(ValueError, match="gate_slots"):
        train_fvi(replace(mixed, gate_slots=2), game, split, device="cpu", resume=partial)
    train_fvi(mixed, game, split, device="cpu", resume=partial)
    done = load_checkpoint(partial)
    assert_training_equal(load_checkpoint(full.with_suffix(".checkpoints")), done)
    assert len(done["buffer"]) == 6 and not any("danger" in b for b in done["buffer"])
    for r in done["report"]["rounds"]:
        assert r["batch_size"] == 24 and r["transitions"] == 60
        h20 = r["heights"]["20"]
        assert h20["gate_starts"]["steps"] == 20
        if simple:
            assert set(h20["gate_metrics"]["draws_by_start"]) == {"0", "8"}
        assert sum(h20["gate_metrics"]["draws_by_start"].values()) == 24
        assert h20["gate_metrics"]["replay_special"] == min(r["round"] - 1, 3) * 20
        assert "gate_starts" not in r["heights"]["10"]
