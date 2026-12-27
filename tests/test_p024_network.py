"""Check P-024 feature extraction, training, restart streams and recovery counts."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.train import parse_args
from test_fvi_checkpoints import assert_training_equal, equal_tree
from test_p020_training import setup
from tetrisrl.experiments.config import GameConfig

from tetrisrl.game.engine import BOTTOMS, MASKS, WIDTHS, Tetris, column_tops, lock_rows
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi import gate_plan as plan
from tetrisrl.learning.fvi.checkpoints import load_checkpoint, save_network, sha256_file
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.gate_metrics import _bands
from tetrisrl.learning.fvi.gate_starts import GateStarts
from tetrisrl.learning.fvi.geometry_features import ClearOpportunities
from tetrisrl.learning.fvi.model import BoardValueNet, OPPORTUNITY_ARCH, encode_planes, load_board_value, predict_values
from tetrisrl.learning.fvi.recovery_metrics import recovery_counts, summarize_recovery
from tetrisrl.learning.fvi.trainer import train_fvi
from tetrisrl.release import CPU_BLOCK


ROOT = Path(__file__).resolve().parents[1]


def opportunity_mask_reference(rows):
    tops = column_tops(rows, 10)
    hits = 0
    for p, rotations in enumerate(MASKS):
        for rot, masks in enumerate(rotations):
            for x in range(11 - WIDTHS[p][rot]):
                y = min(tops[x+c] - bottom - 1 for c, bottom in enumerate(BOTTOMS[p][rot]))
                result = lock_rows(rows, 10, masks, x, y)
                if result.cleared and not result.terminal:
                    hits |= 1 << p
    return hits


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_opportunities(device):
    rng = np.random.default_rng(260003002)
    module = ClearOpportunities().to(device)
    for h in (1, 2, 3, 4, 7, 8, 10, 12, 16, 20, 32):
        boards = [[0]*h, [1022]*h, [1021]*h, [1022, 1021, 1, 1022][:h] + [0]*max(0, h-4)]
        for _ in range(30):
            start = int(rng.integers(h))
            boards.append([0]*start + rng.integers(0, 1023, size=h-start).tolist())
        if h >= 7:
            for seed in range(3):
                game = Tetris(h, 10, seed=260004000+seed+h*10, rules=PROJECT_RULES, randomizer="iid")
                while not game.game_over:
                    game.place(0, 0)
                    if not game.game_over:
                        boards.append(game.rows.copy())
        boards += [[int(f"{r:010b}"[::-1], 2) for r in b] for b in boards]
        rows = torch.tensor(boards, device=device, dtype=torch.int16)
        images = encode_planes(rows[:, None].expand(-1, 3, -1), 10)
        result = module(rows, images[:, 0])
        masks = (result * (1 << torch.arange(7, device=device))).sum(1).tolist()
        assert masks == [opportunity_mask_reference(b) for b in boards]


def test_new_column(tmp_path):
    torch.manual_seed(260003003)
    prev = BoardValueNet("spatial_geom10", rules=PROJECT_RULES)
    torch.manual_seed(260003003)
    net = BoardValueNet(OPPORTUNITY_ARCH, rules=PROJECT_RULES)
    assert net.spec()["parameters"] == prev.spec()["parameters"] + 64
    x = torch.zeros(4, 3, 10, dtype=torch.int16)
    x[1:, 0, -1] = torch.tensor([1022, 1020, 1011])
    torch.testing.assert_close(net(x), prev(x))
    w = net.layers[4].condition_projection.weight
    assert w[:, -1].count_nonzero() == 0
    condition = []
    handle = net.layers[4].condition_projection.register_forward_pre_hook(
        lambda _, args: condition.append(args[0].detach()))
    net(x).sum().backward()
    handle.remove()
    assert w.grad[:, -1].abs().sum() > 0
    expected = [opportunity_mask_reference(b).bit_count()/7 for b in x[:, 0].tolist()]
    torch.testing.assert_close(condition[0][:, -1], torch.tensor(expected))
    with torch.no_grad():
        w[:, -1].copy_(torch.linspace(-.5, .5, 64))
    path = tmp_path / "q.pt"
    save_network(net, path)
    restored = load_board_value(path, "cpu")
    torch.testing.assert_close(restored.normalized(x, readout_only=True), net(x), atol=2e-6, rtol=1e-5)
    bad = torch.load(path, weights_only=True)
    bad["spec"]["board_features"]["scales"][-1] = 1
    torch.save(bad, path)
    with pytest.raises(ValueError, match="board_features"):
        load_board_value(path, "cpu")


def test_release_config():
    fork = json.loads((ROOT / "configs/p024-mixed.json").read_bytes())
    base = json.loads((ROOT / fork["parent_config"]).read_bytes())
    game = GameConfig(**base["game"])
    config = FVIConfig(**base["training"])
    assert game.rules == PROJECT_RULES and game.randomizer == "iid"
    assert config.arch == OPPORTUNITY_ARCH and config.seed == 101
    assert config.heights() == [7, 8, 10, 12, 16, 20]
    assert config.average_every_round and config.recovery_window == 20
    assert config.rounds == fork["parent_round"] == 1200
    assert fork["rounds"] == 1500
    assert config.rollout_slots * config.slot_steps * fork["rounds"] == 48_384_000
    assert config.updates_per_round * fork["rounds"] == 750_000
    assert config.update_parameters_at(1200) == (1.5e-5, 2040)
    assert config.rollout_seed == 260_000_000 and config.validation_seed == 263_000_000
    assert fork["gate_slots"] + sum(plan.SLOTS.values()) == 10


def test_q_resume_and_monitor(tmp_path, monkeypatch):
    # Use the small CPU blocks also used for watching games. Training normally pads to 1,024.
    monkeypatch.setattr("tetrisrl.learning.fvi.rollout.predict_values",
                        lambda net, planes, **kwargs: predict_values(net, planes, block=CPU_BLOCK, **kwargs))
    monkeypatch.setattr("tetrisrl.learning.fvi.trainer.audit_tetrai_targets", lambda *args, **kwargs: {})
    cfg = setup(arch=OPPORTUNITY_ARCH, train_heights="7,8,10,12,16,20",
                rollout_slots=36, slot_steps=2, buffer_capacity=720, validate_every=10,
                rollout_seed=265300000, validation_seed=265400000)
    game = GameConfig(rules=PROJECT_RULES, max_pieces=3)

    def run(name, settings, **options):
        path = tmp_path / f"{name}.json"
        train_fvi(settings, game, path, device="cpu", **options)
        state = load_checkpoint(path.with_suffix(".checkpoints"))
        for v in state["report"]["validations"]:
            snap = path.with_suffix(".snapshots") / f"average-{v['round']:06d}.pt"
            assert sha256_file(snap) == v["average_snapshot"]
        return state

    cfg = replace(cfg, average_every_round=True, recovery_window=2)
    parent = run("parent", cfg)["checkpoint"]["path"]
    _, gated, config, _ = parse_args([
        "--fork-from", parent, "--output-dir", str(tmp_path / "child"), "--restart", "p024",
        "--rounds", "4", "--gate-cap", "5",
    ])
    assert config == game
    for changes in (dict(gate_slots=3), dict(gate_starts=None), dict(train_heights="10,20"),
                    dict(rollout_seed=241000001), dict(validation_seed=240012009)):
        with pytest.raises(ValueError, match="gate"):
            replace(gated, **changes)
    full = run("full", gated, fork_from=parent)
    first = run("split", replace(gated, rounds=2), fork_from=parent)
    resumed = run("split", gated, resume=first["checkpoint"]["path"])
    assert_training_equal(full, resumed)
    fork = json.loads((ROOT / "configs/p024-mixed.json").read_bytes())
    assert full["report"]["gate_starts_sha256"] == fork["gate_starts_sha256"]
    assert full["report"]["gate_multi_starts_sha256"] == fork["gate_multi_starts_sha256"]
    for row in full["report"]["rounds"]:
        for h in (7, 8):
            assert "gate_starts" not in row["heights"][str(h)]
        for i, h in enumerate((10, 12, 16, 20), 1):
            group = row["heights"][str(h)]
            assert group["gate_starts"]["steps"] == i * cfg.slot_steps
            assert sum(group["gate_steps_by_start"].values()) == i * cfg.slot_steps
            assert sum(group["gate_metrics"]["draws_by_start"].values()) == 8
    assert list(range(1, 5)) == [v["round"] for v in full["report"]["validations"]]
    assert [3] == [r["round"] for r in full["report"]["rounds"] if "recovery_window" in r]
    assert full["report"]["rounds"][1]["recovery_window"]["7"]["truncated"] == 6
    assert not any("shortlist_audit" in r for r in full["report"]["rounds"])
    plain = run("plain", replace(cfg, recovery_window=0, average_every_round=False))
    control = run("control", replace(gated, recovery_window=0, average_every_round=False),
                  fork_from=plain["checkpoint"]["path"])
    for key in ("online", "target", "average", "optimizer", "sampling_rng", "buffer"):
        equal_tree(full[key], control[key])
    equal_tree(full["resident"]["groups"], control["resident"]["groups"])
    assert not torch.equal(full["average"]["layers.4.condition_projection.weight"][:, -1],
                           torch.zeros(64))


def test_risk_reference():
    rng = np.random.default_rng(265500000)
    for height in (7, 10, 12, 16, 20):
        low = 60 if height <= 12 else 80
        level = height - (2 if height <= 10 else 4)
        high = 10*(level+2)

        def score(rows):
            return sum(height-y for y in column_tops(rows.tolist(), 10))

        for seed in range(80):
            x = rng.integers(1023, size=(8, 3, height), dtype=np.uint16)
            for planes in x:
                planes[:, :rng.integers(height)] = 0
            dead = np.zeros(8, bool)
            dead[-1] = rng.random() < .3
            # Sum column heights directly on ordinary boards.
            data = dict(x=x, x_terminal=dead, segments=[(seed, len(x), bool(dead[-1]))])
            finished = [SimpleNamespace(seed=seed, truncated=not dead[-1])]
            ordinary = recovery_counts(data, finished, {})
            summary = summarize_recovery([ordinary])
            values = [score(b[0]) for b, d in zip(x, dead) if not d]
            assert summary["p99"] == max(values)/10
            assert summary["mean_height"] == sum(values)/(10*len(values))
            if height < 10:
                continue
            assert ordinary["entrances"] == sum(
                score(b[1]^b[2]) < low and (d or score(b[0]) >= low) for b, d in zip(x, dead))
            # Split a segment across two rounds. Count its first exit only once.
            progress, records = {}, []
            for pos in (0, 4):
                record = dict(x=x[pos:pos+4], x_terminal=dead[pos:pos+4], segments=[(seed, 4, False)],
                              x_start_source=np.full(4, level))
                records.append(recovery_counts(record, finished if pos else [], progress))
            assert not progress
            special = summarize_recovery(records)["gates"][str(level)]
            outcome = "unresolved"
            if high < 10*height and score(x[0, 1]^x[0, 2]) >= high:
                outcome = "already_high"
            else:
                for i, (b, d) in enumerate(zip(x, dead), 1):
                    if d or (high < height*10 and score(b[0]) >= high):
                        outcome = "worsened"
                        break
                    if score(b[0]) < low:
                        outcome = "recovered"
                        assert special["mean_recovery_steps"] == i
                        break
            assert special[outcome] == 1
            assert sum(special[k] for k in ("worsened", "recovered", "unresolved", "already_high")) == 1
            assert special["death_rate"] == dead[-1]


def test_slot_streams_and_restore(tmp_path):
    pools = ROOT / "configs/p024-starts"
    random = np.random.default_rng(245001077)
    for i, (h, levels) in enumerate(plan.LEVELS.items()):
        game = GameConfig(height=h, rules=PROJECT_RULES)
        args = game, pools / f"h{h}.npz", i + 1, 256
        draws = np.random.default_rng(np.random.SeedSequence(240100001, spawn_key=(h,)))
        gate = GateStarts(*args)
        history = []
        for j in range(120):
            slot = int(random.integers(i + 1))
            seed, rows, src = gate.spawn(slot)
            level = (7 if history.count(7) <= history.count(8) else 8) if h == 10 else levels[slot]
            index = int(draws.integers(len(gate.rows[level])))
            assert seed == 241000000 + i * 1000000 + j
            assert src == dict(gate_source=level, gate_root=int(gate.roots[level][index]), gate_index=index)
            assert rows == gate.rows[level][index].tolist()
            for _ in range(random.integers(1, 200)):
                gate.record_step(level)
                history.append(level)
            if j in (21, 78):
                gate = GateStarts(*args, gate.state_dict())
        with pytest.raises(ValueError, match="source"):
            gate.restore_source(src | {"seed": 221000000}, slot)
        with np.load(args[1]) as source:
            values = dict(source)
        rows = random.integers(1023, size=(64, h), dtype=np.uint16)
        for row in rows:
            row[:random.integers(h)] = 0
        edges = {10: (6, 7, 8, 9), 12: (6, 7, 8, 9, 10, 11), 16: (8, 10, 12, 14)}
        heights = [sum(h - y for y in column_tops(row.tolist(), 10)) for row in rows]
        assert _bands(rows).tolist() == [sum(total >= n * 10 for n in edges[h]) for total in heights]
        broken = tmp_path / f"h{h}.npz"
        np.savez(broken, **(values | {"purpose": "evaluation"}))
        with pytest.raises(ValueError, match="purpose"):
            GateStarts(game, broken, i + 1, 256)
