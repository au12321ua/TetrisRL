"""Verify the bundled wide networks, twelve-slot fork, draws and checkpoint state."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import train
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi.checkpoints import save_network, validate_fork
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.gate_starts import gate_end_reason
from tetrisrl.learning.fvi.model import BoardValueNet, OPPORTUNITY_ARCH, load_board_value
from tetrisrl.learning.fvi.multiheight import MultiHeightRollout
from tetrisrl.learning.fvi.recovery_metrics import recovery_counts

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dim,count", [(64, 79409), (128, 292849), (256, 1137521)])
def test_width_snapshot(tmp_path, dim, count):
    torch.manual_seed(265600042)
    net = BoardValueNet(OPPORTUNITY_ARCH, rules=PROJECT_RULES, token_width=dim)
    assert net.spec()["parameters"] == count
    assert net.spec()["feedforward_width"] == 2 * dim
    projection = net.layers[4].condition_projection.weight
    assert projection.shape == (dim, 11)
    assert not projection[:, -1].count_nonzero()
    path = tmp_path / "model.pt"
    save_network(net, path)
    obj = torch.load(path, weights_only=True)
    if dim == 64:
        del obj["spec"]["token_width"]
        torch.save(obj, path)
    loaded = load_board_value(path, "cpu")
    assert loaded.spec() == net.spec()
    with torch.inference_mode():
        for h in (7, 8, 10, 12, 16, 20):
            x = torch.randint(0, 1023, (3, 3, h), dtype=torch.int16)
            assert torch.equal(net(x), loaded(x))
            torch.testing.assert_close(net(x), loaded.normalized(x, readout_only=True))
    obj["spec"]["token_width"] = 128 if dim == 64 else 64
    torch.save(obj, path)
    with pytest.raises(ValueError, match="parameters"):
        load_board_value(path, "cpu")


@pytest.mark.parametrize("arch,width", [("spatial_geom10", 128), (OPPORTUNITY_ARCH, 96), (OPPORTUNITY_ARCH, 64.)])
def test_invalid_width(arch, width):
    with pytest.raises(ValueError, match="token_width"):
        FVIConfig(arch=arch, token_width=width)
    with pytest.raises(ValueError, match="token_width"):
        BoardValueNet(arch, token_width=width, rules=PROJECT_RULES)


@pytest.mark.parametrize("width", [128, 256])
def test_fork_settings_and_resident_slots(monkeypatch, tmp_path, width):
    # Parse the release settings on a CPU-only installation without starting a run.
    fork = json.loads((ROOT / "configs/wide-mixed.json").read_bytes())
    monkeypatch.setattr(train, "resolve_device", lambda value: torch.device(value))
    _, base, game, parent = train.parse_args(["--config", str(ROOT / fork["parent_configs"][str(width)])])
    assert base.rounds == fork["parent_round"] == 300
    assert base.token_width == width and base.heights() == [7, 8, 10, 12, 16, 20]
    saved = dict(training=asdict(base), config=asdict(game), round=300, output=str(parent), environment={})
    monkeypatch.setattr(train, "checkpoint_metadata", lambda path: (path, saved))
    argv = ["--fork-from", str(parent), "--restart", "wide", "--output-dir", str(tmp_path)]
    _, mixed, _, output = train.parse_args(argv)
    assert mixed.rounds == 1200 and mixed.gate_slots == 6 and mixed.token_width == width
    validate_fork(saved, asdict(mixed), asdict(game), output, {})
    with pytest.raises(ValueError, match="token_width"):
        validate_fork(saved, asdict(replace(mixed, token_width=64)), asdict(game), output, {})
    with pytest.raises(ValueError, match="middle gate"):
        replace(mixed, rollout_seed=271000001)
    with pytest.raises(SystemExit):
        train.parse_args(argv + ["--gate-slots", "4"])
    saved["training"]["token_width"] = 64
    with pytest.raises(SystemExit):
        train.parse_args(argv)

    args = (game, base.heights(), base.rollout_slots, range(264000000, 264001000), base.seed)
    original = MultiHeightRollout(*args, danger_settings=base).state_dict()
    resident = MultiHeightRollout(*args, state=original, danger_settings=mixed)
    state = resident.state_dict()
    restored = MultiHeightRollout(*args, state=state, danger_settings=mixed)
    assert restored.state_dict() == state
    for h in base.heights():
        count = {12: 2, 16: 4, 20: 6}.get(h, 0)
        group = state["groups"][h]
        assert group["slots"][count:] == original["groups"][h]["slots"][count:]
        if count == 0:
            assert "gate" not in group
            continue
        gate = resident.groups[h].gate
        draws = np.random.default_rng(220300002 if h == 20 else np.random.SeedSequence(240100001, spawn_key=(h,)))
        mid = np.random.default_rng(np.random.SeedSequence(220300002, spawn_key=(27,)))
        next_seed = {12: 242000000, 16: 243000000, 20: 221000000}[h]
        mid_seed = 271000000
        # Check initial draws plus nonuniform restarts against separate scalar draw streams.
        for j, slot in enumerate([*range(count), *np.random.default_rng(915435).integers(count, size=50)]):
            if h == 20 and slot >= 4:
                source = (8, 10)[slot - 4]
                seed, mid_seed = mid_seed, mid_seed + 1
                draw = mid
            else:
                if h == 20:
                    source = (12, 14, 14, 16)[draws.integers(4)]
                else:
                    source = {12: (8, 10), 16: (10, 10, 12, 14)}[h][slot]
                seed, next_seed = next_seed, next_seed + 1
                draw = draws
            index = int(draw.integers(len(gate.rows[source])))
            if j < count:
                actor = group["slots"][slot]
                actual = (actor["seed"], actor["game"]["rows"], actor)
            else:
                actual = gate.spawn(slot)
                assert actual == restored.groups[h].gate.spawn(slot)
            assert actual[:2] == (seed, gate.rows[source][index].tolist())
            assert actual[2]["gate_source"] == source and actual[2]["gate_index"] == index
    state["groups"][20]["gate"]["mid"]["sha256"] = "tampered"
    with pytest.raises(ValueError, match="middle starts file hash"):
        MultiHeightRollout(*args, state=state, danger_settings=mixed)


def test_middle_slot_stop_and_report_follow_the_same_threshold():
    # A stack with mean height 6.5 has cleared the deep recovery threshold but not the middle one.
    for h in (5, 6, 7, 8):
        rows = [0] * (20-h) + [341, 682] + [0] * (h-2)
        game = SimpleNamespace(height=20, width=10, rows=rows, pieces=1, game_over=False)
        for level, mid in ((8, True), (10, True), (12, True), (8, False)):
            recovered = (h - .5) < (6 if mid and level in (8, 10) else 8)
            assert (gate_end_reason(game, 256, level=level, mid=mid) == "recovered") == recovered
            data = {"x": np.array([[rows, rows, [0]*20]], dtype=np.uint16), "x_terminal": np.array([False]),
                    "x_start_source": np.array([level]), "segments": [(264001111, 1, False)]}
            counts = recovery_counts(data, [], {}, mid=mid)
            assert counts["gates"][str(level)]["recovered"] == int(recovered)
