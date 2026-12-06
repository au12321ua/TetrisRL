"""P-012 的逐格、汇总 token 与模型快照对照。"""

import copy

import numpy as np
import pytest
import torch

from tetrisrl.learning.fvi.geometry_features import GeometryFeatures, geometry_features_reference
from tetrisrl.learning.fvi.model import BoardValueNet, encode_position, load_board_value, predict_values
from tetrisrl.learning.fvi.spatial import spatial_positions
from tetrisrl.learning.fvi.targets import spatial_target_forward


DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable")))


def occupancy_from_rows(rows):
    return ((rows[..., None].to(torch.int32) >> torch.arange(10, device=rows.device)) & 1).bool()


@pytest.mark.parametrize("arch", ["spatial", "spatial_geom10"])
@pytest.mark.parametrize("device", DEVICES)
def test_target_uses_value_query_and_live_weights(arch, device):
    torch.manual_seed(9301204)
    net = BoardValueNet(arch).eval().to(device)
    fp32 = spatial_target_forward(net, "readout_fp32")
    if device == "cuda":
        fp16 = spatial_target_forward(net, "readout_fp16")
    else:
        with pytest.raises(ValueError, match="CUDA"):
            spatial_target_forward(net, "readout_fp16")
    with torch.inference_mode():
        for height in (7, 20):
            rows = torch.randint(0, 1024, (9, 3, height), dtype=torch.int16, device=device)
            net.target_mean.fill_(31.25)
            net.target_scale.fill_(height)
            net.layers[-1].bias.add_(0.25)
            torch.testing.assert_close(fp32(rows), net(rows), rtol=1e-6, atol=2e-5)
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    reference = net.normalized(rows)
                actual = fp16(rows)
                assert actual.dtype == torch.float32
                torch.testing.assert_close(actual, reference.float() * height + 31.25, atol=.015, rtol=0)


def surface_rows(heights, height):
    return [sum((height - r <= column_height) << c for c, column_height in enumerate(heights))
            for r in range(height)]


def test_geometry_counts_walls_first_hole_row_and_deep_wells():
    layer = GeometryFeatures()
    # 顶行的实心格参与列转换。第 3 行首次出现两个洞，取右边更高的列。
    holes = [512, 512, 513, 0, 513, 512, 513]
    raw = layer.raw_features(occupancy_from_rows(torch.tensor([[0] * 7, holes])))
    assert raw[0].tolist() == [14, 10, 0, 0, 0, 0, 0, 0, 24, 0]
    assert raw[1, :7].tolist() == [14, 16, 3, 4.5, 6, 2, 7]
    assert raw[1, -1].item() == 16

    height = 7
    expected = []
    boards = []
    for c, deep_score in ((0, 6320), (1, 5880), (2, 5880), (3, 5000), (9, 6320)):
        for depth, score in ((1, 352), (2, 1760), (3, deep_score)):
            heights = [height] * 10
            heights[c] -= depth
            boards.append(surface_rows(heights, height))
            expected.append(score)
    heights = [height, 4, height, 2, height, height, height, height, height, height]
    boards.append(surface_rows(heights, height))
    expected.append(2 * 5880 + 990 + 3 * 4010)
    raw = layer.raw_features(occupancy_from_rows(torch.tensor(boards)))
    assert raw[:, 7].tolist() == expected


@pytest.mark.parametrize("device", DEVICES)
def test_geometry_matches_cellwise_counts_on_random_and_structured_boards(device):
    generator = torch.Generator().manual_seed(9301201)
    layer = GeometryFeatures().to(device)
    for height in (1, 3, 7, 8, 10, 12, 16, 20, 27):
        probability = torch.rand((25, 1, 1), generator=generator)
        pixels = torch.rand((25, height, 10), generator=generator) < probability
        random_rows = (pixels * (1 << torch.arange(10))).sum(2).tolist()
        skyline_rows = [surface_rows(row, height) for row in
                        torch.randint(0, height + 1, (25, 10), generator=generator).tolist()]
        cases = random_rows + skyline_rows + [[0] * height, [1023] * height]
        rows = torch.tensor(cases, dtype=torch.int16, device=device)
        actual = layer.raw_features(occupancy_from_rows(rows))
        reference = torch.tensor([geometry_features_reference(board) for board in cases], device=device)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        normalized = (reference - reference.new_tensor([2 * height, 10] + [0] * 8))
        normalized = normalized / reference.new_tensor([20, 10, 10, 10, 40, 10, 20, 10000, 36, 16])
        torch.testing.assert_close(layer(occupancy_from_rows(rows)), normalized, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_spatial_geometry_conditions_only_first_value_token_and_backpropagates(device):
    torch.manual_seed(9301202)
    network = BoardValueNet("spatial_geom10", gamma=0.99).to(device)
    planes = torch.randint(0, 1024, (3, 3, 7), dtype=torch.int16, device=device)
    spatial = network.layers[4]
    captured = {}

    def attention_input(_module, args):
        captured["tokens"] = args[0]

    handle = spatial.blocks[0].register_forward_pre_hook(attention_input)
    values = network(planes)
    handle.remove()
    first_layer_tokens = captured["tokens"]
    raw = first_layer_tokens.new_tensor([geometry_features_reference(rows) for rows in planes[:, 0].tolist()])
    condition = (raw - raw.new_tensor([14, 10] + [0] * 8))
    condition = condition / raw.new_tensor([20, 10, 10, 10, 40, 10, 20, 10000, 36, 16])
    expected_value = spatial.value_token[:, 0] + condition @ spatial.condition_projection.weight.T
    torch.testing.assert_close(first_layer_tokens[:, 0], expected_value, rtol=1e-5, atol=1e-6)
    encoded = encode_position(planes, 10)
    for i in range(4):
        encoded = network.layers[i](encoded)
    expected_space = spatial.embedding(encoded.flatten(2).transpose(1, 2))
    expected_space = expected_space + spatial_positions(7, 5, device=device)
    torch.testing.assert_close(first_layer_tokens[:, 1:], expected_space, rtol=1e-5, atol=1e-6)

    values.sum().backward()
    gradient = spatial.condition_projection.weight.grad
    assert torch.isfinite(gradient).all() and (gradient != 0).any()
    assert (spatial.value_token.grad != 0).any()
    assert (network.layers[0].weight.grad != 0).any()


def test_spatial_geometry_snapshot_validates_features_and_loads_legacy_spatial(tmp_path):
    torch.manual_seed(9301203)
    planes = torch.randint(0, 1024, (2, 3, 12), dtype=torch.int16)
    net = BoardValueNet("spatial_geom10", height=7, gamma=0.99)
    spec = net.spec()
    assert spec["parameters"] == 78705 + 10 * 64
    assert spec["board_features"]["source"] == "post"
    path = tmp_path / "model.pt"
    torch.save({"spec": spec, "state_dict": net.state_dict()}, path)
    restored = load_board_value(path, "cpu")
    torch.testing.assert_close(restored(planes), net(planes), rtol=0, atol=0)
    assert restored.spec() == spec

    for key, invalid in (("encoding_version", 2), ("scales", [1] * 10),
                         ("names", list(reversed(spec["board_features"]["names"]))),
                         ("source", "pre")):
        wrong = copy.deepcopy(spec)
        wrong["board_features"][key] = invalid
        torch.save({"spec": wrong, "state_dict": net.state_dict()}, path)
        with pytest.raises(ValueError, match="incompatible spatial_geom10 board_features"):
            load_board_value(path, "cpu")
    wrong = copy.deepcopy(spec)
    wrong.pop("value_token_conditioning")
    torch.save({"spec": wrong, "state_dict": net.state_dict()}, path)
    with pytest.raises(ValueError, match="incompatible spatial_geom10 value_token_conditioning"):
        load_board_value(path, "cpu")

    old = BoardValueNet("spatial", height=7, gamma=0.99)
    legacy_spec = {key: old.spec()[key] for key in ("arch", "height", "width", "plane_set", "gamma")}
    torch.save({"spec": legacy_spec, "state_dict": old.state_dict()}, path)
    torch.testing.assert_close(load_board_value(path, "cpu")(planes), old(planes), rtol=0, atol=0)
