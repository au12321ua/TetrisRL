"""二维位置、注意力/梯度与朴素实现逐项对照，不用构造任务代替游戏评估。"""

import copy
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tetrisrl.learning.fvi.model import BoardValueNet, encode_position
from tetrisrl.learning.fvi.spatial import AttentionBlock, SpatialValue, spatial_positions
from tetrisrl.learning.fvi.targets import evaluate_blocks, target_block


def naive_positions(height, width, dim=64):
    half = dim // 2
    output = np.empty((height * width, dim))
    for row in range(height):
        for column in range(width):
            for axis, coordinate in enumerate((row, column)):
                for i in range(half // 2):
                    angle = coordinate * math.exp(-math.log(10000) * (2 * i) / half)
                    output[row * width + column, axis * half + 2 * i] = math.sin(angle)
                    output[row * width + column, axis * half + 2 * i + 1] = math.cos(angle)
    return output


def naive_block(block, tokens):
    """逐样本、逐头、逐查询计算点积 softmax 与加权值，作为 SDPA 的对照。"""
    n, length, dim = tokens.shape
    qkv = block.qkv(block.norm1(tokens)).reshape(n, length, 3, 4, dim // 4)
    batches = []
    for b in range(n):
        heads = []
        for head in range(4):
            q, k, v = (qkv[b, :, kind, head] for kind in range(3))
            heads.append(torch.stack([((q[row] @ k.T) / math.sqrt(k.shape[-1])).softmax(-1) @ v for row in range(length)]))
        batches.append(torch.cat(heads, dim=-1))
    output = tokens + block.project(torch.stack(batches))
    return output + block.feedforward(block.norm2(output))


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_spatial_positions_match_cellwise_reference_and_keep_coordinates(dim):
    for height in (1, 7, 9, 20, 27, 32):
        actual = spatial_positions(height, 5, device="cpu", dtype=torch.float64, token_width=dim)
        np.testing.assert_allclose(actual, naive_positions(height, 5, dim), atol=1e-15, rtol=1e-15)
    short = spatial_positions(7, 5, device="cpu", token_width=dim)
    tall = spatial_positions(20, 5, device="cpu", token_width=dim)
    assert torch.equal(short, tall[:35])
    assert not torch.equal(tall[0], tall[5])  # 同一列，不同行
    assert not torch.equal(tall[0], tall[1])  # 同一行，不同列


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_attention_matches_naive_forward_and_parameter_gradients(dim):
    torch.manual_seed(9351000)
    block = AttentionBlock(dim).double()
    reference = copy.deepcopy(block)
    tokens = torch.randn(2, 7, dim, dtype=torch.float64, requires_grad=True)
    naive_tokens = tokens.detach().clone().requires_grad_()
    actual, expected = block(tokens), naive_block(reference, naive_tokens)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(tokens.grad, naive_tokens.grad, atol=1e-11, rtol=1e-11)
    for a, b in zip(block.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-11)


def test_token_order_value_readout_and_spatial_interaction_match_reference():
    torch.manual_seed(9351001)
    layer = SpatialValue().double()
    features = torch.randn(2, 32, 3, 5, dtype=torch.float64)
    rows = torch.stack([features[:, :, row, col] for row in range(3) for col in range(5)], dim=1)
    tokens = layer.embedding(rows) + torch.as_tensor(naive_positions(3, 5))
    tokens = torch.cat((layer.value_token.expand(2, -1, -1), tokens), dim=1)
    for block in layer.blocks:
        tokens = naive_block(block, tokens)
    expected = layer.norm(tokens[:, 0])
    torch.testing.assert_close(layer(features), expected, atol=1e-12, rtol=1e-12)
    # 一致置换空间 token 与其坐标只改序列存储顺序，[VALUE] 读出应保持一致。
    embedded = layer.embedding(rows) + torch.as_tensor(naive_positions(3, 5))
    permuted = torch.cat((layer.value_token.expand(2, -1, -1), embedded.flip(1)), dim=1)
    torch.testing.assert_close(layer.norm(layer.blocks(permuted)[:, 0]), expected, atol=1e-12, rtol=1e-12)
    # 只移动内容、不移动坐标会改变表示；不能错误地把棋盘当无位置的集合。
    moved = features.flip(-1)
    assert not torch.allclose(layer(features), layer(moved), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_spatial_blocked_forward_matches_direct_and_old_network_stays_unchanged(device):
    torch.manual_seed(9351002)
    net = BoardValueNet("spatial", gamma=0.99).to(device).eval()
    assert target_block(net) == 2048
    assert target_block(BoardValueNet("pooled")) == 65536
    planes = torch.randint(0, 1024, (9, 3, 11), dtype=torch.int16, device=device)
    with torch.inference_mode():
        direct = net(planes)
        blocked = evaluate_blocks(net, planes, block=4, pad=True)
        torch.testing.assert_close(blocked, direct, atol=2e-6, rtol=2e-5)
    assert net.spec()["parameters"] == 78705
    # 四平面仍沿用旧 Q 的信息边界与编码。
    torch.testing.assert_close(encode_position(planes, 10)[:, :3],
                               ((planes.to(torch.int32)[:, :, :, None] >> torch.arange(10, device=device)) & 1).float())
