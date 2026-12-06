"""CNN 空间 token 的二维位置、自注意力和专用价值读出（全部保持 FP32）。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial_positions(height, width, *, device, dtype=torch.float32):
    """64 维固定正弦位置：前 32 维为顶部行号，后 32 维为特征图列号。

    坐标不随棋盘高度归一化；相同行号在不同高度棋盘上的编码完全相同。
    展平顺序为逐行逐列，与 CNN 的 flatten(2).transpose(1, 2) 一致。
    """
    frequency = torch.exp(torch.arange(0, 32, 2, device=device, dtype=dtype) * (-math.log(10000) / 32))
    rows = torch.arange(height, device=device, dtype=dtype)[:, None] * frequency
    columns = torch.arange(width, device=device, dtype=dtype)[:, None] * frequency
    row = torch.stack((rows.sin(), rows.cos()), dim=-1).flatten(1)
    column = torch.stack((columns.sin(), columns.cos()), dim=-1).flatten(1)
    return torch.cat((row[:, None].expand(-1, width, -1),
                      column[None].expand(height, -1, -1)), dim=-1).reshape(height * width, 64)


class AttentionBlock(nn.Module):
    """Pre-LN，4 头、64 维，前馈宽 128；无 dropout 或批间统计。"""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.project = nn.Linear(64, 64)
        self.norm2 = nn.LayerNorm(64)
        self.feedforward = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, tokens, *, readout_only=False):
        batch, length, _ = tokens.shape
        q, k, v = self.qkv(self.norm1(tokens)).reshape(batch, length, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        if readout_only:
            q, tokens = q[:, :, :1], tokens[:, :1]
        values = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        tokens = tokens + self.project(values.transpose(1, 2).reshape(batch, tokens.shape[1], 64))
        return tokens + self.feedforward(self.norm2(tokens))


class SpatialValue(nn.Module):
    """每个 CNN 空间位置一个 token；[VALUE] 与棋盘一起交互，输出固定长度状态。"""

    def __init__(self, condition_width=0):
        super().__init__()
        self.embedding = nn.Linear(32, 64)
        self.value_token = nn.Parameter(torch.empty(1, 1, 64))
        nn.init.normal_(self.value_token, std=0.02)
        self.blocks = nn.Sequential(AttentionBlock(), AttentionBlock())
        self.norm = nn.LayerNorm(64)
        self.condition_projection = nn.Linear(condition_width, 64, bias=False) if condition_width else None

    def forward(self, features, condition=None, *, readout_only=False):
        batch, _, height, width = features.shape
        tokens = self.embedding(features.flatten(2).transpose(1, 2))
        tokens = tokens + spatial_positions(height, width, device=tokens.device, dtype=tokens.dtype)
        value = self.value_token.expand(batch, -1, -1)
        if self.condition_projection is not None:
            value = value + self.condition_projection(condition).unsqueeze(1)
        tokens = torch.cat((value, tokens), dim=1)
        if readout_only:
            tokens = self.blocks[1](self.blocks[0](tokens), readout_only=True)
        else:
            tokens = self.blocks(tokens)
        return self.norm(tokens[:, 0])
