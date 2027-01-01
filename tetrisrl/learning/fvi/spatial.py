"""CNN 空间 token 的二维位置、自注意力和专用价值读出（全部保持 FP32）。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial_positions(height, width, *, device, dtype=torch.float32, token_width=64):
    """固定正弦位置，前后各一半维度编码顶部行号和特征图列号。

    坐标不随棋盘高度归一化；相同行号在不同高度棋盘上的编码完全相同。
    展平顺序为逐行逐列，与 CNN 的 flatten(2).transpose(1, 2) 一致。
    """
    axis = token_width // 2
    frequency = torch.exp(torch.arange(0, axis, 2, device=device, dtype=dtype) * (-math.log(10000) / axis))
    rows = torch.arange(height, device=device, dtype=dtype)[:, None] * frequency
    columns = torch.arange(width, device=device, dtype=dtype)[:, None] * frequency
    row = torch.stack((rows.sin(), rows.cos()), dim=-1).flatten(1)
    column = torch.stack((columns.sin(), columns.cos()), dim=-1).flatten(1)
    return torch.cat((row[:, None].expand(-1, width, -1),
                      column[None].expand(height, -1, -1)), dim=-1).reshape(height * width, token_width)


class AttentionBlock(nn.Module):
    """Pre-LN，4 头，前馈宽为 token 维度的两倍，无 dropout 或批间统计。"""

    def __init__(self, token_width=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(token_width)
        self.qkv = nn.Linear(token_width, 3 * token_width)
        self.project = nn.Linear(token_width, token_width)
        self.norm2 = nn.LayerNorm(token_width)
        self.feedforward = nn.Sequential(nn.Linear(token_width, 2 * token_width), nn.GELU(),
                                         nn.Linear(2 * token_width, token_width))

    def forward(self, tokens, *, readout_only=False):
        batch, length, dim = tokens.shape
        q, k, v = self.qkv(self.norm1(tokens)).reshape(batch, length, 3, 4, dim // 4).permute(2, 0, 3, 1, 4).unbind(0)
        if readout_only:
            q, tokens = q[:, :, :1], tokens[:, :1]
        values = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        tokens = tokens + self.project(values.transpose(1, 2).reshape(batch, tokens.shape[1], dim))
        return tokens + self.feedforward(self.norm2(tokens))


class SpatialValue(nn.Module):
    """每个 CNN 空间位置一个 token；[VALUE] 与棋盘一起交互，输出固定长度状态。"""

    def __init__(self, condition_width=0, *, token_width=64):
        super().__init__()
        self.embedding = nn.Linear(32, token_width)
        self.value_token = nn.Parameter(torch.empty(1, 1, token_width))
        nn.init.normal_(self.value_token, std=0.02)
        self.blocks = nn.Sequential(AttentionBlock(token_width), AttentionBlock(token_width))
        self.norm = nn.LayerNorm(token_width)
        self.condition_projection = nn.Linear(condition_width, token_width, bias=False) if condition_width else None

    def forward(self, features, condition=None, *, readout_only=False):
        batch, _, height, width = features.shape
        tokens = self.embedding(features.flatten(2).transpose(1, 2))
        tokens = tokens + spatial_positions(height, width, device=tokens.device, dtype=tokens.dtype,
                                            token_width=self.embedding.out_features)
        value = self.value_token.expand(batch, -1, -1)
        if self.condition_projection is not None:
            value = value + self.condition_projection(condition).unsqueeze(1)
        tokens = torch.cat((value, tokens), dim=1)
        if readout_only:
            tokens = self.blocks[1](self.blocks[0](tokens), readout_only=True)
        else:
            tokens = self.blocks(tokens)
        return self.norm(tokens[:, 0])
