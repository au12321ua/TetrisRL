"""原始棋盘价值网络（工作一 A1）：三平面候选编码、网络结构与输出刻度重定。

每个候选落点编码为三个位行平面（每平面 height 个整数，第 c 位为第 c 列）：
  0 = 消行后的棋盘（afterstate），1 = 消行前、含刚落下方块的棋盘，2 = 刚落下方块的四格。
后两者只包含当前块与当前棋盘的信息，不读取下一块、袋子或 RNG。
网络输出 = 归一化输出 × target_scale + target_mean，单位为未来消行数。
"""

from __future__ import annotations

import torch
from torch import nn
from tetrisrl.learning.fvi.board_features import (
    DT8_ENCODING_VERSION, DT8_NAMES, DT8_SCALES, DT8_SHIFTS, board_feature_counts, center_board_features,
)
from tetrisrl.learning.fvi.geometry_features import (
    GEOMETRY_ENCODING_VERSION, GEOMETRY_NAMES, GEOMETRY_SCALES, GEOMETRY_SHIFTS, ClearOpportunities, GeometryFeatures,
)
from tetrisrl.learning.fvi.spatial import SpatialValue
from tetrisrl.game.engine import PIECE_NAMES
from tetrisrl.game.rules import LEGACY_RULES, PROJECT_RULES, validate_rules


PLANE_SETS = {"e3": (0, 1, 2), "post": (0,)}
OPPORTUNITY_ARCH = "spatial_geom10q"
GEOMETRY_ARCHES = ("spatial_geom10", OPPORTUNITY_ARCH)
SPATIAL_ARCHES = ("spatial", *GEOMETRY_ARCHES)
MULTIHEIGHT_ARCHES = ("canvas", "pooled", "pooled_dt8", *SPATIAL_ARCHES)


def validate_token_width(arch, token_width):
    choices = (64, 128, 256) if arch == OPPORTUNITY_ARCH else (64,)
    if type(token_width) is not int or token_width not in choices:
        raise ValueError(f"{arch} requires token_width in {choices}")


def encode_canvas(planes, width, canvas_height=20, floor=None):
    """顶部对齐；post/pre 的地板填满，piece 为零，第四平面单独标记地板。

    floor 可显式描述已经扩展过的物理棋盘，供等价表示的参考对照。
    """
    images = encode_planes(planes, width)
    height = planes.shape[-1]
    if height > canvas_height:
        raise ValueError("board exceeds canvas height")
    if floor is None:
        floor = torch.zeros_like(images[:, :1])
    else:
        floor = floor.to(device=images.device, dtype=images.dtype)
    padding = canvas_height - height
    images = torch.nn.functional.pad(images, (0, 0, 0, padding))
    floor = torch.nn.functional.pad(floor, (0, 0, 0, padding), value=1)
    occupancy = torch.cat([floor, floor, torch.zeros_like(floor)], dim=1)
    return torch.cat([torch.maximum(images, occupancy), floor], dim=1)


def encode_position(planes, width):
    """真实 h 行输入，增加离顶部的距离；固定按 20 归一化并截断，避免随高度改变刻度。"""
    images = encode_planes(planes, width)
    distance = torch.arange(planes.shape[-1], device=planes.device).clamp(max=20).to(images.dtype) / 20
    position = distance[None, None, :, None].expand(len(planes), 1, -1, width)
    return torch.cat([images, position], dim=1)


class HeightPool(nn.Module):
    def forward(self, images):
        return torch.cat([images.amax(dim=2), images.mean(dim=2)], dim=1).flatten(1)


class DT8Linear(nn.Linear):
    """加宽已有线性层，并保持公共列运算的形状和初始舍入顺序。"""

    def __init__(self, shared):
        super().__init__(shared.in_features + len(DT8_NAMES), shared.out_features,
                         device=shared.weight.device, dtype=shared.weight.dtype)
        with torch.no_grad():
            self.weight[:, :shared.in_features].copy_(shared.weight)
            self.weight[:, shared.in_features:].zero_()
            self.bias.copy_(shared.bias)

    def reset_parameters(self):
        # 构造时从普通 pooled 复制初值，无需再推进全局 RNG。
        pass

    def forward(self, inputs):
        shared, features = inputs.split((self.in_features - len(DT8_NAMES), len(DT8_NAMES)), dim=-1)
        common_weights, feature_weights = self.weight.split((shared.shape[-1], len(DT8_NAMES)), dim=-1)
        # 加宽矩阵乘会改变累加顺序，零列也可能改变初始价值和贪心并列。
        common = nn.functional.linear(shared.contiguous(), common_weights.contiguous(), self.bias)
        return common + nn.functional.linear(features, feature_weights)


def encode_planes(planes, width, plane_set="e3"):
    """(N,3,H) 整数位行 → (N,len(plane_set),H,W) float32 的 0/1 图像。"""
    if planes.ndim != 3 or planes.shape[1] != 3 or planes.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("planes must be an integer (N,3,H) tensor")
    # A slice avoids a host index upload during CUDA graph capture.
    index = slice(None) if plane_set == "e3" else list(PLANE_SETS[plane_set])
    columns = torch.arange(width, device=planes.device, dtype=torch.int32)
    return ((planes[:, index, :, None].to(torch.int32) >> columns) & 1).to(torch.float32)


class BoardValueNet(nn.Module):
    """固定尺寸卷积网络及支持多高度的画布、池化和空间注意力网络。"""

    def __init__(self, arch="small", height=10, width=10, plane_set="e3", gamma=1.0, rules=LEGACY_RULES,
                 *, token_width=64):
        super().__init__()
        validate_token_width(arch, token_width)
        self.rules = validate_rules(rules)
        channels = len(PLANE_SETS[plane_set])
        if arch == "small":
            h, w = (height + 1) // 2, (width + 1) // 2
            layers = [nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(),
                      nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                      nn.Flatten(), nn.Linear(32 * h * w, 64), nn.ReLU(), nn.Linear(64, 1)]
        elif arch == "large":
            layers = [nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU()]
            for _ in range(3):
                layers += [nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()]
            layers += [nn.Flatten(), nn.Linear(64 * height * width, 256), nn.ReLU(), nn.Linear(256, 1)]
        elif arch == "canvas":
            layers = [nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
                      nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
                      nn.Linear(32 * 10 * ((width + 1) // 2), 64), nn.ReLU(), nn.Linear(64, 1)]
        elif arch in ("pooled", "pooled_dt8"):
            layers = [nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
                      nn.Conv2d(16, 32, 3, stride=(1, 2), padding=1), nn.ReLU(), HeightPool(),
                      nn.Linear(64 * ((width + 1) // 2), 320), nn.ReLU(), nn.Linear(320, 1)]
            if arch == "pooled_dt8":
                layers[5], layers[7] = DT8Linear(layers[5]), DT8Linear(layers[7])
                self.register_buffer("dt8_scales", layers[5].weight.new_tensor(DT8_SCALES), persistent=False)
        elif arch in SPATIAL_ARCHES:
            condition_width = len(GEOMETRY_NAMES) if arch in GEOMETRY_ARCHES else 0
            layers = [nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
                      nn.Conv2d(16, 32, 3, stride=(1, 2), padding=1), nn.ReLU(),
                      SpatialValue(condition_width, token_width=token_width),
                      nn.Linear(token_width, token_width), nn.ReLU(), nn.Linear(token_width, 1)]
            if condition_width:
                self.geometry = GeometryFeatures()
            if arch == OPPORTUNITY_ARCH:
                if rules != PROJECT_RULES:
                    raise ValueError("spatial_geom10q requires project_rules_v2")
                self.opportunities = ClearOpportunities()
                # 保持同种子旧网络的其余初值，只给原几何投影加一列零。
                projection = layers[4].condition_projection
                w = projection.weight
                projection.weight = nn.Parameter(torch.cat((w, w.new_zeros((w.shape[0], 1))), dim=1))
                projection.in_features += 1
        else:
            raise ValueError(f"arch must be one of {('small', 'large', *MULTIHEIGHT_ARCHES)}")
        if arch in MULTIHEIGHT_ARCHES and (plane_set != "e3" or width != 10):
            raise ValueError("multiheight architectures require e3 planes and width 10")
        self.layers = nn.Sequential(*layers)
        self.arch, self.height, self.width, self.plane_set, self.gamma = arch, height, width, plane_set, gamma
        self.register_buffer("target_mean", torch.zeros((), dtype=torch.float32))
        self.register_buffer("target_scale", torch.ones((), dtype=torch.float32))

    def normalized(self, planes, *, readout_only=False):
        if self.arch == "canvas":
            images = encode_canvas(planes, self.width)
        elif self.arch in MULTIHEIGHT_ARCHES:
            images = encode_position(planes, self.width)
        else:
            images = encode_planes(planes, self.width, self.plane_set)
        images = images.to(self.layers[0].weight.dtype)
        if self.arch == "pooled_dt8":
            counts = board_feature_counts(images[:, 0])
            features = center_board_features(counts, planes.shape[-1], self.width).to(images.dtype) / self.dt8_scales
            # 复用原卷积与池化，保持池化向量和隐藏层的既有顺序。
            pooled = images
            for i in range(5):
                pooled = self.layers[i](pooled)
            hidden = self.layers[6](self.layers[5](torch.cat((pooled, features), dim=1)))
            return self.layers[7](torch.cat((hidden, features), dim=1)).squeeze(-1)
        if self.arch in GEOMETRY_ARCHES or (self.arch == "spatial" and readout_only):
            spatial = images
            for i in range(4):
                spatial = self.layers[i](spatial)
            condition = self.geometry(images[:, 0]) if self.arch in GEOMETRY_ARCHES else None
            if self.arch == OPPORTUNITY_ARCH:
                hits = self.opportunities(planes[:, 0], images[:, 0])
                q = hits.sum(1, keepdim=True, dtype=torch.int32).to(condition.dtype) / len(PIECE_NAMES)
                condition = torch.cat((condition, q), dim=1)
            hidden = self.layers[4](spatial, condition, readout_only=readout_only)
            for i in range(5, 8):
                hidden = self.layers[i](hidden)
            return hidden.squeeze(-1)
        return self.layers(images).squeeze(-1)

    def forward(self, planes):
        return self.normalized(planes) * self.target_scale + self.target_mean

    @torch.no_grad()
    def rescale(self, mean, scale):
        """改变输出刻度但保持网络输出不变（Pop-Art 的保持输出部分）。"""
        if not scale > 0:
            raise ValueError("scale must be positive")
        last = self.layers[-1]
        old_mean, old_scale = float(self.target_mean), float(self.target_scale)
        last.weight.mul_(old_scale / scale)
        last.bias.mul_(old_scale).add_(old_mean - mean).div_(scale)
        self.target_mean.fill_(mean)
        self.target_scale.fill_(scale)

    def spec(self):
        spec = {"arch": self.arch, "height": self.height, "width": self.width,
                "plane_set": self.plane_set, "gamma": self.gamma,
                "parameters": sum(p.numel() for p in self.parameters()), "rules": self.rules}
        if self.arch in MULTIHEIGHT_ARCHES:
            spec.update({"supported_heights": [1, 20 if self.arch == "canvas" else None],
                         "encoding": "top-aligned-floor" if self.arch == "canvas" else "top-distance-cap20",
                         "encoding_version": 1})
        if self.arch == "pooled_dt8":
            spec["board_features"] = {"names": list(DT8_NAMES), "subtract": list(DT8_SHIFTS),
                                      "scales": list(DT8_SCALES), "encoding_version": DT8_ENCODING_VERSION}
        if self.arch in SPATIAL_ARCHES:
            dim = self.layers[4].embedding.out_features
            spec.update({"readout": "value-token", "tokens": "height*5", "position": "sinusoidal-2d-top-row",
                         "token_width": dim, "attention_heads": 4, "attention_layers": 2,
                         "feedforward_width": 2 * dim, "normalization": "pre-ln", "target_block": 2048})
        if self.arch in GEOMETRY_ARCHES:
            spec["value_token_conditioning"] = "bias-free-linear-add-before-attention"
            spec["board_features"] = {"source": "post", "names": list(GEOMETRY_NAMES),
                                      "subtract": list(GEOMETRY_SHIFTS), "scales": list(GEOMETRY_SCALES),
                                      "encoding_version": GEOMETRY_ENCODING_VERSION}
        if self.arch == OPPORTUNITY_ARCH:
            features = spec["board_features"]
            features["names"].append("clear_surviving_piece_count")
            features["subtract"].append(0)
            features["scales"].append(len(PIECE_NAMES))
            features["encoding_version"] = 2
            spec["randomizer"] = "iid"
        return spec


INFERENCE_BLOCK = 1024


@torch.inference_mode()
def predict_values(network, planes, block=INFERENCE_BLOCK, *, pad_multiple=None):
    """按固定大小的块推理；快速评估可选更小的补齐粒度。

    GPU 上不同批大小会选不同的计算顺序，输出在末位不同，并列附近的 argmax 会因此翻转。
    固定块使每个棋盘的输出与批内组成、位置无关，评估与搜索可逐局复现。
    """
    multiple = block if pad_multiple is None else pad_multiple
    if multiple <= 0 or block <= 0 or block % multiple:
        raise ValueError("pad_multiple must be a positive divisor of block")
    out = []
    for start in range(0, len(planes), block):
        chunk = planes[start:start + block]
        count = len(chunk)
        extra = -count % multiple
        if extra:
            chunk = torch.cat([chunk, chunk.new_zeros((extra,) + tuple(chunk.shape[1:]))])
        out.append(network(chunk)[:count])
    return torch.cat(out) if out else torch.zeros(0, device=planes.device)


def load_board_value(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    spec = checkpoint["spec"]
    network = BoardValueNet(spec["arch"], spec["height"], spec["width"], spec["plane_set"], spec["gamma"],
                            spec.get("rules", LEGACY_RULES), token_width=spec.get("token_width", 64))
    if network.arch in ("pooled_dt8", *GEOMETRY_ARCHES):
        expected = network.spec()
        keys = ("encoding", "encoding_version", "board_features")
        if network.arch in GEOMETRY_ARCHES:
            keys += ("value_token_conditioning",)
        if network.arch == OPPORTUNITY_ARCH:
            keys += ("randomizer", "parameters")
            if "token_width" in spec:
                keys += ("feedforward_width", "attention_heads", "attention_layers")
        for key in keys:
            if spec.get(key) != expected[key]:
                raise ValueError(f"incompatible {network.arch} {key}")
    network.load_state_dict(checkpoint["state_dict"])
    return network.to(device).eval()
