"""结算后可见棋盘的十项几何特征，含设备张量与逐格参考。

井评分与形状匹配改编自 tetr-ai V2.0。
https://github.com/misakamm/tetr-ai/tree/b336d5dc36f957d0e20613bcc286cd8efc21f906

MIT License
Copyright (c) 2026 御坂美琴

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn
from torch.nn.functional import pad

from tetrisrl.game.engine import BOTTOMS, MASKS, PIECE_NAMES


GEOMETRY_NAMES = (
    "row_transitions", "col_transitions", "holes", "weighted_edge_holes", "hole_cover",
    "rows_with_holes", "highest_hole_column_height", "surface_well_score", "shape_adaptability", "top_danger",
)
GEOMETRY_SHIFTS = ("2H", "W", 0, 0, 0, 0, 0, 0, 0, 0)
GEOMETRY_SCALES = (20, 10, 10, 10, 40, 10, 20, 10000, 36, 16)
GEOMETRY_ENCODING_VERSION = 1
WIDTH = 10


class ClearOpportunities(nn.Module):
    """已消行的宽 10 后盘 → 七个块种能否直落消行并存活。只使用可见位行。"""

    def __init__(self):
        super().__init__()
        # 每个块种最多 34 个动作，重复首个动作补齐不影响 any。
        actions = []
        for rotations, profiles in zip(MASKS, BOTTOMS, strict=True):
            moves = []
            for masks, bottom in zip(rotations, profiles, strict=True):
                for x in range(WIDTH + 1 - len(bottom)):
                    contact = [(x + i, b + 1) for i, b in enumerate(bottom)]
                    contact += [contact[0]] * (4 - len(contact))
                    gaps = [m << x for m in masks] + [-1] * (4 - len(masks))
                    moves.append([(c, b, g) for (c, b), g in zip(contact, gaps, strict=True)])
            actions.append(moves)
        size = max(map(len, actions))
        table = torch.tensor([a + [a[0]] * (size - len(a)) for a in actions], dtype=torch.int32)
        self.register_buffer("columns", table[..., 0].long().contiguous(), persistent=False)
        self.register_buffer("bottom", table[..., 1].contiguous(), persistent=False)
        self.register_buffer("gaps", table[..., 2].contiguous(), persistent=False)
        self.register_buffer("offsets", torch.arange(4, dtype=torch.int32), persistent=False)

    def forward(self, rows, occupancy):
        h = rows.shape[1]
        r = torch.arange(h, dtype=torch.int32, device=rows.device)
        top = torch.where(occupancy.bool(), r[None, :, None], h).amin(1)
        y = (top[:, self.columns] - self.bottom).amin(-1)
        index = y[..., None] + self.offsets
        # 隐藏行不能消。末端补位的掩码为 -1，永远不命中。
        visible = rows.gather(1, index.clamp(0, h - 1).long().flatten(1)).view_as(index)
        cleared = ((index >= 0) & ((visible ^ 1023) == self.gaps)).sum(-1, dtype=torch.int32)
        return ((cleared > 0) & (y + cleared >= 0)).any(-1)


def _shape_patterns():
    """各非 I 块的底沿坡度，用 tetr-ai 的正、反号匹配定义。"""
    for name, rotations in zip(PIECE_NAMES, BOTTOMS, strict=True):
        if name == "I":
            continue
        patterns = set()
        for bottom in rotations:
            if len(bottom) >= 2:
                slopes = tuple(b - a for a, b in zip(bottom, bottom[1:]))
                patterns.update((slopes, tuple(-slope for slope in slopes)))
        yield patterns


def _shape_tables():
    # 索引 0..4 对应坡度 -2..2；其余坡度统一查第 5 项，匹配为空。
    single = torch.zeros(6, 6, dtype=torch.bool)
    pair = torch.zeros(6, 6, 6, dtype=torch.bool)
    for piece, patterns in enumerate(_shape_patterns()):
        for pattern in patterns:
            if len(pattern) == 1:
                single[pattern[0] + 2, piece] = True
            else:
                first, second = pattern
                pair[first + 2, second + 2, piece] = True
    return single, pair


class GeometryFeatures(nn.Module):
    """将 (N,H,10) 可见占用图转换为固定刻度的 (N,10) 特征。"""

    def __init__(self):
        super().__init__()
        single, pair = _shape_tables()
        self.register_buffer("single_patterns", single, persistent=False)
        self.register_buffer("pair_patterns", pair, persistent=False)
        self.register_buffer("edge_hole_weights_twice", torch.tensor(
            (3, 2, 2, 0, 0, 0, 0, 2, 2, 3), dtype=torch.int32), persistent=False)
        self.register_buffer("well_rates", torch.tensor(
            (5330, 4890, 4890, 4010, 4010, 4010, 4010, 4890, 4890, 5330), dtype=torch.int32),
            persistent=False)
        self.register_buffer("scales", torch.tensor(GEOMETRY_SCALES, dtype=torch.float32), persistent=False)

    def raw_features(self, occupancy):
        """原始量包含半整数边洞；其余使用整数约简后转为浮点。"""
        height = occupancy.shape[1]
        occupied = occupancy.bool()
        empty = ~occupied
        rows = torch.arange(height, dtype=torch.int32, device=occupied.device)[None, :, None]

        walls = pad(occupied, (1, 1), value=True)
        row_transitions = (walls[:, :, 1:] != walls[:, :, :-1]).sum((1, 2), dtype=torch.int32)
        col_transitions = ((occupied[:, 1:] != occupied[:, :-1]).sum((1, 2), dtype=torch.int32)
                           + occupied[:, 0].sum(1, dtype=torch.int32)
                           + empty[:, -1].sum(1, dtype=torch.int32))

        top = torch.where(occupied, rows, height).amin(1)
        column_height = height - top
        column_count = occupied.sum(1, dtype=torch.int32)
        column_holes = column_height - column_count
        holes = column_holes.sum(1, dtype=torch.int32)
        edge_holes = (column_holes * self.edge_hole_weights_twice).sum(1, dtype=torch.int32) * 0.5
        is_hole = empty & (rows > top[:, None])
        rows_with_holes = is_hole.any(2).sum(1, dtype=torch.int32)
        # 先数每个实心格下方的格子，再扣除两格均实心的同列配对。
        below = (occupied * (height - 1 - rows)).sum(1, dtype=torch.int32)
        hole_cover = (below - column_count * (column_count - 1) // 2).sum(1, dtype=torch.int32)
        first_holes = torch.where(is_hole, rows, height).amin(1)
        first_row = first_holes.amin(1, keepdim=True)
        highest_hole = torch.where((first_holes == first_row) & (first_row < height), column_height, 0).amax(1)

        surface_walls = pad(column_height, (1, 1), value=height)
        depth = (torch.minimum(surface_walls[:, :-2], surface_walls[:, 2:]) - column_height).clamp_min(0)
        shallow_score = 352 * (depth == 1) + 1760 * (depth == 2)
        well_score = torch.where(depth <= 2, shallow_score, 990 + (depth - 2) * self.well_rates)
        wells = 2 * well_score.sum(1, dtype=torch.int32) - well_score.amax(1)

        slopes = column_height[:, 1:] - column_height[:, :-1]
        index = torch.where(slopes.abs() <= 2, slopes + 2, 5).long()
        matches = (self.single_patterns[index].sum(1, dtype=torch.int32)
                   + self.pair_patterns[index[:, :-1], index[:, 1:]].sum(1, dtype=torch.int32))
        shapes = (4 * (matches > 0) + 2 * (matches > 1)).sum(1, dtype=torch.int32)
        danger = (4 - top.amin(1)).clamp_min(0).square()

        return torch.stack((row_transitions, col_transitions, holes, edge_holes, hole_cover,
                            rows_with_holes, highest_hole, wells, shapes, danger), dim=1)

    def centered_features(self, occupancy):
        counts = self.raw_features(occupancy)
        row = counts[:, :1] - 2 * occupancy.shape[1]
        column = counts[:, 1:2] - WIDTH
        return torch.cat((row, column, counts[:, 2:]), dim=1)

    def forward(self, occupancy):
        return self.centered_features(occupancy).to(self.scales.dtype) / self.scales


def geometry_features_reference(rows):
    """单盘位行 → 原始特征；逐格、逐列和逐形状扫描。"""
    height = len(rows)
    cells = [[bool(row & (1 << c)) for c in range(WIDTH)] for row in rows]
    row_transitions = 0
    for row in cells:
        padded = [True, *row, True]
        row_transitions += sum(a != b for a, b in zip(padded, padded[1:]))
    col_transitions = holes = hole_cover = 0
    edge_holes = 0.0
    heights = [0] * WIDTH
    hole_rows = set()
    first_hole = height
    highest_hole = 0
    for c, column in enumerate(zip(*cells)):
        padded = (False, *column, True)
        col_transitions += sum(a != b for a, b in zip(padded, padded[1:]))
        above = 0
        for r, occupied in enumerate(column):
            if occupied:
                if above == 0:
                    heights[c] = height - r
                above += 1
            elif above:
                holes += 1
                hole_cover += above
                hole_rows.add(r)
                distance = min(c, WIDTH - 1 - c)
                edge_holes += (1.5, 1, 1)[distance] if distance < 3 else 0
                if r < first_hole:
                    first_hole, highest_hole = r, heights[c]
                elif r == first_hole:
                    highest_hole = max(highest_hole, heights[c])

    wells = []
    for c, center in enumerate(heights):
        left = heights[c - 1] if c else height
        right = heights[c + 1] if c + 1 < WIDTH else height
        depth = min(left, right) - center
        if depth <= 2:
            wells.append((0, 352, 1760)[max(0, depth)])
        else:
            distance = min(c, WIDTH - 1 - c, 3)
            wells.append(990 + (depth - 2) * (5330, 4890, 4890, 4010)[distance])

    slopes = [b - a for a, b in zip(heights, heights[1:])]
    adaptability = 0
    for patterns in _shape_patterns():
        count = sum(tuple(slopes[start:start + len(pattern)]) == pattern
                    for start in range(len(slopes)) for pattern in patterns)
        adaptability += (0, 4, 6)[min(count, 2)]

    danger = max(0, 4 - (height - max(heights))) ** 2
    return (row_transitions, col_transitions, holes, edge_holes, hole_cover, len(hole_rows), highest_hole,
            2 * sum(wells) - max(wells), adaptability, danger)
