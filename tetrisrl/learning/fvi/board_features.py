"""从 afterstate 占用图批量提取八项棋盘几何特征。"""

import torch
from torch.nn.functional import pad


DT8_NAMES = ("row_transitions", "col_transitions", "holes", "wells", "hole_depth",
             "rows_with_holes", "pattern_diversity", "top_danger")
DT8_SHIFTS = ("2H", "W", 0, 0, 0, 0, 0, 0)
# P-010 普通 pooled 第 4800 轮回放，按六个训练高度等权估计。
DT8_SCALES = (2.63, 2.63, 1.69, 2.93, 6.86, 1.34, 5.0, 16.0)
DT8_ENCODING_VERSION = 1


def board_feature_counts(occupancy):
    """(N,H,W) 的 0/1 占用图 → (N,8) 的 int32 计数。第 0 行在顶部。"""
    height = occupancy.shape[1]
    occupied = occupancy.bool()
    empty = ~occupied
    rows = torch.arange(height, dtype=torch.int32, device=occupied.device)[None, :, None]
    walls = pad(occupied, (1, 1), value=True)
    row_transitions = (walls[:, :, 1:] != walls[:, :, :-1]).sum((1, 2), dtype=torch.int32)
    col_transitions = ((occupied[:, 1:] != occupied[:, :-1]).sum((1, 2), dtype=torch.int32)
                       + empty[:, -1].sum(1, dtype=torch.int32))

    top = torch.where(occupied, rows, height).amin(1)
    column_height = height - top
    column_count = occupied.sum(1, dtype=torch.int32)
    holes = (column_height - column_count).sum(1, dtype=torch.int32)
    rows_with_holes = (empty & (rows > top[:, None])).any(2).sum(1, dtype=torch.int32)
    # 先数每个实心格下方的格子，再扣除每列中两格均实心的配对。
    below = (occupied * (height - 1 - rows)).sum(1, dtype=torch.int32)
    hole_depth = (below - column_count * (column_count - 1) // 2).sum(1, dtype=torch.int32)

    is_well = empty & walls[:, :, :-2] & walls[:, :, 2:]
    last_non_well = torch.where(is_well, -1, rows).cummax(dim=1).values
    wells = (rows - last_non_well).sum((1, 2), dtype=torch.int32)

    slopes = column_height[:, 1:] - column_height[:, :-1]
    small_slopes = torch.arange(-2, 3, dtype=torch.int32, device=occupied.device)
    diversity = (slopes[:, :, None] == small_slopes).any(1).sum(1, dtype=torch.int32)
    danger = (4 - top.amin(1)).clamp_min(0).square()
    return torch.stack((row_transitions, col_transitions, holes, wells, hole_depth,
                        rows_with_holes, diversity, danger), dim=1)


def center_board_features(counts, height, width):
    """行、列转换扣除同尺寸空盘的转换数。"""
    return torch.cat((counts[:, :1] - 2 * height, counts[:, 1:2] - width, counts[:, 2:]), dim=1)
