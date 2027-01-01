"""Training levels, parallel slots and independent random streams for multiheight recovery."""

PURPOSE = "p021-training-c-v1"
LEVELS = {10: (7, 8), 12: (8, 10), 16: (10, 12, 14)}
SLOTS = {10: 1, 12: 2, 16: 3}
# A second slot at level 10 increases the share of moderately high boards.
WIDE_LEVELS = {12: (8, 10), 16: (10, 10, 12, 14)}
WIDE_SLOTS = {height: len(levels) for height, levels in WIDE_LEVELS.items()}
LOW = {10: 6, 12: 6, 16: 8}
COLLECTION_SEED, BRANCH_SEED, DRAW_SEED = 240000000, 240100000, 240100001
ROOT_COUNT, ROOT_STEPS = 512, 8192
GAME_SEEDS = {h: range(241000000 + i * 1000000, 242000000 + i * 1000000) for i, h in enumerate(LEVELS)}


def root_seeds(height):
    start = COLLECTION_SEED + 1000 * height
    return range(start, start + ROOT_COUNT)
