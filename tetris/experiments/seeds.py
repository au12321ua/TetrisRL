"""训练、验证与保留评估种子的共同边界。"""

from __future__ import annotations


EVALUATION_SEEDS = tuple(range(1000, 1200))
CONFIRMATION_SEEDS = tuple(range(5000, 6000))


def check_learning_seeds(*groups):
    seen = set()
    reserved = set(EVALUATION_SEEDS) | set(CONFIRMATION_SEEDS)
    for seeds in groups:
        seeds = tuple(seeds)
        if not seeds or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError("nonempty nonnegative integer seeds are required")
        if len(set(seeds)) != len(seeds) or seen.intersection(seeds):
            raise ValueError("learning seed groups must be distinct and disjoint")
        if reserved.intersection(seeds):
            raise ValueError("seeds 1000..1199 and 5000..5999 are reserved for evaluation")
        seen.update(seeds)
