"""Fixed-success forward-flux sampling from collected danger-zone entries."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from operator import mul
from time import monotonic

import numpy as np

from tetrisrl.experiments.lifetime_streams import PIECES, SELECT, Streams
from tetrisrl.experiments.lifetime_library import BOUNDARY, HEIGHT, WIDTH, height_sums


_DEFAULT_GATES = (10, 12, 14, 16, 18)


@dataclass(frozen=True)
class _Pool:
    rows: np.ndarray
    roots: np.ndarray
    dead: np.ndarray


def _cost(pieces, accepted_pieces, attempts, started_attempts, step_calls, start):
    seconds = monotonic() - start
    return {"pieces": pieces, "accepted_pieces": accepted_pieces,
            "attempts": attempts, "started_attempts": started_attempts, "step_calls": step_calls,
            "wall_seconds": seconds, "pieces_per_second": pieces / seconds if seconds else None}


def _save_successes(passed, ids, rows, dead, mask):
    for i, board, terminal in zip(ids[mask], rows[mask], dead[mask], strict=True):
        passed[int(i)] = (board, terminal)


def _run_stage(step, pool, streams, level, count, cap, batch_size, boundary, target):
    start = monotonic()
    parents = streams.rng(SELECT, level).integers(len(pool.rows), size=cap)
    piece_counts = np.zeros(cap, dtype=np.int64)
    threshold = HEIGHT * WIDTH + 1 if target is None else WIDTH * target
    lower = WIDTH * boundary
    passed_on_entry = pool.dead | (height_sums(pool.rows) >= threshold)

    # Refill idle slots. Completion order does not change the attempt order.
    active = np.empty(0, dtype=np.int64)
    boards = np.empty((0, HEIGHT), dtype=np.uint16)
    rngs = {}
    passed = {}
    started = step_calls = 0
    while len(active) or (started < cap and len(passed) < count):
        if len(passed) < count and started < cap:
            end = min(cap, started + batch_size - len(active))
            new_ids = np.arange(started, end, dtype=np.int64)
            indices = parents[new_ids]
            carries = passed_on_entry[indices]
            _save_successes(passed, new_ids, pool.rows[indices], pool.dead[indices], carries)
            draws = new_ids[~carries]
            active = np.concatenate((active, draws))
            boards = np.concatenate((boards, pool.rows[parents[draws]]))
            rngs.update((i, streams.rng(PIECES, level, int(i))) for i in draws)
            started = end

        if len(passed) >= count:
            # Finish every attempt before the Nth success in ID order.
            # A later ID cannot displace an earlier success.
            cutoff = sorted(passed)[count - 1]
            need = active < cutoff
            active, boards = active[need], boards[need]
        if not len(active):
            continue

        pieces = np.fromiter((rngs[i].integers(7) for i in active), dtype=np.int32, count=len(active))
        boards, dead = step(boards, pieces)
        piece_counts[active] += 1
        step_calls += 1
        scores = height_sums(boards)
        reached = dead | (scores >= threshold)
        _save_successes(passed, active, boards, dead, reached)
        continuing = ~reached & (scores >= lower)
        for i in active[~continuing]:
            del rngs[i]
        active, boards = active[continuing], boards[continuing]

    accepted = np.asarray(sorted(passed)[:count], dtype=np.int64)
    complete = len(accepted) == count
    attempts = int(accepted[-1]) + 1 if complete else cap
    chosen = parents[accepted]
    next_pool = _Pool(
        np.array([passed[i][0] for i in accepted], dtype=np.uint16).reshape(-1, HEIGHT),
        pool.roots[chosen],
        np.array([passed[i][1] for i in accepted], dtype=np.bool_),
    )
    _, family_counts = np.unique(next_pool.roots, return_counts=True)
    zero = piece_counts[accepted] == 0
    deaths = int(np.count_nonzero(next_pool.dead & ~zero))
    cost = _cost(int(piece_counts.sum()), int(piece_counts[:attempts].sum()), attempts, started, step_calls, start)
    return next_pool, {
        "level": level, "target": target, "target_successes": count, "attempt_cap": cap,
        "successes": len(accepted), "p": (count - 1) / (attempts - 1) if complete else None,
        "input_roots": len(np.unique(pool.roots)), "output_roots": len(family_counts),
        "family_ess": float(len(accepted)**2 / (family_counts @ family_counts)) if len(accepted) else 0.,
        "draws_by_entry": np.bincount(parents[:attempts], minlength=len(pool.rows)).tolist(),
        "successes_by_entry": np.bincount(chosen, minlength=len(pool.rows)).tolist(),
        "events": {"carried": int(zero.sum()), "death": deaths,
                   "gate": int((~zero).sum()) - deaths, "return": attempts - len(accepted)},
        "cost": cost,
    }


def run_excursions(
    step, group_id: int, entry_rows: np.ndarray, entry_roots: np.ndarray, entry_dead: np.ndarray, *,
    streams: Streams, successes: tuple[int, ...], caps: tuple[int, ...], batch_size: int,
    gates: tuple[int, ...] = _DEFAULT_GATES, boundary: int = BOUNDARY,
):
    """Estimate the chance of dying on one visit before returning below the boundary.

    The stepper reads visible bit rows (top to bottom) and a current piece per
    board. It returns the settled rows and terminal flags. Entries are
    sampled uniformly by occurrence, so duplicate boards stay in the pool.
    The final stage targets death. The piece costs record all computed
    work and the subset within the accepted prefix of attempts.
    """
    start = monotonic()
    levels = len(gates) + 1
    if (type(boundary) is not int or not 1 <= boundary <= HEIGHT
            or any(type(g) is not int or not boundary < g <= HEIGHT for g in gates)
            or tuple(sorted(set(gates))) != tuple(gates)):
        raise ValueError("FFS requires strictly increasing mean-height gates above the boundary")
    if (type(batch_size) is not int or batch_size < 1
            or len(successes) != levels or len(caps) != levels
            or any(type(n) is not int or n < 2 for n in successes)
            or any(type(cap) is not int or cap < 1 for cap in caps)):
        raise ValueError("FFS requires a positive batch size, positive attempt caps and at least two successes per gate")
    if type(group_id) is not int or group_id < 0 or streams.batch != group_id:
        raise ValueError("FFS streams must identify the source group")
    entry_rows, entry_roots, entry_dead = map(np.asarray, (entry_rows, entry_roots, entry_dead))
    if (entry_rows.ndim != 2 or entry_rows.shape[1] != HEIGHT or entry_rows.dtype != np.uint16
            or np.any(entry_rows >= 1 << WIDTH) or entry_roots.shape != (len(entry_rows),)
            or entry_roots.dtype.kind not in "iu" or np.any(entry_roots < 0)
            or entry_dead.shape != (len(entry_rows),) or entry_dead.dtype != np.bool_):
        raise ValueError("FFS requires width-10 height-20 row masks, root IDs and terminal flags")
    if np.any(~entry_dead & (height_sums(entry_rows) < WIDTH * boundary)):
        raise ValueError("a live FFS entry must already be at or above the danger boundary")

    pool = _Pool(entry_rows, entry_roots, entry_dead)
    stages = []
    cumulative = []
    status, failed = "no_entries", None
    if len(pool.rows):
        status = "complete"
        for level, (target, count, cap) in enumerate(zip((*gates, None), successes, caps, strict=True)):
            pool, stage = _run_stage(step, pool, streams, level, count, cap, batch_size, boundary, target)
            stages.append(stage)
            if stage["p"] is None:
                status, failed = "insufficient", level
                break
        cumulative = list(accumulate((s["p"] for s in stages if s["p"] is not None), mul))

    cost = _cost(*(sum(stage["cost"][key] for stage in stages)
                   for key in ("pieces", "accepted_pieces", "attempts", "started_attempts", "step_calls")), start)
    p = None if status == "insufficient" else cumulative[-1] if cumulative else 0.
    return {"group": group_id, "entries": len(entry_rows), "status": status, "failed_level": failed,
            "p": p, "cumulative": cumulative, "stages": stages, "cost": cost}
