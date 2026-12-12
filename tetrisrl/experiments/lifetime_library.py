"""Transactional storage for independent high-20 regeneration cycles and their entries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import NamedTuple

import numpy as np

from tetrisrl.experiments.lifetime_streams import PIECES, SEED_VERSION, Streams
from tetrisrl.game.rules import PROJECT_RULES


WIDTH, HEIGHT, BOUNDARY = 10, 20, 8
_ROW_MASKS = 1 << WIDTH
_POPCOUNT = np.array([mask.bit_count() for mask in range(_ROW_MASKS)], dtype=np.uint8)
_METADATA = {"width": WIDTH, "height": HEIGHT, "boundary": BOUNDARY,
             "rules": PROJECT_RULES, "randomizer": "iid", "seed_version": SEED_VERSION}
_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    singleton integer PRIMARY KEY CHECK (singleton=1), protocol text NOT NULL
);
CREATE TABLE IF NOT EXISTS groups (
    id integer PRIMARY KEY, roots integer NOT NULL, stream text NOT NULL,
    revision integer NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS roots (
    group_id integer REFERENCES groups NOT NULL, root integer NOT NULL,
    pieces integer NOT NULL, dead integer, rows blob, rng text,
    PRIMARY KEY (group_id, root)
);
CREATE TABLE IF NOT EXISTS entries (
    group_id integer NOT NULL, root integer NOT NULL, step integer NOT NULL,
    dead integer NOT NULL, rows blob NOT NULL,
    PRIMARY KEY (group_id, root, step),
    FOREIGN KEY (group_id, root) REFERENCES roots
);
CREATE TABLE IF NOT EXISTS versions (
    id text PRIMARY KEY, document text NOT NULL
);
"""


def height_sums(rows: np.ndarray) -> np.ndarray:
    """Sum the column heights by filling every cell below the first occupied cell."""
    filled = np.bitwise_or.accumulate(rows, axis=1)
    return _POPCOUNT[filled].sum(axis=1, dtype=np.int16)


@dataclass(frozen=True)
class GroupSummary:
    group: int
    roots: int
    complete_roots: int
    pieces: int
    entries: int
    deaths: int

    @property
    def complete(self):
        return self.roots == self.complete_roots


@dataclass(frozen=True)
class LibrarySnapshot:
    version: str
    policy: dict
    groups: tuple[GroupSummary, ...]


class EntryBatch(NamedTuple):
    rows: np.ndarray
    roots: np.ndarray
    steps: np.ndarray
    dead: np.ndarray


class RootBatch(NamedTuple):
    pieces: np.ndarray
    dead: np.ndarray


@dataclass
class _LiveRoot:
    root: int
    pieces: int
    rows: np.ndarray
    rng: np.random.Generator
    danger: bool


def _json(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _rows_blob(rows):
    return rows.astype("<u2", copy=False).tobytes()


def _rows_array(blob):
    return np.frombuffer(blob, dtype="<u2").astype(np.uint16, copy=False)


def _positive_int(value):
    return type(value) is int and value > 0


class EntryLibrary:
    """Persist roots and entries atomically, then freeze the selected complete groups."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, _SCHEMA_VERSION):
                raise ValueError(f"unsupported entry library format {version}")
            if version == 0:
                self._db.executescript(
                    f"BEGIN IMMEDIATE;{_SCHEMA}PRAGMA user_version={_SCHEMA_VERSION};COMMIT;"
                )
        except BaseException:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._db.close()

    def group_summary(self, group: int) -> GroupSummary | None:
        """Count committed moves and entries, including roots that are still in progress."""
        stats = self._db.execute(
            """
            SELECT g.roots, count(r.dead), coalesce(sum(r.pieces), 0), coalesce(sum(r.dead), 0),
                   (SELECT count(*) FROM entries WHERE group_id=g.id)
            FROM groups g LEFT JOIN roots r ON r.group_id=g.id
            WHERE g.id=? GROUP BY g.id
            """, (group,),
        ).fetchone()
        if stats is None:
            return None
        roots, complete_roots, pieces, deaths, entries = stats
        return GroupSummary(group, roots, complete_roots, pieces, entries, deaths)

    def _load_group(self, group, roots, streams, policy):
        protocol = _json({**_METADATA, "policy": policy})
        stream = _json({"base_seed": streams.base_seed, "config_key": streams.config_key,
                        "replicate": streams.replicate, "batch": streams.batch,
                        "source": "PCG64", "piece_sampling": "integers(7)"})
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (protocol,))
            saved_protocol = self._db.execute("SELECT protocol FROM metadata").fetchone()[0]
            if saved_protocol != protocol:
                raise ValueError("entry library policy differs from requested policy")
            self._db.execute("INSERT OR IGNORE INTO groups(id, roots, stream) VALUES (?, ?, ?)",
                             (group, roots, stream))
            saved_roots, saved_stream, revision = self._db.execute(
                "SELECT roots, stream, revision FROM groups WHERE id=?", (group,),
            ).fetchone()
            if (saved_roots, saved_stream) != (roots, stream):
                raise ValueError("root count or random stream differs from registered group")
            next_root = self._db.execute(
                "SELECT coalesce(max(root) + 1, 0) FROM roots WHERE group_id=?", (group,),
            ).fetchone()[0]
            pending = self._db.execute(
                "SELECT root, pieces, rows, rng FROM roots WHERE group_id=? AND dead IS NULL ORDER BY root",
                (group,),
            ).fetchall()

        active = []
        for root, pieces, blob, rng_state in pending:
            rng = streams.rng(PIECES, 0, root)
            rng.bit_generator.state = json.loads(rng_state)
            board = _rows_array(blob)
            danger = bool(height_sums(board[None, :])[0] >= WIDTH * BOUNDARY)
            active.append(_LiveRoot(root, pieces, board, rng, danger))
        return revision, next_root, active

    def _checkpoint(self, group, revision, active, finished, entries):
        pending = [
            (group, root.root, root.pieces, None, _rows_blob(root.rows), _json(root.rng.bit_generator.state))
            for root in active
        ]
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            advanced = self._db.execute(
                "UPDATE groups SET revision=revision+1 WHERE id=? AND revision=?", (group, revision),
            ).rowcount
            if advanced != 1:
                raise RuntimeError("group changed during collection; retry from its latest checkpoint")
            self._db.executemany(
                """
                INSERT INTO roots VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (group_id, root) DO UPDATE SET
                    pieces=excluded.pieces, dead=excluded.dead, rows=excluded.rows, rng=excluded.rng
                """, [*pending, *finished],
            )
            self._db.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?)", entries)

    def collect_group(self, step, *, group: int, roots: int, streams: Streams, policy: dict,
                      batch_size: int = 256, max_pieces: int | None = None,
                      checkpoint_steps: int = 256) -> GroupSummary:
        """Advance the registered roots. The optional piece cap can stop partway through a root."""
        if (not all(_positive_int(v) for v in (roots, batch_size, checkpoint_steps))
                or type(group) is not int or group < 0 or group != streams.batch
                or max_pieces is not None and (type(max_pieces) is not int or max_pieces < 0)):
            raise ValueError("invalid group, root count, batch size, checkpoint period, or piece budget")
        revision, next_root, active = self._load_group(group, roots, streams, policy)
        budget = max_pieces
        while (active or next_root < roots) and (budget is None or budget > 0):
            finished, entries = [], []
            for _ in range(checkpoint_steps):
                limit = batch_size if budget is None else min(batch_size, budget)
                take = min(max(0, limit - len(active)), roots - next_root)
                for root in range(next_root, next_root + take):
                    active.append(_LiveRoot(root, 0, np.zeros(HEIGHT, dtype=np.uint16),
                                            streams.rng(PIECES, 0, root), False))
                next_root += take
                selected = active[:limit]
                rows = np.stack([root.rows for root in selected])
                pieces = np.fromiter((root.rng.integers(7) for root in selected), dtype=np.int32,
                                     count=len(selected))
                after, dead = step(rows, pieces)
                if (after.shape != rows.shape or after.dtype != np.uint16 or np.any(after >= _ROW_MASKS)
                        or dead.shape != pieces.shape or dead.dtype != np.bool_):
                    raise ValueError("step must return valid uint16 row masks and boolean deaths")
                scores = height_sums(after)
                keep = []
                for root, board, danger, died, nonempty in zip(
                        selected, after, scores >= WIDTH * BOUNDARY, dead, scores > 0, strict=True):
                    root.pieces += 1
                    if not root.danger and (danger or died):
                        entries.append((group, root.root, root.pieces, int(died), _rows_blob(board)))
                    if died or not nonempty:
                        finished.append((group, root.root, root.pieces, int(died), None, None))
                    else:
                        root.rows = board.copy()
                        root.danger = danger
                        keep.append(root)
                active = keep + active[len(selected):]
                if budget is not None:
                    budget -= len(selected)
                if (not active and next_root == roots) or budget == 0:
                    break
            self._checkpoint(group, revision, active, finished, entries)
            revision += 1

        return self.group_summary(group)

    def snapshot(self, groups) -> str:
        """Freeze complete groups. The version commits to the protocol, seeds, and game records."""
        groups = tuple(groups)
        if not groups or len(set(groups)) != len(groups):
            raise ValueError("select distinct collection groups for the snapshot")
        summaries, group_digests = [], []
        group_ids = sorted(groups)
        for group in group_ids:
            summary = self.group_summary(group)
            if summary is None or not summary.complete:
                raise ValueError(f"collection group {group} is incomplete")
            summaries.append(asdict(summary))
            digest = hashlib.sha256(self._db.execute(
                "SELECT stream FROM groups WHERE id=?", (group,),
            ).fetchone()[0].encode())
            for root, pieces, dead in self._db.execute(
                    "SELECT root, pieces, dead FROM roots WHERE group_id=? ORDER BY root", (group,)):
                digest.update(f"r{root},{pieces},{dead};".encode())
            for root, step, dead, board in self._db.execute(
                    "SELECT root, step, dead, rows FROM entries WHERE group_id=? ORDER BY root, step", (group,)):
                digest.update(f"e{root},{step},{dead};".encode())
                digest.update(board)
            group_digests.append(digest.hexdigest())

        protocol = json.loads(self._db.execute("SELECT protocol FROM metadata").fetchone()[0])
        document = _json({"protocol": protocol, "groups": summaries, "group_digests": group_digests})
        version = hashlib.sha256(document.encode()).hexdigest()
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO versions VALUES (?, ?)", (version, document))
        return version

    def read_snapshot(self, version: str) -> LibrarySnapshot:
        row = self._db.execute("SELECT document FROM versions WHERE id=?", (version,)).fetchone()
        if row is None:
            raise ValueError(f"unknown entry library version {version}")
        document = json.loads(row[0])
        return LibrarySnapshot(version, document["protocol"]["policy"],
                               tuple(GroupSummary(**item) for item in document["groups"]))

    def _frozen_group(self, version, group):
        for summary in self.read_snapshot(version).groups:
            if summary.group == group:
                return summary
        raise ValueError(f"group {group} is outside version {version}")

    def read_stream(self, version: str, group: int) -> dict:
        """Read the registered piece stream for a frozen group."""
        self._frozen_group(version, group)
        stream = self._db.execute("SELECT stream FROM groups WHERE id=?", (group,)).fetchone()[0]
        return json.loads(stream)

    def read_entries(self, version: str, group: int) -> EntryBatch:
        """Read every upcrossing ordered by root and step, regardless of batch scheduling."""
        summary = self._frozen_group(version, group)
        rows = np.empty((summary.entries, HEIGHT), dtype=np.uint16)
        roots = np.empty(summary.entries, dtype=np.int64)
        steps = np.empty(summary.entries, dtype=np.int64)
        dead = np.empty(summary.entries, dtype=np.bool_)
        records = self._db.execute(
            "SELECT root, step, dead, rows FROM entries WHERE group_id=? ORDER BY root, step", (group,),
        )
        for i, (root, step, died, board) in enumerate(records):
            rows[i] = _rows_array(board)
            roots[i], steps[i], dead[i] = root, step, died
        for array in (rows, roots, steps, dead):
            array.flags.writeable = False
        return EntryBatch(rows, roots, steps, dead)

    def read_roots(self, version: str, group: int) -> RootBatch:
        """Read completed lengths and terminal flags, including roots with zero entries."""
        summary = self._frozen_group(version, group)
        pieces = np.empty(summary.roots, dtype=np.int64)
        dead = np.empty(summary.roots, dtype=np.bool_)
        for root, count, died in self._db.execute(
                "SELECT root, pieces, dead FROM roots WHERE group_id=? ORDER BY root", (group,)):
            pieces[root], dead[root] = count, died
        pieces.flags.writeable = dead.flags.writeable = False
        return RootBatch(pieces, dead)
