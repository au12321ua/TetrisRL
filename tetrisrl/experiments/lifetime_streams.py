"""Seed derivation for the high-20 lifetime protocol."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np

SEED_VERSION = 1
PIECES, SELECT = 0, 1
P013_SHA256 = "c7baaf8d5aec8137415c6aec7edfc60d55ab1406fd44ccf2db1c69ecf8595677"
PAPER_STREAM_KEY = "p025-e1-h20-v1"
PAIRED_STREAM_KEY = "p020-four-snapshots-h20-v1"


def configuration_key(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).digest()
    return tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, len(digest), 4))


@dataclass(frozen=True)
class Streams:
    base_seed: int
    config_key: tuple[int, ...]
    replicate: int = 0
    batch: int = 0

    def key(self, purpose, level, index=0):
        return (SEED_VERSION, *self.config_key, purpose, self.replicate, self.batch, level, index)

    def rng(self, purpose, level, index=0):
        seed = np.random.SeedSequence(self.base_seed, spawn_key=self.key(purpose, level, index))
        return np.random.default_rng(seed)


def make_streams(protocol, phase, group, repeat=0):
    policy = protocol["policy"]
    if "stream_key" in protocol:
        if protocol["stream_key"] not in (PAIRED_STREAM_KEY, PAPER_STREAM_KEY):
            raise ValueError("unrecognized lifetime stream key")
        # Each study shares external random numbers across arms within a group.
        stream = {"process": protocol["stream_key"], "phase": phase, "boundary": protocol["boundary"]}
    else:
        # The original model's collection (including training starts) used the full policy.
        process = "p019-h20-network-v1" if policy["inference"] == "graph_fp32" else "h20-tetr-ai-v2"
        stream = {"process": process, "phase": phase, "policy": policy, "boundary": protocol["boundary"]}
    key = configuration_key(stream)
    return Streams(protocol[f"{phase}_seed"], key, replicate=repeat, batch=group)
