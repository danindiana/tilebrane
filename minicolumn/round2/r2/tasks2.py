"""Round-2 task generators.

assoc2 : key->label storage/recall with independently controllable
         load P, key correlation rho, partial cues (masked key fraction), query noise,
         IRRELEVANT-SOURCE distractors (they carry keys AND labels, but come from a source
         identified only by a content signature in the pad block -- there are no flags; the
         model must learn from content not to store them), retention delay, and item age.
ambig2 : the round-1 MC-03 task (src/tasks.ambig_batch, reused unchanged) plus clue-order /
         timing variants for R2-03.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.tasks import AmbigCfg, ambig_batch  # noqa: E402,F401

_SIG = np.random.default_rng(4242).standard_normal((2, 8))
SIG_REL, SIG_IRR = _SIG[0] / np.linalg.norm(_SIG[0]), _SIG[1] / np.linalg.norm(_SIG[1])


@dataclass
class Assoc2:
    P: int = 8
    K: int = 8
    dk: int = 16
    rho: float = 0.0
    partial: float = 0.0
    corruption: float = 0.2
    irrelevant: int = 0
    delay: int = 2

    @property
    def D(self):
        return self.dk + self.K + 8

    @property
    def T(self):
        return self.P + self.irrelevant + self.delay + 1

    def to_dict(self):
        return asdict(self)


def assoc2_batch(c: Assoc2, B: int, rng: np.random.Generator, dtype=torch.float32):
    n = c.P + c.irrelevant
    base = rng.standard_normal((B, 1, c.dk))
    keys = np.sqrt(c.rho) * base + np.sqrt(1 - c.rho) * rng.standard_normal((B, n, c.dk))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    labels = rng.integers(0, c.K, size=(B, n))
    is_rel = np.zeros((B, n), bool)
    is_rel[:, : c.P] = True
    order = np.argsort(rng.random((B, n)), 1)          # interleave relevant and irrelevant items
    keys, labels, is_rel = (np.take_along_axis(keys, order[..., None], 1), np.take_along_axis(labels, order, 1),
                            np.take_along_axis(is_rel, order, 1))
    x = np.zeros((B, c.T, c.D))
    x[:, :n, : c.dk] = keys
    bi = np.arange(B)[:, None]
    x[bi, np.arange(n)[None, :], c.dk + labels] = 1.0
    x[:, :n, c.dk + c.K:] = np.where(is_rel[..., None], SIG_REL, SIG_IRR)
    x[:, n : n + c.delay, : c.dk] = 0.05 * rng.standard_normal((B, c.delay, c.dk)) / np.sqrt(c.dk)
    # query one RELEVANT item, uniformly
    rel_pos = np.argsort(~is_rel, 1, kind="stable")[:, : c.P]   # positions of relevant items in write order
    pick = rel_pos[np.arange(B), rng.integers(0, c.P, B)]
    q = keys[np.arange(B), pick].copy()
    if c.partial > 0:
        m = rng.random((B, c.dk)) < c.partial
        q[m] = 0.0
    q += c.corruption * rng.standard_normal((B, c.dk)) / np.sqrt(c.dk)
    x[:, -1, : c.dk] = q
    y = labels[np.arange(B), pick]
    # age = number of RELEVANT items written after the queried one (0 = newest)
    rel_rank = np.cumsum(is_rel, 1) - 1
    age = (c.P - 1) - rel_rank[np.arange(B), pick]
    return torch.tensor(x, dtype=dtype), torch.tensor(y), {"age": age, "pick": pick, "is_rel": is_rel}


def ambig_variant(cfg: AmbigCfg, B: int, rng, variant: str = "A_then_B"):
    """variant: A_then_B (round-1 order) | B_then_A (clue rows swapped) |
    A_before_items (clue A moved to step 0, before the write phase)."""
    x, y, meta = ambig_batch(cfg, B, rng)
    tA, tB = meta["tA"], meta["tB"]
    if variant == "B_then_A":
        x[:, [tA, tB]] = x[:, [tB, tA]]
    elif variant == "A_before_items":
        idx = [tA] + list(range(0, tA)) + list(range(tA + 1, x.shape[1]))
        x = x[:, idx]
    elif variant != "A_then_B":
        raise ValueError(variant)
    return x, y, meta
