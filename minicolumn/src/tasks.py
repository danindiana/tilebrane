"""Episode generators. Every episode draws FRESH keys and FRESH key->label bindings, so a model
cannot memorise answers; only a storage/retrieval procedure transfers to test episodes.

Interfaces (shared by all models of an experiment):
  structured  : fixed channel blocks, e.g. [key | value one-hot | pad]
  transformed : x' = x Q^T with one fixed random orthogonal Q (seeded by INTERFACE_SEED, not by
                the episode seed). Models that do not parse channels are invariant to it in
                principle; anything that hard-codes channel meaning is not.

No write/query flag channels are provided: whether a step should be stored or used as a query
has to be inferred from content (Q5/Q6 in HYPOTHESES.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import torch

INTERFACE_SEED = 777


def mixing_matrix(D: int) -> np.ndarray:
    rng = np.random.default_rng(INTERFACE_SEED + D)
    q, r = np.linalg.qr(rng.standard_normal((D, D)))
    return q * np.sign(np.diag(r))


def _unit_rows(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- MC-01 / MC-02
@dataclass
class AssocCfg:
    P: int = 6            # stored pairs
    K: int = 8            # label alphabet
    dk: int = 16          # key dimension
    distractors: int = 2  # key-like steps with empty value block, between writes and query
    corruption: float = 0.0  # std of Gaussian noise added to the query key (relative to unit key)
    interface: str = "structured"

    @property
    def D(self):
        return self.dk + self.K + 8  # 8 always-zero pad channels in the structured interface

    def to_dict(self):
        return asdict(self)


def assoc_batch(cfg: AssocCfg, B: int, rng: np.random.Generator, dtype=torch.float32):
    """Returns x (B, P+distractors+1, D), y (B,), plus meta needed by algorithmic references."""
    T = cfg.P + cfg.distractors + 1
    x = np.zeros((B, T, cfg.D))
    keys = _unit_rows(rng.standard_normal((B, cfg.P, cfg.dk)))
    labels = rng.integers(0, cfg.K, size=(B, cfg.P))
    x[:, : cfg.P, : cfg.dk] = keys
    x[np.arange(B)[:, None], np.arange(cfg.P)[None, :], cfg.dk + labels] = 1.0
    if cfg.distractors:
        x[:, cfg.P : cfg.P + cfg.distractors, : cfg.dk] = _unit_rows(rng.standard_normal((B, cfg.distractors, cfg.dk)))
    m = rng.integers(0, cfg.P, size=B)
    qk = keys[np.arange(B), m] + cfg.corruption * rng.standard_normal((B, cfg.dk)) / np.sqrt(cfg.dk)
    x[:, -1, : cfg.dk] = qk
    y = labels[np.arange(B), m]
    if cfg.interface == "transformed":
        x = x @ mixing_matrix(cfg.D).T
    meta = {"keys": keys, "labels": labels, "query_index": m}
    return torch.tensor(x, dtype=dtype), torch.tensor(y), meta


# ----------------------------------------------------------------------------- MC-03
@dataclass
class AmbigCfg:
    rows: int = 2          # c1: number of distinct clue-A values among stored items
    cols: int = 2          # c2: candidate-set size left after clue A
    extra_load: int = 0    # additional stored items from unrelated rows/cols (memory load)
    delay: int = 4         # steps between clue A and clue B
    distractors: int = 0   # clue-like novel vectors inside the delay (<= delay)
    corruption: float = 0.0
    similarity: float = 0.0  # correlation between different clue-A vectors (shared component)
    K: int = 8
    da: int = 12
    db: int = 12
    interface: str = "structured"

    @property
    def D(self):
        return self.da + self.db + self.K + 8

    @property
    def T(self):
        return self.rows * self.cols + self.extra_load + 1 + self.delay + 1

    def to_dict(self):
        return asdict(self)


def ambig_batch(cfg: AmbigCfg, B: int, rng: np.random.Generator, dtype=torch.float32):
    """Write phase: rows*cols (+extra) items [a_i | b_j | onehot(label_ij)] in random order.
    Then clue A = a_i* (+noise), `delay` filler steps (small noise, some replaced by novel
    clue-like distractors), then clue B = b_j* (+noise). Target: label_(i*, j*).
    Clue A alone leaves `cols` candidates, clue B alone leaves `rows` candidates."""
    R, Cc, E = cfg.rows, cfg.cols, cfg.extra_load
    n_items = R * Cc + E
    s = cfg.similarity
    base = rng.standard_normal((B, 1, cfg.da))
    a = _unit_rows(np.sqrt(s) * base + np.sqrt(1 - s) * rng.standard_normal((B, R + E, cfg.da)))
    b = _unit_rows(rng.standard_normal((B, Cc + E, cfg.db)))
    item_a = np.concatenate([np.repeat(np.arange(R), Cc), R + np.arange(E)])
    item_b = np.concatenate([np.tile(np.arange(Cc), R), Cc + np.arange(E)])
    labels = rng.integers(0, cfg.K, size=(B, n_items))
    order = np.argsort(rng.random((B, n_items)), axis=1)
    x = np.zeros((B, cfg.T, cfg.D))
    bi = np.arange(B)[:, None]
    ia, ib = item_a[order], item_b[order]
    x[:, :n_items, : cfg.da] = a[bi, ia]
    x[:, :n_items, cfg.da : cfg.da + cfg.db] = b[bi, ib]
    x[bi, np.arange(n_items)[None, :], cfg.da + cfg.db + labels[bi, order]] = 1.0
    tgt_r = rng.integers(0, R, size=B)
    tgt_c = rng.integers(0, Cc, size=B)
    tgt_item = tgt_r * Cc + tgt_c
    tA, tB = n_items, n_items + 1 + cfg.delay
    noise_sd = cfg.corruption / np.sqrt(cfg.da)
    x[:, tA, : cfg.da] = a[np.arange(B), tgt_r] + noise_sd * rng.standard_normal((B, cfg.da))
    filler = 0.05 * rng.standard_normal((B, cfg.delay, cfg.da + cfg.db)) / np.sqrt(cfg.da)
    x[:, tA + 1 : tB, : cfg.da + cfg.db] = filler
    for d in range(min(cfg.distractors, cfg.delay)):
        t = tA + 1 + d * max(1, cfg.delay // max(cfg.distractors, 1))
        x[:, t, : cfg.da] = _unit_rows(rng.standard_normal((B, cfg.da)))
    x[:, tB, cfg.da : cfg.da + cfg.db] = b[np.arange(B), tgt_c] + noise_sd * rng.standard_normal((B, cfg.db))
    y = labels[np.arange(B), tgt_item]
    if cfg.interface == "transformed":
        x = x @ mixing_matrix(cfg.D).T
    meta = {"a": a, "b": b, "item_a": item_a, "item_b": item_b, "labels": labels,
            "tA": tA, "tB": tB, "n_items": n_items, "x_struct": None}
    return torch.tensor(x, dtype=dtype), torch.tensor(y), meta


# ----------------------------------------------------------------------------- algorithmic refs
def ambig_algorithmic(cfg: AmbigCfg, x: torch.Tensor, meta) -> dict:
    """Privileged-parsing references (they know the channel layout and which steps are clues).
    Only meaningful on the structured interface. Returns predicted labels per method."""
    assert cfg.interface == "structured"
    X = x.numpy().astype(np.float64)
    n, tA, tB = meta["n_items"], meta["tA"], meta["tB"]
    st_a, st_b = X[:, :n, : cfg.da], X[:, :n, cfg.da : cfg.da + cfg.db]
    st_lab = X[:, :n, cfg.da + cfg.db : cfg.da + cfg.db + cfg.K].argmax(-1)
    ca, cb = X[:, tA, : cfg.da], X[:, tB, cfg.da : cfg.da + cfg.db]
    sa = np.einsum("bnd,bd->bn", st_a, ca)
    sb = np.einsum("bnd,bd->bn", st_b, cb)
    nn_pred = st_lab[np.arange(len(X)), (sa + sb).argmax(1)]
    # candidate-set intersection: items whose a-part matches the best row, then best b among them
    best_a = sa.max(1, keepdims=True)
    cand = np.isclose(sa, best_a, atol=1e-9) | (sa >= best_a - 1e-9)
    sb_masked = np.where(cand, sb, -np.inf)
    inter_pred = st_lab[np.arange(len(X)), sb_masked.argmax(1)]
    # clue-B-only (forgets clue A): best b match among all items, ties broken by first index
    b_only_pred = st_lab[np.arange(len(X)), sb.argmax(1)]
    return {"nearest_neighbor": nn_pred, "intersection": inter_pred, "clue_B_only": b_only_pred}
