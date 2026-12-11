"""Benchmark & discriminating task generators for TILEBRANE-CMS v0.2.0.

Key upgrades over v0.1.0 (addressing ADV-01, ADV-02, ADV-10, and both audit corrections):
1. Orthogonal input rotation Q in O(D_IN) applied consistently per seed (with separate OOD
   rotation Q_OOD generator for explicit out-of-distribution non-invariance testing).
2. T2b_distractor: delayed stimulus identity with adversarial opposite-class distractors during
   the delay period, separating genuine temporal gating from causal running-average baselines.
3. T3_stream (clean, overflow, interference): strictly sequential token streams designed for
   bounded-slot streaming associative memory (zero retrospective full-episode access).
4. T6_overlap: 8-context continual learning where contexts share overlapping subspaces
   (50% active neurons per context, ~25% pairwise overlap; NOT disjoint 50/50 masks!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

D_IN = 32
N_CLASSES = 4


@dataclass
class TaskSplit:
    x: torch.Tensor       # (N, T, D_IN) float32
    y: torch.Tensor       # (N,) int64
    ctx: torch.Tensor     # (N,) int64 context identifier
    meta: Dict[str, object]


def make_orthogonal_matrix(d: int, seed: int) -> np.ndarray:
    """Sample a reproducible Haar-random orthogonal matrix Q in O(d)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs[None, :]
    return q.astype(np.float32)


def apply_rotation(split: TaskSplit, q: Optional[np.ndarray]) -> TaskSplit:
    """Right-multiply all input vectors x(t) by orthogonal matrix Q (x @ Q)."""
    if q is None:
        return split
    qt = torch.from_numpy(q)
    return TaskSplit(
        x=split.x @ qt,
        y=split.y.clone(),
        ctx=split.ctx.clone(),
        meta={**split.meta, "rotated": True},
    )


def _class_prototypes(seed: int, d: int = 24, n_classes: int = N_CLASSES) -> np.ndarray:
    rng = np.random.default_rng(seed + 99991)
    p = rng.standard_normal((n_classes, d)).astype(np.float32)
    p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-8
    return p * 2.0


def make_t1_classification(
    seed: int,
    n_train: int = 384,
    n_test: int = 192,
    T: int = 8,
    noise: float = 0.55,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit]:
    """T1: 4-class noisy stimulus classification (optionally rotated by Q in O(32))."""
    protos = _class_prototypes(seed)

    def _gen(n: int, s: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        y = np.tile(np.arange(N_CLASSES), n // N_CLASSES)
        rng.shuffle(y)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        for i in range(n):
            x[i, 0:4, :24] += protos[y[i]]
        sp = TaskSplit(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)),
                       torch.zeros(n, dtype=torch.long), {"task": "T1", "T": T})
        return apply_rotation(sp, q_rot)

    return _gen(n_train, seed + 11), _gen(n_test, seed + 12)


def make_t2_delayed_identity(
    seed: int,
    n_train: int = 384,
    n_test: int = 192,
    stim_ticks: int = 3,
    delay_ticks: int = 18,
    noise: float = 0.45,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit]:
    """T2: Delayed stimulus identity (21 ticks total; causal running average retained as baseline)."""
    protos = _class_prototypes(seed + 100)
    T = stim_ticks + delay_ticks

    def _gen(n: int, s: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        y = np.tile(np.arange(N_CLASSES), n // N_CLASSES)
        rng.shuffle(y)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        for i in range(n):
            x[i, :stim_ticks, :24] += protos[y[i]] * 1.15
            x[i, -1, 30] += 1.5  # Go cue
        sp = TaskSplit(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)),
                       torch.zeros(n, dtype=torch.long), {"task": "T2", "T": T})
        return apply_rotation(sp, q_rot)

    return _gen(n_train, seed + 21), _gen(n_test, seed + 22)


def make_t2b_delayed_distractor(
    seed: int,
    n_train: int = 448,
    n_test: int = 192,
    delay_ticks: int = 16,
    noise: float = 0.35,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit]:
    """T2b: Delayed identity with exact-canceling + uniform-class delay distractors.

    Tick 0..2: target stimulus prototype (+1.25 * protos[y]) + 'encode' marker (ch 28 = +2.0).
    Tick 3..5: exact opposite-sign canceling distractor (-1.25 * protos[y], ch 28 = 0) so the
               time-averaged episode sum over [:24] has ZERO expected class correlation (~25%
               for ANY permutation-invariant running-average classifier!).
    Tick 6..T-2: uniform random distractors drawn from ALL 4 classes (zero absence-of-class leak!).
    Tick T-1: Go cue (ch 30 = +2.0).
    """
    protos = _class_prototypes(seed + 150)
    T = 3 + delay_ticks + 1

    def _gen(n: int, s: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        y = np.tile(np.arange(N_CLASSES), n // N_CLASSES)
        rng.shuffle(y)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        for i in range(n):
            x[i, 0:3, :24] += protos[y[i]] * 1.25
            x[i, 0:3, 28] += 2.0  # encode marker
            # Exact-canceling anti-prototype on ticks 3..5 eliminates time-average leakage completely
            x[i, 3:6, :24] -= protos[y[i]] * 1.25
            # Uniform random distractors across ALL 4 classes (no absence-of-class leak!)
            for t in range(6, T - 1):
                dc = int(rng.integers(0, N_CLASSES))
                x[i, t, :24] += protos[dc] * 0.90
            x[i, -1, 30] += 2.0  # Go cue
        sp = TaskSplit(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)),
                       torch.zeros(n, dtype=torch.long), {"task": "T2b_distractor", "T": T})
        return apply_rotation(sp, q_rot)

    return _gen(n_train, seed + 25), _gen(n_test, seed + 26)


def make_t3_streaming_associative(
    seed: int,
    n_train: int = 512,
    n_test: int = 256,
    n_pairs: int = 4,
    key_corr: float = 0.0,
    partial_keep_frac: float = 0.65,
    noise: float = 0.15,
    query_recent_only: bool = False,
    k_recent: int = 4,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit]:
    """T3_stream: Strictly sequential associative key-value stream (supports clean, overflow & interference).

    Ticks 0..n_pairs-1: write ticks carrying (key[:24], value_onehot[24:28], write_flag[28]=+2.0).
    Ticks n_pairs..n_pairs+1: two neutral delay ticks.
    Tick n_pairs+2: query tick carrying partial/noisy key[:24], zero value, query_flag[29]=+2.0.
    If q_rot is supplied, the ENTIRE 32-D vector at every tick is orthogonally rotated by Q,
    so NO model may hardcode channel indices [0..23], [24..27], 28, or 29!
    """
    T = n_pairs + 3

    def _gen(n: int, s: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            # Generate n_pairs keys (optionally correlated via shared base direction)
            shared = rng.standard_normal(24).astype(np.float32)
            shared /= np.linalg.norm(shared) + 1e-8
            keys = []
            for _ in range(n_pairs):
                k = rng.standard_normal(24).astype(np.float32)
                k /= np.linalg.norm(k) + 1e-8
                if key_corr > 0.0:
                    k = key_corr * shared + np.sqrt(max(1e-6, 1.0 - key_corr ** 2)) * k
                    k /= np.linalg.norm(k) + 1e-8
                keys.append(k * 2.0)
            vals = rng.permutation(N_CLASSES) if n_pairs <= N_CLASSES else rng.integers(0, N_CLASSES, size=n_pairs)
            for p in range(n_pairs):
                x[i, p, :24] += keys[p]
                x[i, p, 24 + int(vals[p])] += 2.2
                x[i, p, 28] += 2.0  # write signal (before optional Q rotation)
            # Pick target pair to query
            if query_recent_only:
                lo = max(0, n_pairs - k_recent)
                target_idx = int(rng.integers(lo, n_pairs))
            else:
                target_idx = int(rng.integers(0, n_pairs))
            mask = (rng.random(24) < partial_keep_frac).astype(np.float32)
            x[i, -1, :24] += keys[target_idx] * mask
            x[i, -1, 29] += 2.0  # query signal (before optional Q rotation)
            y[i] = int(vals[target_idx])
        sp = TaskSplit(
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.zeros(n, dtype=torch.long),
            {"task": "T3_stream", "T": T, "n_pairs": n_pairs, "key_corr": key_corr},
        )
        return apply_rotation(sp, q_rot)

    return _gen(n_train, seed + 31), _gen(n_test, seed + 32)


def make_t4_context_action(
    seed: int,
    n_train: int = 448,
    n_test: int = 192,
    T: int = 8,
    noise: float = 0.45,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit]:
    """T4: Nonlinear context-dependent action selection (2 contexts; XOR-shifted mapping)."""
    protos = _class_prototypes(seed + 300)

    def _gen(n: int, s: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        y = np.zeros(n, dtype=np.int64)
        ctx = np.zeros(n, dtype=np.int64)
        for i in range(n):
            stim = i % N_CLASSES
            c = (i // N_CLASSES) % 2
            ctx[i] = c
            x[i, :4, :24] += protos[stim]
            x[i, :, 28 + c] += 2.0  # context cue inside sensory stream
            y[i] = stim if c == 0 else (stim + 2) % N_CLASSES
        perm = rng.permutation(n)
        sp = TaskSplit(
            torch.from_numpy(x[perm]),
            torch.from_numpy(y[perm]),
            torch.from_numpy(ctx[perm]),
            {"task": "T4_ctx", "T": T},
        )
        return apply_rotation(sp, q_rot)

    return _gen(n_train, seed + 41), _gen(n_test, seed + 42)


def make_t5_reversal_adaptation(
    seed: int,
    n_train: int = 384,
    n_adapt: int = 256,
    n_test: int = 192,
    T: int = 8,
    noise: float = 0.45,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[TaskSplit, TaskSplit, TaskSplit, TaskSplit]:
    """T5: Stimulus-action mapping reversal adaptation (Phase A -> Phase B shift)."""
    protos = _class_prototypes(seed + 400)

    def _gen(n: int, s: int, shift: int) -> TaskSplit:
        rng = np.random.default_rng(s)
        stim = np.tile(np.arange(N_CLASSES), n // N_CLASSES)
        rng.shuffle(stim)
        x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
        for i in range(n):
            x[i, :4, :24] += protos[stim[i]]
        y = (stim + shift) % N_CLASSES
        sp = TaskSplit(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)),
                       torch.zeros(n, dtype=torch.long), {"task": "T5_adapt", "shift": shift})
        return apply_rotation(sp, q_rot)

    return (
        _gen(n_train, seed + 51, 0),
        _gen(n_test, seed + 52, 0),
        _gen(n_adapt, seed + 53, 1),
        _gen(n_test, seed + 54, 1),
    )


def make_t6_overlapping_continual(
    seed: int,
    n_contexts: int = 8,
    n_train_per_ctx: int = 256,
    n_test_per_ctx: int = 128,
    T: int = 8,
    noise: float = 0.40,
    q_rot: Optional[np.ndarray] = None,
) -> Tuple[List[TaskSplit], List[TaskSplit]]:
    """T6_overlap (REV-02): 8-context sequential continual learning with distinct permutations.

    Addresses ADV-02 by moving from 2 contexts (trivially disjoint 50/50 masks) to 8 sequential
    contexts, forcing overlapping active neuron sets (~25% pairwise overlap when 50% active!)
    so consolidation / interference mitigation is genuinely tested rather than bypassed!
    """
    protos = _class_prototypes(seed + 500)
    rng_perm = np.random.default_rng(seed + 555)
    # 8 distinct non-identical label permutations across the 4 stimuli
    all_perms = [
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 1, 2],
        [0, 2, 1, 3],
        [3, 1, 2, 0],
        [1, 0, 3, 2],
        [2, 0, 3, 1],
    ]
    perm_order = rng_perm.permutation(len(all_perms))
    ctx_perms = [all_perms[int(idx)] for idx in perm_order[:n_contexts]]
    # Context indicator vectors in channels [24..31] (8-D orthogonal basis before Q rotation)
    train_splits: List[TaskSplit] = []
    test_splits: List[TaskSplit] = []

    for c in range(n_contexts):
        pmap = ctx_perms[c]

        def _gen(n: int, s: int) -> TaskSplit:
            rng = np.random.default_rng(s)
            stim = np.tile(np.arange(N_CLASSES), n // N_CLASSES)
            rng.shuffle(stim)
            x = rng.normal(0.0, noise, size=(n, T, D_IN)).astype(np.float32)
            y = np.array([pmap[int(st)] for st in stim], dtype=np.int64)
            for i in range(n):
                x[i, :4, :24] += protos[stim[i]]
                x[i, :, 24 + (c % 8)] += 1.8
            sp = TaskSplit(
                torch.from_numpy(x),
                torch.from_numpy(y),
                torch.full((n,), c, dtype=torch.long),
                {"task": "T6_overlap", "context_id": c, "n_contexts": n_contexts},
            )
            return apply_rotation(sp, q_rot)

        train_splits.append(_gen(n_train_per_ctx, seed + 600 + 2 * c))
        test_splits.append(_gen(n_test_per_ctx, seed + 601 + 2 * c))

    return train_splits, test_splits
