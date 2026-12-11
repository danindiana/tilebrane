#!/usr/bin/env python3
"""Frozen 6-Task Sensorimotor, Memory, Associative & Continual Learning Suite (T1-T6).

All tasks use a unified sensory input dimension D_IN = 32 (tile-aligned for Tenstorrent Grayskull)
and K = 4 discrete motor actions. Every seed creates independent prototypes, train/test splits,
and noise realizations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

D_IN = 32
N_CLASSES = 4


@dataclass
class TaskSplit:
    x: torch.Tensor          # (N, T, D_IN) float32
    y: torch.Tensor          # (N,) int64 class targets
    ctx: torch.Tensor        # (N,) int64 context id (0 when single-context, 0/1 for T4/T6)
    meta: Dict[str, object]


def _make_prototypes(rng: np.random.Generator, dim: int, n_classes: int = N_CLASSES) -> np.ndarray:
    """Create well-conditioned unit-norm class prototypes in R^dim."""
    raw = rng.standard_normal((n_classes, dim))
    # Orthogonalize via QR so all 4 classes are equidistant
    q, _ = np.linalg.qr(raw.T)
    protos = q[:, :n_classes].T.astype(np.float32)
    return protos * np.sqrt(dim / 4.0)


def make_t1_classification(
    seed: int,
    n_train: int = 400,
    n_test: int = 200,
    t_steps: int = 8,
    noise_std: float = 0.65,
) -> Tuple[TaskSplit, TaskSplit]:
    """T1: Four-class noisy stimulus classification over T=8 ticks."""
    rng = np.random.default_rng(seed)
    protos = _make_prototypes(rng, D_IN, N_CLASSES)

    def _gen(n: int) -> TaskSplit:
        y = rng.integers(0, N_CLASSES, size=n, dtype=np.int64)
        # Constant prototype + per-tick Gaussian noise
        base = protos[y][:, None, :]  # (n, 1, D_IN)
        x = base + rng.normal(0.0, noise_std, size=(n, t_steps, D_IN)).astype(np.float32)
        ctx = np.zeros(n, dtype=np.int64)
        return TaskSplit(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ctx), {"task": "T1", "T": t_steps})

    return _gen(n_train), _gen(n_test)


def make_t2_delayed_identity(
    seed: int,
    n_train: int = 600,
    n_test: int = 200,
    stim_ticks: int = 4,
    delay_ticks: int = 16,
    stim_noise: float = 0.55,
    delay_noise: float = 0.35,
) -> Tuple[TaskSplit, TaskSplit]:
    """T2: Stimulus on ticks 0..3, delay noise on ticks 4..19, response cue on tick 20 (T=21)."""
    rng = np.random.default_rng(seed)
    # Reserve channel 31 for response go-cue, channels 0..30 for sensory prototypes
    protos = _make_prototypes(rng, D_IN - 1, N_CLASSES)
    total_t = stim_ticks + delay_ticks + 1

    def _gen(n: int) -> TaskSplit:
        y = rng.integers(0, N_CLASSES, size=n, dtype=np.int64)
        x = rng.normal(0.0, delay_noise, size=(n, total_t, D_IN)).astype(np.float32)
        x[:, :, -1] = 0.0
        x[:, :stim_ticks, :-1] = protos[y][:, None, :] + rng.normal(
            0.0, stim_noise, size=(n, stim_ticks, D_IN - 1)
        ).astype(np.float32)
        x[:, -1, -1] = 1.5  # Go cue on final tick
        ctx = np.zeros(n, dtype=np.int64)
        return TaskSplit(
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(ctx),
            {"task": "T2", "T": total_t, "delay_ticks": delay_ticks},
        )

    return _gen(n_train), _gen(n_test)


def make_t3_associative_recall(
    seed: int,
    n_train: int = 600,
    n_test: int = 200,
    n_pairs: int = 4,
    distractor_ticks: int = 4,
    mask_frac: float = 0.50,
    cue_noise: float = 0.15,
) -> Tuple[TaskSplit, TaskSplit]:
    """T3: In-episode novel associative recall from 50%-masked partial cues after distractors.

    Channel layout (D_IN = 32):
      - [0..23]  : 24-D key vector (novel orthogonal keys per episode!)
      - [24..27] : 4-D one-hot bound value (present during write ticks, zero during query)
      - [28]     : write_flag (1.0 during ticks 0..n_pairs-1)
      - [29]     : query_flag (1.0 during final query tick)
      - [30..31] : zero padding
    """
    rng = np.random.default_rng(seed)
    key_dim = 24
    total_t = n_pairs + distractor_ticks + 1

    def _gen(n: int) -> TaskSplit:
        x = np.zeros((n, total_t, D_IN), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            keys = _make_prototypes(rng, key_dim, n_pairs)  # fresh keys every episode
            vals = rng.permutation(N_CLASSES)[:n_pairs]     # fresh binding every episode
            for m in range(n_pairs):
                x[i, m, :key_dim] = keys[m] + rng.normal(0.0, 0.05, size=key_dim)
                x[i, m, key_dim + vals[m]] = 1.0
                x[i, m, 28] = 1.0
            # Distractor ticks with random key-channel interference
            if distractor_ticks > 0:
                x[i, n_pairs : n_pairs + distractor_ticks, :key_dim] = rng.normal(
                    0.0, 0.25, size=(distractor_ticks, key_dim)
                )
            # Partial noisy cue on final tick
            q_idx = int(rng.integers(0, n_pairs))
            mask = (rng.random(key_dim) >= mask_frac).astype(np.float32)
            # Guarantee at least 25% of cue coordinates survive masking
            if mask.sum() < key_dim // 4:
                mask[: key_dim // 4] = 1.0
            partial_key = keys[q_idx] * mask + rng.normal(0.0, cue_noise, size=key_dim)
            x[i, -1, :key_dim] = partial_key.astype(np.float32)
            x[i, -1, 29] = 1.0
            y[i] = int(vals[q_idx])
        ctx = np.zeros(n, dtype=np.int64)
        return TaskSplit(
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(ctx),
            {"task": "T3", "T": total_t, "n_pairs": n_pairs, "distractor_ticks": distractor_ticks},
        )

    return _gen(n_train), _gen(n_test)


def make_t4_context_action(
    seed: int,
    n_train: int = 600,
    n_test: int = 200,
    t_steps: int = 8,
    noise_std: float = 0.65,
) -> Tuple[TaskSplit, TaskSplit]:
    """T4: Context-dependent action selection (4-class XOR interaction).

    Channels [0..27]: 28-D noisy stimulus prototype.
    Channels [28..29]: 2-D one-hot context cue (ctx 0 -> s, ctx 1 -> (s+2) mod 4).
    """
    rng = np.random.default_rng(seed)
    stim_dim = 28
    protos = _make_prototypes(rng, stim_dim, N_CLASSES)

    def _gen(n: int) -> TaskSplit:
        s = rng.integers(0, N_CLASSES, size=n, dtype=np.int64)
        c = rng.integers(0, 2, size=n, dtype=np.int64)
        y = np.where(c == 0, s, (s + 2) % N_CLASSES).astype(np.int64)
        x = np.zeros((n, t_steps, D_IN), dtype=np.float32)
        x[:, :, :stim_dim] = protos[s][:, None, :] + rng.normal(
            0.0, noise_std, size=(n, t_steps, stim_dim)
        ).astype(np.float32)
        for i in range(n):
            x[i, :, 28 + c[i]] = 1.5
        return TaskSplit(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(c), {"task": "T4", "T": t_steps})

    return _gen(n_train), _gen(n_test)


def make_t5_reversal_adaptation(
    seed: int,
    n_phase1: int = 400,
    n_adapt: int = 120,
    n_test: int = 200,
    t_steps: int = 8,
    noise_std: float = 0.65,
) -> Tuple[TaskSplit, TaskSplit, TaskSplit, TaskSplit]:
    """T5: Abrupt stimulus-action mapping reversal (no context cue).

    Returns (train_A, test_A, adapt_B, test_B) where A: s -> s, B: s -> (s+1) mod 4.
    """
    rng = np.random.default_rng(seed)
    protos = _make_prototypes(rng, D_IN, N_CLASSES)

    def _gen(n: int, shift: int) -> TaskSplit:
        s = rng.integers(0, N_CLASSES, size=n, dtype=np.int64)
        y = ((s + shift) % N_CLASSES).astype(np.int64)
        x = protos[s][:, None, :] + rng.normal(0.0, noise_std, size=(n, t_steps, D_IN)).astype(np.float32)
        ctx = np.zeros(n, dtype=np.int64)
        return TaskSplit(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ctx), {"task": "T5", "shift": shift})

    return _gen(n_phase1, 0), _gen(n_test, 0), _gen(n_adapt, 1), _gen(n_test, 1)


def make_t6_continual_retention(
    seed: int,
    n_train_per_ctx: int = 400,
    n_test_per_ctx: int = 200,
    t_steps: int = 8,
    noise_std: float = 0.65,
) -> Tuple[TaskSplit, TaskSplit, TaskSplit, TaskSplit]:
    """T6: Sequential continual learning across conflicting Context 0 then Context 1 (zero replay).

    Returns (train_A, test_A, train_B, test_B) sharing the exact same sensory prototypes.
    Context 0 maps s -> s; Context 1 maps s -> (s+2) mod 4.
    """
    rng = np.random.default_rng(seed)
    stim_dim = 28
    protos = _make_prototypes(rng, stim_dim, N_CLASSES)

    def _gen(n: int, ctx_id: int) -> TaskSplit:
        s = rng.integers(0, N_CLASSES, size=n, dtype=np.int64)
        y = (s if ctx_id == 0 else (s + 2) % N_CLASSES).astype(np.int64)
        c = np.full(n, ctx_id, dtype=np.int64)
        x = np.zeros((n, t_steps, D_IN), dtype=np.float32)
        x[:, :, :stim_dim] = protos[s][:, None, :] + rng.normal(
            0.0, noise_std, size=(n, t_steps, stim_dim)
        ).astype(np.float32)
        x[:, :, 28 + ctx_id] = 1.5
        return TaskSplit(
            torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(c), {"task": "T6", "ctx": ctx_id, "T": t_steps}
        )

    return _gen(n_train_per_ctx, 0), _gen(n_test_per_ctx, 0), _gen(n_train_per_ctx, 1), _gen(n_test_per_ctx, 1)
