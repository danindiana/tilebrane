#!/usr/bin/env python3
"""Faithful Scaled Replica of the Existing Hilbertbrane Substrate (Hilbertbrane-Mini).

Implements all architectural features described in Section 1 of the assignment:
  - 3D Hilbert-ordered spatial lattice (default 8x8x8 = 512 neurons: 64 sensory, 384 interior, 64 motor)
  - Sparse directed E/I (80/20) local/regional/long-range connectivity
  - Discrete-time leaky integrate-and-fire (LIF) dynamics
  - Q12 fixed-point quantization (optional stochastic rounding / BF16 / FP32 for H03 ablation)
  - Synaptic transmission delays of 1..8 ticks
  - Eligibility traces + reward-modulated three-factor plasticity (plus shuffled-reward & vector-credit modes)
  - Configurable motor fan-in (3, 6, 9, 32, 128, full), topology (Hilbert vs small-world vs random), and WTA.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from tasks import D_IN, N_CLASSES, TaskSplit


def quantize_q12(x: np.ndarray, stochastic: bool = False, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Quantize array to Q12 fixed-point (step = 2^-12)."""
    scaled = x * 4096.0
    if stochastic:
        assert rng is not None
        fl = np.floor(scaled)
        prob = scaled - fl
        q = fl + (rng.random(scaled.shape) < prob).astype(np.float32)
    else:
        q = np.round(scaled)
    return (q / 4096.0).astype(np.float32)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(x.astype(np.float32)).to(torch.bfloat16).float().numpy()


def _hilbert_3d_coords(n_side: int) -> np.ndarray:
    """Return 3D coordinates ordered along a locality-preserving 3D Morton/Hilbert-like Z-curve."""
    coords = []
    for idx in range(n_side ** 3):
        # Bit-deinterleave 3D Morton code (preserves 3D spatial locality across partitions)
        x = y = z = 0
        for b in range(4):
            x |= ((idx >> (3 * b + 0)) & 1) << b
            y |= ((idx >> (3 * b + 1)) & 1) << b
            z |= ((idx >> (3 * b + 2)) & 1) << b
        coords.append((x, y, z))
    return np.array(coords, dtype=np.float32)


@dataclass
class HilbertbraneConfig:
    n_side: int = 8               # 8^3 = 512 neurons
    n_sensory: int = 64
    n_motor: int = 64
    mean_fan_in: int = 16         # Matches 518,144 / 32,768 = 15.8
    motor_fan_in: int = 3         # Matches reported median eligible motor fan-in = 3
    preserve_motor_weight_sum: bool = True
    motor_weight_sum: float = 1.8
    leak: float = 0.82
    threshold: float = 0.75
    max_delay: int = 8
    topology: str = "hilbert"     # "hilbert" | "small_world" | "random"
    rewire_prob: float = 0.25
    precision: str = "q12_det"    # "q12_det" | "q12_sr" | "bf16" | "fp32"
    learning_rule: str = "three_factor"  # "none" | "shuffled_3f" | "three_factor" | "motor_delta" | "dfa"
    lr: float = 0.005
    elig_decay: float = 0.85
    use_wta: bool = False
    seed: int = 201


class HilbertbraneMini:
    """Vectorized NumPy implementation of the scaled Hilbertbrane LIF substrate."""

    def __init__(self, cfg: HilbertbraneConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.n_total = cfg.n_side ** 3
        self.n_s = cfg.n_sensory
        self.n_m = cfg.n_motor
        self.n_a = self.n_total - self.n_s - self.n_m
        assert self.n_a > 0

        # Partition along Hilbert curve: sensory at start, associative interior middle, motor at end
        self.s_slice = slice(0, self.n_s)
        self.a_slice = slice(self.n_s, self.n_s + self.n_a)
        self.m_slice = slice(self.n_s + self.n_a, self.n_total)

        self.coords = _hilbert_3d_coords(cfg.n_side)
        self.is_inhib = self.rng.random(self.n_total) < 0.20

        # Input projection from D_IN sensory channels into n_s sensory neurons
        self.w_sens = (self.rng.standard_normal((self.n_s, D_IN)) * (1.2 / np.sqrt(D_IN))).astype(np.float32)

        # Build sparse directed adjacency + weights + delays (1..max_delay)
        self.W = np.zeros((self.n_total, self.n_total), dtype=np.float32)
        self.mask = np.zeros((self.n_total, self.n_total), dtype=bool)
        self.delays = np.ones((self.n_total, self.n_total), dtype=np.int32)
        self._build_graph()

        # Fixed random feedback matrix for DFA comparison (D-H01)
        self.B_dfa = (self.rng.standard_normal((self.n_a, N_CLASSES)) / np.sqrt(N_CLASSES)).astype(np.float32)
        # Motor pool assignment: 64 motor neurons -> 4 pools of 16
        self.pool_size = self.n_m // N_CLASSES
        self.reward_baseline = 0.25
        self.dead_zone_updates = 0
        self.total_updates = 0

    def _build_graph(self) -> None:
        cfg = self.cfg
        n = self.n_total
        # Pairwise Euclidean distance in 3D lattice
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1)) + 1e-6

        # 1. Connections into associative interior (local/regional/long-range bias for Hilbert)
        for i in range(self.n_s, self.n_s + self.n_a):
            if cfg.topology == "hilbert":
                # Strongly local + modest regional/long-range
                probs = np.exp(-dist[i] / 1.6) + 0.015 * np.exp(-dist[i] / 4.5) + 0.002
            elif cfg.topology == "small_world":
                p_loc = np.exp(-dist[i] / 1.6)
                p_loc /= p_loc.sum()
                probs = (1.0 - cfg.rewire_prob) * p_loc + cfg.rewire_prob / n
            else:
                probs = np.ones(n, dtype=np.float32)
            probs[i] = 0.0
            probs[self.m_slice] = 0.0  # No motor-to-interior feedback in baseline
            probs /= probs.sum()
            k = min(cfg.mean_fan_in, n - self.n_m - 1)
            srcs = self.rng.choice(n, size=k, replace=False, p=probs)
            self.mask[i, srcs] = True
            # Balanced E/I weights keeping driven regime stable
            mag = self.rng.uniform(0.18, 0.42, size=k).astype(np.float32)
            signs = np.where(self.is_inhib[srcs], -1.8, 1.0).astype(np.float32)
            self.W[i, srcs] = mag * signs
            if cfg.max_delay > 1:
                self.delays[i, srcs] = np.clip(np.round(dist[i, srcs]).astype(np.int32), 1, cfg.max_delay)

        # 2. Connections from associative interior into motor neurons (fan-in = cfg.motor_fan_in)
        a_indices = np.arange(self.n_s, self.n_s + self.n_a)
        for i in range(self.n_s + self.n_a, n):
            k_m = min(cfg.motor_fan_in, self.n_a)
            if cfg.topology == "hilbert":
                p = np.exp(-dist[i, a_indices] / 2.2) + 0.01
                p /= p.sum()
                srcs = self.rng.choice(a_indices, size=k_m, replace=False, p=p)
            else:
                srcs = self.rng.choice(a_indices, size=k_m, replace=False)
            self.mask[i, srcs] = True
            raw_mag = self.rng.uniform(0.3, 1.0, size=k_m).astype(np.float32)
            if cfg.preserve_motor_weight_sum:
                raw_mag = raw_mag * (cfg.motor_weight_sum / (raw_mag.sum() + 1e-8))
            else:
                raw_mag = raw_mag * (0.45 / np.sqrt(max(k_m, 1)))
            signs = np.where(self.is_inhib[srcs], -1.0, 1.0).astype(np.float32)
            self.W[i, srcs] = raw_mag * signs
            if cfg.max_delay > 1:
                self.delays[i, srcs] = self.rng.integers(1, cfg.max_delay + 1, size=k_m)

        self.W = self._apply_precision(self.W)

        # Precompute per-delay weight slices for fast vectorized forward pass
        self._rebuild_delay_slices()

    def _rebuild_delay_slices(self) -> None:
        self.delay_masks = [self.mask & (self.delays == d) for d in range(1, self.cfg.max_delay + 1)]
        self.W_by_delay = [np.where(m_d, self.W, 0.0).astype(np.float32) for m_d in self.delay_masks]
        self.W_by_delay_T = [w.T.copy() for w in self.W_by_delay]
        self._active_delays = [d for d, m_d in enumerate(self.delay_masks) if np.any(m_d)]

    def _apply_precision(self, arr: np.ndarray) -> np.ndarray:
        p = self.cfg.precision
        if p == "fp32":
            return arr.astype(np.float32)
        if p == "bf16":
            return quantize_bf16(arr)
        if p == "q12_sr":
            return quantize_q12(arr, stochastic=True, rng=self.rng)
        return quantize_q12(arr, stochastic=False)

    def mean_sensory_to_motor_path_length(self) -> float:
        """Compute average shortest directed hop distance from sensory to motor neurons (for D-H10)."""
        adj = [np.flatnonzero(self.mask[:, j]) for j in range(self.n_total)]
        dists = []
        motor_start = self.n_s + self.n_a
        for s in range(self.n_s):
            vis = {s: 0}
            q = deque([s])
            while q:
                u = q.popleft()
                du = vis[u]
                for v in adj[u]:
                    if v not in vis:
                        vis[v] = du + 1
                        q.append(v)
            for m in range(motor_start, self.n_total):
                if m in vis:
                    dists.append(vis[m])
        return float(np.mean(dists)) if dists else float("inf")

    def forward_batch(self, x_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run discrete LIF dynamics over a batch (B, T, D_IN).

        Returns:
          interior_rates : (B, n_a) spike-rate vector across associative interior
          motor_rates    : (B, n_m) spike-rate vector across motor neurons
          motor_hist     : (B, T, n_total) full spike history (for delay/eligibility analyses)
        """
        B, T, _ = x_batch.shape
        n = self.n_total
        max_d = self.cfg.max_delay
        v = np.zeros((B, n), dtype=np.float32)
        spike_hist = np.zeros((B, T + max_d, n), dtype=np.float32)

        # Sensory input drive for all ticks: (B, T, n_s)
        i_sens = np.einsum("btd,sd->bts", x_batch, self.w_sens) + 0.35

        lam = self.cfg.leak
        th = self.cfg.threshold
        for t in range(T):
            syn = np.zeros((B, n), dtype=np.float32)
            for d_idx in self._active_delays:
                syn += spike_hist[:, t + max_d - (d_idx + 1), :] @ self.W_by_delay_T[d_idx]
            syn[:, self.s_slice] += i_sens[:, t, :]
            # Small tonic drive to keep interior in driven regime (Obs. 1)
            syn[:, self.a_slice] += 0.12
            v = lam * v + syn
            sp = (v >= th).astype(np.float32)
            v = v * (1.0 - sp)
            spike_hist[:, t + max_d, :] = sp

        spikes = spike_hist[:, max_d:, :]  # (B, T, n)
        # Rate over last half of episode (or final 4 ticks)
        win = max(1, min(4, T))
        interior_rates = spikes[:, -win:, self.a_slice].mean(axis=1)
        motor_rates = spikes[:, -win:, self.m_slice].mean(axis=1)
        return interior_rates, motor_rates, spikes

    def motor_logits(self, motor_rates: np.ndarray) -> np.ndarray:
        """Aggregate 64 motor neurons into 4 action pools (fixed population sum, optional WTA)."""
        B = motor_rates.shape[0]
        pools = motor_rates.reshape(B, N_CLASSES, self.pool_size).mean(axis=2)
        if self.cfg.use_wta:
            pools = pools - pools.mean(axis=1, keepdims=True)
            pools = pools / (pools.std(axis=1, keepdims=True) + 1e-4)
        return pools

    def train_online(self, split: TaskSplit, epochs: int = 1) -> Dict[str, float]:
        """Run online trial-by-trial plasticity under the configured learning rule."""
        X = split.x.numpy()
        Y = split.y.numpy()
        N = X.shape[0]
        m_start = self.n_s + self.n_a
        a_start = self.n_s
        a_end = m_start
        rule = self.cfg.learning_rule

        if rule == "none":
            return {"dead_zone_frac": 0.0}

        for _ in range(epochs):
            perm = self.rng.permutation(N)
            for idx in perm:
                x1 = X[idx : idx + 1]
                y_true = int(Y[idx])
                a_rate, m_rate, spikes = self.forward_batch(x1)
                logits = self.motor_logits(m_rate)[0]
                pred = int(np.argmax(logits))
                reward = 1.0 if pred == y_true else 0.0
                if rule == "shuffled_3f":
                    reward = 1.0 if self.rng.random() < 0.25 else 0.0

                # Compute motor-synapse eligibility e_mj (post_m * pre_a)
                e_ma = np.outer(m_rate[0] + 0.05, a_rate[0]) * self.mask[m_start:, a_start:a_end]

                if rule in ("three_factor", "shuffled_3f"):
                    adv = reward - self.reward_baseline
                    self.reward_baseline = 0.95 * self.reward_baseline + 0.05 * reward
                    # Also update interior synapses with scalar reward (as in Hilbertbrane)
                    e_aa = np.outer(a_rate[0], a_rate[0]) * self.mask[a_start:a_end, a_start:a_end]
                    dw_m = self.cfg.lr * adv * e_ma
                    dw_a = self.cfg.lr * adv * e_aa
                    self._apply_masked_update(m_start, self.n_total, a_start, a_end, dw_m)
                    self._apply_masked_update(a_start, a_end, a_start, a_end, dw_a)
                elif rule in ("motor_delta", "dfa"):
                    # Vector error per class pool broadcast to motor neurons
                    ex = np.exp((logits - logits.max()) * 4.0)
                    probs = ex / ex.sum()
                    target = np.zeros(N_CLASSES, dtype=np.float32)
                    target[y_true] = 1.0
                    delta_k = target - probs  # (4,)
                    delta_m = np.repeat(delta_k, self.pool_size)  # (n_m,)
                    dw_m = self.cfg.lr * np.outer(delta_m, a_rate[0]) * self.mask[m_start:, a_start:a_end]
                    self._apply_masked_update(m_start, self.n_total, a_start, a_end, dw_m)
                    if rule == "dfa":
                        # Direct Feedback Alignment broadcast into associative interior
                        l_a = self.B_dfa @ delta_k  # (n_a,)
                        s_rate = spikes[0, :, self.s_slice].mean(axis=0)
                        dw_as = (self.cfg.lr * 0.5) * np.outer(l_a, s_rate) * self.mask[a_start:a_end, self.s_slice]
                        dw_aa = (self.cfg.lr * 0.25) * np.outer(l_a, a_rate[0]) * self.mask[a_start:a_end, a_start:a_end]
                        self._apply_masked_update(a_start, a_end, 0, self.n_s, dw_as)
                        self._apply_masked_update(a_start, a_end, a_start, a_end, dw_aa)

        dz_frac = self.dead_zone_updates / max(self.total_updates, 1)
        return {"dead_zone_frac": float(dz_frac)}

    def _apply_masked_update(self, r0: int, r1: int, c0: int, c1: int, dw: np.ndarray) -> None:
        m = self.mask[r0:r1, c0:c1]
        active = m & (np.abs(dw) > 1e-12)
        if not np.any(active):
            return
        old = self.W[r0:r1, c0:c1]
        new_raw = np.clip(old + dw, -2.5, 2.5)
        new_q = self._apply_precision(new_raw)
        self.total_updates += int(active.sum())
        self.dead_zone_updates += int((active & (new_q == old)).sum())
        updated = np.where(m, new_q, 0.0)
        self.W[r0:r1, c0:c1] = updated
        # Update only the touched slice of W_by_delay_T in-place (exact, avoids full 8x512x512 rebuild!)
        for d_idx in self._active_delays:
            md_sub = self.delay_masks[d_idx][r0:r1, c0:c1]
            if np.any(md_sub):
                self.W_by_delay_T[d_idx][c0:c1, r0:r1] = np.where(md_sub, updated, 0.0).T

    def evaluate(self, split: TaskSplit) -> Dict[str, float]:
        a_rates, m_rates, _ = self.forward_batch(split.x.numpy())
        logits = self.motor_logits(m_rates)
        preds = np.argmax(logits, axis=1)
        acc = float((preds == split.y.numpy()).mean())
        return {"motor_action_acc": acc, "interior_rates": a_rates, "motor_rates": m_rates}


def ridge_probe_accuracy(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, reg: float = 1.0) -> float:
    """Closed-form Ridge linear classifier accuracy for diagnostic decoding."""
    n_tr, d = X_train.shape
    Xb_tr = np.hstack([X_train, np.ones((n_tr, 1), dtype=np.float32)])
    Xb_te = np.hstack([X_test, np.ones((X_test.shape[0], 1), dtype=np.float32)])
    Y_oh = np.eye(N_CLASSES, dtype=np.float32)[y_train]
    reg_mat = reg * np.eye(d + 1, dtype=np.float32)
    reg_mat[-1, -1] = 0.0
    W = np.linalg.solve(Xb_tr.T @ Xb_tr + reg_mat, Xb_tr.T @ Y_oh)
    preds = np.argmax(Xb_te @ W, axis=1)
    return float((preds == y_test).mean())
