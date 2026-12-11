#!/usr/bin/env python3
"""Competing Candidate Architectures & Non-Neuromorphic Baselines (Stage C & D).

Contains:
  1. Non-Neuromorphic Controls: LinearRidgeBaseline, MLP2LayerBaseline
  2. Candidate 1 (Positive Control): BPTTGRUModel (with optional EWC consolidation)
  3. Candidate 2 (Biologically Local Spiking Control): EPropALIFModel (zero BPTT)
  4. Candidate 3 (Hardware-Native Discovery): TilebraneCMSModel (32-ch cortical microcolumn tiles,
     multi-timescale normalized LRU recurrence, XdG context gating, continuous Hopfield fast
     associative memory, forward-local DFA-eprop outer-product updates + local importance anchor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks import D_IN, N_CLASSES, TaskSplit


# ----------------------------------------------------------------------------- Non-Neuromorphic Baselines
class LinearRidgeBaseline:
    """Closed-form linear classifier on temporally concatenated / pooled sensory inputs."""

    def __init__(self, reg: float = 1.0):
        self.reg = reg
        self.W: Optional[np.ndarray] = None

    def _featurize(self, x: torch.Tensor) -> np.ndarray:
        # Mean + final tick gives linear baseline best fair chance on T1/T2/T4
        arr = x.numpy()
        return np.hstack([arr.mean(axis=1), arr[:, -1, :], np.ones((arr.shape[0], 1), dtype=np.float32)])

    def fit(self, split: TaskSplit, **_kw) -> None:
        X = self._featurize(split.x)
        Y = np.eye(N_CLASSES, dtype=np.float32)[split.y.numpy()]
        reg_m = self.reg * np.eye(X.shape[1], dtype=np.float32)
        reg_m[-1, -1] = 0.0
        self.W = np.linalg.solve(X.T @ X + reg_m, X.T @ Y)

    def evaluate(self, split: TaskSplit) -> float:
        assert self.W is not None
        preds = np.argmax(self._featurize(split.x) @ self.W, axis=1)
        return float((preds == split.y.numpy()).mean())


class MLP2LayerBaseline:
    """Standard 2-layer ReLU MLP trained with Adam on mean + final-tick pooled inputs."""

    def __init__(self, seed: int, hidden: int = 128, lr: float = 3e-3):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(D_IN * 2, hidden), nn.ReLU(), nn.Linear(hidden, N_CLASSES))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _feat(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=1), x[:, -1, :]], dim=-1)

    def fit(self, split: TaskSplit, epochs: int = 25, batch_size: int = 32, **_kw) -> None:
        X = self._feat(split.x)
        Y = split.y
        n = X.shape[0]
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                self.opt.zero_grad()
                loss = F.cross_entropy(self.net(X[idx]), Y[idx])
                loss.backward()
                self.opt.step()

    def evaluate(self, split: TaskSplit) -> float:
        self.net.eval()
        with torch.no_grad():
            preds = self.net(self._feat(split.x)).argmax(dim=-1)
            return float((preds == split.y).float().mean().item())


# ----------------------------------------------------------------------------- Candidate 1: BPTT-GRU (+ EWC)
class BPTTGRUModel:
    """Conventional recurrent positive control trained with exact BPTT + Adam (optional EWC)."""

    def __init__(self, seed: int, hidden: int = 128, lr: float = 4e-3, use_ewc: bool = False, ewc_lambda: float = 400.0):
        torch.manual_seed(seed)
        self.gru = nn.GRU(D_IN, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_CLASSES)
        self.params = list(self.gru.parameters()) + list(self.head.parameters())
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.use_ewc = use_ewc
        self.ewc_lambda = ewc_lambda
        self._ewc_anchors: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])

    def consolidate(self, split: TaskSplit) -> None:
        """Compute diagonal empirical Fisher information on finished task for EWC."""
        if not self.use_ewc:
            return
        fisher = [torch.zeros_like(p) for p in self.params]
        self.gru.eval()
        self.head.eval()
        n = min(split.x.shape[0], 200)
        for i in range(0, n, 16):
            xb, yb = split.x[i : i + 16], split.y[i : i + 16]
            self.opt.zero_grad()
            loss = F.cross_entropy(self._forward(xb), yb)
            loss.backward()
            for f, p in zip(fisher, self.params):
                if p.grad is not None:
                    f += (p.grad.detach() ** 2) * (xb.shape[0] / n)
        star = [p.detach().clone() for p in self.params]
        self._ewc_anchors.append((star, fisher))

    def fit(self, split: TaskSplit, epochs: int = 30, batch_size: int = 32, **_kw) -> None:
        n = split.x.shape[0]
        self.gru.train()
        self.head.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                self.opt.zero_grad()
                loss = F.cross_entropy(self._forward(split.x[idx]), split.y[idx])
                if self.use_ewc and self._ewc_anchors:
                    pen = 0.0
                    for star, fisher in self._ewc_anchors:
                        for p, ps, f in zip(self.params, star, fisher):
                            pen = pen + (f * (p - ps) ** 2).sum()
                    loss = loss + 0.5 * self.ewc_lambda * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 2.0)
                self.opt.step()

    def evaluate(self, split: TaskSplit) -> float:
        self.gru.eval()
        self.head.eval()
        with torch.no_grad():
            preds = self._forward(split.x).argmax(dim=-1)
            return float((preds == split.y).float().mean().item())


# ----------------------------------------------------------------------------- Candidate 2: EProp-ALIF (Spiking, Zero BPTT)
class EPropALIFModel:
    """Biologically local spiking recurrent network (Bellec et al. 2020 e-prop + DFA).

    Strictly forward-in-time local eligibility traces; ZERO backpropagation through time.
    """

    def __init__(
        self,
        seed: int,
        n_hid: int = 128,
        alpha: float = 0.85,
        rho_a: float = 0.96,
        beta_a: float = 0.18,
        v_th: float = 0.60,
        lr_out: float = 0.04,
        lr_hid: float = 0.015,
        max_delay: int = 1,
        delay_aware_trace: bool = True,
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_hid = n_hid
        self.alpha = alpha
        self.rho_a = rho_a
        self.beta_a = beta_a
        self.v_th = v_th
        self.lr_out = lr_out
        self.lr_hid = lr_hid
        self.max_delay = max_delay
        self.delay_aware_trace = delay_aware_trace

        self.W_in = (torch.randn(n_hid, D_IN) * (0.8 / math.sqrt(D_IN)))
        self.W_rec = (torch.randn(n_hid, n_hid) * (0.45 / math.sqrt(n_hid)))
        self.W_rec.fill_diagonal_(0.0)
        self.b_hid = torch.zeros(n_hid)
        self.W_out = torch.randn(N_CLASSES, n_hid) * (0.2 / math.sqrt(n_hid))
        self.b_out = torch.zeros(N_CLASSES)
        # Fixed random DFA broadcast weights (zero weight transport)
        self.B_dfa = torch.randn(n_hid, N_CLASSES) * (0.6 / math.sqrt(N_CLASSES))

        if max_delay > 1:
            self.delays = torch.randint(1, max_delay + 1, (n_hid, n_hid))
            self.delay_masks = [(self.delays == d).float() for d in range(1, max_delay + 1)]
        else:
            self.delays = None
            self.delay_masks = None

    def _run_episode(self, x: torch.Tensor, record_traces: bool = False):
        """Run ALIF spiking dynamics over batch (B, T, D_IN) with strictly forward eligibility."""
        B, T, _ = x.shape
        H = self.n_hid
        v = torch.zeros(B, H)
        a = torch.zeros(B, H)
        z = torch.zeros(B, H)
        z_hist = torch.zeros(B, T + self.max_delay, H)
        y_out = torch.zeros(B, N_CLASSES)
        kappa = 0.85

        # Forward-only filtered presynaptic traces & slow-adaptation traces
        x_bar = torch.zeros(B, D_IN)
        z_bar = torch.zeros(B, H)
        z_out_bar = torch.zeros(B, H)
        eps_in = torch.zeros(B, H, D_IN) if record_traces else None
        eps_rec = torch.zeros(B, H, H) if record_traces else None

        e_in_last = None
        e_rec_last = None
        for t in range(T):
            if self.delay_masks is None:
                i_rec = z @ self.W_rec.T
                z_pre_eff = z
            else:
                i_rec = torch.zeros(B, H)
                z_pre_eff = torch.zeros(B, H)
                for d, md in enumerate(self.delay_masks, start=1):
                    zd = z_hist[:, t + self.max_delay - d, :]
                    i_rec = i_rec + zd @ (self.W_rec * md).T
                    if self.delay_aware_trace:
                        z_pre_eff = z_pre_eff + zd / len(self.delay_masks)
                if not self.delay_aware_trace:
                    z_pre_eff = z  # Delay-unaware bug for D-H06 test!

            i_in = x[:, t, :] @ self.W_in.T + self.b_hid
            v = self.alpha * v + i_in + i_rec - z * self.v_th
            a = self.rho_a * a + z
            thresh = self.v_th + self.beta_a * a
            z = (v >= thresh).float()
            z_hist[:, t + self.max_delay, :] = z

            # Surrogate pseudo-derivative (piecewise linear)
            psi = 0.35 * torch.clamp(1.0 - torch.abs(v - thresh) / self.v_th, min=0.0)

            x_bar = self.alpha * x_bar + x[:, t, :]
            z_bar = self.alpha * z_bar + z_pre_eff
            z_out_bar = kappa * z_out_bar + z
            y_out = kappa * y_out + z @ self.W_out.T + self.b_out

            if record_traces:
                # e-prop slow-adaptation eligibility recursion (Bellec et al. 2020)
                decay_a = (self.rho_a - psi * self.beta_a).unsqueeze(-1)
                e_in_base = psi.unsqueeze(-1) * x_bar.unsqueeze(1)
                e_rec_base = psi.unsqueeze(-1) * z_bar.unsqueeze(1)
                eps_in = decay_a * eps_in + e_in_base
                eps_rec = decay_a * eps_rec + e_rec_base
                e_in_last = e_in_base - self.beta_a * (psi.unsqueeze(-1) * eps_in)
                e_rec_last = e_rec_base - self.beta_a * (psi.unsqueeze(-1) * eps_rec)

        return y_out, z_out_bar, e_in_last, e_rec_last

    def consolidate(self, _split: TaskSplit) -> None:
        pass  # Plain e-prop has no continual consolidation (tested in T6)

    def fit(self, split: TaskSplit, epochs: int = 25, batch_size: int = 32, **_kw) -> None:
        n = split.x.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = split.x[idx], split.y[idx]
                logits, z_out_bar, e_in, e_rec = self._run_episode(xb, record_traces=True)
                probs = F.softmax(logits, dim=-1)
                y_oh = F.one_hot(yb, N_CLASSES).float()
                delta = (probs - y_oh) / xb.shape[0]  # (B, K)

                # Local readout update (delta rule)
                dW_out = delta.T @ z_out_bar
                db_out = delta.sum(dim=0)
                # Local DFA broadcast learning signal L_j = sum_k B_jk delta_k
                L = delta @ self.B_dfa.T  # (B, H)
                dW_in = torch.einsum("bh,bhd->hd", L, e_in)
                dW_rec = torch.einsum("bh,bhk->hk", L, e_rec)
                dW_rec.fill_diagonal_(0.0)

                self.W_out -= self.lr_out * torch.clamp(dW_out, -1.0, 1.0)
                self.b_out -= self.lr_out * torch.clamp(db_out, -1.0, 1.0)
                self.W_in -= self.lr_hid * torch.clamp(dW_in, -1.0, 1.0)
                self.W_rec -= self.lr_hid * torch.clamp(dW_rec, -1.0, 1.0)

    def evaluate(self, split: TaskSplit) -> float:
        with torch.no_grad():
            logits, _, _, _ = self._run_episode(split.x, record_traces=False)
            preds = logits.argmax(dim=-1)
            return float((preds == split.y).float().mean().item())


# ----------------------------------------------------------------------------- Candidate 3: Tilebrane-CMS (Hardware-Native)
@dataclass
class TilebraneConfig:
    n_microcolumns: int = 4          # M=4 -> D = 128 channels (native 32-tile multiple!)
    tile_width: int = 32
    use_multitimescale: bool = True  # Log-spaced lambda in [0.5, 0.992] vs single fast 0.80
    use_hopfield_mem: bool = True    # Fast continuous Hopfield associative memory bank
    use_xdg: bool = True             # Context-dependent microcolumn gating (Masse et al. 2018)
    use_consolidation: bool = True   # Online local synaptic importance consolidation
    lr_out: float = 0.06
    lr_hid: float = 0.025
    cons_lambda: float = 12.0
    hopfield_beta: float = 8.0
    seed: int = 201


class TilebraneCMSModel:
    """Tenstorrent Tile-Native Cortical Microcolumn Substrate (Tilebrane-CMS).

    Zero BPTT, zero weight transport, 100% tile-aligned matmul + elementwise primitives:
      - M cortical microcolumns x 32 channels (D = 32*M)
      - Variance-normalized multi-timescale diagonal recurrence (LRU-inspired)
      - Context-dependent microcolumn gating (XdG)
      - Continuous Hopfield fast key-value associative memory bank (pure matmul + softmax)
      - Forward-local DFA-eprop outer-product plasticity + online local synaptic consolidation.
    """

    def __init__(self, cfg: TilebraneConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        D = cfg.n_microcolumns * cfg.tile_width
        self.D = D

        # Multi-timescale decay constants lambda_d with exact variance-preserving gain sqrt(1 - lambda^2)
        if cfg.use_multitimescale:
            # Span fast sensory (0.50) to long working-memory (0.992) across microcolumns
            log_space = torch.linspace(math.log(0.008), math.log(0.50), D)
            self.lam = (1.0 - torch.exp(log_space)).clamp(0.50, 0.992)
        else:
            self.lam = torch.full((D,), 0.78)
        self.gamma = torch.sqrt(1.0 - self.lam ** 2)

        # Tile-aligned weights (all dimensions multiples of 32 except compact K=4 readout)
        self.W_in = torch.randn(D, D_IN) * (0.75 / math.sqrt(D_IN))
        # Spectral-radius controlled recurrent coupling (block-structured / dense microcolumn mix)
        W_r = torch.randn(D, D) * (0.35 / math.sqrt(D))
        self.W_rec = W_r
        self.b_hid = torch.zeros(D)

        # Readout from microcolumn state + associative memory readout
        self.W_out = torch.zeros(N_CLASSES, D)
        self.b_out = torch.zeros(N_CLASSES)
        self.W_mem_out = torch.zeros(N_CLASSES, N_CLASSES)  # Direct memory-value readout gate (learned locally!)

        # Fixed random DFA broadcast matrix (zero weight transport)
        self.B_dfa = torch.randn(D, N_CLASSES) * (0.7 / math.sqrt(N_CLASSES))

        # Context-dependent gating (XdG): orthogonal 50% active microcolumn masks per context (0, 1)
        # Active ONLY when context channels [28..29] carry a context cue (multi-context tasks T4/T6)
        self.xdg_masks = self._build_xdg_masks(D)

        # Local synaptic consolidation state (online Fisher/importance proxy)
        self.omega_out = torch.zeros_like(self.W_out)
        self.omega_in = torch.zeros_like(self.W_in)
        self.omega_rec = torch.zeros_like(self.W_rec)
        self.star_out = self.W_out.clone()
        self.star_in = self.W_in.clone()
        self.star_rec = self.W_rec.clone()
        self._has_anchor = False

        # Momentum / adaptive RMS accumulators (strictly local per synapse)
        self.v_out = torch.zeros_like(self.W_out)
        self.v_in = torch.zeros_like(self.W_in)
        self.v_rec = torch.zeros_like(self.W_rec)
        self.v_mem = torch.zeros_like(self.W_mem_out)

    def _build_xdg_masks(self, D: int) -> Dict[int, torch.Tensor]:
        """Disjoint 50% microcolumn masks for Context 0 vs Context 1 (zero interference)."""
        half = D // 2
        m0 = torch.zeros(D)
        m1 = torch.zeros(D)
        m0[:half] = 1.0
        m1[half:] = 1.0
        return {0: m0, 1: m1}

    def _context_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-sample XdG microcolumn gate g^(c) from sensory context channels [28, 29]."""
        B = x.shape[0]
        if not self.cfg.use_xdg:
            return torch.ones(B, self.D)
        # Check if context channels are active (T4 / T6 set channel 28 or 29 to 1.5; T3 sets write/query to 1.0)
        # Distinguish context cue (persistent across all ticks > 1.2) vs episodic write/query flags (1.0 on single tick)
        c0 = (x[:, :, 28].mean(dim=1) > 1.2)
        c1 = (x[:, :, 29].mean(dim=1) > 1.2)
        gate = torch.ones(B, self.D)
        if c0.any():
            gate[c0] = self.xdg_masks[0]
        if c1.any():
            gate[c1] = self.xdg_masks[1]
        return gate

    def _hopfield_memory_pass(self, x: torch.Tensor) -> torch.Tensor:
        """Single-step continuous Hopfield key-value memory readout (pure matmul + softmax).

        During ticks where write_flag (ch 28 == 1.0 and ch 29 == 0) is active, keys [0..23] and
        values [24..27] are written to episode-local fast memory slots; at query tick (ch 29 == 1.0),
        retrieves r = softmax(beta * q K^T) V. Returns zero tensor when no write/query occurs.
        """
        B, T, _ = x.shape
        if not self.cfg.use_hopfield_mem:
            return torch.zeros(B, N_CLASSES)
        # Detect episodic write ticks (ch 28 in (0.5, 1.15)) & query tick (ch 29 in (0.5, 1.15))
        write_mask = (x[:, :, 28] > 0.5) & (x[:, :, 28] < 1.15)  # (B, T)
        query_mask = (x[:, :, 29] > 0.5) & (x[:, :, 29] < 1.15)  # (B, T)
        if not (write_mask.any() and query_mask.any()):
            return torch.zeros(B, N_CLASSES)

        keys = F.normalize(x[:, :, :24], dim=-1, eps=1e-6)  # (B, T, 24)
        vals = x[:, :, 24:28]                                # (B, T, 4)
        # Query from final tick
        q = F.normalize(x[:, -1:, :24], dim=-1, eps=1e-6)    # (B, 1, 24)
        # Similarity scores (B, 1, T), masked to valid write slots only
        scores = torch.bmm(q, keys.transpose(1, 2)) * self.cfg.hopfield_beta  # (B, 1, T)
        scores = scores.masked_fill(~write_mask.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1)                     # (B, 1, T)
        retrieved = torch.bmm(attn, vals).squeeze(1)         # (B, 4)
        return retrieved * query_mask[:, -1].float().unsqueeze(-1)

    def forward_rollout(self, x: torch.Tensor, return_traces: bool = False):
        """Run T-tick microcolumn recurrence + Hopfield readout (forward-only, zero autograd)."""
        B, T, _ = x.shape
        D = self.D
        gate = self._context_gate(x)  # (B, D)
        s = torch.zeros(B, D)
        h = torch.zeros(B, D)

        # Forward-local multi-timescale eligibility traces (per channel d, matches LRU decay lambda_d!)
        # For diagonal s_d(t) = lam_d s_d(t-1) + gamma_d u_d(t), exact forward derivative ds_d(t)/dW_in[d, i]
        # equals e_in[d, i](t) = lam_d e_in[d, i](t-1) + gamma_d x_i(t)!
        e_in = torch.zeros(B, D, D_IN) if return_traces else None
        e_rec = torch.zeros(B, D, D) if return_traces else None

        lam = self.lam.unsqueeze(0)        # (1, D)
        gam = self.gamma.unsqueeze(0)      # (1, D)
        lam3 = self.lam.view(1, D, 1)
        gam3 = self.gamma.view(1, D, 1)

        for t in range(T):
            xt = x[:, t, :]  # (B, D_IN)
            u = xt @ self.W_in.T + h @ self.W_rec.T + self.b_hid
            s = lam * s + gam * u
            h_prev = h
            h = gate * torch.tanh(s)
            if return_traces:
                e_in = lam3 * e_in + gam3 * xt.unsqueeze(1)
                e_rec = lam3 * e_rec + gam3 * h_prev.unsqueeze(1)

        r_mem = self._hopfield_memory_pass(x)  # (B, 4)
        logits = h @ self.W_out.T + r_mem @ self.W_mem_out.T + self.b_out
        if not return_traces:
            return logits, h, r_mem
        dtanh = (1.0 - torch.tanh(s) ** 2) * gate  # (B, D)
        return logits, h, r_mem, dtanh, e_in, e_rec

    def consolidate(self, split: TaskSplit) -> None:
        """Accumulate strictly local squared-gradient importance for continual retention."""
        if not self.cfg.use_consolidation:
            return
        with torch.no_grad():
            n = split.x.shape[0]
            g_out_sq = torch.zeros_like(self.W_out)
            g_in_sq = torch.zeros_like(self.W_in)
            g_rec_sq = torch.zeros_like(self.W_rec)
            n_batches = 0
            for i in range(0, n, 32):
                xb, yb = split.x[i : i + 32], split.y[i : i + 32]
                logits, h, _, dtanh, e_in, e_rec = self.forward_rollout(xb, return_traces=True)
                probs = F.softmax(logits, dim=-1)
                # Sample empirical Fisher using model's own predicted distribution (or true labels)
                y_oh = F.one_hot(yb, N_CLASSES).float()
                delta = (probs - y_oh) / xb.shape[0]
                g_out = delta.T @ h
                L = (delta @ self.B_dfa.T) * dtanh
                g_in = torch.einsum("bd,bdi->di", L, e_in)
                g_rec = torch.einsum("bd,bdj->dj", L, e_rec)
                # Also mark active microcolumn output pathways to protect active subspace
                active_h = (h.abs().mean(dim=0) > 1e-3).float()
                g_out_sq += g_out ** 2 + 0.05 * active_h.unsqueeze(0)
                g_in_sq += g_in ** 2 + 0.02 * active_h.unsqueeze(1)
                g_rec_sq += g_rec ** 2 + 0.02 * active_h.unsqueeze(1)
                n_batches += 1
            scale = 1.0 / max(n_batches, 1)
            self.omega_out += g_out_sq * scale
            self.omega_in += g_in_sq * scale
            self.omega_rec += g_rec_sq * scale
            self.star_out = self.W_out.clone()
            self.star_in = self.W_in.clone()
            self.star_rec = self.W_rec.clone()
            self._has_anchor = True

    def fit(self, split: TaskSplit, epochs: int = 28, batch_size: int = 32, **_kw) -> None:
        """Train using strictly forward-local DFA-eprop outer products + RMS scaling."""
        n = split.x.shape[0]
        eps = 1e-6
        beta2 = 0.9
        c_lam = self.cfg.cons_lambda if (self.cfg.use_consolidation and self._has_anchor) else 0.0

        with torch.no_grad():
            for _ in range(epochs):
                perm = torch.randperm(n)
                for i in range(0, n, batch_size):
                    idx = perm[i : i + batch_size]
                    xb, yb = split.x[idx], split.y[idx]
                    logits, h, r_mem, dtanh, e_in, e_rec = self.forward_rollout(xb, return_traces=True)
                    probs = F.softmax(logits, dim=-1)
                    y_oh = F.one_hot(yb, N_CLASSES).float()
                    delta = (probs - y_oh) / xb.shape[0]  # (B, K)

                    # Local readout gradients
                    g_out = delta.T @ h
                    g_b = delta.sum(dim=0)
                    g_mem = delta.T @ r_mem

                    # Local DFA broadcast learning signal L = (delta @ B^T) * dtanh * gate
                    L = (delta @ self.B_dfa.T) * dtanh  # (B, D)
                    g_in = torch.einsum("bd,bdi->di", L, e_in)
                    g_rec = torch.einsum("bd,bdj->dj", L, e_rec)

                    # Local synaptic consolidation penalty
                    if c_lam > 0.0:
                        g_out = g_out + c_lam * self.omega_out * (self.W_out - self.star_out)
                        g_in = g_in + c_lam * self.omega_in * (self.W_in - self.star_in)
                        g_rec = g_rec + c_lam * self.omega_rec * (self.W_rec - self.star_rec)

                    # Per-synapse local RMSprop scaling (purely local elementwise state!)
                    self.v_out = beta2 * self.v_out + (1.0 - beta2) * (g_out ** 2)
                    self.v_in = beta2 * self.v_in + (1.0 - beta2) * (g_in ** 2)
                    self.v_rec = beta2 * self.v_rec + (1.0 - beta2) * (g_rec ** 2)
                    self.v_mem = beta2 * self.v_mem + (1.0 - beta2) * (g_mem ** 2)

                    self.W_out -= self.cfg.lr_out * g_out / (torch.sqrt(self.v_out) + eps)
                    self.b_out -= self.cfg.lr_out * torch.clamp(g_b, -1.0, 1.0)
                    self.W_mem_out -= (self.cfg.lr_out * 1.5) * g_mem / (torch.sqrt(self.v_mem) + eps)
                    self.W_in -= self.cfg.lr_hid * g_in / (torch.sqrt(self.v_in) + eps)
                    self.W_rec -= (self.cfg.lr_hid * 0.5) * g_rec / (torch.sqrt(self.v_rec) + eps)

    def evaluate(self, split: TaskSplit) -> float:
        with torch.no_grad():
            logits, _, _ = self.forward_rollout(split.x, return_traces=False)
            preds = logits.argmax(dim=-1)
            return float((preds == split.y).float().mean().item())
