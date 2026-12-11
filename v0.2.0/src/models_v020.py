"""TILEBRANE-CMS v0.2.0 Architectures and Fair Matched Controls.

Addresses REV-01..REV-07, ADV-08..ADV-13, and both Independent Review Corrections:
1. TilebraneCMSv020:
   - Zero BPTT / zero autograd (strictly forward-local vector DFA-eprop).
   - Actual block-sparse microcolumn recurrence (M=8 columns x 32 channels = 256,
     3D Hilbert inter-column topology by default; configurable for ablations).
   - Zero hardcoded channel indices (works under arbitrary orthogonal rotation Q in O(32)).
   - Strictly streaming bounded-slot associative memory (circular FIFO ring of K_slots=6
     ticks, exact causal tick-by-tick step(x_t, state) -> (logits_t, next_state),
     rotation-equivariant cosine retrieval with locally trained W_mem_out).
   - Overlapping XdG context masks (50% active per context across 8 contexts -> ~25% overlap)
     + online synaptic consolidation (omega anchor on shared synapses).
2. Fair Matched Controls:
   - CausalRunningAvgLinear & CausalRunningAvgMLP (Correction 2: retained causal bounded-state baselines).
   - BPTTGRU_v020, BPTTGRU_EWC_v020 (tuned Fisher + lambda), BPTTGRU_XdG_v020 (matched XdG!).
   - EPropALIF_v020 (RMSprop matched!), EPropALIF_XdG_v020 (matched XdG!).
   - Clean structural ablations: -StreamingMem, -MultiTS, -XdG, -Cons, DenseRec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import build_column_connectivity_mask
from tasks_v020 import D_IN, N_CLASSES, TaskSplit


def make_overlapping_xdg_masks(
    n_contexts: int,
    dim: int,
    active_frac: float = 0.50,
    seed: int = 0,
) -> Dict[int, torch.Tensor]:
    """Generate deterministic overlapping binary context masks (50% active -> ~25% pairwise overlap).

    Unlike v0.1.0 (which used strictly disjoint 50/50 masks for 2 contexts where m0*m1=0),
    these masks force genuine neuron sharing across contexts so consolidation is actually tested!
    """
    rng = np.random.default_rng(seed + 7777)
    n_active = max(1, int(round(dim * active_frac)))
    masks: Dict[int, torch.Tensor] = {}
    for c in range(n_contexts):
        m = np.zeros(dim, dtype=np.float32)
        idx = rng.choice(dim, size=n_active, replace=False)
        m[idx] = 1.0
        masks[c] = torch.from_numpy(m)
    return masks


# =============================================================================
# 1. Causal Bounded-State Running-Average Baselines (Audit Correction 2)
# =============================================================================
class CausalRunningAvgLinear:
    """Strictly causal bounded-state baseline: maintains running mean x_bar_t = (1/t) sum x_tau."""

    def __init__(self, reg: float = 1.0):
        self.reg = reg
        self.W = torch.zeros(D_IN + 1, N_CLASSES)

    @staticmethod
    def _stream_mean(x: torch.Tensor) -> torch.Tensor:
        # Streaming causal accumulation: state = (running_mean [B, 32], count [1])
        B, T, D = x.shape
        mean = torch.zeros(B, D)
        for t in range(T):
            mean = mean + (x[:, t, :] - mean) / float(t + 1)
        return torch.cat([mean, torch.ones(B, 1)], dim=-1)

    def fit(self, sp: TaskSplit, **_kw) -> None:
        feat = self._stream_mean(sp.x)
        y_oh = F.one_hot(sp.y, N_CLASSES).float()
        lhs = feat.T @ feat + self.reg * torch.eye(D_IN + 1)
        self.W = torch.linalg.solve(lhs, feat.T @ y_oh)

    def evaluate(self, sp: TaskSplit) -> float:
        feat = self._stream_mean(sp.x)
        return float(((feat @ self.W).argmax(dim=-1) == sp.y).float().mean().item())


class CausalRunningAvgMLP:
    """Strictly causal bounded-state running-average 2-layer MLP (RMSprop matched)."""

    def __init__(self, hidden: int = 128, seed: int = 0, lr: float = 0.008):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(D_IN, hidden), nn.Tanh(), nn.Linear(hidden, N_CLASSES))
        self.opt = torch.optim.RMSprop(self.net.parameters(), lr=lr, alpha=0.9)

    @staticmethod
    def _stream_mean(x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        mean = torch.zeros(B, D)
        for t in range(T):
            mean = mean + (x[:, t, :] - mean) / float(t + 1)
        return mean

    def fit(self, sp: TaskSplit, epochs: int = 25, batch: int = 32, **_kw) -> None:
        g = torch.Generator().manual_seed(11)
        feat = self._stream_mean(sp.x)
        N = feat.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g)
            for s in range(0, N, batch):
                idx = perm[s:s + batch]
                self.opt.zero_grad()
                loss = F.cross_entropy(self.net(feat[idx]), sp.y[idx])
                loss.backward()
                self.opt.step()

    @torch.no_grad()
    def evaluate(self, sp: TaskSplit) -> float:
        feat = self._stream_mean(sp.x)
        return float((self.net(feat).argmax(dim=-1) == sp.y).float().mean().item())


# =============================================================================
# 2. TILEBRANE-CMS v0.2.0 (Zero BPTT, Block-Sparse Microcolumns, Streaming Memory)
# =============================================================================
@dataclass
class TilebraneV020Config:
    n_microcolumns: int = 8
    col_width: int = 32
    topology: str = "hilbert_3d_intercol"  # or 'dense_full', 'block_diag', etc.
    inter_col_degree: int = 2
    use_streaming_mem: bool = True
    mem_slots: int = 6
    mem_beta: float = 8.0
    use_multi_timescale: bool = True
    use_xdg: bool = True
    xdg_n_contexts: int = 8
    xdg_active_frac: float = 0.50
    use_consolidation: bool = True
    cons_lambda: float = 0.35
    lr: float = 0.012
    seed: int = 0


class TilebraneCMSv020:
    """TILEBRANE-CMS v0.2.0: Forward-local, schema-agnostic, streaming, block-sparse microcolumns.

    Strict guarantees:
    - ZERO torch.autograd / ZERO BPTT anywhere (all updates wrapped in @torch.no_grad()).
    - ZERO hardcoded channel slices (no [0..23], [24..27], ch 28, or ch 29!).
    - Strictly streaming bounded-slot associative memory: step(x_t, state) -> (logits_t, state_t).
    - Actual block-sparse microcolumn recurrent mask (24 active 32x32 blocks vs 64 dense).
    - Explicit context ID passed via sp.ctx (or 0 when single-context); same context ID is
      provided symmetrically to BPTT_GRU+XdG and EProp_ALIF+XdG controls!
    """

    def __init__(self, cfg: TilebraneV020Config):
        self.cfg = cfg
        self.D = cfg.n_microcolumns * cfg.col_width
        g = torch.Generator().manual_seed(cfg.seed)

        mask_np, topo_stats = build_column_connectivity_mask(
            cfg.n_microcolumns, cfg.col_width, cfg.topology, cfg.inter_col_degree, seed=cfg.seed
        )
        self.rec_mask = torch.from_numpy(mask_np)  # (D, D)
        self.topo_stats = topo_stats
        fan_in_rec = max(1.0, float(self.rec_mask.sum(dim=1).mean().item()))

        # Learnable parameters
        self.W_in = torch.randn(self.D, D_IN, generator=g) * (1.0 / math.sqrt(D_IN))
        self.W_rec = (torch.randn(self.D, self.D, generator=g) * (0.35 / math.sqrt(fan_in_rec))) * self.rec_mask
        self.W_out = torch.randn(N_CLASSES, self.D, generator=g) * (1.0 / math.sqrt(self.D))
        self.b_out = torch.zeros(N_CLASSES)
        # Streaming associative memory readout (initialized to 0 so it activates ONLY when informative!)
        self.W_mem_out = torch.zeros(N_CLASSES, D_IN)

        # Fixed structural broadcast matrix (zero weight transport)
        self.B_dfa = torch.randn(N_CLASSES, self.D, generator=g) * (1.0 / math.sqrt(N_CLASSES))

        # Per-microcolumn timescale constants (exact grouped eligibility traces, 1 lambda per column!)
        if cfg.use_multi_timescale:
            col_lams = torch.exp(torch.linspace(math.log(0.50), math.log(0.992), cfg.n_microcolumns))
        else:
            col_lams = torch.full((cfg.n_microcolumns,), 0.72)
        self.col_lams = col_lams                                          # (M,)
        self.col_gams = torch.sqrt(torch.clamp(1.0 - col_lams ** 2, min=1e-4))
        self.lam = col_lams.repeat_interleave(cfg.col_width)              # (D,)
        self.gamma = self.col_gams.repeat_interleave(cfg.col_width)       # (D,)

        # Overlapping XdG context masks (50% active per context -> ~25% overlap across 8 contexts)
        self.xdg_masks = make_overlapping_xdg_masks(
            cfg.xdg_n_contexts, self.D, cfg.xdg_active_frac, seed=cfg.seed
        )

        # RMSprop state
        self.v_in = torch.zeros_like(self.W_in)
        self.v_rec = torch.zeros_like(self.W_rec)
        self.v_out = torch.zeros_like(self.W_out)
        self.v_mem = torch.zeros_like(self.W_mem_out)

        # Online consolidation importance & anchor (protects shared neurons across overlapping contexts!)
        self.omega_in = torch.zeros_like(self.W_in)
        self.omega_rec = torch.zeros_like(self.W_rec)
        self.omega_out = torch.zeros_like(self.W_out)
        self.star_in = self.W_in.clone()
        self.star_rec = self.W_rec.clone()
        self.star_out = self.W_out.clone()
        self._has_anchor = False

        # Track running gradient squared for online consolidation importance
        self._g2_in = torch.zeros_like(self.W_in)
        self._g2_rec = torch.zeros_like(self.W_rec)
        self._g2_out = torch.zeros_like(self.W_out)

    def _get_gate(self, ctx: torch.Tensor) -> torch.Tensor:
        B = ctx.shape[0]
        if not self.cfg.use_xdg:
            return torch.ones(B, self.D)
        out = torch.empty(B, self.D)
        for i in range(B):
            c = int(ctx[i].item()) % self.cfg.xdg_n_contexts
            out[i] = self.xdg_masks[c]
        return out

    def init_stream_state(self, batch: int) -> Dict[str, torch.Tensor]:
        """Initialize strictly bounded causal state for tick-by-tick streaming execution."""
        M = self.cfg.n_microcolumns
        K = self.cfg.mem_slots
        return {
            "s": torch.zeros(batch, self.D),
            "h": torch.zeros(batch, self.D),
            "x_bar": torch.zeros(batch, M, D_IN),       # exact per-microcolumn input trace
            "h_bar": torch.zeros(batch, M, self.D),     # exact per-microcolumn recurrent trace
            "mem_buf": torch.zeros(batch, K, D_IN),     # bounded circular FIFO memory slots
            "mem_valid": torch.zeros(batch, K),         # slot occupancy mask (0/1)
            "mem_ptr": torch.zeros(batch, dtype=torch.long),
        }

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        gate: torch.Tensor,
        state: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Strictly causal single-tick transition: accesses ONLY (x_t, gate, state_{t-1})."""
        B = x_t.shape[0]
        M = self.cfg.n_microcolumns
        K = self.cfg.mem_slots

        s_prev = state["s"]
        h_prev = state["h"]
        x_bar = state["x_bar"]
        h_bar = state["h_bar"]
        mem_buf = state["mem_buf"]
        mem_valid = state["mem_valid"]
        mem_ptr = state["mem_ptr"]

        # 1. Block-sparse microcolumn LRU recurrence
        u_t = x_t @ self.W_in.T + h_prev @ self.W_rec.T
        s_t = self.lam * s_prev + self.gamma * u_t
        h_t = gate * torch.tanh(s_t)

        # 2. Exact per-microcolumn causal eligibility traces (since each column shares a single lambda)
        cl = self.col_lams.view(1, M, 1)
        cg = self.col_gams.view(1, M, 1)
        x_bar_next = cl * x_bar + cg * x_t.unsqueeze(1)
        h_bar_next = cl * h_bar + cg * h_prev.unsqueeze(1)

        # 3. Strictly streaming bounded-slot associative read (rotation-invariant cosine similarity!)
        if self.cfg.use_streaming_mem:
            q_norm = F.normalize(x_t, dim=-1, eps=1e-6)                         # (B, D_IN)
            k_norm = F.normalize(mem_buf, dim=-1, eps=1e-6)                     # (B, K, D_IN)
            sim = torch.bmm(k_norm, q_norm.unsqueeze(-1)).squeeze(-1)           # (B, K)
            # Mask unoccupied slots to -1e4 so empty slots never dilute attention
            sim = sim.masked_fill(mem_valid < 0.5, -1e4)
            any_valid = (mem_valid.sum(dim=-1, keepdim=True) > 0.5).float()
            attn = F.softmax(self.cfg.mem_beta * sim, dim=-1) * any_valid       # (B, K)
            r_mem = torch.bmm(attn.unsqueeze(1), mem_buf).squeeze(1)            # (B, D_IN)

            # Update bounded circular FIFO buffer with current x_t (zero hardcoded write channels!)
            slot_idx = mem_ptr % K
            slot_oh = F.one_hot(slot_idx, K).float()                            # (B, K)
            w_m = slot_oh.unsqueeze(-1)
            mem_buf_next = mem_buf * (1.0 - w_m) + x_t.unsqueeze(1) * w_m
            mem_valid_next = torch.clamp(mem_valid + slot_oh, 0.0, 1.0)
            mem_ptr_next = mem_ptr + 1
        else:
            r_mem = torch.zeros(B, D_IN)
            mem_buf_next, mem_valid_next, mem_ptr_next = mem_buf, mem_valid, mem_ptr

        # 4. Motor readout
        logits_t = h_t @ self.W_out.T + self.b_out
        if self.cfg.use_streaming_mem:
            logits_t = logits_t + r_mem @ self.W_mem_out.T

        next_state = {
            "s": s_t,
            "h": h_t,
            "x_bar": x_bar_next,
            "h_bar": h_bar_next,
            "mem_buf": mem_buf_next,
            "mem_valid": mem_valid_next,
            "mem_ptr": mem_ptr_next,
        }
        return logits_t, r_mem, next_state

    @torch.no_grad()
    def _run_batch(self, xb: torch.Tensor, ctxb: torch.Tensor, yb: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = xb.shape
        gate = self._get_gate(ctxb)
        state = self.init_stream_state(B)
        logits = None
        r_mem = None
        for t in range(T):
            logits, r_mem, state = self.step(xb[:, t, :], gate, state)

        if yb is not None:
            probs = F.softmax(logits, dim=-1)
            y_oh = F.one_hot(yb, N_CLASSES).float()
            delta = (probs - y_oh) / float(B)

            # Motor readout local gradients
            g_out = delta.T @ state["h"]
            g_b = delta.sum(dim=0)
            g_mem = (delta.T @ r_mem) if self.cfg.use_streaming_mem else torch.zeros_like(self.W_mem_out)

            # Forward-local DFA broadcast (zero weight transport)
            tanh_s = torch.tanh(state["s"])
            local = (delta @ self.B_dfa) * (1.0 - tanh_s ** 2) * gate  # (B, D)

            # Exact per-microcolumn outer-product gradients
            M, W = self.cfg.n_microcolumns, self.cfg.col_width
            local_m = local.view(B, M, W)
            # g_in_m[m] = local_m[:, m, :].T @ x_bar[:, m, :] -> (M, W, D_IN) -> (D, D_IN)
            g_in = torch.einsum("bmw,bmd->mwd", local_m, state["x_bar"]).reshape(self.D, D_IN)
            g_rec = torch.einsum("bmw,bmk->mwk", local_m, state["h_bar"]).reshape(self.D, self.D)
            g_rec.mul_(self.rec_mask)

            # Accumulate Fisher-like squared local gradients for online consolidation
            self._g2_out.mul_(0.95).addcmul_(g_out, g_out, value=0.05)
            self._g2_in.mul_(0.95).addcmul_(g_in, g_in, value=0.05)
            self._g2_rec.mul_(0.95).addcmul_(g_rec, g_rec, value=0.05)

            # Online synaptic consolidation anchor pull (for overlapping contexts!)
            if self.cfg.use_consolidation and self._has_anchor:
                lam_c = self.cfg.cons_lambda
                g_out = g_out + lam_c * self.omega_out * (self.W_out - self.star_out)
                g_in = g_in + lam_c * self.omega_in * (self.W_in - self.star_in)
                g_rec = g_rec + lam_c * self.omega_rec * (self.W_rec - self.star_rec)

            eps = 1e-6
            for p, gm, v in (
                (self.W_out, g_out, self.v_out),
                (self.W_in, g_in, self.v_in),
                (self.W_rec, g_rec, self.v_rec),
            ):
                v.mul_(0.9).addcmul_(gm, gm, value=0.1)
                p.add_(gm / (v.sqrt() + eps), alpha=-self.cfg.lr)
            if self.cfg.use_streaming_mem:
                self.v_mem.mul_(0.9).addcmul_(g_mem, g_mem, value=0.1)
                self.W_mem_out.add_(g_mem / (self.v_mem.sqrt() + eps), alpha=-self.cfg.lr * 1.5)
            self.b_out.add_(g_b, alpha=-self.cfg.lr)
            self.W_rec.mul_(self.rec_mask)

        return logits

    @torch.no_grad()
    def consolidate(self, sp: Optional[TaskSplit] = None) -> None:
        """Anchor weights and accumulate normalized local importance after a continual context."""
        if not self.cfg.use_consolidation:
            return
        # Normalize importance per tensor so cons_lambda stays well-scaled across 8 contexts
        for omega, g2, w, star in (
            (self.omega_out, self._g2_out, self.W_out, self.star_out),
            (self.omega_in, self._g2_in, self.W_in, self.star_in),
            (self.omega_rec, self._g2_rec, self.W_rec, self.star_rec),
        ):
            norm = float(g2.mean().item()) + 1e-8
            omega.add_(torch.clamp(g2 / norm, 0.0, 10.0))
            star.copy_(w)
        self._has_anchor = True

    def fit(self, sp: TaskSplit, epochs: int = 26, batch: int = 32) -> None:
        g = torch.Generator().manual_seed(self.cfg.seed + 31)
        N = sp.x.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g)
            for s in range(0, N, batch):
                idx = perm[s:s + batch]
                self._run_batch(sp.x[idx], sp.ctx[idx], sp.y[idx])

    @torch.no_grad()
    def evaluate(self, sp: TaskSplit) -> float:
        logits = self._run_batch(sp.x, sp.ctx, None)
        return float((logits.argmax(dim=-1) == sp.y).float().mean().item())


# =============================================================================
# 3. Matched BPTT-GRU Controls (+ Tuned EWC, + Matched XdG!)
# =============================================================================
class BPTTGRU_v020:
    """Conventional BPTT-GRU positive control with optional tuned EWC OR matched per-tick XdG."""

    def __init__(
        self,
        hidden: int = 128,
        seed: int = 0,
        lr: float = 0.006,
        use_ewc: bool = False,
        ewc_lambda: float = 200.0,
        use_xdg: bool = False,
        xdg_n_contexts: int = 8,
    ):
        torch.manual_seed(seed)
        self.hidden = hidden
        self.use_ewc = use_ewc
        self.ewc_lambda = ewc_lambda
        self.use_xdg = use_xdg
        self.xdg_n_contexts = xdg_n_contexts
        self.cell = nn.GRUCell(D_IN, hidden)
        self.head = nn.Linear(hidden, N_CLASSES)
        self.params = list(self.cell.parameters()) + list(self.head.parameters())
        self.opt = torch.optim.RMSprop(self.params, lr=lr, alpha=0.9)
        self.xdg_masks = make_overlapping_xdg_masks(xdg_n_contexts, hidden, 0.50, seed=seed)
        self.fisher: List[torch.Tensor] = []
        self.star: List[torch.Tensor] = []

    def _gate(self, ctx: torch.Tensor) -> torch.Tensor:
        B = ctx.shape[0]
        if not self.use_xdg:
            return torch.ones(B, self.hidden)
        out = torch.empty(B, self.hidden)
        for i in range(B):
            out[i] = self.xdg_masks[int(ctx[i].item()) % self.xdg_n_contexts]
        return out

    def _forward(self, xb: torch.Tensor, ctxb: torch.Tensor) -> torch.Tensor:
        B, T, _ = xb.shape
        gate = self._gate(ctxb)
        h = torch.zeros(B, self.hidden)
        for t in range(T):
            h = self.cell(xb[:, t, :], h) * gate
        return self.head(h)

    def consolidate(self, sp: TaskSplit) -> None:
        if not self.use_ewc:
            return
        # Classical diagonal Fisher normalized to unit mean so ewc_lambda scales cleanly
        f_cur = [torch.zeros_like(p) for p in self.params]
        N = min(128, sp.x.shape[0])
        for i in range(0, N, 16):
            self.opt.zero_grad()
            logits = self._forward(sp.x[i:i + 16], sp.ctx[i:i + 16])
            loss = F.cross_entropy(logits, sp.y[i:i + 16])
            loss.backward()
            for j, p in enumerate(self.params):
                if p.grad is not None:
                    f_cur[j].add_(p.grad.detach() ** 2)
        for j in range(len(f_cur)):
            f_cur[j] /= float(max(1, N // 16))
            norm = float(f_cur[j].mean().item()) + 1e-8
            f_cur[j] = torch.clamp(f_cur[j] / norm, 0.0, 20.0)
        if not self.fisher:
            self.fisher = f_cur
            self.star = [p.detach().clone() for p in self.params]
        else:
            for j in range(len(f_cur)):
                self.fisher[j] = self.fisher[j] + f_cur[j]
                self.star[j] = self.params[j].detach().clone()

    def fit(self, sp: TaskSplit, epochs: int = 26, batch: int = 32) -> None:
        g = torch.Generator().manual_seed(41)
        N = sp.x.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g)
            for s in range(0, N, batch):
                idx = perm[s:s + batch]
                self.opt.zero_grad()
                logits = self._forward(sp.x[idx], sp.ctx[idx])
                loss = F.cross_entropy(logits, sp.y[idx])
                if self.use_ewc and self.fisher:
                    pen = torch.tensor(0.0)
                    for p, f, st in zip(self.params, self.fisher, self.star):
                        pen = pen + 0.5 * (f * (p - st) ** 2).mean()
                    loss = loss + self.ewc_lambda * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 2.0)
                self.opt.step()

    @torch.no_grad()
    def evaluate(self, sp: TaskSplit) -> float:
        return float((self._forward(sp.x, sp.ctx).argmax(dim=-1) == sp.y).float().mean().item())


# =============================================================================
# 4. Matched Spiking EProp-ALIF Control (RMSprop + optional Matched XdG!)
# =============================================================================
class EPropALIF_v020:
    """Spiking forward-local EProp-ALIF with matched RMSprop optimizer and optional matched XdG."""

    def __init__(self, n_hid: int = 128, seed: int = 0, lr: float = 0.010, use_xdg: bool = False, xdg_n_contexts: int = 8):
        g = torch.Generator().manual_seed(seed)
        self.n_hid = n_hid
        self.lr = lr
        self.use_xdg = use_xdg
        self.xdg_n_contexts = xdg_n_contexts

        self.W_in = torch.randn(n_hid, D_IN, generator=g) * (0.8 / math.sqrt(D_IN))
        self.W_rec = torch.randn(n_hid, n_hid, generator=g) * (0.25 / math.sqrt(n_hid))
        self.W_out = torch.randn(N_CLASSES, n_hid, generator=g) * (1.0 / math.sqrt(n_hid))
        self.b_out = torch.zeros(N_CLASSES)
        self.B_dfa = torch.randn(N_CLASSES, n_hid, generator=g) * (1.0 / math.sqrt(N_CLASSES))
        self.xdg_masks = make_overlapping_xdg_masks(xdg_n_contexts, n_hid, 0.50, seed=seed)

        self.v_in = torch.zeros_like(self.W_in)
        self.v_rec = torch.zeros_like(self.W_rec)
        self.v_out = torch.zeros_like(self.W_out)

    def _gate(self, ctx: torch.Tensor) -> torch.Tensor:
        B = ctx.shape[0]
        if not self.use_xdg:
            return torch.ones(B, self.n_hid)
        out = torch.empty(B, self.n_hid)
        for i in range(B):
            out[i] = self.xdg_masks[int(ctx[i].item()) % self.xdg_n_contexts]
        return out

    @torch.no_grad()
    def _run_batch(self, xb: torch.Tensor, ctxb: torch.Tensor, yb: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = xb.shape
        gate = self._gate(ctxb)
        v = torch.zeros(B, self.n_hid)
        a = torch.zeros(B, self.n_hid)
        z = torch.zeros(B, self.n_hid)
        z_bar = torch.zeros(B, self.n_hid)
        x_bar = torch.zeros(B, D_IN)
        psi_acc = torch.zeros(B, self.n_hid)

        alpha, rho, beta_a = 0.85, 0.94, 0.25
        for t in range(T):
            xt = xb[:, t, :]
            v = alpha * v + xt @ self.W_in.T + z @ self.W_rec.T - z * 0.6
            thr = 0.55 + beta_a * a
            z_prev = z
            z = ((v - thr) >= 0.0).float() * gate
            a = rho * a + z
            psi = 0.3 * torch.clamp(1.0 - torch.abs(v - thr), min=0.0) * gate
            z_bar = 0.92 * z_bar + 0.08 * z_prev
            x_bar = 0.92 * x_bar + 0.08 * xt
            psi_acc = 0.90 * psi_acc + 0.10 * psi

        logits = (z_bar + 0.3 * z) @ self.W_out.T + self.b_out
        if yb is not None:
            probs = F.softmax(logits, dim=-1)
            y_oh = F.one_hot(yb, N_CLASSES).float()
            delta = (probs - y_oh) / float(B)
            g_out = delta.T @ (z_bar + 0.3 * z)
            g_b = delta.sum(dim=0)
            local = (delta @ self.B_dfa) * psi_acc
            g_in = local.T @ x_bar
            g_rec = local.T @ z_bar

            eps = 1e-6
            for p, gm, vm in ((self.W_out, g_out, self.v_out), (self.W_in, g_in, self.v_in), (self.W_rec, g_rec, self.v_rec)):
                vm.mul_(0.9).addcmul_(gm, gm, value=0.1)
                p.add_(gm / (vm.sqrt() + eps), alpha=-self.lr)
            self.b_out.add_(g_b, alpha=-self.lr)
        return logits

    def fit(self, sp: TaskSplit, epochs: int = 26, batch: int = 32) -> None:
        g = torch.Generator().manual_seed(51)
        N = sp.x.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g)
            for s in range(0, N, batch):
                idx = perm[s:s + batch]
                self._run_batch(sp.x[idx], sp.ctx[idx], sp.y[idx])

    @torch.no_grad()
    def evaluate(self, sp: TaskSplit) -> float:
        return float((self._run_batch(sp.x, sp.ctx, None).argmax(dim=-1) == sp.y).float().mean().item())

    def consolidate(self, sp: Optional[TaskSplit] = None) -> None:
        pass
