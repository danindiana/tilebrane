"""Batched, differentiable minicolumn primitive (torch, CPU).

One step, for input x_t (B, D_in), recurrent state h (B, d_h), memory M (B, d_v, d_k):

    z      = [x_t ; h]                         (h omitted when d_h == 0)
    k, v, q = W_K z, W_V z, W_Q z              (k, q unit-normalised for the delta rule)
    g      = sigmoid(w_g . z + b_g)            (or 1 when gate == 'none')
    r      = read(M, q)                        READ BEFORE WRITE
    h'     = (1 - a) * h + a * tanh(A h + C x_t + D r + b_h),   a = sigmoid(alpha) per unit
    M'     = lam M + eta g (v - c M k) k^T      c = 0 Hebbian, 1 delta
    y      = W_O [h' ; r]                      (logits, read at the final step)

Memory variants: 'none', 'hebbian', 'delta', 'attn' (softmax attention over every past write,
weighted by the gate: a conventional unbounded attention memory, used as a baseline).

Lesions (for controls): lesion_memory zeroes r, lesion_recurrence zeroes A h.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import math
import torch
import torch.nn as nn


@dataclass
class MCConfig:
    d_in: int
    n_out: int
    d_k: int = 16
    d_v: int = 16
    d_h: int = 0
    mem: str = "delta"  # none | hebbian | delta | attn
    gate: str = "learned"  # learned | none
    lam: float = 1.0
    eta: float = 1.0
    attn_beta: float = 8.0
    tau_min: float = 1.0
    tau_max: float = 32.0
    lesion_memory: bool = False
    lesion_recurrence: bool = False

    def to_dict(self):
        return asdict(self)


class Minicolumn(nn.Module):
    def __init__(self, cfg: MCConfig):
        super().__init__()
        self.cfg = c = cfg
        dz = c.d_in + c.d_h
        if c.mem != "none":
            self.W_K = nn.Linear(dz, c.d_k, bias=False)
            self.W_V = nn.Linear(dz, c.d_v, bias=False)
            self.W_Q = nn.Linear(dz, c.d_k, bias=False)
            if c.gate == "learned":
                self.w_g = nn.Linear(dz, 1)
                nn.init.zeros_(self.w_g.weight)
                nn.init.constant_(self.w_g.bias, 2.0)  # start mostly-writing
        d_r = c.d_v if c.mem != "none" else 0
        if c.d_h > 0:
            self.A = nn.Linear(c.d_h, c.d_h, bias=False)
            nn.init.orthogonal_(self.A.weight, gain=0.9)
            self.C = nn.Linear(c.d_in, c.d_h)
            self.D = nn.Linear(d_r, c.d_h, bias=False) if d_r else None
            # multi-timescale leak: a = 1/tau, tau log-spaced in [tau_min, tau_max]
            taus = torch.logspace(math.log10(c.tau_min), math.log10(c.tau_max), c.d_h)
            a = (1.0 / taus).clamp(1e-4, 1 - 1e-4)
            self.alpha = nn.Parameter(torch.log(a / (1 - a)))
        self.W_O = nn.Linear(c.d_h + d_r, c.n_out)

    # ------------------------------------------------------------------ helpers
    def init_state(self, B: int, dtype=torch.float32):
        c = self.cfg
        h = torch.zeros(B, c.d_h, dtype=dtype) if c.d_h else None
        if c.mem in ("hebbian", "delta"):
            M = torch.zeros(B, c.d_v, c.d_k, dtype=dtype)
        elif c.mem == "attn":
            M = []
        else:
            M = None
        return h, M

    def _proj(self, z):
        c = self.cfg
        k, v, q = self.W_K(z), self.W_V(z), self.W_Q(z)
        if c.mem in ("delta", "attn"):
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        g = torch.sigmoid(self.w_g(z)) if c.gate == "learned" else torch.ones(z.shape[0], 1, dtype=z.dtype)
        return k, v, q, g

    def _read(self, M, q):
        c = self.cfg
        if c.mem in ("hebbian", "delta"):
            return torch.bmm(M, q.unsqueeze(-1)).squeeze(-1)
        if c.mem == "attn":
            if not M:
                return torch.zeros(q.shape[0], c.d_v, dtype=q.dtype)
            K = torch.stack([m[0] for m in M], 1)  # B, n, d_k
            V = torch.stack([m[1] for m in M], 1)
            G = torch.stack([m[2] for m in M], 1)  # B, n, 1
            logits = c.attn_beta * torch.bmm(K, q.unsqueeze(-1)) + torch.log(G + 1e-6)
            a = torch.softmax(logits, dim=1)
            return (a * V).sum(1)
        raise ValueError(c.mem)

    def _write(self, M, k, v, g):
        c = self.cfg
        s = c.eta * g.unsqueeze(-1)  # B,1,1
        if c.mem == "hebbian":
            return c.lam * M + s * v.unsqueeze(-1) * k.unsqueeze(1)
        if c.mem == "delta":
            pred = torch.bmm(M, k.unsqueeze(-1)).squeeze(-1)
            return c.lam * M + s * (v - pred).unsqueeze(-1) * k.unsqueeze(1)
        if c.mem == "attn":
            return M + [(k, v, g)]
        raise ValueError(c.mem)

    # ------------------------------------------------------------------ forward
    def step(self, x, h, M):
        c = self.cfg
        z = torch.cat([x, h], -1) if c.d_h else x
        r = None
        if c.mem != "none":
            k, v, q, g = self._proj(z)
            r = self._read(M, q)
            if c.lesion_memory:
                r = torch.zeros_like(r)
            M = self._write(M, k, v, g)
        if c.d_h:
            pre = self.C(x)
            if not c.lesion_recurrence:
                pre = pre + self.A(h)
            if r is not None and self.D is not None:
                pre = pre + self.D(r)
            a = torch.sigmoid(self.alpha)
            h = (1 - a) * h + a * torch.tanh(pre)
        return h, M, r

    def forward(self, x):
        """x: (B, T, D_in) -> logits (B, n_out) read after the final step."""
        B, T, _ = x.shape
        h, M = self.init_state(B, x.dtype)
        r = None
        for t in range(T):
            h, M, r = self.step(x[:, t], h, M)
        parts = []
        if self.cfg.d_h:
            parts.append(h)
        if r is not None:
            parts.append(r)
        return self.W_O(torch.cat(parts, -1))


class GRUBaseline(nn.Module):
    def __init__(self, d_in: int, d_h: int, n_out: int):
        super().__init__()
        self.gru = nn.GRU(d_in, d_h, batch_first=True)
        self.W_O = nn.Linear(d_h, n_out)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.W_O(out[:, -1])


class GRUAttention(nn.Module):
    """GRU whose final state queries softmax attention over projections of every past input:
    a conventional (unbounded, non-fast-weight) attention memory baseline."""

    def __init__(self, d_in: int, d_h: int, d_k: int, n_out: int, beta: float = 8.0):
        super().__init__()
        self.gru = nn.GRU(d_in, d_h, batch_first=True)
        self.W_K = nn.Linear(d_in + d_h, d_k, bias=False)
        self.W_V = nn.Linear(d_in, d_k, bias=False)
        self.W_Q = nn.Linear(d_h + d_in, d_k, bias=False)
        self.W_O = nn.Linear(d_h + d_k, n_out)
        self.beta = beta

    def forward(self, x):
        out, _ = self.gru(x)  # B,T,H
        h_prev = torch.cat([torch.zeros_like(out[:, :1]), out[:, :-1]], 1)
        K = self.W_K(torch.cat([x, h_prev], -1))
        K = K / (K.norm(dim=-1, keepdim=True) + 1e-6)
        V = self.W_V(x)
        q = self.W_Q(torch.cat([out[:, -1], x[:, -1]], -1))
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        a = torch.softmax(self.beta * torch.einsum("btk,bk->bt", K[:, :-1], q), -1)
        r = torch.einsum("bt,btk->bk", a, V[:, :-1])
        return self.W_O(torch.cat([out[:, -1], r], -1))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
