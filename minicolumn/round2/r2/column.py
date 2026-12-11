"""Round-2 minicolumn with a pluggable memory, explicit lesions and instrumentation hooks.

    z  = [x ; h]
    k, v, q = W_K z, W_V z, W_Q z ;  g = sigmoid(w_g . z + b_g)
    r  = read(mem, q)              (read before write)
    mem = write(mem, k, v, g)
    h' = (1 - a) * h + a * tanh(C x + D r + [A h] + b),   a = sigmoid(alpha), log-spaced init
    y  = W_O [h ; r]  at the final step

Lesions (test-time switches; all default off):
  cross      : remove A h (cross-unit recurrence) - the R1 'lesion_recurrence'
  leak       : remove (1 - a) * h (per-unit self-retention) but keep A h
  retention  : h_prev := 0 at the start of every step (no temporal state retention at all)
  memory     : r := 0
  no_A (construction-time): the model has no A at all (trained without cross-unit recurrence)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .memory import make_memory


class Column2(nn.Module):
    def __init__(self, d_in: int, n_out: int, mem: str = "delta", d: int = 32, d_h: int = 32,
                 use_A: bool = True, T_max: int = 64, policy: str = "weakest", tau_max: float = 32.0,
                 cand: bool = False):
        super().__init__()
        self.d_in, self.n_out, self.mem_kind, self.d, self.d_h, self.use_A = d_in, n_out, mem, d, d_h, use_A
        dz = d_in + d_h
        self.has_mem = mem != "none"
        if self.has_mem:
            self.mem = make_memory(mem, d, T_max=T_max, policy=policy)
            self.W_K = nn.Linear(dz, d, bias=False)
            self.W_V = nn.Linear(dz, d, bias=False)
            self.W_Q = nn.Linear(dz, d, bias=False)
            self.w_g = nn.Linear(dz, 1)
            nn.init.zeros_(self.w_g.weight)
            nn.init.constant_(self.w_g.bias, 2.0)
        self.cand = cand
        if cand:  # explicit candidate register over slots (diagnostic, R2-03)
            assert mem in ("slots", "hardnn", "unbounded")
            self.w_c = nn.Linear(dz, 1)
            nn.init.zeros_(self.w_c.weight)
            nn.init.constant_(self.w_c.bias, -2.0)
            self.cand_scale = nn.Parameter(torch.tensor(1.0))
        d_r = d if self.has_mem else 0
        if d_h:
            self.C = nn.Linear(d_in, d_h)
            self.D = nn.Linear(d_r, d_h, bias=False) if d_r else None
            self.A = nn.Linear(d_h, d_h, bias=False) if use_A else None
            if self.A is not None:
                nn.init.orthogonal_(self.A.weight, gain=0.9)
            taus = torch.logspace(0, math.log10(tau_max), d_h)
            a = (1.0 / taus).clamp(1e-4, 1 - 1e-4)
            self.alpha = nn.Parameter(torch.log(a / (1 - a)))
        self.W_O = nn.Linear(d_h + d_r, n_out)
        self.lesions = set()

    def persistent_floats(self):
        return (self.mem.state_floats() if self.has_mem else 0) + self.d_h + (self.mem.n if self.cand else 0)

    def forward(self, x, record_steps=None, override=None):
        """record_steps: iterable of step indices -> returns (logits, records) where records[t]
        holds h (after step t), memory state (after step t), r and read info at step t.
        override: optional callable(t, h, mem_state) -> (h, mem_state) applied BEFORE step t."""
        B, T, _ = x.shape
        if self.mem_kind == "unbounded":  # unrestricted attention: one slot per time step of THIS input
            self.mem.n = T
        h = torch.zeros(B, self.d_h, dtype=x.dtype) if self.d_h else None
        st = self.mem.init(B, x.dtype) if self.has_mem else None
        cand = torch.full((B, self.mem.n), 1.0 / self.mem.n, dtype=x.dtype) if self.cand else None
        rec = {}
        r = None
        for t in range(T):
            if override is not None:
                h, st = override(t, h, st)
            xt = x[:, t]
            if "retention" in self.lesions and h is not None:
                h = torch.zeros_like(h)
            z = torch.cat([xt, h], -1) if self.d_h else xt
            info = {}
            if self.has_mem:
                k, v, q = self.W_K(z), self.W_V(z), self.W_Q(z)
                g = torch.sigmoid(self.w_g(z))
                if self.cand:
                    bias = torch.nn.functional.softplus(self.cand_scale) * torch.log(cand + 1e-3)
                    r, info = self.mem.read(st, q, extra_bias=bias)
                    gam = torch.sigmoid(self.w_c(z))
                    cand = (1 - gam) * cand + gam * info["attn"]
                    info = {**info, "cand": cand}
                else:
                    r, info = self.mem.read(st, q)
                if "memory" in self.lesions:
                    r = torch.zeros_like(r)
                st = self.mem.write(st, k, v, g)
                info = {**info, "g": g, "q": q, "k": k}
            if self.d_h:
                pre = self.C(xt)
                if self.D is not None:
                    pre = pre + self.D(r)
                if self.A is not None and "cross" not in self.lesions:
                    pre = pre + self.A(h)
                a = torch.sigmoid(self.alpha)
                keep = torch.zeros_like(h) if "leak" in self.lesions else (1 - a) * h
                h = keep + a * torch.tanh(pre)
            if record_steps is not None and t in record_steps:
                rec[t] = {"h": None if h is None else h.detach(), "mem": _detach(st), "r": None if r is None else r.detach(),
                          "info": {k_: (v_.detach() if torch.is_tensor(v_) else v_) for k_, v_ in info.items()}}
        parts = ([h] if self.d_h else []) + ([r] if r is not None else [])
        logits = self.W_O(torch.cat(parts, -1))
        return (logits, rec) if record_steps is not None else logits


def _detach(st):
    if st is None:
        return None
    if torch.is_tensor(st):
        return st.detach()
    return {k: _detach(v) for k, v in st.items()}


class RecurrentOnly(Column2):
    """Leaky diagonal recurrent memory of S floats (no A, no fast memory): the 'recurrent memory'
    arm of the matched-resource comparison."""

    def __init__(self, d_in, n_out, S):
        super().__init__(d_in, n_out, mem="none", d_h=S, use_A=False, tau_max=64.0)
