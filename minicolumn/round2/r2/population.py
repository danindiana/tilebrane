"""R2-06 — vectorised population of N minicolumns with restricted, delayed communication.

Column i at tick t receives z_i = [x_i(t) ; inbox_i(t) ; h_i] where x_i is ITS OWN sensory input
(zero unless the task routes input to it) and inbox_i is computed from the messages
o_j(t-1) = W_msg_j [h_j ; r_j] of the previous tick (one tick per hop).
Routing:
  none     inbox = 0
  oracle   fixed task-aware edges (given by the caller), one learned m x m map per edge
  local    ring neighbours i-1, i+1, one learned map per edge
  learned  content-based routing: inbox_i = B_i sum_j softmax_j(q_i . key_j) o_j over all j != i
           (full connectivity, but one aggregated m-float message per tick)
Only column `port` has a readout. Memory per column: 'slots' (d/2 slots, weakest-replacement,
softmax read) or 'delta' (d x d). No cross-unit matrix A (leaky diagonal state only).
Test-time switches: lesion_comm (inbox = 0), permute_messages (messages shuffled across the
batch every tick, i.e. delivered from a different episode).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


class Population(nn.Module):
    def __init__(self, N, D, K, d=16, d_h=16, m=16, mem="slots", routing="local", edges=None, port=0):
        super().__init__()
        self.N, self.D, self.K, self.d, self.d_h, self.m = N, D, K, d, d_h, m
        self.mem, self.routing, self.port = mem, routing, port
        self.n_slots = max(1, d // 2)
        dz = D + m + d_h

        def P(*shape, scale=None):
            w = torch.randn(N, *shape) * (scale if scale is not None else 1 / math.sqrt(shape[-1]))
            return nn.Parameter(w)

        self.W_K, self.W_V, self.W_Q = P(d, dz), P(d, dz), P(d, dz)
        self.w_g = P(dz, scale=0.0)
        self.b_g = nn.Parameter(torch.full((N,), 2.0))
        self.C = P(d_h, D + m)
        self.b_h = nn.Parameter(torch.zeros(N, d_h))
        self.Dr = P(d_h, d)
        taus = torch.logspace(0, math.log10(32), d_h)
        a = (1 / taus).clamp(1e-4, 1 - 1e-4)
        self.alpha = nn.Parameter(torch.log(a / (1 - a)).repeat(N, 1))
        self.W_msg = P(m, d_h + d)
        self.log_beta = nn.Parameter(torch.full((N,), math.log(8.0)))
        self.lam_logit = nn.Parameter(torch.full((N,), math.log(0.999 / 0.001)))
        if routing == "local":
            self.B_left, self.B_right = P(m, m), P(m, m)
        elif routing == "oracle":
            self.edges = list(edges)
            self.B_edge = nn.Parameter(torch.randn(len(self.edges), m, m) / math.sqrt(m))
        elif routing == "learned":
            self.Wq_r, self.Wk_r, self.B_in = P(m, d_h), P(m, m), P(m, m)
        self.W_O = nn.Linear(d_h + d, K)
        self.lesion_comm = False
        self.permute_messages = False

    def state_floats_per_column(self):
        mem = self.n_slots * 2 * self.d if self.mem == "slots" else self.d * self.d
        return mem + self.d_h

    def message_floats_per_tick(self):
        """Floats delivered per tick across the whole population."""
        if self.routing == "none":
            return 0
        if self.routing == "oracle":
            return len(self.edges) * self.m
        if self.routing == "local":
            return 2 * self.N * self.m
        return self.N * self.m  # learned: one aggregated message per receiver (computed from N-1 senders)

    def _inbox(self, o, h):
        B = o.shape[0]
        if self.routing == "none" or self.lesion_comm:
            return torch.zeros(B, self.N, self.m, dtype=o.dtype)
        if self.permute_messages:
            o = o[torch.randperm(B)]
        if self.routing == "local":
            left, right = o.roll(1, dims=1), o.roll(-1, dims=1)
            return torch.einsum("nij,bnj->bni", self.B_left, left) + torch.einsum("nij,bnj->bni", self.B_right, right)
        if self.routing == "oracle":
            inbox = torch.zeros(B, self.N, self.m, dtype=o.dtype)
            for e, (j, i) in enumerate(self.edges):
                inbox[:, i] = inbox[:, i] + o[:, j] @ self.B_edge[e].T
            return inbox
        q = torch.einsum("nmh,bnh->bnm", self.Wq_r, h)
        k = torch.einsum("nmk,bnk->bnm", self.Wk_r, o)
        s = torch.einsum("bim,bjm->bij", q, k) / math.sqrt(self.m)
        s = s.masked_fill(torch.eye(self.N, dtype=torch.bool), -1e9)
        agg = torch.einsum("bij,bjm->bim", torch.softmax(s, -1), o)
        return torch.einsum("nij,bnj->bni", self.B_in, agg)

    def forward(self, xs, return_trace=False):
        """xs: (B, T, N, D) per-column sensory input. Returns logits of the port column."""
        B, T, N, D = xs.shape
        d, dt = self.d, xs.dtype
        h = torch.zeros(B, N, self.d_h, dtype=dt)
        o = torch.zeros(B, N, self.m, dtype=dt)
        if self.mem == "slots":
            Ks = torch.zeros(B, N, self.n_slots, d, dtype=dt)
            Vs = torch.zeros(B, N, self.n_slots, d, dtype=dt)
            Gs = torch.zeros(B, N, self.n_slots, dtype=dt)
        else:
            M = torch.zeros(B, N, d, d, dtype=dt)
        lam = torch.sigmoid(self.lam_logit)[None, :, None, None]
        r = torch.zeros(B, N, d, dtype=dt)
        for t in range(T):
            inbox = self._inbox(o, h)
            z = torch.cat([xs[:, t], inbox, h], -1)
            k = torch.einsum("ndz,bnz->bnd", self.W_K, z)
            v = torch.einsum("ndz,bnz->bnd", self.W_V, z)
            q = _unit(torch.einsum("ndz,bnz->bnd", self.W_Q, z))
            g = torch.sigmoid(torch.einsum("nz,bnz->bn", self.w_g, z) + self.b_g)
            if self.mem == "slots":
                bias = torch.where(Gs > 0, torch.log(Gs.clamp_min(1e-6)), torch.full_like(Gs, -1e9))
                logit = self.log_beta.exp()[None, :, None] * torch.einsum("bnsd,bnd->bns", Ks, q) + bias
                r = torch.einsum("bns,bnsd->bnd", torch.softmax(logit, -1), Vs)
                Gd = Gs * 0.98
                slot = Gd.argmin(-1)
                oh = torch.nn.functional.one_hot(slot, self.n_slots).to(dt)
                Ks = Ks * (1 - oh)[..., None] + oh[..., None] * _unit(k)[:, :, None]
                Vs = Vs * (1 - oh)[..., None] + oh[..., None] * v[:, :, None]
                Gs = Gd * (1 - oh) + oh * g[..., None]
            else:
                r = torch.einsum("bnvk,bnk->bnv", M, q)
                kn = _unit(k)
                pred = torch.einsum("bnvk,bnk->bnv", M, kn)
                M = lam * M + g[..., None, None] * (v - pred)[..., None] * kn[:, :, None, :]
            pre = torch.einsum("nhx,bnx->bnh", self.C, torch.cat([xs[:, t], inbox], -1)) + \
                torch.einsum("nhd,bnd->bnh", self.Dr, r) + self.b_h
            a = torch.sigmoid(self.alpha)
            h = (1 - a) * h + a * torch.tanh(pre)
            o = torch.einsum("nmx,bnx->bnm", self.W_msg, torch.cat([h, r], -1))
        p = self.port
        return self.W_O(torch.cat([h[:, p], r[:, p]], -1))
