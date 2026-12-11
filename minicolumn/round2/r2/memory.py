"""Round-2 bounded memories with one interface, batched and differentiable (torch, CPU).

Every memory exposes
    init(B, dtype)        -> state (a dict of tensors)
    read(state, q)        -> (r, info)      info: dict for instrumentation (attention etc.)
    write(state, k, v, g) -> state
    state_floats()        -> persistent floats per column (the budget that is matched)

Kinds
  slots      bounded softmax key-value attention over n slots
             replacement: 'fifo' | 'weakest' (overwrite the slot with the smallest retained
             write weight; weights decay by `lam` per step) | 'gated' (advance only when g > 0.5)
  hardnn     same storage; forward reads the single best-matching slot, backward uses the
             softmax read (straight-through estimator)
  hebbian    matrix memory  M <- lam M + g v k^T
  delta      matrix memory  M <- lam M + g (v - M k) k^T, unit keys
  hybrid     n_s 'weakest' slots + a compressed delta matrix over a lower-dim key; both written
             every step; r = a_s r_slots + a_m r_matrix (learned a_s, a_m)
  slots + policy 'skip_st'   (R2-08) weakest-slot eviction, but the write itself can be SKIPPED:
             forward w = 1[g > 0.5] (exact replace or exact skip), backward dw/dg = 1
             (straight-through), so the gate learns when not to spend a slot. Same state.
  slots + policy 'skip_soft' (R2-08) slot <- (1-g) slot + g new, G <- (1-g) G + g (continuous blend)
  unbounded  slots with n = T_max and FIFO (never evicts within an episode): unrestricted attention

NB: sharpening the read of a matrix memory (e.g. a nonlinearity on M q) is NOT equivalent to
sharpening attention over keys: M q = sum_j v_j (k_j . q) has already summed the items, so any
function applied afterwards sees only the superposition. Slot memories keep items separate until
the read. (FORMAL-MODELS-R2.md, P7.)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _unit(x, eps=1e-6):
    return x / (x.norm(dim=-1, keepdim=True) + eps)


class SlotMemory(nn.Module):
    def __init__(self, n: int, d_k: int, d_v: int, policy: str = "weakest", beta: float = 8.0,
                 hard: bool = False, lam: float = 0.98):
        super().__init__()
        assert policy in ("fifo", "weakest", "gated", "skip_st", "skip_soft")
        self.n, self.d_k, self.d_v, self.policy, self.hard, self.lam = n, d_k, d_v, policy, hard, lam
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta)))

    def state_floats(self):
        return self.n * (self.d_k + self.d_v)

    def init(self, B, dtype=torch.float32):
        return {"K": torch.zeros(B, self.n, self.d_k, dtype=dtype),
                "V": torch.zeros(B, self.n, self.d_v, dtype=dtype),
                "G": torch.zeros(B, self.n, dtype=dtype),       # retained write weight (0 = empty)
                "ptr": torch.zeros(B, dtype=torch.long)}

    def attention(self, st, q, extra_bias=None):
        q = _unit(q)
        G = st["G"]
        bias = torch.where(G > 0, torch.log(G.clamp_min(1e-6)), torch.full_like(G, -1e9))  # empty slots excluded
        logits = self.log_beta.exp() * torch.einsum("bnk,bk->bn", st["K"], q) + bias
        if extra_bias is not None:
            logits = logits + extra_bias
        return torch.softmax(logits, -1), logits

    def read(self, st, q, extra_bias=None):
        a, logits = self.attention(st, q, extra_bias)
        r_soft = torch.einsum("bn,bnv->bv", a, st["V"])
        if not self.hard:
            return r_soft, {"attn": a}
        idx = logits.argmax(-1)
        r_hard = st["V"][torch.arange(len(idx)), idx]
        return r_soft + (r_hard - r_soft).detach(), {"attn": a, "argmax": idx}

    def write(self, st, k, v, g):
        B = k.shape[0]
        g = g.reshape(B)
        k = _unit(k)
        if self.policy in ("skip_st", "skip_soft"):  # R2-08: skippable weakest-slot write
            G = st["G"] * self.lam
            slot = G.argmin(-1)
            w = ((g > 0.5).to(k.dtype) + g - g.detach()) if self.policy == "skip_st" else g
            u = torch.nn.functional.one_hot(slot, self.n).to(k.dtype) * w[:, None]
            K = st["K"] * (1 - u)[..., None] + u[..., None] * k[:, None, :]
            V = st["V"] * (1 - u)[..., None] + u[..., None] * v[:, None, :]
            Gn = G * (1 - u) + u * (g[:, None] if self.policy == "skip_st" else 1.0)
            return {"K": K, "V": V, "G": Gn, "ptr": st["ptr"] + (w.detach() > 0.5).long()}
        G = st["G"] * (self.lam if self.policy == "weakest" else 1.0)
        if self.policy == "weakest":
            slot = G.argmin(-1)
            do = torch.ones(B, dtype=torch.bool)
        elif self.policy == "fifo":
            slot = st["ptr"] % self.n
            do = torch.ones(B, dtype=torch.bool)
        else:  # gated
            slot = st["ptr"] % self.n
            do = g.detach() > 0.5
        onehot = torch.nn.functional.one_hot(slot, self.n).to(k.dtype) * do[:, None].to(k.dtype)
        keep = 1 - onehot
        K = st["K"] * keep[..., None] + onehot[..., None] * k[:, None, :]
        V = st["V"] * keep[..., None] + onehot[..., None] * v[:, None, :]
        G = G * keep + onehot * g[:, None]
        ptr = st["ptr"] + do.long()
        return {"K": K, "V": V, "G": G, "ptr": ptr}


class MatrixMemory(nn.Module):
    def __init__(self, d_k: int, d_v: int, rule: str = "delta", lam_init: float = 0.999, learn_lam: bool = True):
        super().__init__()
        assert rule in ("hebbian", "delta")
        self.d_k, self.d_v, self.rule = d_k, d_v, rule
        p = math.log(lam_init / (1 - lam_init))
        self.lam_logit = nn.Parameter(torch.tensor(p), requires_grad=learn_lam)

    def state_floats(self):
        return self.d_k * self.d_v

    def init(self, B, dtype=torch.float32):
        return {"M": torch.zeros(B, self.d_v, self.d_k, dtype=dtype)}

    def _key(self, k):
        return _unit(k) if self.rule == "delta" else k

    def read(self, st, q):
        return torch.einsum("bvk,bk->bv", st["M"], self._key(q)), {}

    def write(self, st, k, v, g):
        k = self._key(k)
        lam = torch.sigmoid(self.lam_logit)
        s = g.reshape(-1, 1, 1)
        M = st["M"]
        if self.rule == "hebbian":
            M = lam * M + s * v[:, :, None] * k[:, None, :]
        else:
            pred = torch.einsum("bvk,bk->bv", M, k)
            M = lam * M + s * (v - pred)[:, :, None] * k[:, None, :]
        return {"M": M}


class HybridMemory(nn.Module):
    """n_s explicit slots + a delta matrix over a d_km-dim projection of the key."""

    def __init__(self, n_s: int, d_k: int, d_v: int, d_km: int):
        super().__init__()
        self.slots = SlotMemory(n_s, d_k, d_v, policy="weakest")
        self.P = nn.Linear(d_k, d_km, bias=False)
        self.mat = MatrixMemory(d_km, d_v, "delta")
        self.a = nn.Parameter(torch.tensor([1.0, 1.0]))

    def state_floats(self):
        return self.slots.state_floats() + self.mat.state_floats()

    def init(self, B, dtype=torch.float32):
        return {"s": self.slots.init(B, dtype), "m": self.mat.init(B, dtype)}

    def read(self, st, q):
        rs, info = self.slots.read(st["s"], q)
        rm, _ = self.mat.read(st["m"], self.P(q))
        return self.a[0] * rs + self.a[1] * rm, {**info, "r_slots": rs, "r_matrix": rm}

    def write(self, st, k, v, g):
        return {"s": self.slots.write(st["s"], k, v, g), "m": self.mat.write(st["m"], self.P(k), v, g)}


def make_memory(kind: str, d: int, T_max: int = 64, policy: str = "weakest"):
    """Budget-matched constructors: every bounded kind holds ~d*d persistent floats."""
    if kind == "slots":
        return SlotMemory(max(1, d // 2), d, d, policy=policy)
    if kind == "hardnn":
        return SlotMemory(max(1, d // 2), d, d, policy=policy, hard=True)
    if kind == "hebbian":
        return MatrixMemory(d, d, "hebbian")
    if kind == "delta":
        return MatrixMemory(d, d, "delta")
    if kind == "hybrid":
        return HybridMemory(max(1, d // 4), d, d, max(1, d // 2))
    if kind == "unbounded":
        return SlotMemory(T_max, d, d, policy="fifo")
    raise ValueError(kind)


def ops_per_tick(kind: str, d: int, n: int | None = None, T: int | None = None) -> dict:
    """Analytic multiply-adds x2 for the memory read+write only, and persistent bytes touched
    (bf16, 2 B/float) per tick. Projections are identical across kinds and excluded."""
    if kind in ("slots", "hardnn", "unbounded"):
        n = n if n is not None else (T if kind == "unbounded" else d // 2)
        flops = 2 * n * d + 2 * n * d + 3 * n  # scores, weighted sum, softmax
        touched = 2 * (n * 2 * d) + 2 * (2 * d)  # read all slots, write one slot
        floats = n * 2 * d
    elif kind in ("hebbian", "delta"):
        flops = 2 * d * d + (4 if kind == "delta" else 2) * d * d
        touched = 2 * d * d * 2  # read M and write M
        floats = d * d
    elif kind == "hybrid":
        ns, dkm = d // 4, d // 2
        flops = 4 * ns * d + 3 * ns + 2 * d * dkm + 2 * dkm * d + 4 * dkm * d
        touched = 2 * (ns * 2 * d) + 4 * d + 2 * dkm * d * 2
        floats = ns * 2 * d + dkm * d
    else:
        raise ValueError(kind)
    return {"flops": flops, "bytes_touched_bf16": touched, "persistent_floats": floats}
