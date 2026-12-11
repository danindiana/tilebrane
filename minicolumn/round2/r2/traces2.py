"""R2-05 — forward-local gradient compression for the memory-only minicolumn.

Reference: the round-1 exact Hebbian traces (src/learning/traces.py, Proposition P3) are kept
unchanged and re-implemented here in a general form; tests assert the two agree.

Model: round-1 Minicolumn(mem in {hebbian, delta}, d_h=0, gate='learned').

Which parameter dependencies each mode covers
---------------------------------------------
| mode       | W_O | W_Q          | W_V            | W_K            | gate w_g,b_g                   | trace floats            |
| exact      | ex  | ex           | ex (E_V)       | ex (E_K)       | ex (E_G, d_v d_k (D+1))        | dD + dD + d^2(D+1)      |
| no_gate    | ex  | ex           | ex             | ex             | 0  (gate frozen at its init)   | 2dD                     |
| meanx      | ex  | ex           | ex             | ex             | approx: E_G ~ E_vk (x) xbar    | 2dD + d^2 + D + 2       |
| sketch_r   | ex  | ex           | ex             | ex             | unbiased over R: R^T(d E_G^R q)| 2dD + d^2 r             |
for the HEBBIAN column ('ex' = exact, P3). For the DELTA column every entry is an approximation:
the traces use the written vector u_t = v_t - M_t k_t in place of v_t, ignore the dependence of
later writes on earlier keys through M_t k_t, and ignore the key/query normalisation Jacobians.
"""
from __future__ import annotations

import torch


def trace_floats(mode: str, d_k: int, d_v: int, D: int, r: int = 0) -> int:
    base = d_k * D + d_v * D
    return {"exact": base + d_v * d_k * (D + 1), "no_gate": base, "meanx": base + d_v * d_k + D + 2,
            "sketch": base + d_v * d_k * r}[mode]


@torch.no_grad()
def trace_grads(model, x, y, mode: str = "exact", r: int = 4, gen: torch.Generator | None = None):
    c = model.cfg
    assert c.d_h == 0 and c.gate == "learned" and c.mem in ("hebbian", "delta")
    delta = c.mem == "delta"
    Bsz, T, D = x.shape
    dt = x.dtype
    WK, WV, WQ = model.W_K.weight, model.W_V.weight, model.W_Q.weight
    wg, bg = model.w_g.weight.squeeze(0), model.w_g.bias
    M = torch.zeros(Bsz, c.d_v, c.d_k, dtype=dt)
    E_V = torch.zeros(Bsz, c.d_k, D, dtype=dt)
    E_K = torch.zeros(Bsz, c.d_v, D, dtype=dt)
    if mode == "exact":
        E_G = torch.zeros(Bsz, c.d_v, c.d_k, D + 1, dtype=dt)
    elif mode == "meanx":
        E_vk = torch.zeros(Bsz, c.d_v, c.d_k, dtype=dt)
        e_x = torch.zeros(Bsz, D + 1, dtype=dt)
        s = torch.zeros(Bsz, dtype=dt)
    elif mode == "sketch":
        R = torch.randn(r, D + 1, generator=gen, dtype=dt) / r ** 0.5  # E[R^T R] = I
        E_GR = torch.zeros(Bsz, c.d_v, c.d_k, r, dtype=dt)
    lam = c.lam
    for t in range(T - 1):
        xt = x[:, t]
        k, v = xt @ WK.T, xt @ WV.T
        if delta:
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        g = torch.sigmoid(xt @ wg + bg)
        gp = g * (1 - g)
        x1 = torch.cat([xt, torch.ones(Bsz, 1, dtype=dt)], -1)
        u = v - torch.einsum("bvk,bk->bv", M, k) if delta else v  # vector actually written
        sw = c.eta * g
        M = lam * M + sw[:, None, None] * u[:, :, None] * k[:, None, :]
        E_V = lam * E_V + sw[:, None, None] * k[:, :, None] * xt[:, None, :]
        E_K = lam * E_K + sw[:, None, None] * u[:, :, None] * xt[:, None, :]
        uk = u[:, :, None] * k[:, None, :]
        if mode == "exact":
            E_G = lam * E_G + (c.eta * gp)[:, None, None, None] * uk[..., None] * x1[:, None, None, :]
        elif mode == "meanx":
            E_vk = lam * E_vk + (c.eta * gp)[:, None, None] * uk
            e_x = lam * e_x + (c.eta * gp)[:, None] * x1
            s = lam * s + c.eta * gp
        elif mode == "sketch":
            E_GR = lam * E_GR + (c.eta * gp)[:, None, None, None] * uk[..., None] * (x1 @ R.T)[:, None, None, :]
    xT = x[:, T - 1]
    q = xT @ WQ.T
    if delta:
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    rr = torch.einsum("bvk,bk->bv", M, q)
    logits = model.W_O(rr)
    e = torch.softmax(logits, -1)
    e[torch.arange(Bsz), y] -= 1.0
    e = e / Bsz
    d_r = e @ model.W_O.weight
    grads = {"W_O.weight": e.T @ rr, "W_O.bias": e.sum(0),
             "W_Q.weight": torch.einsum("bk,bd->kd", torch.einsum("bvk,bv->bk", M, d_r), xT),
             "W_V.weight": torch.einsum("bv,bd->vd", d_r, torch.einsum("bk,bkd->bd", q, E_V)),
             "W_K.weight": torch.einsum("bk,bd->kd", q, torch.einsum("bv,bvd->bd", d_r, E_K))}
    if mode == "exact":
        gw = torch.einsum("bv,bk,bvkd->bd", d_r, q, E_G).sum(0)
    elif mode == "meanx":
        gw = (torch.einsum("bv,bk,bvk->b", d_r, q, E_vk)[:, None] * e_x / (s[:, None] + 1e-12)).sum(0)
    elif mode == "sketch":
        gw = (torch.einsum("bv,bk,bvkr->br", d_r, q, E_GR) @ R).sum(0)
    else:
        gw = torch.zeros(D + 1, dtype=dt)
    grads["w_g.weight"], grads["w_g.bias"] = gw[:D].unsqueeze(0), gw[D:]
    return grads, logits
