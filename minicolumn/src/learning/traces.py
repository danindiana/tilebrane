"""Forward-only eligibility traces for a memory-only Hebbian minicolumn.

Model (Minicolumn with mem='hebbian', d_h=0, gate='learned'), episode x_1..x_T, query at T:
    k_t = W_K x_t,  v_t = W_V x_t,  g_t = sigmoid(w_g.x_t + b_g),  q = W_Q x_T
    M_T = sum_{t<T} lam^{T-1-t} eta g_t v_t k_t^T          (read happens before the step-T write)
    r   = M_T q,   y = W_O r + b_O

Because r is BILINEAR in (v_t, k_t) and linear in g_t, the exact gradient of any loss L(y) w.r.t.
the write-side parameters factorises through running sums that a column can keep online:

    E_V = sum c_t g_t k_t x_t^T        (d_k x D)     dL/dW_V = delta_r (q^T E_V)
    E_K = sum c_t g_t v_t x_t^T        (d_v x D)     dL/dW_K = q (delta_r^T E_K)
    E_G = sum c_t g_t(1-g_t) (v_t k_t^T) (x) [x_t;1]  (d_v x d_k x (D+1))
                                                      dL/d[w_g;b_g] = delta_r^T E_G q
    with c_t = eta lam^{T-1-t}, implemented by decaying every trace by lam per step.

and dL/dW_Q = (M_T^T delta_r) x_T^T uses only the column's own state. This is an exact gradient
(Proposition P3 in FORMAL-MODELS.md), checked against autograd in tests/test_traces.py. It is NOT
exact for the delta rule (M_T then depends on earlier keys through M k) or when h feeds the keys.

delta_r is the error delivered to the column: W_O^T (p - y) ('transport') or B (p - y) with a
fixed random B ('dfa').
"""
from __future__ import annotations

import torch


@torch.no_grad()
def hebbian_trace_grads(model, x: torch.Tensor, y: torch.Tensor, feedback: str = "transport", B_fb=None):
    """Return ({param_name: grad}, logits) for a batch; grads are batch means of CE loss grads."""
    c = model.cfg
    assert c.mem == "hebbian" and c.d_h == 0 and c.gate == "learned"
    Bsz, T, D = x.shape
    dt = x.dtype
    WK, WV, WQ = model.W_K.weight, model.W_V.weight, model.W_Q.weight
    wg, bg = model.w_g.weight.squeeze(0), model.w_g.bias
    M = torch.zeros(Bsz, c.d_v, c.d_k, dtype=dt)
    E_V = torch.zeros(Bsz, c.d_k, D, dtype=dt)
    E_K = torch.zeros(Bsz, c.d_v, D, dtype=dt)
    E_G = torch.zeros(Bsz, c.d_v, c.d_k, D + 1, dtype=dt)
    for t in range(T - 1):
        xt = x[:, t]
        k, v = xt @ WK.T, xt @ WV.T
        g = torch.sigmoid(xt @ wg + bg)  # B
        gp = g * (1 - g)
        x1 = torch.cat([xt, torch.ones(Bsz, 1, dtype=dt)], -1)
        s = c.eta * g
        M = c.lam * M + s[:, None, None] * v[:, :, None] * k[:, None, :]
        E_V = c.lam * E_V + s[:, None, None] * k[:, :, None] * xt[:, None, :]
        E_K = c.lam * E_K + s[:, None, None] * v[:, :, None] * xt[:, None, :]
        E_G = c.lam * E_G + (c.eta * gp)[:, None, None, None] * (v[:, :, None] * k[:, None, :])[..., None] * x1[:, None, None, :]
    xT = x[:, T - 1]
    q = xT @ WQ.T
    r = torch.bmm(M, q[:, :, None]).squeeze(-1)
    logits = model.W_O(r)
    p = torch.softmax(logits, -1)
    err = p.clone()
    err[torch.arange(Bsz), y] -= 1.0
    err = err / Bsz  # mean-reduced CE
    if feedback == "transport":
        d_r = err @ model.W_O.weight  # B, d_v
    elif feedback == "dfa":
        d_r = err @ B_fb  # B_fb: (n_out, d_v)
    else:
        raise ValueError(feedback)
    grads = {
        "W_O.weight": err.T @ r,
        "W_O.bias": err.sum(0),
        "W_Q.weight": torch.einsum("bk,bd->kd", torch.einsum("bvk,bv->bk", M, d_r), xT),
        "W_V.weight": torch.einsum("bv,bd->vd", d_r, torch.einsum("bk,bkd->bd", q, E_V)),
        "W_K.weight": torch.einsum("bk,bd->kd", q, torch.einsum("bv,bvd->bd", d_r, E_K)),
    }
    gw = torch.einsum("bv,bk,bvkd->bd", d_r, q, E_G).sum(0)
    grads["w_g.weight"] = gw[:D].unsqueeze(0)
    grads["w_g.bias"] = gw[D:]
    return grads, logits


def apply_grads(model, grads):
    named = dict(model.named_parameters())
    for name, g in grads.items():
        p = named[name]
        p.grad = g.to(p.dtype).reshape(p.shape).clone()
