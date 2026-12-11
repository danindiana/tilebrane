"""R2-05 fixtures: the general trace implementation reproduces the round-1 exact reference
(itself verified against autograd), and the documented approximations behave as stated."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from round2.r2.tasks2 import Assoc2, assoc2_batch  # noqa: E402
from round2.r2.traces2 import trace_grads  # noqa: E402
from src.learning.traces import hebbian_trace_grads  # noqa: E402
from src.primitives.minicolumn import MCConfig, Minicolumn  # noqa: E402


def setup(mem="hebbian", lam=0.9):
    torch.manual_seed(9101)
    tc = Assoc2(P=4, irrelevant=2, delay=1)
    x, y, _ = assoc2_batch(tc, 6, np.random.default_rng(9102), dtype=torch.float64)
    m = Minicolumn(MCConfig(d_in=tc.D, n_out=tc.K, d_k=12, d_v=10, mem=mem, gate="learned", lam=lam, eta=0.7)).double()
    with torch.no_grad():
        m.w_g.weight.normal_(0, 0.3)
    return m, x, y


def autograd(m, x, y):
    m.zero_grad()
    F.cross_entropy(m(x), y).backward()
    return {n: p.grad.clone() for n, p in m.named_parameters()}


def test_exact_equals_round1_reference_and_autograd():
    m, x, y = setup()
    g2, _ = trace_grads(m, x, y, "exact")
    g1, _ = hebbian_trace_grads(m, x, y)
    ga = autograd(m, x, y)
    for n in ga:
        torch.testing.assert_close(g2[n].reshape(ga[n].shape), g1[n].reshape(ga[n].shape), rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(g2[n].reshape(ga[n].shape), ga[n], rtol=1e-9, atol=1e-12)


def test_non_gate_parameters_exact_in_every_mode():
    m, x, y = setup()
    ga = autograd(m, x, y)
    for mode in ("no_gate", "meanx", "sketch"):
        g, _ = trace_grads(m, x, y, mode, r=4, gen=torch.Generator().manual_seed(0))
        for n in ("W_O.weight", "W_Q.weight", "W_V.weight", "W_K.weight"):
            torch.testing.assert_close(g[n].reshape(ga[n].shape), ga[n], rtol=1e-9, atol=1e-12)


def test_sketch_unbiased_for_gate_gradient():
    m, x, y = setup()
    ga = autograd(m, x, y)["w_g.weight"]
    gen = torch.Generator().manual_seed(1)
    acc = torch.zeros_like(ga)
    n = 800
    for _ in range(n):
        acc += trace_grads(m, x, y, "sketch", r=4, gen=gen)[0]["w_g.weight"].reshape(ga.shape)
    cos = F.cosine_similarity((acc / n).flatten(), ga.flatten(), dim=0)
    assert cos > 0.95


def test_delta_traces_are_approximate():
    m, x, y = setup(mem="delta")
    ga = autograd(m, x, y)
    g, _ = trace_grads(m, x, y, "exact")
    torch.testing.assert_close(g["W_O.weight"].reshape(ga["W_O.weight"].shape), ga["W_O.weight"], rtol=1e-6, atol=1e-9)
    assert not torch.allclose(g["W_K.weight"].reshape(ga["W_K.weight"].shape), ga["W_K.weight"], atol=1e-6)
