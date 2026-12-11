"""Proposition P3: forward-only traces give the EXACT gradient for the Hebbian memory column."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.learning.traces import hebbian_trace_grads
from src.primitives.minicolumn import MCConfig, Minicolumn
from src.tasks import AssocCfg, assoc_batch
from src.seeds import FIXTURE


@pytest.mark.parametrize("lam", [1.0, 0.8])
def test_trace_grads_equal_autograd(lam):
    torch.manual_seed(FIXTURE[8])
    tc = AssocCfg(P=4, K=8, dk=16, distractors=2, interface="transformed")
    x, y, _ = assoc_batch(tc, 7, np.random.default_rng(FIXTURE[9]), dtype=torch.float64)
    cfg = MCConfig(d_in=tc.D, n_out=tc.K, d_k=12, d_v=10, mem="hebbian", gate="learned", lam=lam, eta=0.7)
    m = Minicolumn(cfg).double()
    with torch.no_grad():  # non-trivial gate so its gradient is exercised
        m.w_g.weight.normal_(0, 0.3)
    grads, logits = hebbian_trace_grads(m, x, y, feedback="transport")
    m.zero_grad()
    out = m(x)
    torch.testing.assert_close(out, logits)
    F.cross_entropy(out, y).backward()
    for name, p in m.named_parameters():
        torch.testing.assert_close(grads[name].reshape(p.shape), p.grad, rtol=1e-9, atol=1e-12, msg=name)


def test_trace_grads_not_exact_for_delta_rule():
    """Sanity: the same trace formulas do NOT give delta-rule gradients (documented limitation)."""
    torch.manual_seed(FIXTURE[8])
    tc = AssocCfg(P=4, K=8, dk=16, distractors=0)
    x, y, _ = assoc_batch(tc, 5, np.random.default_rng(FIXTURE[9]), dtype=torch.float64)
    cfg = MCConfig(d_in=tc.D, n_out=tc.K, d_k=12, d_v=10, mem="hebbian", gate="learned")
    m = Minicolumn(cfg).double()
    grads, _ = hebbian_trace_grads(m, x, y)
    m.cfg.mem = "delta"
    m.zero_grad()
    F.cross_entropy(m(x), y).backward()
    assert not torch.allclose(grads["W_K.weight"], m.W_K.weight.grad, atol=1e-6)
