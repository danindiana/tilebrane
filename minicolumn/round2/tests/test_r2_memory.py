"""Round-2 numerical-correctness fixtures (CPU) against the round-1 float64 reference."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from round2.r2.column import Column2  # noqa: E402
from round2.r2.common import paired  # noqa: E402
from round2.r2.memory import HybridMemory, MatrixMemory, SlotMemory, make_memory  # noqa: E402
from src.reference.memory_ref import MatrixMemory as RefMatrix, SlotMemory as RefSlots  # noqa: E402

FX = 9100


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


@pytest.mark.parametrize("rule", ["hebbian", "delta"])
def test_matrix_matches_reference(rule):
    rng = np.random.default_rng(FX)
    d, P = 8, 12
    K, V, Q = rng.standard_normal((P, d)), rng.standard_normal((P, d)), rng.standard_normal((P, d))
    m = MatrixMemory(d, d, rule, lam_init=0.9).double()
    lam = float(torch.sigmoid(m.lam_logit))
    ref = RefMatrix(d, d, rule, lam=lam)
    st = m.init(1, torch.float64)
    for k, v, q in zip(K, V, Q):
        kk = unit(k) if rule == "delta" else k
        qq = unit(q) if rule == "delta" else q
        r, _ = m.read(st, torch.tensor(q[None]))
        np.testing.assert_allclose(r.detach().numpy()[0], ref.read(qq), atol=1e-5)
        st = m.write(st, torch.tensor(k[None]), torch.tensor(v[None]), torch.ones(1, 1, dtype=torch.float64))
        ref.write(kk, v)


def test_fifo_slots_match_reference():
    rng = np.random.default_rng(FX + 1)
    n, d, beta = 4, 8, 6.0
    K, V = unit(rng.standard_normal((7, d))), rng.standard_normal((7, d))
    m = SlotMemory(n, d, d, policy="fifo", beta=beta).double()
    ref = RefSlots(n, d, d, beta=beta)
    st = m.init(1, torch.float64)
    for k, v in zip(K, V):
        st = m.write(st, torch.tensor(k[None]), torch.tensor(v[None]), torch.ones(1, 1, dtype=torch.float64))
        ref.write(k, v)
        for q in K:
            r, _ = m.read(st, torch.tensor(q[None]))
            np.testing.assert_allclose(r.detach().numpy()[0], ref.read(q), atol=1e-5)


def test_weakest_replacement_evicts_smallest_weight():
    m = SlotMemory(2, 4, 4, policy="weakest", lam=1.0)
    st = m.init(1)
    e = torch.eye(4)
    st = m.write(st, e[0:1], e[0:1], torch.tensor([[0.9]]))
    st = m.write(st, e[1:2], e[1:2], torch.tensor([[0.2]]))
    st = m.write(st, e[2:3], e[2:3], torch.tensor([[0.9]]))  # must replace the g=0.2 item
    keys = st["K"][0].argmax(-1).tolist()
    assert sorted(keys) == [0, 2]


def test_hardnn_forward_is_argmax_value_backward_flows():
    m = SlotMemory(3, 4, 4, policy="fifo", hard=True, beta=1.0)
    st = m.init(1)
    e = torch.eye(4)
    for i in range(3):
        st = m.write(st, e[i:i + 1], 5 * e[i:i + 1], torch.ones(1, 1))
    q = (e[1:2] + 0.1 * e[0:1]).requires_grad_(True)
    r, _ = m.read(st, q)
    torch.testing.assert_close(r.detach(), 5 * e[1:2])
    r.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_budgets_matched():
    d = 32
    floats = {k: make_memory(k, d).state_floats() for k in ("slots", "hardnn", "hebbian", "delta", "hybrid")}
    assert set(floats.values()) == {d * d}, floats


def test_hybrid_reads_are_sum_of_parts():
    torch.manual_seed(FX)
    m = HybridMemory(2, 8, 8, 4)
    st = m.init(3)
    for _ in range(3):
        st = m.write(st, torch.randn(3, 8), torch.randn(3, 8), torch.ones(3, 1))
    r, info = m.read(st, torch.randn(3, 8))
    torch.testing.assert_close(r, m.a[0] * info["r_slots"] + m.a[1] * info["r_matrix"])


def test_retention_lesion_removes_dependence_on_past():
    torch.manual_seed(FX)
    col = Column2(6, 3, mem="delta", d=8, d_h=8)
    col.lesions = {"retention", "memory"}
    x = torch.randn(2, 5, 6)
    x2 = x.clone()
    x2[:, :4] = torch.randn(2, 4, 6)  # change everything except the last step
    torch.testing.assert_close(col(x), col(x2))
    col.lesions = set()
    assert not torch.allclose(col(x), col(x2))


def test_cross_lesion_differs_from_retention_lesion():
    torch.manual_seed(FX)
    col = Column2(6, 3, mem="delta", d=8, d_h=8)
    x = torch.randn(4, 6, 6)
    col.lesions = {"cross"}
    a = col(x)
    col.lesions = {"retention"}
    b = col(x)
    assert not torch.allclose(a, b)


def test_paired_signflip_exact():
    out = paired([1, 1, 1, 1, 1], [0, 0, 0, 0, 0])
    assert out["mean_diff"] == 1 and abs(out["p_signflip_two_sided"] - 2 / 32) < 1e-12
    out = paired([0.5, 0.4], [0.5, 0.4])
    assert out["p_signflip_two_sided"] == 1.0


def test_skip_st_exact_forward_and_gradient_when_skipping():
    from round2.r2.memory import SlotMemory
    torch.manual_seed(0)
    m = SlotMemory(4, 6, 5, policy="skip_st")
    st = m.init(2)
    k, v = torch.randn(2, 6), torch.randn(2, 5)
    g = torch.tensor([0.9, 0.1], requires_grad=True)
    st2 = m.write(st, k, v, g)
    # episode 0 wrote exactly (unit key) into one slot; episode 1 skipped exactly
    assert torch.allclose(st2["K"][0].norm(dim=-1).max(), torch.tensor(1.0), atol=1e-5)
    assert torch.count_nonzero(st2["K"][1]) == 0 and torch.count_nonzero(st2["G"][1]) == 0
    assert st2["ptr"].tolist() == [1, 0]
    # straight-through: the skipped episode still sends gradient to its gate
    st2["V"].sum().backward()
    assert g.grad[1].abs() > 0 and g.grad[0].abs() > 0


def test_skip_soft_blends_and_budget_unchanged():
    from round2.r2.memory import SlotMemory
    m = SlotMemory(4, 6, 5, policy="skip_soft")
    st = m.init(1)
    k, v = torch.randn(1, 6), torch.randn(1, 5)
    st2 = m.write(st, k, v, torch.tensor([0.25]))
    assert torch.allclose(st2["V"].abs().sum(), 0.25 * v.abs().sum(), atol=1e-6)
    assert m.state_floats() == SlotMemory(4, 6, 5, policy="weakest").state_floats()
