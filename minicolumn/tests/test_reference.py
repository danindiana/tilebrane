"""Known-answer fixtures for the float64 reference memories and the torch primitive."""
import numpy as np
import pytest
import torch

from src.reference.memory_ref import (MatrixMemory, NormalizedLinearMemory, SlotMemory,
                                      delta_rule_frobenius_bound)
from src.primitives.minicolumn import MCConfig, Minicolumn
from src.seeds import FIXTURE, family_of


def ortho(d, n, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q[:, :n].T


@pytest.mark.parametrize("rule", ["hebbian", "delta"])
def test_orthonormal_keys_exact_recall(rule):
    d = 16
    K = ortho(d, d, FIXTURE[0])
    V = np.random.default_rng(FIXTURE[1]).standard_normal((d, 8))
    m = MatrixMemory(d, 8, rule=rule)
    for k, v in zip(K, V):
        m.write(k, v)
    for k, v in zip(K, V):
        np.testing.assert_allclose(m.read(k), v, atol=1e-10)


def test_delta_rule_overwrites_hebbian_accumulates():
    d = 8
    k = ortho(d, 1, FIXTURE[2])[0]
    v1, v2 = np.ones(4), -np.ones(4)
    h, dl = MatrixMemory(d, 4, "hebbian"), MatrixMemory(d, 4, "delta")
    for m in (h, dl):
        m.write(k, v1)
        m.write(k, v2)
    np.testing.assert_allclose(dl.read(k), v2, atol=1e-12)  # replaced
    np.testing.assert_allclose(h.read(k), v1 + v2, atol=1e-12)  # superposed (= 0)


def test_delta_rule_least_squares_fixed_point():
    """Repeated delta-rule sweeps converge to the least-squares map for linearly independent keys."""
    rng = np.random.default_rng(FIXTURE[3])
    d, P = 12, 8
    K = rng.standard_normal((P, d))
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V = rng.standard_normal((P, 5))
    m = MatrixMemory(d, 5, "delta", eta=0.5)
    for _ in range(400):
        for k, v in zip(K, V):
            m.write(k, v)
    np.testing.assert_allclose(K @ m.M.T, V, atol=1e-6)


def test_slot_memory_exact_and_fifo():
    d = 16
    K = ortho(d, 4, FIXTURE[4])
    V = np.eye(4)
    s = SlotMemory(n_slots=3, d_k=d, d_v=4, beta=60.0)
    for k, v in zip(K, V):
        s.write(k, v)
    assert np.argmax(s.read(K[3])) == 3
    assert np.argmax(s.read(K[1])) == 1
    # first item evicted (FIFO with 3 slots): its key is orthogonal to all stored keys -> uniform
    np.testing.assert_allclose(s.read(K[0]), [0, 1 / 3, 1 / 3, 1 / 3], atol=1e-9)


def test_normalized_linear_single_item_exact():
    m = NormalizedLinearMemory(6, 3)
    k, v = np.arange(6) / 10.0, np.array([1.0, -2.0, 3.0])
    m.write(k, v)
    np.testing.assert_allclose(m.read(k), v, atol=1e-6)


def test_delta_rule_frobenius_bound_holds():
    """Proposition P1: ||M_t||_F <= s_max v_max / (1 - rho) under decay lam < 1, unit keys."""
    rng = np.random.default_rng(FIXTURE[5])
    lam, eta, d = 0.95, 0.8, 16
    m = MatrixMemory(d, d, "delta", lam=lam, eta=eta)
    bound = delta_rule_frobenius_bound(lam, eta, 1.0)
    worst = 0.0
    for _ in range(5000):
        k = rng.standard_normal(d); k /= np.linalg.norm(k)
        v = rng.standard_normal(d); v /= np.linalg.norm(v)
        m.write(k, v, g=rng.random())
        worst = max(worst, np.linalg.norm(m.M))
    assert worst <= bound + 1e-9
    assert np.isfinite(bound)


@pytest.mark.parametrize("mem", ["hebbian", "delta"])
def test_torch_primitive_matches_reference(mem):
    """Gate off, identity projections: the torch column must equal the NumPy reference."""
    torch.manual_seed(FIXTURE[6])
    d = 8
    cfg = MCConfig(d_in=d, n_out=d, d_k=d, d_v=d, mem=mem, gate="none")
    mc = Minicolumn(cfg).double()
    with torch.no_grad():
        for W in (mc.W_K, mc.W_V, mc.W_Q):
            W.weight.copy_(torch.eye(d, dtype=torch.float64))
    rng = np.random.default_rng(FIXTURE[7])
    xs = rng.standard_normal((5, d))
    ref = MatrixMemory(d, d, mem)
    h, M = mc.init_state(1, torch.float64)
    for x in xs:
        _, M, r = mc.step(torch.tensor(x[None]), h, M)
        kq = x / np.linalg.norm(x) if mem == "delta" else x
        r_ref = ref.read(kq)
        ref.write(kq, x)
        np.testing.assert_allclose(r.detach().numpy()[0], r_ref, atol=1e-5)


def test_seed_families_disjoint():
    assert family_of(1000) == "dev" and family_of(3005) == "confirm"
    with pytest.raises(ValueError):
        family_of(5)
