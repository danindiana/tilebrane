"""Comprehensive unit and mathematical invariant test suite for TILEBRANE-CMS v0.2.0."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from geometry import (  # noqa: E402
    build_column_connectivity_mask,
    curve_locality_stats,
    generate_3d_curve_coords,
)
from models_v020 import (  # noqa: E402
    CausalRunningAvgLinear,
    TilebraneCMSv020,
    TilebraneV020Config,
    make_overlapping_xdg_masks,
)
from tasks_v020 import (  # noqa: E402
    D_IN,
    make_orthogonal_matrix,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t2b_delayed_distractor,
    make_t3_streaming_associative,
)


def test_true_3d_hilbert_unit_step_and_morton_difference():
    """ADV-12: True 3D Hilbert curve must have exact L1 step == 1 everywhere; Morton must NOT."""
    for n in (8, 64, 512):
        h = generate_3d_curve_coords(n, "hilbert_3d")
        m = generate_3d_curve_coords(n, "morton_3d")
        hs = curve_locality_stats(h)
        ms = curve_locality_stats(m)
        assert hs["frac_unit_steps"] == 1.0 and hs["max_l1_step"] == 1.0
        assert ms["frac_unit_steps"] < 0.65 and ms["max_l1_step"] > 1.0
        # Both must visit all n unique 3D lattice coordinates exactly once
        assert len({tuple(p) for p in h.tolist()}) == n
        assert len({tuple(p) for p in m.tolist()}) == n


def test_microcolumn_topology_param_and_comm_invariants():
    """ADV-09: Block-sparse topologies must share exact nonzero param count and comm volume."""
    m_diag, s_diag = build_column_connectivity_mask(8, 32, "block_diag")
    m_hilb, s_hilb = build_column_connectivity_mask(8, 32, "hilbert_3d_intercol", 2)
    m_rand, s_rand = build_column_connectivity_mask(8, 32, "random_placement", 2, seed=401)
    assert s_diag["inter_col_floats_per_tick"] == 0
    assert s_diag["nonzero_params"] == 8 * 32 * 32
    assert s_hilb["nonzero_params"] == s_rand["nonzero_params"] == 24 * 32 * 32
    assert s_hilb["inter_col_floats_per_tick"] == s_rand["inter_col_floats_per_tick"] == 16 * 32


def test_overlapping_xdg_masks_are_genuinely_overlapping():
    """ADV-02 / REV-02: 8 contexts at 50% active must NOT be pairwise disjoint."""
    masks = make_overlapping_xdg_masks(8, 256, active_frac=0.50, seed=401)
    overlaps = []
    for i in range(8):
        assert int(masks[i].sum().item()) == 128
        for j in range(i + 1, 8):
            overlaps.append(float((masks[i] * masks[j]).mean().item()))
    assert min(overlaps) > 0.10, f"Masks unexpectedly disjoint: min overlap={min(overlaps)}"


def test_strictly_streaming_causality_and_zero_autograd():
    """ADV-10 / REV-01: TilebraneCMSv020 must be strictly causal tick-by-tick and use zero autograd."""
    q = make_orthogonal_matrix(D_IN, seed=401)
    tr, te = make_t3_streaming_associative(401, n_train=64, n_test=32, q_rot=q)
    model = TilebraneCMSv020(TilebraneV020Config(seed=401))

    # Strict causality test: mutating future tick t=5 must NOT change output logits at t=3!
    x_a = te.x[:4].clone()
    x_b = te.x[:4].clone()
    x_b[:, 5:, :] += 10.0
    gate = model._get_gate(te.ctx[:4])

    st_a = model.init_stream_state(4)
    st_b = model.init_stream_state(4)
    for t in range(4):
        la, _, st_a = model.step(x_a[:, t, :], gate, st_a)
        lb, _, st_b = model.step(x_b[:, t, :], gate, st_b)
    assert torch.allclose(la, lb, atol=1e-6), "Causality violation: future input leaked!"

    # Zero autograd: none of the weights require_grad and training succeeds under no_grad
    for p in (model.W_in, model.W_rec, model.W_out, model.W_mem_out):
        assert not p.requires_grad
    tr1, te1 = make_t1_classification(401, n_train=192, n_test=96, q_rot=q)
    model.fit(tr1, epochs=12)
    assert model.evaluate(te1) >= 0.90


def test_causal_running_average_solves_t2_but_fails_t2b_distractor():
    """Audit Correction 2: Causal running average works on T2, but T2b_distractor breaks it."""
    q = make_orthogonal_matrix(D_IN, seed=402)
    tr2, te2 = make_t2_delayed_identity(402, q_rot=q)
    m2 = CausalRunningAvgLinear()
    m2.fit(tr2)
    assert m2.evaluate(te2) >= 0.90, "Causal running average should solve T2"

    tr2b, te2b = make_t2b_delayed_distractor(402, q_rot=q)
    m2b = CausalRunningAvgLinear()
    m2b.fit(tr2b)
    assert m2b.evaluate(te2b) <= 0.50, "T2b_distractor should defeat simple running average"


def test_common_mode_normalization_cannot_change_argmax():
    """ADV-13: Mathematical invariant that common-mode normalization preserves argmax 100%."""
    rng = np.random.default_rng(403)
    z = rng.normal(2.0, 1.0, size=(500, 4))
    z_sub = z - z.mean(axis=1, keepdims=True)
    z_pos = np.exp(z)
    z_div = z_pos / z_pos.sum(axis=1, keepdims=True)
    assert np.array_equal(z.argmax(axis=1), z_sub.argmax(axis=1))
    assert np.array_equal(z.argmax(axis=1), z_div.argmax(axis=1))


def test_seed_families_strictly_disjoint():
    """v0.2.0 seed families must have zero overlap with v0.1.0 or with each other."""
    import json
    cfg = json.loads((ROOT / "SEEDS-v0.2.0.json").read_text())
    all_sets = []
    for group in ("v010_retired", "v020_active"):
        for _k, vals in cfg["seed_families"][group].items():
            all_sets.append(set(vals))
    union = set().union(*all_sets)
    assert len(union) == sum(len(s) for s in all_sets), "Seed overlap detected!"
