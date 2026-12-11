#!/usr/bin/env python3
"""Unit and sanity tests for tasks, Hilbertbrane-Mini, competing architectures, and Q12 math."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hilbertbrane_mini import HilbertbraneConfig, HilbertbraneMini, quantize_q12, ridge_probe_accuracy  # noqa: E402
from models import (  # noqa: E402
    BPTTGRUModel,
    EPropALIFModel,
    LinearRidgeBaseline,
    MLP2LayerBaseline,
    TilebraneCMSModel,
    TilebraneConfig,
)
from tasks import (  # noqa: E402
    D_IN,
    N_CLASSES,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)


def test_task_shapes_and_class_balance():
    tr1, te1 = make_t1_classification(101)
    assert tr1.x.shape == (400, 8, D_IN) and te1.x.shape == (200, 8, D_IN)
    assert set(tr1.y.tolist()) == {0, 1, 2, 3}

    tr2, te2 = make_t2_delayed_identity(101)
    assert tr2.x.shape == (600, 21, D_IN) and te2.x.shape == (200, 21, D_IN)

    tr3, te3 = make_t3_associative_recall(101)
    assert tr3.x.shape == (600, 9, D_IN) and te3.x.shape == (200, 9, D_IN)

    tr4, te4 = make_t4_context_action(101)
    assert tr4.x.shape == (600, 8, D_IN) and set(tr4.ctx.tolist()) == {0, 1}

    trA, teA, adB, teB = make_t5_reversal_adaptation(101)
    assert trA.x.shape[0] == 400 and adB.x.shape[0] == 120 and teB.x.shape[0] == 200

    trA6, teA6, trB6, teB6 = make_t6_continual_retention(101)
    assert trA6.ctx.unique().tolist() == [0] and trB6.ctx.unique().tolist() == [1]


def test_t3_and_t4_defeat_linear_classifier():
    """Verify T3 (novel associative binding) and T4 (4-class XOR) cannot be solved linearly."""
    tr3, te3 = make_t3_associative_recall(101)
    lin3 = LinearRidgeBaseline()
    lin3.fit(tr3)
    assert lin3.evaluate(te3) < 0.36, "T3 should not be solvable by a static linear classifier"

    tr4, te4 = make_t4_context_action(101)
    lin4 = LinearRidgeBaseline()
    lin4.fit(tr4)
    # With 2 contexts (s -> s vs s -> (s+2)%4), knowing s eliminates 2 of 4 classes -> 50% linear ceiling
    assert lin4.evaluate(te4) < 0.56, "T4 (2-context XOR) should not exceed ~50% linear ceiling"


def test_q12_dead_zone_and_stochastic_rounding_unbiased():
    rng = np.random.default_rng(101)
    tiny = np.full(10000, 5e-5, dtype=np.float32)  # < 2^-13 = 1.22e-4
    assert np.all(quantize_q12(tiny, stochastic=False) == 0.0)
    sr_mean = quantize_q12(tiny, stochastic=True, rng=rng).mean()
    assert abs(sr_mean - 5e-5) < 1.5e-5


def test_hilbertbrane_mini_graph_invariants():
    cfg = HilbertbraneConfig(motor_fan_in=6, max_delay=8, seed=101)
    hb = HilbertbraneMini(cfg)
    m_start = hb.n_s + hb.n_a
    fan_ins = hb.mask[m_start:, :].sum(axis=1)
    assert np.all(fan_ins == 6)
    assert hb.delays[hb.mask].min() >= 1 and hb.delays[hb.mask].max() <= 8
    assert np.isfinite(hb.mean_sensory_to_motor_path_length())


def test_local_models_use_zero_autograd_and_learn_t1():
    tr1, te1 = make_t1_classification(101, n_train=240, n_test=120)

    eprop = EPropALIFModel(seed=101, n_hid=64)
    assert not eprop.W_in.requires_grad and not eprop.W_rec.requires_grad and not eprop.W_out.requires_grad
    eprop.fit(tr1, epochs=12)
    assert eprop.evaluate(te1) > 0.75

    tb = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=101))
    assert not tb.W_in.requires_grad and not tb.W_rec.requires_grad and not tb.W_out.requires_grad
    tb.fit(tr1, epochs=12)
    assert tb.evaluate(te1) > 0.85


def test_bptt_and_mlp_sanity_on_t1():
    tr1, te1 = make_t1_classification(101, n_train=240, n_test=120)
    mlp = MLP2LayerBaseline(seed=101, hidden=64)
    mlp.fit(tr1, epochs=12)
    assert mlp.evaluate(te1) > 0.85

    gru = BPTTGRUModel(seed=101, hidden=64)
    gru.fit(tr1, epochs=12)
    assert gru.evaluate(te1) > 0.85


def test_seed_isolation():
    tr_a, _ = make_t1_classification(101)
    tr_b, _ = make_t1_classification(301)
    assert not torch.allclose(tr_a.x, tr_b.x)
