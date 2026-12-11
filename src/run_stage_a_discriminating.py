#!/usr/bin/env python3
"""Stage A — Execute All 10 Discriminating Hypothesis Experiments (D-H01 through D-H10).

Runs on validation seeds [201, 202, 203] and writes full structured results to
results/stage_a_discriminating.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hilbertbrane_mini import HilbertbraneConfig, HilbertbraneMini, ridge_probe_accuracy  # noqa: E402
from models import BPTTGRUModel, EPropALIFModel, TilebraneCMSModel, TilebraneConfig  # noqa: E402
from tasks import (  # noqa: E402
    N_CLASSES,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)

VAL_SEEDS = [201, 202, 203]


def _stats(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "per_seed": [round(float(v), 4) for v in vals],
    }


def run_d_h01() -> Dict[str, object]:
    """H01: Scalar 3-factor SNR collapse vs motor-local vector delta & DFA on identical graph."""
    print("[D-H01] Scalar 3-factor vs shuffled vs motor-local vector delta vs DFA...")
    res = {}
    for rule in ("none", "shuffled_3f", "three_factor", "motor_delta", "dfa"):
        accs = []
        int_accs = []
        for s in VAL_SEEDS:
            tr, te = make_t1_classification(s, n_train=400, n_test=200)
            # Use k_m=32 in D-H01 so motor fan-in does not confound credit assignment!
            cfg = HilbertbraneConfig(motor_fan_in=32, preserve_motor_weight_sum=False, precision="fp32", learning_rule=rule, lr=0.02, seed=s)
            hb = HilbertbraneMini(cfg)
            hb.train_online(tr, epochs=2)
            ev_tr = hb.evaluate(tr)
            ev_te = hb.evaluate(te)
            accs.append(ev_te["motor_action_acc"])
            int_accs.append(ridge_probe_accuracy(ev_tr["interior_rates"], tr.y.numpy(), ev_te["interior_rates"], te.y.numpy()))
        res[rule] = {"motor_action_acc": _stats(accs), "interior_linear_acc": _stats(int_accs)}
    return res


def run_d_h02() -> Dict[str, object]:
    """H02: Frozen interior (~75%+ decodable) -> motor fan-in sweep k in {3,6,9,32,128,384}."""
    print("[D-H02] Motor fan-in sweep (fixed constant-weight-sum vs trained linear motor readout)...")
    fan_ins = [3, 6, 9, 32, 128, 384]
    out = {}
    for k in fan_ins:
        fixed_accs, motor_probe_accs, trained_sparse_accs, int_accs = [], [], [], []
        for s in VAL_SEEDS:
            tr, te = make_t1_classification(s, n_train=400, n_test=200)
            cfg = HilbertbraneConfig(motor_fan_in=k, preserve_motor_weight_sum=True, learning_rule="none", seed=s)
            hb = HilbertbraneMini(cfg)
            ev_tr = hb.evaluate(tr)
            ev_te = hb.evaluate(te)
            fixed_accs.append(ev_te["motor_action_acc"])
            int_accs.append(ridge_probe_accuracy(ev_tr["interior_rates"], tr.y.numpy(), ev_te["interior_rates"], te.y.numpy()))
            motor_probe_accs.append(ridge_probe_accuracy(ev_tr["motor_rates"], tr.y.numpy(), ev_te["motor_rates"], te.y.numpy()))

            # Also train motor weights with vector delta rule at this exact fan-in k
            cfg_tr = HilbertbraneConfig(motor_fan_in=k, preserve_motor_weight_sum=False, precision="fp32", learning_rule="motor_delta", lr=0.025, seed=s)
            hb_tr = HilbertbraneMini(cfg_tr)
            hb_tr.train_online(tr, epochs=2)
            trained_sparse_accs.append(hb_tr.evaluate(te)["motor_action_acc"])
        out[str(k)] = {
            "interior_linear_acc": _stats(int_accs),
            "fixed_motor_action_acc": _stats(fixed_accs),
            "fixed_motor_linear_decode_acc": _stats(motor_probe_accs),
            "trained_motor_delta_acc": _stats(trained_sparse_accs),
        }
    return out


def run_d_h03() -> Dict[str, object]:
    """H03: Q12 deterministic dead-zone stall vs Q12 stochastic rounding vs BF16 vs FP32."""
    print("[D-H03] Precision sweep (FP32 / BF16 / Q12-det / Q12-SR) across learning rates...")
    lrs = [1e-4, 5e-4, 2e-3, 1e-2, 5e-2]
    out = {}
    for prec in ("fp32", "bf16", "q12_det", "q12_sr"):
        out[prec] = {}
        for lr in lrs:
            accs, dzs = [], []
            for s in VAL_SEEDS:
                tr, te = make_t1_classification(s, n_train=400, n_test=200)
                cfg = HilbertbraneConfig(motor_fan_in=64, preserve_motor_weight_sum=False, precision=prec, learning_rule="motor_delta", lr=lr, seed=s)
                hb = HilbertbraneMini(cfg)
                info = hb.train_online(tr, epochs=2)
                accs.append(hb.evaluate(te)["motor_action_acc"])
                dzs.append(info["dead_zone_frac"])
            out[prec][str(lr)] = {"motor_action_acc": _stats(accs), "dead_zone_frac": _stats(dzs)}
    return out


def run_d_h04() -> Dict[str, object]:
    """H04: Subcritical membrane leak vs post-stimulus delay horizon (tau = 0, 4, 8, 16, 24)."""
    print("[D-H04] Post-stimulus memory decay vs leak lambda and multi-timescale LRU...")
    delays = [0, 4, 8, 16, 24]
    leaks = [0.70, 0.85, 0.95, 0.985]
    out = {"hilbertbrane_leak_sweep": {}, "tilebrane_multitimescale_lru": {}}
    for lam in leaks:
        out["hilbertbrane_leak_sweep"][str(lam)] = {}
        for tau in delays:
            accs = []
            for s in VAL_SEEDS:
                tr, te = make_t2_delayed_identity(s, n_train=300, n_test=150, stim_ticks=4, delay_ticks=tau)
                cfg = HilbertbraneConfig(leak=lam, learning_rule="none", seed=s)
                hb = HilbertbraneMini(cfg)
                ev_tr = hb.evaluate(tr)
                ev_te = hb.evaluate(te)
                accs.append(ridge_probe_accuracy(ev_tr["interior_rates"], tr.y.numpy(), ev_te["interior_rates"], te.y.numpy()))
            out["hilbertbrane_leak_sweep"][str(lam)][str(tau)] = _stats(accs)

    for tau in delays:
        accs = []
        for s in VAL_SEEDS:
            tr, te = make_t2_delayed_identity(s, n_train=300, n_test=150, stim_ticks=4, delay_ticks=tau)
            tb = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_multitimescale=True, seed=s))
            with torch.no_grad():
                _, h_tr, _ = tb.forward_rollout(tr.x)
                _, h_te, _ = tb.forward_rollout(te.x)
            accs.append(ridge_probe_accuracy(h_tr.numpy(), tr.y.numpy(), h_te.numpy(), te.y.numpy()))
        out["tilebrane_multitimescale_lru"][str(tau)] = _stats(accs)
    return out


def run_d_h05() -> Dict[str, object]:
    """H05: Frozen sparse LIF linear readout on T1 (stimulus ID) vs T4 (context XOR) vs XdG."""
    print("[D-H05] Context-dependent nonlinear mixing: sparse LIF vs XdG microcolumns...")
    hb_t1, hb_t4, tb_no_xdg_t4, tb_xdg_t4 = [], [], [], []
    for s in VAL_SEEDS:
        tr1, te1 = make_t1_classification(s, n_train=400, n_test=200)
        hb1 = HilbertbraneMini(HilbertbraneConfig(learning_rule="none", seed=s))
        hb_t1.append(ridge_probe_accuracy(hb1.evaluate(tr1)["interior_rates"], tr1.y.numpy(), hb1.evaluate(te1)["interior_rates"], te1.y.numpy()))

        tr4, te4 = make_t4_context_action(s, n_train=500, n_test=200)
        hb4 = HilbertbraneMini(HilbertbraneConfig(learning_rule="none", seed=s))
        hb_t4.append(ridge_probe_accuracy(hb4.evaluate(tr4)["interior_rates"], tr4.y.numpy(), hb4.evaluate(te4)["interior_rates"], te4.y.numpy()))

        tb_no = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_xdg=False, seed=s))
        with torch.no_grad():
            _, h_tr, _ = tb_no.forward_rollout(tr4.x)
            _, h_te, _ = tb_no.forward_rollout(te4.x)
        tb_no_xdg_t4.append(ridge_probe_accuracy(h_tr.numpy(), tr4.y.numpy(), h_te.numpy(), te4.y.numpy()))

        tb_yes = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_xdg=True, seed=s))
        with torch.no_grad():
            _, h_tr2, _ = tb_yes.forward_rollout(tr4.x)
            _, h_te2, _ = tb_yes.forward_rollout(te4.x)
        tb_xdg_t4.append(ridge_probe_accuracy(h_tr2.numpy(), tr4.y.numpy(), h_te2.numpy(), te4.y.numpy()))

    return {
        "hilbertbrane_frozen_linear_T1": _stats(hb_t1),
        "hilbertbrane_frozen_linear_T4_xor": _stats(hb_t4),
        "tilebrane_frozen_no_xdg_T4_xor": _stats(tb_no_xdg_t4),
        "tilebrane_frozen_with_xdg_T4_xor": _stats(tb_xdg_t4),
    }


def run_d_h06() -> Dict[str, object]:
    """H06: Synaptic delay dispersion (d=1 vs d in 1..8 delay-unaware vs delay-aware) in EProp-ALIF."""
    print("[D-H06] Synaptic delay dispersion & eligibility synchronization in EProp-ALIF...")
    out = {}
    for label, max_d, aware in [("d1_uniform", 1, True), ("d1_8_unaware", 8, False), ("d1_8_aware", 8, True)]:
        t1_accs, t2_accs = [], []
        for s in VAL_SEEDS:
            tr1, te1 = make_t1_classification(s, n_train=400, n_test=200)
            m1 = EPropALIFModel(seed=s, n_hid=96, max_delay=max_d, delay_aware_trace=aware)
            m1.fit(tr1, epochs=18)
            t1_accs.append(m1.evaluate(te1))

            tr2, te2 = make_t2_delayed_identity(s, n_train=500, n_test=200, delay_ticks=12)
            m2 = EPropALIFModel(seed=s, n_hid=96, max_delay=max_d, delay_aware_trace=aware)
            m2.fit(tr2, epochs=18)
            t2_accs.append(m2.evaluate(te2))
        out[label] = {"T1_acc": _stats(t1_accs), "T2_delay12_acc": _stats(t2_accs)}
    return out


def run_d_h07() -> Dict[str, object]:
    """H07: Missing fast-weight associative memory primitive (T3 across distractor lengths 0, 4, 12)."""
    print("[D-H07] Associative partial-cue recall: EProp-ALIF vs Tilebrane (-Hopfield) vs Tilebrane (+Hopfield)...")
    out = {}
    for dist_t in (0, 4, 12):
        ep_a, tb_no_a, tb_yes_a = [], [], []
        for s in VAL_SEEDS:
            tr, te = make_t3_associative_recall(s, n_train=500, n_test=200, distractor_ticks=dist_t)
            ep = EPropALIFModel(seed=s, n_hid=96)
            ep.fit(tr, epochs=18)
            ep_a.append(ep.evaluate(te))

            tb_no = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_hopfield_mem=False, seed=s))
            tb_no.fit(tr, epochs=18)
            tb_no_a.append(tb_no.evaluate(te))

            tb_yes = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_hopfield_mem=True, seed=s))
            tb_yes.fit(tr, epochs=18)
            tb_yes_a.append(tb_yes.evaluate(te))
        out[f"distractors_{dist_t}"] = {
            "EProp_ALIF": _stats(ep_a),
            "Tilebrane_no_Hopfield": _stats(tb_no_a),
            "Tilebrane_with_Hopfield": _stats(tb_yes_a),
        }
    return out


def run_d_h08() -> Dict[str, object]:
    """H08: Stability-plasticity interference on T6 (sequential Context 0 -> Context 1, zero replay)."""
    print("[D-H08] Continual retention vs catastrophic forgetting (BPTT-GRU vs +EWC vs Tilebrane)...")
    out = {}
    for name in ("BPTT_GRU_plain", "BPTT_GRU_EWC", "Tilebrane_no_XdG_no_Cons", "Tilebrane_full"):
        a_bef, b_acc, a_aft, fgt = [], [], [], []
        for s in VAL_SEEDS:
            trA, teA, trB, teB = make_t6_continual_retention(s)
            if name == "BPTT_GRU_plain":
                m = BPTTGRUModel(seed=s, hidden=128, use_ewc=False)
            elif name == "BPTT_GRU_EWC":
                m = BPTTGRUModel(seed=s, hidden=128, use_ewc=True, ewc_lambda=400.0)
            elif name == "Tilebrane_no_XdG_no_Cons":
                m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_xdg=False, use_consolidation=False, seed=s))
            else:
                m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_xdg=True, use_consolidation=True, seed=s))
            m.fit(trA, epochs=22)
            acc_a0 = m.evaluate(teA)
            m.consolidate(trA)
            m.fit(trB, epochs=22)
            acc_b = m.evaluate(teB)
            acc_a1 = m.evaluate(teA)
            a_bef.append(acc_a0)
            b_acc.append(acc_b)
            a_aft.append(acc_a1)
            fgt.append(acc_a0 - acc_a1)
        out[name] = {
            "TaskA_before": _stats(a_bef),
            "TaskB_acc": _stats(b_acc),
            "TaskA_after_retention": _stats(a_aft),
            "forgetting_drop": _stats(fgt),
        }
    return out


def run_d_h09() -> Dict[str, object]:
    """H09: Motor competition / WTA baseline subtraction under high common-mode background rate."""
    print("[D-H09] Motor WTA / baseline subtraction under noisy spiking background...")
    raw_accs, wta_accs = [], []
    for s in VAL_SEEDS:
        rng = np.random.default_rng(s)
        # Simulate 4 motor pools with small class signal (+0.35 spikes) on top of fluctuating common-mode background
        n_trials = 500
        y = rng.integers(0, N_CLASSES, size=n_trials)
        # Pool-specific baseline bias + trial common-mode drive
        pool_bias = np.array([0.0, 0.30, -0.20, 0.45], dtype=np.float32)
        bg = rng.uniform(5.0, 15.0, size=(n_trials, 1))
        rates = np.maximum(0.1, bg + pool_bias[None, :] + 0.50 * np.eye(N_CLASSES)[y])
        counts = rng.poisson(rates).astype(np.float32)
        raw_accs.append(float((np.argmax(counts, axis=1) == y).mean()))
        # Divisive / baseline-calibrated WTA (subtract running per-pool mean rate -> removes tonic offset!)
        cal = counts - counts.mean(axis=0, keepdims=True)
        cal = cal / (cal.std(axis=1, keepdims=True) + 1e-4)
        wta_accs.append(float((np.argmax(cal, axis=1) == y).mean()))
    return {"raw_spike_argmax": _stats(raw_accs), "baseline_calibrated_WTA": _stats(wta_accs)}


def run_d_h10() -> Dict[str, object]:
    """H10: Hilbert spatial locality vs small-world vs random topology at fixed (N, E, k_m=6)."""
    print("[D-H10] Topology comparison (Hilbert vs small-world vs random) at fixed E and k_m=6...")
    out = {}
    for topo in ("hilbert", "small_world", "random"):
        paths, int_accs, mot_accs, act_accs = [], [], [], []
        for s in VAL_SEEDS:
            tr, te = make_t1_classification(s, n_train=400, n_test=200)
            cfg = HilbertbraneConfig(motor_fan_in=6, topology=topo, learning_rule="none", seed=s)
            hb = HilbertbraneMini(cfg)
            paths.append(hb.mean_sensory_to_motor_path_length())
            ev_tr = hb.evaluate(tr)
            ev_te = hb.evaluate(te)
            act_accs.append(ev_te["motor_action_acc"])
            int_accs.append(ridge_probe_accuracy(ev_tr["interior_rates"], tr.y.numpy(), ev_te["interior_rates"], te.y.numpy()))
            mot_accs.append(ridge_probe_accuracy(ev_tr["motor_rates"], tr.y.numpy(), ev_te["motor_rates"], te.y.numpy()))
        out[topo] = {
            "mean_path_length_S_to_M": _stats(paths),
            "interior_linear_acc": _stats(int_accs),
            "motor_linear_decode_acc": _stats(mot_accs),
            "fixed_motor_action_acc": _stats(act_accs),
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    results = {
        "seeds": VAL_SEEDS,
        "D-H01": run_d_h01(),
        "D-H02": run_d_h02(),
        "D-H03": run_d_h03(),
        "D-H04": run_d_h04(),
        "D-H05": run_d_h05(),
        "D-H06": run_d_h06(),
        "D-H07": run_d_h07(),
        "D-H08": run_d_h08(),
        "D-H09": run_d_h09(),
        "D-H10": run_d_h10(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "results" / "stage_a_discriminating.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} in {results['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
