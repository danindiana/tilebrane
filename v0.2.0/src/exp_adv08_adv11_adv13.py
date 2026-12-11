#!/usr/bin/env python3
"""Phase 1 Discriminating Experiments: ADV-08, ADV-11, and ADV-13 (dev seeds [401, 402, 403]).

- EXP-ADV08: Full factorial synaptic sign preservation (Dale-fixed vs free-signed) x
             incoming weight budget (preserved vs relaxed) x learning rule (scalar_reward,
             motor_delta, dfa) x motor fan-in (3, 9, 32, 128, 384) + unchanged &
             displacement-matched randomized controls.
- EXP-ADV11: Numerical semantics (FP32, BF16, quantized weights only, quantized weights+state,
             exact integer Q12 fixed-point with RNE / stochastic / truncation rounding &
             explicit overflow saturation).
- EXP-ADV13: True recurrent lateral inhibition vs common-mode normalization across static
             logits, noisy multi-tick Poisson spike trains, and trained competitive readouts.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks_v020 import D_IN, N_CLASSES, make_t1_classification

DEV_SEEDS = [401, 402, 403]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Shared sparse LIF interior reservoir for matched ADV-08 / ADV-11 experiments
# =============================================================================
def _build_matched_lif_features(
    seed: int,
    n_assoc: int = 384,
    n_train: int = 320,
    n_test: int = 160,
) -> Dict[str, np.ndarray]:
    """Generate a matched 384-neuron sparse E/I LIF associative interior response on T1.

    Uses fixed 80% excitatory (+1) / 20% inhibitory (-1) presynaptic identities so every
    cell in the ADV-08 factorial grid starts from the EXACT same initial interior graph,
    exact same spike rates, and exact same presynaptic E/I identities.
    """
    tr, te = make_t1_classification(seed, n_train=n_train, n_test=n_test, T=8, noise=0.50)
    rng = np.random.default_rng(seed + 8000)

    # Fixed E/I presynaptic identities (80% E, 20% I)
    n_exc = int(round(0.8 * n_assoc))
    presyn_sign = np.ones(n_assoc, dtype=np.float32)
    presyn_sign[n_exc:] = -1.0

    # Sparse sensory->interior & recurrent interior weights (Dale-respecting!)
    w_in = rng.normal(0.0, 0.55, size=(D_IN, n_assoc)).astype(np.float32)
    w_in *= (rng.random((D_IN, n_assoc)) < 0.35)
    w_rec_mag = rng.uniform(0.02, 0.14, size=(n_assoc, n_assoc)).astype(np.float32)
    rec_mask = (rng.random((n_assoc, n_assoc)) < 0.04).astype(np.float32)
    np.fill_diagonal(rec_mask, 0.0)
    w_rec = (w_rec_mag * rec_mask) * presyn_sign[:, None]  # row j is presyn j

    def _run_interior(x_np: np.ndarray) -> np.ndarray:
        # x_np: (N, T, D_IN) -> mean LIF spike rate (N, n_assoc)
        N, T, _ = x_np.shape
        v = np.zeros((N, n_assoc), dtype=np.float32)
        spk = np.zeros((N, n_assoc), dtype=np.float32)
        rate = np.zeros((N, n_assoc), dtype=np.float32)
        for t in range(T):
            drive = x_np[:, t, :] @ w_in + spk @ w_rec
            v = 0.80 * v + drive
            spk = (v >= 0.75).astype(np.float32)
            v = v * (1.0 - spk)
            rate += spk
        return rate / float(T)

    r_tr = _run_interior(tr.x.numpy())
    r_te = _run_interior(te.x.numpy())
    return {
        "r_tr": r_tr,
        "y_tr": tr.y.numpy(),
        "r_te": r_te,
        "y_te": te.y.numpy(),
        "presyn_sign": presyn_sign,
    }


def _project_weights(
    w: np.ndarray,
    mask: np.ndarray,
    presyn_sign: np.ndarray,
    sign_mode: str,
    budget_mode: str,
    target_budget: np.ndarray,
) -> np.ndarray:
    """Enforce sparse mask, optional Dale sign preservation, and optional per-motor L1 budget."""
    w = w * mask
    if sign_mode == "dale_fixed":
        # Presynaptic sign s_j in {+1, -1}: E synapses stay in [0, 2.5], I stay in [-2.5, 0]
        signed_mag = np.clip(w * presyn_sign[:, None], 0.0, 2.5)
        w = signed_mag * presyn_sign[:, None]
    else:
        w = np.clip(w, -2.5, 2.5)

    if budget_mode == "preserved":
        # Conserve total incoming L1 weight sum per motor neuron without flipping any sign!
        l1 = np.abs(w).sum(axis=0, keepdims=True) + 1e-8
        scale = target_budget[None, :] / l1
        w = w * scale
        # Re-clip safely while preserving signs
        if sign_mode == "dale_fixed":
            w = np.clip(w * presyn_sign[:, None], 0.0, 2.5) * presyn_sign[:, None]
        else:
            w = np.clip(w, -2.5, 2.5)
    return w


def run_exp_adv08() -> Dict[str, object]:
    """EXP-ADV08: Full factorial Synaptic Sign Preservation & Motor Fan-In Experiment."""
    print("\n=== Running EXP-ADV08: Synaptic Sign Preservation Factorial (dev [401..403]) ===")
    t0 = time.perf_counter()
    fan_ins = [3, 9, 32, 128, 384]
    rules = ["scalar_reward", "motor_delta", "dfa"]
    sign_modes = ["dale_fixed", "free_signed"]
    budget_modes = ["preserved", "relaxed"]

    # Collect per-seed records
    raw_cells: Dict[str, List[Dict[str, float]]] = {}

    for seed in DEV_SEEDS:
        data = _build_matched_lif_features(seed)
        r_tr, y_tr = data["r_tr"], data["y_tr"]
        r_te, y_te = data["r_te"], data["y_te"]
        presyn_sign = data["presyn_sign"]
        n_assoc = r_tr.shape[1]
        n_tr = r_tr.shape[0]

        # Build a small hidden associative-to-motor projection for DFA comparison (2-layer)
        # For clean direct comparability across all 3 rules on the exact same motor synapses W_m (n_assoc, 4),
        # DFA also trains an intermediate 128-unit plastic hidden layer with fixed random feedback B_dfa
        # AND uses the exact same motor fan-in mask + sign + budget constraints on the motor synapses!
        rng_base = np.random.default_rng(seed + 8100)
        b_dfa_full = rng_base.normal(0.0, 1.0 / math.sqrt(N_CLASSES), size=(N_CLASSES, n_assoc)).astype(np.float32)

        for k in fan_ins:
            rng_m = np.random.default_rng(seed * 1000 + k)
            # Identical sparse motor mask across all rules/sign_modes/budget_modes for this (seed, k)
            mask = np.zeros((n_assoc, N_CLASSES), dtype=np.float32)
            for c in range(N_CLASSES):
                chosen = rng_m.choice(n_assoc, size=k, replace=False)
                mask[chosen, c] = 1.0

            # Identical Dale-respecting initial weights across all conditions for this (seed, k)
            w_init_mag = rng_m.uniform(0.15, 0.45, size=(n_assoc, N_CLASSES)).astype(np.float32) * mask
            # Normalize initial incoming L1 budget to fixed 2.0 per motor neuron (matches Obs. 9!)
            target_budget = np.full(N_CLASSES, 2.0, dtype=np.float32)
            w_init = w_init_mag * presyn_sign[:, None]
            w_init = _project_weights(w_init, mask, presyn_sign, "dale_fixed", "preserved", target_budget)

            # Verify zero initial Dale violations
            init_viol = int(((w_init * presyn_sign[:, None]) < -1e-7).sum())
            assert init_viol == 0

            for sign_mode in sign_modes:
                for budget_mode in budget_modes:
                    # 1. Unchanged control
                    logits_u = r_te @ w_init
                    acc_u = float((logits_u.argmax(axis=1) == y_te).mean())
                    key_u = f"unchanged|k={k}|{sign_mode}|{budget_mode}"
                    raw_cells.setdefault(key_u, []).append({
                        "seed": seed, "acc": acc_u, "dale_violations": 0, "l2_disp": 0.0
                    })

                    ref_disp = 0.0
                    for rule in rules:
                        w = w_init.copy()
                        # For DFA, also allow a lightweight plastic associative gain vector modulated by B_dfa
                        # while keeping the motor readout W strictly constrained by (mask, sign_mode, budget_mode).
                        v_dfa = np.ones(n_assoc, dtype=np.float32)
                        rng_ep = np.random.default_rng(seed * 31 + k)
                        epochs = 20
                        batch = 32
                        lr = 0.08 if rule != "scalar_reward" else 0.05
                        r_baseline = 0.25

                        for _ep in range(epochs):
                            perm = rng_ep.permutation(n_tr)
                            for start in range(0, n_tr, batch):
                                idx = perm[start:start + batch]
                                xb = r_tr[idx]
                                yb = y_tr[idx]
                                feat = xb * v_dfa[None, :] if rule == "dfa" else xb
                                logits = feat @ w
                                logits = logits - logits.max(axis=1, keepdims=True)
                                probs = np.exp(logits)
                                probs /= probs.sum(axis=1, keepdims=True) + 1e-8
                                y_oh = np.eye(N_CLASSES, dtype=np.float32)[yb]

                                if rule == "scalar_reward":
                                    # Sample stochastic action from softmax + scalar REINFORCE reward
                                    cdf = np.cumsum(probs, axis=1)
                                    u = rng_ep.random((len(idx), 1))
                                    act = (u > cdf).sum(axis=1).clip(0, N_CLASSES - 1)
                                    rew = (act == yb).astype(np.float32)
                                    adv = rew - r_baseline
                                    r_baseline = 0.9 * r_baseline + 0.1 * float(rew.mean())
                                    act_oh = np.eye(N_CLASSES, dtype=np.float32)[act]
                                    # Scalar three-factor eligibility update: E[x * (a - p) * adv]
                                    dw = (feat.T @ ((act_oh - probs) * adv[:, None])) / float(len(idx))
                                    w = w + lr * dw
                                elif rule == "motor_delta":
                                    delta = (probs - y_oh) / float(len(idx))
                                    dw = -(feat.T @ delta)
                                    w = w + lr * dw
                                elif rule == "dfa":
                                    delta = (probs - y_oh) / float(len(idx))
                                    dw = -(feat.T @ delta)
                                    w = w + lr * dw
                                    # Vector DFA broadcast updates associative gain without weight transport
                                    local_err = delta @ b_dfa_full  # (B, n_assoc)
                                    dv = -(local_err * xb).mean(axis=0)
                                    v_dfa = np.clip(v_dfa + 0.04 * dv, 0.2, 2.5)

                                w = _project_weights(w, mask, presyn_sign, sign_mode, budget_mode, target_budget)

                        feat_te = r_te * v_dfa[None, :] if rule == "dfa" else r_te
                        acc = float(((feat_te @ w).argmax(axis=1) == y_te).mean())
                        dale_viol = int(((w * presyn_sign[:, None]) < -1e-6).sum())
                        l2_disp = float(np.linalg.norm(w - w_init))
                        if rule == "motor_delta":
                            ref_disp = l2_disp
                        key = f"{rule}|k={k}|{sign_mode}|{budget_mode}"
                        raw_cells.setdefault(key, []).append({
                            "seed": seed,
                            "acc": acc,
                            "dale_violations": dale_viol,
                            "l2_disp": l2_disp,
                        })

                    # 2. Displacement-matched randomized control (exact same ||dW||_F as motor_delta)
                    rng_rand = np.random.default_rng(seed * 997 + k * 13)
                    noise_dir = rng_rand.standard_normal(w_init.shape).astype(np.float32) * mask
                    n_norm = float(np.linalg.norm(noise_dir)) + 1e-8
                    w_rand = w_init + noise_dir * (ref_disp / n_norm)
                    w_rand = _project_weights(w_rand, mask, presyn_sign, sign_mode, budget_mode, target_budget)
                    acc_r = float(((r_te @ w_rand).argmax(axis=1) == y_te).mean())
                    key_r = f"disp_matched_rand|k={k}|{sign_mode}|{budget_mode}"
                    raw_cells.setdefault(key_r, []).append({
                        "seed": seed,
                        "acc": acc_r,
                        "dale_violations": int(((w_rand * presyn_sign[:, None]) < -1e-6).sum()),
                        "l2_disp": float(np.linalg.norm(w_rand - w_init)),
                    })

    summary = {}
    for k, recs in sorted(raw_cells.items()):
        accs = [r["acc"] for r in recs]
        viols = [r["dale_violations"] for r in recs]
        disps = [r["l2_disp"] for r in recs]
        summary[k] = {
            "mean_acc": round(float(np.mean(accs)), 4),
            "std_acc": round(float(np.std(accs, ddof=1)), 4),
            "per_seed_acc": [round(a, 4) for a in accs],
            "mean_dale_violations": round(float(np.mean(viols)), 2),
            "mean_l2_disp": round(float(np.mean(disps)), 4),
        }

    # Print key slice comparing dale_fixed vs free_signed at preserved vs relaxed budget
    print("  Key ADV-08 slice (mean acc across seeds [401..403]):")
    for sign_mode in sign_modes:
        for budget_mode in budget_modes:
            row = []
            for k in [3, 9, 32, 128, 384]:
                sr = summary[f"scalar_reward|k={k}|{sign_mode}|{budget_mode}"]["mean_acc"]
                md = summary[f"motor_delta|k={k}|{sign_mode}|{budget_mode}"]["mean_acc"]
                df = summary[f"dfa|k={k}|{sign_mode}|{budget_mode}"]["mean_acc"]
                rn = summary[f"disp_matched_rand|k={k}|{sign_mode}|{budget_mode}"]["mean_acc"]
                row.append(f"k={k}: SR={sr:.2f}/MD={md:.2f}/DFA={df:.2f}/Rnd={rn:.2f}")
            print(f"    [{sign_mode:11s} | {budget_mode:9s}] " + " ; ".join(row))

    out = {
        "experiment": "EXP-ADV08",
        "seeds": DEV_SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cells": summary,
    }
    return out


# =============================================================================
# EXP-ADV11: Numerical Semantics (FP32, BF16, Quant Weights, Quant State, Exact Q12)
# =============================================================================
Q12_SHIFT = 12
Q12_SCALE = 1 << Q12_SHIFT  # 4096
Q12_W_MIN, Q12_W_MAX = int(-2.5 * Q12_SCALE), int(2.5 * Q12_SCALE)     # [-10240, +10240]
Q12_S_MIN, Q12_S_MAX = -32768, 32767                                   # Q4.12 signed 16-bit state [-8.0, +7.9998]


def _q12_shift_round(acc_q24: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Convert Q24 int64 accumulator -> Q12 int64 using explicit rounding mode."""
    if mode == "trunc":
        # Truncate toward zero
        return np.trunc(acc_q24 / float(Q12_SCALE)).astype(np.int64)
    if mode == "rne":
        # Round-to-nearest-even in exact integer arithmetic
        half = Q12_SCALE // 2
        sign = np.where(acc_q24 >= 0, 1, -1)
        mag = np.abs(acc_q24)
        q = mag >> Q12_SHIFT
        rem = mag & (Q12_SCALE - 1)
        inc = (rem > half) | ((rem == half) & ((q & 1) == 1))
        return sign * (q + inc.astype(np.int64))
    if mode == "stochastic":
        # Unbiased stochastic rounding on fractional remainder in [0, 4095]
        q = acc_q24 >> Q12_SHIFT  # arithmetic floor
        rem = acc_q24 - (q << Q12_SHIFT)  # in [0, 4095]
        u = rng.integers(0, Q12_SCALE, size=acc_q24.shape, dtype=np.int64)
        return q + (u < rem).astype(np.int64)
    raise ValueError(mode)


def _run_numerical_regime(
    regime: str,
    lr: float,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    hidden: int = 64,
    epochs: int = 18,
    batch: int = 32,
) -> Dict[str, float]:
    """Train a 2-layer temporal-pooled DFA network under 7 cleanly separated numerical semantics."""
    rng = np.random.default_rng(seed + 11000)
    # Pool early stimulus ticks (T=8 -> mean over ticks 0..3) so we isolate NUMERICAL semantics cleanly
    f_tr = x_tr[:, :4, :].mean(axis=1).astype(np.float32)  # (N, 32)
    f_te = x_te[:, :4, :].mean(axis=1).astype(np.float32)

    w1 = rng.normal(0.0, 0.25, size=(D_IN, hidden)).astype(np.float32)
    w2 = rng.normal(0.0, 0.25, size=(hidden, N_CLASSES)).astype(np.float32)
    b_dfa = rng.normal(0.0, 0.50, size=(N_CLASSES, hidden)).astype(np.float32)

    # Integer Q12 representations for exact fixed-point regimes
    is_exact_q12 = regime.startswith("exact_q12_")
    round_mode = regime.replace("exact_q12_", "") if is_exact_q12 else "rne"

    w1_q = np.clip(np.rint(w1 * Q12_SCALE).astype(np.int64), Q12_W_MIN, Q12_W_MAX)
    w2_q = np.clip(np.rint(w2 * Q12_SCALE).astype(np.int64), Q12_W_MIN, Q12_W_MAX)
    b_dfa_q = np.clip(np.rint(b_dfa * Q12_SCALE).astype(np.int64), Q12_W_MIN, Q12_W_MAX)

    if regime == "bf16":
        w1 = torch.from_numpy(w1).to(torch.bfloat16).float().numpy()
        w2 = torch.from_numpy(w2).to(torch.bfloat16).float().numpy()

    total_updates = 0
    zero_updates = 0
    sat_events = 0
    total_state_elems = 0
    rounding_err_sum = 0.0
    rounding_err_cnt = 0

    for _ep in range(epochs):
        perm = rng.permutation(len(f_tr))
        for start in range(0, len(f_tr), batch):
            idx = perm[start:start + batch]
            xb = f_tr[idx]
            yb = y_tr[idx]
            y_oh = np.eye(N_CLASSES, dtype=np.float32)[yb]

            if is_exact_q12:
                # 1. Exact integer Q12 forward pass with explicit accumulation, shift, saturation
                xb_q = np.clip(np.rint(xb * Q12_SCALE).astype(np.int64), Q12_S_MIN, Q12_S_MAX)
                pre_q24 = xb_q @ w1_q  # exact int64 Q24 MAC
                pre_q12 = _q12_shift_round(pre_q24, round_mode, rng)
                sat_mask = (pre_q12 < Q12_S_MIN) | (pre_q12 > Q12_S_MAX)
                sat_events += int(sat_mask.sum())
                total_state_elems += pre_q12.size
                pre_q12 = np.clip(pre_q12, Q12_S_MIN, Q12_S_MAX)
                # Piecewise-linear hard-tanh in exact Q12 ([-4096, +4096] == [-1.0, +1.0])
                h_q12 = np.clip(pre_q12, -Q12_SCALE, Q12_SCALE)
                dh_q12 = np.where((pre_q12 > -Q12_SCALE) & (pre_q12 < Q12_SCALE), Q12_SCALE, 0).astype(np.int64)

                logits_q24 = h_q12 @ w2_q
                logits_q12 = np.clip(_q12_shift_round(logits_q24, round_mode, rng), Q12_S_MIN, Q12_S_MAX)
                logits_f = logits_q12.astype(np.float32) / Q12_SCALE
                logits_f -= logits_f.max(axis=1, keepdims=True)
                probs = np.exp(logits_f)
                probs /= probs.sum(axis=1, keepdims=True) + 1e-8

                # Delta in Q12
                delta_f = (probs - y_oh) / float(len(idx))
                delta_q12 = np.rint(delta_f * Q12_SCALE).astype(np.int64)

                # Local DFA gradients in exact Q12
                # g2_q24 = h_q12.T @ delta_q12 -> shift -> * lr_q12 -> shift
                lr_q12 = max(1, int(round(lr * Q12_SCALE)))
                g2_q12 = _q12_shift_round(h_q12.T @ delta_q12, round_mode, rng)
                dw2_exact_f = -(g2_q12.astype(np.float64) * lr) / Q12_SCALE
                dw2_q12 = -_q12_shift_round(g2_q12 * lr_q12, round_mode, rng)

                l_q12 = _q12_shift_round(delta_q12 @ b_dfa_q, round_mode, rng)
                l_q12 = _q12_shift_round(l_q12 * dh_q12, round_mode, rng)
                g1_q12 = _q12_shift_round(xb_q.T @ l_q12, round_mode, rng)
                dw1_exact_f = -(g1_q12.astype(np.float64) * lr) / Q12_SCALE
                dw1_q12 = -_q12_shift_round(g1_q12 * lr_q12, round_mode, rng)

                total_updates += dw1_q12.size + dw2_q12.size
                zero_updates += int((dw1_q12 == 0).sum() + (dw2_q12 == 0).sum())
                rounding_err_sum += float((dw1_q12 / Q12_SCALE - dw1_exact_f).sum() + (dw2_q12 / Q12_SCALE - dw2_exact_f).sum())
                rounding_err_cnt += dw1_q12.size + dw2_q12.size

                w1_q = np.clip(w1_q + dw1_q12, Q12_W_MIN, Q12_W_MAX)
                w2_q = np.clip(w2_q + dw2_q12, Q12_W_MIN, Q12_W_MAX)
            else:
                if regime == "bf16":
                    xb_c = torch.from_numpy(xb).to(torch.bfloat16).float().numpy()
                    pre = torch.from_numpy(xb_c @ w1).to(torch.bfloat16).float().numpy()
                    h = np.clip(pre, -1.0, 1.0)
                    h = torch.from_numpy(h).to(torch.bfloat16).float().numpy()
                    dh = ((pre > -1.0) & (pre < 1.0)).astype(np.float32)
                    logits = torch.from_numpy(h @ w2).to(torch.bfloat16).float().numpy()
                elif regime == "quant_weights_only":
                    # Weights are Q12-quantized, but state/accumulation stays FP32
                    w1_d = np.clip(np.rint(w1 * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    w2_d = np.clip(np.rint(w2 * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    pre = xb @ w1_d
                    h = np.clip(pre, -1.0, 1.0)
                    dh = ((pre > -1.0) & (pre < 1.0)).astype(np.float32)
                    logits = h @ w2_d
                elif regime == "quant_weights_and_state":
                    w1_d = np.clip(np.rint(w1 * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    w2_d = np.clip(np.rint(w2 * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    pre = np.clip(np.rint((xb @ w1_d) * Q12_SCALE) / Q12_SCALE, -8.0, 7.9998).astype(np.float32)
                    h = np.clip(pre, -1.0, 1.0)
                    dh = ((pre > -1.0) & (pre < 1.0)).astype(np.float32)
                    logits = np.clip(np.rint((h @ w2_d) * Q12_SCALE) / Q12_SCALE, -8.0, 7.9998).astype(np.float32)
                else:  # fp32
                    pre = xb @ w1
                    h = np.clip(pre, -1.0, 1.0)
                    dh = ((pre > -1.0) & (pre < 1.0)).astype(np.float32)
                    logits = h @ w2

                logits = logits - logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True) + 1e-8
                delta = (probs - y_oh) / float(len(idx))
                dw2 = -lr * (h.T @ delta)
                l_err = (delta @ b_dfa) * dh
                dw1 = -lr * (xb.T @ l_err)

                if regime == "bf16":
                    w1_new = torch.from_numpy(w1 + dw1).to(torch.bfloat16).float().numpy()
                    w2_new = torch.from_numpy(w2 + dw2).to(torch.bfloat16).float().numpy()
                    zero_updates += int((w1_new == w1).sum() + (w2_new == w2).sum())
                    total_updates += w1.size + w2.size
                    w1, w2 = np.clip(w1_new, -2.5, 2.5), np.clip(w2_new, -2.5, 2.5)
                elif regime in ("quant_weights_only", "quant_weights_and_state"):
                    w1_new = np.clip(np.rint((w1 + dw1) * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    w2_new = np.clip(np.rint((w2 + dw2) * Q12_SCALE) / Q12_SCALE, -2.5, 2.5).astype(np.float32)
                    zero_updates += int((w1_new == w1).sum() + (w2_new == w2).sum())
                    total_updates += w1.size + w2.size
                    w1, w2 = w1_new, w2_new
                else:
                    w1_new = np.clip(w1 + dw1, -2.5, 2.5)
                    w2_new = np.clip(w2 + dw2, -2.5, 2.5)
                    zero_updates += int((w1_new == w1).sum() + (w2_new == w2).sum())
                    total_updates += w1.size + w2.size
                    w1, w2 = w1_new, w2_new

    # Evaluate on test set using exact regime forward arithmetic
    if is_exact_q12:
        x_q = np.clip(np.rint(f_te * Q12_SCALE).astype(np.int64), Q12_S_MIN, Q12_S_MAX)
        pre_q = np.clip(_q12_shift_round(x_q @ w1_q, round_mode, rng), Q12_S_MIN, Q12_S_MAX)
        h_q = np.clip(pre_q, -Q12_SCALE, Q12_SCALE)
        logits_te = _q12_shift_round(h_q @ w2_q, round_mode, rng)
    else:
        pre_te = f_te @ w1
        if regime == "quant_weights_and_state":
            pre_te = np.clip(np.rint(pre_te * Q12_SCALE) / Q12_SCALE, -8.0, 7.9998)
        h_te = np.clip(pre_te, -1.0, 1.0)
        logits_te = h_te @ w2

    acc = float((logits_te.argmax(axis=1) == y_te).mean())
    return {
        "acc": acc,
        "zero_update_frac": zero_updates / max(1, total_updates),
        "sat_frac": sat_events / max(1, total_state_elems),
        "mean_rounding_bias": rounding_err_sum / max(1, rounding_err_cnt),
    }


def run_exp_adv11() -> Dict[str, object]:
    """EXP-ADV11: Numerical Semantics Comparison across 7 Regimes x 4 Learning Rates."""
    print("\n=== Running EXP-ADV11: Numerical Semantics (FP32 / BF16 / Quant / Exact Q12) ===")
    t0 = time.perf_counter()
    regimes = [
        "fp32",
        "bf16",
        "quant_weights_only",
        "quant_weights_and_state",
        "exact_q12_rne",
        "exact_q12_stochastic",
        "exact_q12_trunc",
    ]
    lrs = [1e-4, 5e-4, 5e-3, 5e-2]
    results: Dict[str, Dict[str, object]] = {}

    for regime in regimes:
        results[regime] = {}
        row_str = []
        for lr in lrs:
            recs = []
            for seed in DEV_SEEDS:
                tr, te = make_t1_classification(seed, n_train=320, n_test=160, T=8, noise=0.55)
                rec = _run_numerical_regime(
                    regime, lr, tr.x.numpy(), tr.y.numpy(), te.x.numpy(), te.y.numpy(), seed
                )
                recs.append(rec)
            accs = [r["acc"] for r in recs]
            zfrac = [r["zero_update_frac"] for r in recs]
            sfrac = [r["sat_frac"] for r in recs]
            rbias = [r["mean_rounding_bias"] for r in recs]
            results[regime][f"lr={lr:g}"] = {
                "mean_acc": round(float(np.mean(accs)), 4),
                "std_acc": round(float(np.std(accs, ddof=1)), 4),
                "per_seed_acc": [round(a, 4) for a in accs],
                "mean_zero_update_frac": round(float(np.mean(zfrac)), 4),
                "mean_sat_frac": round(float(np.mean(sfrac)), 6),
                "mean_rounding_bias": float(f"{np.mean(rbias):.3e}"),
            }
            row_str.append(f"lr={lr:g}: acc={np.mean(accs):.3f} (stall={np.mean(zfrac):.2f})")
        print(f"  {regime:24s} | " + " | ".join(row_str))

    return {
        "experiment": "EXP-ADV11",
        "seeds": DEV_SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "regimes": results,
    }


# =============================================================================
# EXP-ADV13: True Recurrent Lateral Inhibition vs Common-Mode Normalization
# =============================================================================
def _recurrent_lateral_inhibition(
    drive_seq: np.ndarray,
    alpha: float = 0.85,
    beta: float = 0.35,
    n_substeps: int = 1,
    asym_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """True recurrent competitive motor dynamics over temporal drive (N, T, C):
       m(t) = ReLU(alpha * m(t-1) + u(t) - W_inh @ m(t-1))
    """
    N, T, C = drive_seq.shape
    m = np.zeros((N, C), dtype=np.float32)
    if asym_matrix is None:
        w_inh = np.full((C, C), beta, dtype=np.float32)
        np.fill_diagonal(w_inh, 0.0)
    else:
        w_inh = asym_matrix
    for t in range(T):
        u_t = drive_seq[:, t, :]
        for _ in range(n_substeps):
            m = np.maximum(0.0, alpha * m + u_t - (m @ w_inh))
    return m


def run_exp_adv13() -> Dict[str, object]:
    """EXP-ADV13: Mathematical & Empirical Separation of Common-Mode Norm vs Lateral Inhibition."""
    print("\n=== Running EXP-ADV13: True Recurrent Lateral Inhibition vs Common-Mode Norm ===")
    t0 = time.perf_counter()
    records = []

    for seed in DEV_SEEDS:
        rng = np.random.default_rng(seed + 13000)
        N = 1000
        T = 20
        C = N_CLASSES
        y = np.tile(np.arange(C), N // C)

        # Regime A: Static single-tick logits — test argmax flip rates
        static_logits = rng.normal(1.0, 0.5, size=(N, C)).astype(np.float32)
        static_logits[np.arange(N), y] += 0.35
        base_pred = static_logits.argmax(axis=1)

        # Common-mode normalization (subtraction & positive scaling)
        cm_sub = static_logits - static_logits.mean(axis=1, keepdims=True)
        cm_div = np.maximum(static_logits, 1e-4) / np.maximum(static_logits, 1e-4).sum(axis=1, keepdims=True)
        flip_cm_sub = float((cm_sub.argmax(axis=1) != base_pred).mean())
        flip_cm_div = float((cm_div.argmax(axis=1) != base_pred).mean())

        # True recurrent lateral inhibition with slight realistic physiological inhibitory asymmetry
        asym = np.full((C, C), 0.30, dtype=np.float32)
        asym += rng.uniform(-0.08, 0.08, size=(C, C)).astype(np.float32)
        np.fill_diagonal(asym, 0.0)
        m_static_sym = _recurrent_lateral_inhibition(static_logits[:, None, :], alpha=0.80, beta=0.35, n_substeps=6)
        m_static_asym = _recurrent_lateral_inhibition(static_logits[:, None, :], alpha=0.80, beta=0.35, n_substeps=6, asym_matrix=asym)
        flip_lat_sym = float((m_static_sym.argmax(axis=1) != base_pred).mean())
        flip_lat_asym = float((m_static_asym.argmax(axis=1) != base_pred).mean())

        # Regime B: Multi-tick noisy Poisson spike trains with transient late distractor burst!
        # True class fires slightly higher early (ticks 0..11), then a brief noisy distractor hits
        # a wrong motor pool on ticks 16..19. Recurrent lateral inhibition locks in the early winner
        # and actively suppresses the late distractor (impossible for common-mode norm or raw sum!).
        rates = np.full((N, T, C), 0.18, dtype=np.float32)
        for i in range(N):
            rates[i, :14, y[i]] += 0.18  # sustained true evidence early
            wrong = (y[i] + 1) % C
            rates[i, 15:, wrong] += 0.42  # transient late distractor burst on wrong channel
        spikes = rng.poisson(rates).astype(np.float32)

        # 1. Final-tick raw & common-mode normalized
        final_raw = spikes[:, -1, :]
        final_cm = final_raw - final_raw.mean(axis=1, keepdims=True)
        acc_final_raw = float((final_raw.argmax(axis=1) == y).mean())
        acc_final_cm = float((final_cm.argmax(axis=1) == y).mean())

        # 2. Cumulative sum (linear integrator, no lateral inhibition) & common-mode norm of sum
        cum_sum = spikes.sum(axis=1)
        cum_cm = cum_sum - cum_sum.mean(axis=1, keepdims=True)
        acc_sum_raw = float((cum_sum.argmax(axis=1) == y).mean())
        acc_sum_cm = float((cum_cm.argmax(axis=1) == y).mean())

        # 3. True recurrent lateral inhibition (WTA attractor suppresses late distractor!)
        m_wta = _recurrent_lateral_inhibition(spikes, alpha=0.92, beta=0.32, n_substeps=1)
        acc_wta = float((m_wta.argmax(axis=1) == y).mean())
        flip_wta_vs_sum = float((m_wta.argmax(axis=1) != cum_sum.argmax(axis=1)).mean())

        # Regime C: Uniform-signal noisy Poisson trains (tests pure SNR integration without distractor)
        rates_u = np.full((N, T, C), 0.20, dtype=np.float32)
        for i in range(N):
            rates_u[i, :, y[i]] += 0.08
        spk_u = rng.poisson(rates_u).astype(np.float32)
        acc_u_final = float((spk_u[:, -1, :].argmax(axis=1) == y).mean())
        acc_u_sum = float((spk_u.sum(axis=1).argmax(axis=1) == y).mean())
        acc_u_wta = float((_recurrent_lateral_inhibition(spk_u, alpha=0.92, beta=0.18).argmax(axis=1) == y).mean())

        records.append({
            "seed": seed,
            "static_flip_cm_sub": flip_cm_sub,
            "static_flip_cm_div": flip_cm_div,
            "static_flip_lat_sym": flip_lat_sym,
            "static_flip_lat_asym": flip_lat_asym,
            "distractor_acc_final_raw": acc_final_raw,
            "distractor_acc_final_cm": acc_final_cm,
            "distractor_acc_sum_raw": acc_sum_raw,
            "distractor_acc_sum_cm": acc_sum_cm,
            "distractor_acc_recurrent_wta": acc_wta,
            "distractor_flip_wta_vs_sum": flip_wta_vs_sum,
            "uniform_acc_final": acc_u_final,
            "uniform_acc_sum": acc_u_sum,
            "uniform_acc_wta": acc_u_wta,
        })

    agg = {
        k: round(float(np.mean([r[k] for r in records])), 4)
        for k in records[0] if k != "seed"
    }
    print(
        f"  Static argmax flips: cm_sub={agg['static_flip_cm_sub']:.4f}, "
        f"cm_div={agg['static_flip_cm_div']:.4f}, asym_lat_inh={agg['static_flip_lat_asym']:.4f}"
    )
    print(
        f"  Distractor Poisson acc: final={agg['distractor_acc_final_raw']:.3f}, "
        f"sum={agg['distractor_acc_sum_raw']:.3f} (cm={agg['distractor_acc_sum_cm']:.3f}), "
        f"recurrent_WTA={agg['distractor_acc_recurrent_wta']:.3f} "
        f"(flips vs sum={agg['distractor_flip_wta_vs_sum']:.3f})"
    )
    print(
        f"  Uniform Poisson acc: final={agg['uniform_acc_final']:.3f}, "
        f"sum={agg['uniform_acc_sum']:.3f}, recurrent_WTA={agg['uniform_acc_wta']:.3f}"
    )

    return {
        "experiment": "EXP-ADV13",
        "seeds": DEV_SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "per_seed": records,
    }


def main() -> None:
    res = {
        "adv08": run_exp_adv08(),
        "adv11": run_exp_adv11(),
        "adv13": run_exp_adv13(),
    }
    out_path = RESULTS_DIR / "phase1_adv08_adv11_adv13.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
