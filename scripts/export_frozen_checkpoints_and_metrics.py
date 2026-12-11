#!/usr/bin/env python3
"""Read-only checkpoint exporter and exact parameter/memory/FLOP accounting script.

Imports the FROZEN, UNMODIFIED implementations in ../src/ without modifying any model code.
Saves trained checkpoints on confirmation seed 301 to ../checkpoints/ and exact model accounting
to ../results/baseline_accounting.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "src"))

from hilbertbrane_mini import HilbertbraneConfig, HilbertbraneMini  # noqa: E402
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


def compute_exact_accounting() -> Dict[str, object]:
    """Programmatically compute exact parameter counts, state capacity, steps & FLOPs."""
    B = 32
    T_t1 = 8
    T_t2 = 21

    # Instantiate frozen models on seed 301 to read exact tensor shapes
    lin = LinearRidgeBaseline()
    mlp = MLP2LayerBaseline(seed=301, hidden=128)
    hb = HilbertbraneMini(HilbertbraneConfig(motor_fan_in=3, precision="q12_det", learning_rule="three_factor", lr=0.005, seed=301))
    gru = BPTTGRUModel(seed=301, hidden=128, use_ewc=False)
    gru_ewc = BPTTGRUModel(seed=301, hidden=128, use_ewc=True)
    ep = EPropALIFModel(seed=301, n_hid=128)
    tb = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))

    mlp_p = sum(p.numel() for p in mlp.net.parameters())
    gru_p = sum(p.numel() for p in gru.params)
    hb_syn = int(hb.mask.sum())
    hb_sens = int(hb.w_sens.size)

    ep_learn = int(ep.W_in.numel() + ep.W_rec.numel() + ep.W_out.numel() + ep.b_out.numel())
    ep_fixed = int(ep.B_dfa.numel() + ep.b_hid.numel())

    tb_learn = int(tb.W_in.numel() + tb.W_rec.numel() + tb.W_out.numel() + tb.b_out.numel() + tb.W_mem_out.numel())
    tb_fixed = int(tb.B_dfa.numel() + tb.lam.numel() + tb.gamma.numel() + tb.b_hid.numel() + sum(v.numel() for v in tb.xdg_masks.values()))
    tb_opt_state = int(tb.v_out.numel() + tb.v_in.numel() + tb.v_rec.numel() + tb.v_mem.numel())
    tb_cons_state = int(tb.omega_out.numel() + tb.omega_in.numel() + tb.omega_rec.numel() + tb.star_out.numel() + tb.star_in.numel() + tb.star_rec.numel())

    return {
        "batch_size_reference": B,
        "models": {
            "Chance": {
                "learnable_params": 0,
                "fixed_structural_params": 0,
                "optimizer_or_consolidation_params": 0,
                "dynamic_state_floats_per_sample": 0,
                "trace_floats_per_sample": 0,
                "t1_train_examples": 400,
                "t1_epochs": 0,
                "t1_opt_steps": 0,
                "flops_per_sample_T8_fwd": 0,
                "supervision": "None (uniform random class in {0,1,2,3})",
            },
            "LinearRidge": {
                "learnable_params": (D_IN * 2 + 1) * N_CLASSES,
                "fixed_structural_params": 0,
                "optimizer_or_consolidation_params": 0,
                "dynamic_state_floats_per_sample": D_IN * 2,
                "trace_floats_per_sample": 0,
                "t1_train_examples": 400,
                "t1_epochs": 1,
                "t1_opt_steps": 1,
                "flops_per_sample_T8_fwd": 2 * (D_IN * 2 + 1) * N_CLASSES,
                "supervision": "Exact 4-class one-hot target Y via closed-form Ridge normal equations; non-causal whole-episode mean + final tick",
            },
            "MLP_2Layer": {
                "learnable_params": int(mlp_p),
                "fixed_structural_params": 0,
                "optimizer_or_consolidation_params": int(mlp_p * 2),
                "dynamic_state_floats_per_sample": 128,
                "trace_floats_per_sample": 0,
                "t1_train_examples": 400,
                "t1_epochs": 25,
                "t1_opt_steps": 25 * 13,
                "flops_per_sample_T8_fwd": 2 * (D_IN * 2 * 128 + 128 * N_CLASSES),
                "supervision": "Exact cross-entropy backprop via Adam; non-causal whole-episode mean + final tick",
            },
            "Hilbertbrane_Mini": {
                "learnable_params": hb_syn,
                "fixed_structural_params": hb_sens + hb_syn,
                "optimizer_or_consolidation_params": 1,
                "dynamic_state_floats_per_sample": hb.n_total * (1 + hb.cfg.max_delay),
                "trace_floats_per_sample": hb_syn,
                "t1_train_examples": 400,
                "t1_epochs": 2,
                "t1_opt_steps": 800,
                "flops_per_sample_T8_fwd": T_t1 * (2 * hb.n_s * D_IN + 2 * hb_syn),
                "supervision": "Scalar 1-bit trial reward R in {0,1} minus running baseline; Q12 deterministic quantization; motor fan-in k=3",
            },
            "BPTT_GRU": {
                "learnable_params": int(gru_p),
                "fixed_structural_params": 0,
                "optimizer_or_consolidation_params": int(gru_p * 2),
                "dynamic_state_floats_per_sample": 128,
                "trace_floats_per_sample": 128 * T_t2,
                "t1_train_examples": 400,
                "t1_epochs": 25,
                "t1_opt_steps": 25 * 13,
                "flops_per_sample_T8_fwd": T_t1 * (2 * 3 * (D_IN * 128 + 128 * 128)) + 2 * 128 * N_CLASSES,
                "supervision": "Exact cross-entropy BPTT through all T ticks via Adam; raw 32-D inputs only (no channel priors)",
            },
            "BPTT_GRU_EWC": {
                "learnable_params": int(gru_p),
                "fixed_structural_params": 0,
                "optimizer_or_consolidation_params": int(gru_p * 4),
                "dynamic_state_floats_per_sample": 128,
                "trace_floats_per_sample": 128 * T_t2,
                "t1_train_examples": 400,
                "t1_epochs": 25,
                "t1_opt_steps": 25 * 13,
                "flops_per_sample_T8_fwd": T_t1 * (2 * 3 * (D_IN * 128 + 128 * 128)) + 2 * 128 * N_CLASSES,
                "supervision": "Exact cross-entropy BPTT + task-boundary consolidation call (empirical diagonal Fisher on Task A, lambda=400)",
            },
            "EProp_ALIF": {
                "learnable_params": ep_learn,
                "fixed_structural_params": ep_fixed,
                "optimizer_or_consolidation_params": 0,
                "dynamic_state_floats_per_sample": 128 * 3 + N_CLASSES,
                "trace_floats_per_sample": 128 * (D_IN + 128) + D_IN + 128 * 2,
                "t1_train_examples": 400,
                "t1_epochs": 25,
                "t1_opt_steps": 25 * 13,
                "flops_per_sample_T8_fwd": T_t1 * (2 * 128 * D_IN + 2 * 128 * 128 + 2 * 128 * N_CLASSES),
                "supervision": "4-D output error vector delta = softmax(y) - y_oh broadcast via fixed random B_dfa; strictly forward-local eligibility traces (plain SGD, no RMSprop)",
            },
            "Tilebrane_CMS": {
                "learnable_params": tb_learn,
                "fixed_structural_params": tb_fixed,
                "optimizer_or_consolidation_params": tb_opt_state + tb_cons_state,
                "dynamic_state_floats_per_sample": 128 * 2 + 24 * 4 + 4 * 4,
                "trace_floats_per_sample": 128 * (D_IN + 128),
                "t1_train_examples": 400,
                "t1_epochs": 25,
                "t1_opt_steps": 25 * 13,
                "flops_per_sample_T8_fwd": T_t1 * (2 * 128 * D_IN + 2 * 128 * 128) + 2 * 128 * N_CLASSES,
                "supervision": "4-D output error vector broadcast via fixed B_dfa + per-synapse local RMSprop + task-boundary consolidate() + architectural channel-index priors (ch 28/29 for XdG & Hopfield write/query, ch 0..23 keys, ch 24..27 values)",
            },
        },
    }


def export_checkpoints(seed: int = 301) -> Dict[str, object]:
    """Train unmodified frozen models on confirmation seed 301 and persist real checkpoints."""
    ckpt_dir = PKG / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    index: Dict[str, object] = {"seed": seed, "checkpoints": {}}

    # 1. Tilebrane-CMS across all 6 tasks (T1..T6)
    tr1, te1 = make_t1_classification(seed)
    tb1 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb1.fit(tr1, epochs=25)
    acc1 = tb1.evaluate(te1)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T1", "seed": seed, "test_acc": acc1,
        "W_in": tb1.W_in, "W_rec": tb1.W_rec, "W_out": tb1.W_out, "b_out": tb1.b_out,
        "W_mem_out": tb1.W_mem_out, "B_dfa": tb1.B_dfa, "lam": tb1.lam, "gamma": tb1.gamma,
    }, ckpt_dir / "tilebrane_cms_T1_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T1_seed301.pt"] = {"task": "T1", "test_acc": round(acc1, 4)}

    tr2, te2 = make_t2_delayed_identity(seed)
    tb2 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb2.fit(tr2, epochs=28)
    acc2 = tb2.evaluate(te2)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T2", "seed": seed, "test_acc": acc2,
        "W_in": tb2.W_in, "W_rec": tb2.W_rec, "W_out": tb2.W_out, "b_out": tb2.b_out,
        "W_mem_out": tb2.W_mem_out, "B_dfa": tb2.B_dfa, "lam": tb2.lam, "gamma": tb2.gamma,
    }, ckpt_dir / "tilebrane_cms_T2_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T2_seed301.pt"] = {"task": "T2", "test_acc": round(acc2, 4)}

    tr3, te3 = make_t3_associative_recall(seed)
    tb3 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb3.fit(tr3, epochs=28)
    acc3 = tb3.evaluate(te3)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T3", "seed": seed, "test_acc": acc3,
        "W_in": tb3.W_in, "W_rec": tb3.W_rec, "W_out": tb3.W_out, "b_out": tb3.b_out,
        "W_mem_out": tb3.W_mem_out, "B_dfa": tb3.B_dfa, "lam": tb3.lam, "gamma": tb3.gamma,
    }, ckpt_dir / "tilebrane_cms_T3_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T3_seed301.pt"] = {"task": "T3", "test_acc": round(acc3, 4)}

    tr4, te4 = make_t4_context_action(seed)
    tb4 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb4.fit(tr4, epochs=28)
    acc4 = tb4.evaluate(te4)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T4", "seed": seed, "test_acc": acc4,
        "W_in": tb4.W_in, "W_rec": tb4.W_rec, "W_out": tb4.W_out, "b_out": tb4.b_out,
        "W_mem_out": tb4.W_mem_out, "B_dfa": tb4.B_dfa, "lam": tb4.lam, "gamma": tb4.gamma,
    }, ckpt_dir / "tilebrane_cms_T4_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T4_seed301.pt"] = {"task": "T4", "test_acc": round(acc4, 4)}

    trA5, teA5, adB5, teB5 = make_t5_reversal_adaptation(seed)
    tb5 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb5.fit(trA5, epochs=25)
    acc5_pre = tb5.evaluate(teA5)
    tb5.fit(adB5, epochs=12)
    acc5_post = tb5.evaluate(teB5)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T5", "seed": seed, "acc_pre_A": acc5_pre, "acc_post_B": acc5_post,
        "W_in": tb5.W_in, "W_rec": tb5.W_rec, "W_out": tb5.W_out, "b_out": tb5.b_out,
        "W_mem_out": tb5.W_mem_out, "B_dfa": tb5.B_dfa, "lam": tb5.lam, "gamma": tb5.gamma,
    }, ckpt_dir / "tilebrane_cms_T5_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T5_seed301.pt"] = {"task": "T5", "acc_pre_A": round(acc5_pre, 4), "acc_post_B": round(acc5_post, 4)}

    trA6, teA6, trB6, teB6 = make_t6_continual_retention(seed)
    tb6 = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=seed))
    tb6.fit(trA6, epochs=25)
    acc6_a0 = tb6.evaluate(teA6)
    tb6.consolidate(trA6)
    tb6.fit(trB6, epochs=25)
    acc6_b = tb6.evaluate(teB6)
    acc6_a1 = tb6.evaluate(teA6)
    torch.save({
        "model": "Tilebrane_CMS", "task": "T6", "seed": seed,
        "acc_A_before": acc6_a0, "acc_B": acc6_b, "acc_A_retention": acc6_a1,
        "W_in": tb6.W_in, "W_rec": tb6.W_rec, "W_out": tb6.W_out, "b_out": tb6.b_out,
        "omega_out": tb6.omega_out, "omega_in": tb6.omega_in, "omega_rec": tb6.omega_rec,
        "B_dfa": tb6.B_dfa, "lam": tb6.lam, "gamma": tb6.gamma,
    }, ckpt_dir / "tilebrane_cms_T6_seed301.pt")
    index["checkpoints"]["tilebrane_cms_T6_seed301.pt"] = {
        "task": "T6", "acc_A_before": round(acc6_a0, 4), "acc_B": round(acc6_b, 4), "acc_A_retention": round(acc6_a1, 4)
    }

    # 2. Positive & Negative Controls (BPTT_GRU on T1 & T6, EProp_ALIF on T1 & T2, Hilbertbrane_Mini on T1)
    gru1 = BPTTGRUModel(seed=seed, hidden=128)
    gru1.fit(tr1, epochs=25)
    g1_acc = gru1.evaluate(te1)
    torch.save({"model": "BPTT_GRU", "task": "T1", "seed": seed, "test_acc": g1_acc,
                "gru": gru1.gru.state_dict(), "head": gru1.head.state_dict()}, ckpt_dir / "bptt_gru_T1_seed301.pt")
    index["checkpoints"]["bptt_gru_T1_seed301.pt"] = {"task": "T1", "test_acc": round(g1_acc, 4)}

    gru6 = BPTTGRUModel(seed=seed, hidden=128, use_ewc=True, ewc_lambda=400.0)
    gru6.fit(trA6, epochs=25)
    gru6.consolidate(trA6)
    gru6.fit(trB6, epochs=25)
    g6_b, g6_a = gru6.evaluate(teB6), gru6.evaluate(teA6)
    torch.save({"model": "BPTT_GRU_EWC", "task": "T6", "seed": seed, "acc_B": g6_b, "acc_A_retention": g6_a,
                "gru": gru6.gru.state_dict(), "head": gru6.head.state_dict()}, ckpt_dir / "bptt_gru_ewc_T6_seed301.pt")
    index["checkpoints"]["bptt_gru_ewc_T6_seed301.pt"] = {"task": "T6", "acc_B": round(g6_b, 4), "acc_A_retention": round(g6_a, 4)}

    ep1 = EPropALIFModel(seed=seed, n_hid=128)
    ep1.fit(tr1, epochs=25)
    ep1_acc = ep1.evaluate(te1)
    torch.save({"model": "EProp_ALIF", "task": "T1", "seed": seed, "test_acc": ep1_acc,
                "W_in": ep1.W_in, "W_rec": ep1.W_rec, "W_out": ep1.W_out, "b_out": ep1.b_out, "B_dfa": ep1.B_dfa},
               ckpt_dir / "eprop_alif_T1_seed301.pt")
    index["checkpoints"]["eprop_alif_T1_seed301.pt"] = {"task": "T1", "test_acc": round(ep1_acc, 4)}

    hb1 = HilbertbraneMini(HilbertbraneConfig(motor_fan_in=3, precision="q12_det", learning_rule="three_factor", lr=0.005, seed=seed))
    hb1.train_online(tr1, epochs=2)
    hb1_acc = hb1.evaluate(te1)["motor_action_acc"]
    np.savez_compressed(ckpt_dir / "hilbertbrane_mini_T1_seed301.npz", W=hb1.W, mask=hb1.mask, delays=hb1.delays, w_sens=hb1.w_sens)
    index["checkpoints"]["hilbertbrane_mini_T1_seed301.npz"] = {"task": "T1", "test_acc": round(hb1_acc, 4)}

    (ckpt_dir / "CHECKPOINT-INDEX.json").write_text(json.dumps(index, indent=2))
    return index


def main() -> int:
    t0 = time.perf_counter()
    acct = compute_exact_accounting()
    (PKG / "results" / "baseline_accounting.json").write_text(json.dumps(acct, indent=2))
    idx = export_checkpoints(seed=301)
    print(f"Exported {len(idx['checkpoints'])} checkpoints and baseline_accounting.json in {time.perf_counter() - t0:.2f}s")
    for k, v in idx["checkpoints"].items():
        print(" ", k, "->", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
