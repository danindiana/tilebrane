#!/usr/bin/env python3
"""TILEBRANE-CMS v0.2.0 Benchmark Runner (Validation [501..503] & Untouched Confirmation [701..705]).

Evaluates all 7 v0.2.0 tasks (T1_rot, T2_delay, T2b_dist, T3_stream_rot, T4_ctx_rot, T5_adapt,
T6_overlap 8-context) + Out-of-Distribution Rotation Control (Q_OOD) across:
- TilebraneCMS_v020 (hilbert_3d block-sparse microcolumns, streaming FIFO memory, overlapping XdG, cons)
- Ablations: v020 -StreamMem, v020 -MultiTS, v020 -XdG, v020 -Cons, v020 DenseRec
- Matched controls: BPTT_GRU, BPTT_GRU+EWC, BPTT_GRU+XdG, EProp_ALIF, EProp_ALIF+XdG,
                    CausalRunningAvgLinear, CausalRunningAvgMLP

Reports BOTH per-seed pass/fail criteria AND aggregate mean +- sample std separately!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_v020 import (
    BPTTGRU_v020,
    CausalRunningAvgLinear,
    CausalRunningAvgMLP,
    EPropALIF_v020,
    TilebraneCMSv020,
    TilebraneV020Config,
)
from tasks_v020 import (
    D_IN,
    apply_rotation,
    make_orthogonal_matrix,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t2b_delayed_distractor,
    make_t3_streaming_associative,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_overlapping_continual,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED_SPLITS = {
    "dev": [401, 402, 403],
    "val": [501, 502, 503],
    "confirm": [701, 702, 703, 704, 705],
}

# Pre-registered thresholds from PROTOCOLS-v0.2.0.md
PER_SEED_THRESH = {
    "T1_rot": 0.90,
    "T2_delay": 0.90,
    "T2b_dist": 0.80,
    "T3_stream": 0.75,
    "T4_ctx_rot": 0.90,
    "T5_adapt": 0.85,
    "T6_new": 0.85,
    "T6_ret": 0.80,
}

AGG_THRESH = {
    "T1_rot": 0.95,
    "T2_delay": 0.95,
    "T2b_dist": 0.85,
    "T3_stream": 0.80,
    "T4_ctx_rot": 0.95,
    "T5_adapt": 0.90,
    "T6_new": 0.90,
    "T6_ret": 0.85,
}


def build_model(name: str, seed: int):
    if name == "Tilebrane_v020":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed))
    if name == "v020_no_StreamMem":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed, use_streaming_mem=False))
    if name == "v020_no_MultiTS":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed, use_multi_timescale=False))
    if name == "v020_no_XdG":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed, use_xdg=False))
    if name == "v020_no_Cons":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed, use_consolidation=False))
    if name == "v020_DenseRec":
        return TilebraneCMSv020(TilebraneV020Config(seed=seed, topology="dense_full"))
    if name == "BPTT_GRU":
        return BPTTGRU_v020(seed=seed, use_ewc=False, use_xdg=False)
    if name == "BPTT_GRU_EWC":
        return BPTTGRU_v020(seed=seed, use_ewc=True, ewc_lambda=250.0, use_xdg=False)
    if name == "BPTT_GRU_XdG":
        return BPTTGRU_v020(seed=seed, use_ewc=False, use_xdg=True)
    if name == "EProp_ALIF":
        return EPropALIF_v020(seed=seed, use_xdg=False)
    if name == "EProp_ALIF_XdG":
        return EPropALIF_v020(seed=seed, use_xdg=True)
    if name == "CausalAvg_Linear":
        return CausalRunningAvgLinear()
    if name == "CausalAvg_MLP":
        return CausalRunningAvgMLP(seed=seed)
    raise ValueError(name)


def eval_model_on_seed(name: str, seed: int) -> Dict[str, float]:
    # Common Haar-random orthogonal rotation Q_train for this seed (REV-01)
    q_train = make_orthogonal_matrix(D_IN, seed + 50000)
    # Independent unseen out-of-distribution rotation Q_OOD (Correction 1!)
    q_ood = make_orthogonal_matrix(D_IN, seed + 90000)

    out: Dict[str, float] = {}

    # 1. T1_rot + OOD rotation non-invariance test
    tr1_raw, te1_raw = make_t1_classification(seed, q_rot=None)
    tr1 = apply_rotation(tr1_raw, q_train)
    te1 = apply_rotation(te1_raw, q_train)
    te1_ood = apply_rotation(te1_raw, q_ood)
    m1 = build_model(name, seed + 1)
    m1.fit(tr1, epochs=26)
    out["T1_rot"] = m1.evaluate(te1)
    out["T1_OOD_rot"] = m1.evaluate(te1_ood)

    # 2. T2_delay (causal running average retained!)
    tr2, te2 = make_t2_delayed_identity(seed, q_rot=q_train)
    m2 = build_model(name, seed + 2)
    m2.fit(tr2, epochs=28)
    out["T2_delay"] = m2.evaluate(te2)

    # 3. T2b_dist (adversarial distractors during delay — separates temporal models from running average!)
    tr2b, te2b = make_t2b_delayed_distractor(seed, q_rot=q_train)
    m2b = build_model(name, seed + 3)
    m2b.fit(tr2b, epochs=28)
    out["T2b_dist"] = m2b.evaluate(te2b)

    # 4. T3_stream (strictly streaming bounded-slot associative recall under Q_train!)
    tr3, te3 = make_t3_streaming_associative(seed, n_pairs=4, q_rot=q_train)
    m3 = build_model(name, seed + 4)
    m3.fit(tr3, epochs=30)
    out["T3_stream"] = m3.evaluate(te3)

    # 5. T4_ctx_rot (XOR context-action under Q_train)
    tr4, te4 = make_t4_context_action(seed, q_rot=q_train)
    m4 = build_model(name, seed + 5)
    m4.fit(tr4, epochs=28)
    out["T4_ctx_rot"] = m4.evaluate(te4)

    # 6. T5_adapt (mapping reversal)
    trA5, teA5, adB5, teB5 = make_t5_reversal_adaptation(seed, q_rot=q_train)
    m5 = build_model(name, seed + 6)
    m5.fit(trA5, epochs=26)
    out["T5_pre"] = m5.evaluate(teA5)
    m5.fit(adB5, epochs=16)
    out["T5_adapt"] = m5.evaluate(teB5)

    # 7. T6_overlap (8 sequential overlapping contexts, 50% active -> ~25% pairwise overlap!)
    trs6, tes6 = make_t6_overlapping_continual(seed, n_contexts=8, q_rot=q_train)
    m6 = build_model(name, seed + 7)
    new_accs = []
    for c in range(len(trs6)):
        m6.fit(trs6[c], epochs=22)
        new_accs.append(m6.evaluate(tes6[c]))
        if hasattr(m6, "consolidate"):
            m6.consolidate(trs6[c])
    # Final retention across all 7 earlier contexts (0..6) after learning all 8 sequentially!
    ret_accs = [m6.evaluate(tes6[c]) for c in range(len(trs6) - 1)]
    out["T6_new"] = float(np.mean(new_accs))
    out["T6_ret"] = float(np.mean(ret_accs))
    out["T6_all8_final"] = float(np.mean([m6.evaluate(tes6[c]) for c in range(len(trs6))]))
    return out


def run_split(split_name: str, models: List[str]) -> Dict[str, object]:
    seeds = SEED_SPLITS[split_name]
    print(f"\n=== Running TILEBRANE-CMS v0.2.0 Benchmark [{split_name.upper()}] seeds={seeds} ===")
    t0 = time.perf_counter()
    summary: Dict[str, object] = {}

    for mname in models:
        tm0 = time.perf_counter()
        per_seed_records = []
        for s in seeds:
            rec = eval_model_on_seed(mname, s)
            rec["seed"] = s
            per_seed_records.append(rec)

        metrics = [k for k in per_seed_records[0] if k != "seed"]
        agg: Dict[str, object] = {}
        per_seed_pass_counts: Dict[str, int] = {}
        agg_pass_flags: Dict[str, bool] = {}

        for mk in metrics:
            vals = [r[mk] for r in per_seed_records]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg[mk] = {
                "mean": round(mean_v, 4),
                "std": round(std_v, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "per_seed": [round(v, 4) for v in vals],
            }
            if mk in PER_SEED_THRESH:
                per_seed_pass_counts[mk] = int(sum(v >= PER_SEED_THRESH[mk] for v in vals))
                agg_pass_flags[mk] = bool(mean_v >= AGG_THRESH[mk])

        # Count how many of the 7 task criteria pass (T6 requires both T6_new and T6_ret)
        tasks_agg_pass = (
            int(agg_pass_flags["T1_rot"])
            + int(agg_pass_flags["T2_delay"])
            + int(agg_pass_flags["T2b_dist"])
            + int(agg_pass_flags["T3_stream"])
            + int(agg_pass_flags["T4_ctx_rot"])
            + int(agg_pass_flags["T5_adapt"])
            + int(agg_pass_flags["T6_new"] and agg_pass_flags["T6_ret"])
        )
        # Count seeds that simultaneously pass ALL 7 criteria!
        full_seed_passes = 0
        for r in per_seed_records:
            ok = all(r[mk] >= th for mk, th in PER_SEED_THRESH.items())
            if ok:
                full_seed_passes += 1

        summary[mname] = {
            "elapsed_s": round(time.perf_counter() - tm0, 2),
            "aggregate": agg,
            "per_seed_pass_counts": per_seed_pass_counts,
            "aggregate_pass_flags": agg_pass_flags,
            "tasks_passed_aggregate_of_7": tasks_agg_pass,
            "seeds_passing_all_7_of_n": f"{full_seed_passes}/{len(seeds)}",
        }
        print(
            f"  {mname:18s} | T1={agg['T1_rot']['mean']:.3f} (OOD={agg['T1_OOD_rot']['mean']:.3f}) "
            f"T2={agg['T2_delay']['mean']:.3f} T2b={agg['T2b_dist']['mean']:.3f} "
            f"T3={agg['T3_stream']['mean']:.3f} T4={agg['T4_ctx_rot']['mean']:.3f} "
            f"T5={agg['T5_adapt']['mean']:.3f} T6={agg['T6_new']['mean']:.3f}/{agg['T6_ret']['mean']:.3f} | "
            f"agg={tasks_agg_pass}/7 all7_seeds={full_seed_passes}/{len(seeds)} ({time.perf_counter()-tm0:.1f}s)"
        )

    out = {
        "split": split_name,
        "seeds": seeds,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_seed_thresholds": PER_SEED_THRESH,
        "aggregate_thresholds": AGG_THRESH,
        "models": summary,
    }
    out_path = RESULTS_DIR / f"v020_benchmark_{split_name}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "val", "confirm"], required=True)
    args = ap.parse_args()

    all_models = [
        "Tilebrane_v020",
        "v020_no_StreamMem",
        "v020_no_MultiTS",
        "v020_no_XdG",
        "v020_no_Cons",
        "v020_DenseRec",
        "BPTT_GRU",
        "BPTT_GRU_EWC",
        "BPTT_GRU_XdG",
        "EProp_ALIF",
        "EProp_ALIF_XdG",
        "CausalAvg_Linear",
        "CausalAvg_MLP",
    ]
    run_split(args.split, all_models)


if __name__ == "__main__":
    main()
