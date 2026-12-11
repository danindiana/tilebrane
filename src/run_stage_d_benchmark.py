#!/usr/bin/env python3
"""Stage D — Complete 6-Task Behavioral Benchmark Suite (T1-T6) & Ablations.

Evaluates 8 models + 4 Tilebrane-CMS ablations across all 6 frozen tasks (EXPERIMENTS.md):
  1. Validation split: seeds [201, 202, 203] -> results/stage_d_validation.json
  2. Untouched confirmation split: seeds [301, 302, 303] -> results/stage_d_confirmation.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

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
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)


def _stats(vals: List[float]) -> Dict[str, object]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "per_seed": [round(float(v), 4) for v in vals],
    }


class _ChanceModel:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def fit(self, _split, **_kw):
        pass

    def consolidate(self, _split):
        pass

    def evaluate(self, split) -> float:
        preds = self.rng.integers(0, 4, size=split.y.shape[0])
        return float((preds == split.y.numpy()).mean())


class _HilbertbraneWrapper:
    def __init__(self, seed: int):
        self.hb = HilbertbraneMini(
            HilbertbraneConfig(motor_fan_in=3, precision="q12_det", learning_rule="three_factor", lr=0.005, seed=seed)
        )

    def fit(self, split, epochs: int = 2, **_kw):
        # Match trial budget to keep runtime reasonable while faithfully running online 3-factor Q12
        self.hb.train_online(split, epochs=min(epochs, 2))

    def consolidate(self, _split):
        pass

    def evaluate(self, split) -> float:
        return self.hb.evaluate(split)["motor_action_acc"]


class _LinearWrapper:
    def __init__(self, _seed: int):
        self.m = LinearRidgeBaseline(reg=1.0)

    def fit(self, split, **_kw):
        self.m.fit(split)

    def consolidate(self, _split):
        pass

    def evaluate(self, split) -> float:
        return self.m.evaluate(split)


class _MLPWrapper:
    def __init__(self, seed: int):
        self.m = MLP2LayerBaseline(seed=seed, hidden=128, lr=3e-3)

    def fit(self, split, epochs: int = 25, **_kw):
        self.m.fit(split, epochs=epochs)

    def consolidate(self, _split):
        pass

    def evaluate(self, split) -> float:
        return self.m.evaluate(split)


def build_model_factories() -> Dict[str, Callable[[int], object]]:
    return {
        "Chance": lambda s: _ChanceModel(s),
        "LinearRidge": lambda s: _LinearWrapper(s),
        "MLP_2Layer": lambda s: _MLPWrapper(s),
        "Hilbertbrane_Mini": lambda s: _HilbertbraneWrapper(s),
        "BPTT_GRU": lambda s: BPTTGRUModel(seed=s, hidden=128, lr=4e-3, use_ewc=False),
        "BPTT_GRU_EWC": lambda s: BPTTGRUModel(seed=s, hidden=128, lr=4e-3, use_ewc=True, ewc_lambda=400.0),
        "EProp_ALIF": lambda s: EPropALIFModel(seed=s, n_hid=128, lr_out=0.04, lr_hid=0.015),
        "Tilebrane_CMS": lambda s: TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=s)),
        # Ablations of Candidate 3
        "Tilebrane_no_Hopfield": lambda s: TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_hopfield_mem=False, seed=s)),
        "Tilebrane_no_XdG": lambda s: TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_xdg=False, seed=s)),
        "Tilebrane_no_Cons": lambda s: TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_consolidation=False, seed=s)),
        "Tilebrane_no_MultiTS": lambda s: TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, use_multitimescale=False, seed=s)),
    }


def evaluate_suite(seeds: List[int]) -> Dict[str, object]:
    factories = build_model_factories()
    out: Dict[str, Dict[str, object]] = {}

    for mname, make_m in factories.items():
        t_m = time.perf_counter()
        print(f"=== Evaluating {mname} across seeds {seeds} ===")
        t1_s, t2_s, t3_s, t4_s = [], [], [], []
        t5_pre, t5_post = [], []
        t6_a0, t6_b, t6_a1, t6_fgt = [], [], [], []

        for s in seeds:
            # T1: 4-class classification
            tr1, te1 = make_t1_classification(s)
            m1 = make_m(s)
            m1.fit(tr1, epochs=25)
            t1_s.append(m1.evaluate(te1))

            # T2: Delayed stimulus identity (tau=16)
            tr2, te2 = make_t2_delayed_identity(s)
            m2 = make_m(s)
            m2.fit(tr2, epochs=28)
            t2_s.append(m2.evaluate(te2))

            # T3: Associative recall from partial cues (novel per episode)
            tr3, te3 = make_t3_associative_recall(s)
            m3 = make_m(s)
            m3.fit(tr3, epochs=28)
            t3_s.append(m3.evaluate(te3))

            # T4: Context-dependent action selection (4-class XOR)
            tr4, te4 = make_t4_context_action(s)
            m4 = make_m(s)
            m4.fit(tr4, epochs=28)
            t4_s.append(m4.evaluate(te4))

            # T5: Adaptation after mapping reversal (120-trial rapid budget)
            trA5, teA5, adB5, teB5 = make_t5_reversal_adaptation(s)
            m5 = make_m(s)
            m5.fit(trA5, epochs=25)
            t5_pre.append(m5.evaluate(teA5))
            # Adapt on 120 trials (equivalent to 6 quick passes over the 120-trial adaptation window)
            m5.fit(adB5, epochs=12)
            t5_post.append(m5.evaluate(teB5))

            # T6: Continual retention (Context 0 -> consolidate -> Context 1, zero replay)
            trA6, teA6, trB6, teB6 = make_t6_continual_retention(s)
            m6 = make_m(s)
            m6.fit(trA6, epochs=25)
            a0 = m6.evaluate(teA6)
            m6.consolidate(trA6)
            m6.fit(trB6, epochs=25)
            b1 = m6.evaluate(teB6)
            a1 = m6.evaluate(teA6)
            t6_a0.append(a0)
            t6_b.append(b1)
            t6_a1.append(a1)
            t6_fgt.append(a0 - a1)

        out[mname] = {
            "T1_classification": _stats(t1_s),
            "T2_delayed_identity": _stats(t2_s),
            "T3_associative_recall": _stats(t3_s),
            "T4_context_action": _stats(t4_s),
            "T5_pre_reversal_A": _stats(t5_pre),
            "T5_post_reversal_B": _stats(t5_post),
            "T6_A_before": _stats(t6_a0),
            "T6_B_acc": _stats(t6_b),
            "T6_A_retention": _stats(t6_a1),
            "T6_forgetting_drop": _stats(t6_fgt),
            "elapsed_s": round(time.perf_counter() - t_m, 2),
        }
        print(
            f"  {mname:22s} | T1={out[mname]['T1_classification']['mean']:.3f} "
            f"T2={out[mname]['T2_delayed_identity']['mean']:.3f} "
            f"T3={out[mname]['T3_associative_recall']['mean']:.3f} "
            f"T4={out[mname]['T4_context_action']['mean']:.3f} "
            f"T5={out[mname]['T5_post_reversal_B']['mean']:.3f} "
            f"T6_B={out[mname]['T6_B_acc']['mean']:.3f} "
            f"T6_RetA={out[mname]['T6_A_retention']['mean']:.3f} "
            f"({out[mname]['elapsed_s']}s)"
        )
    return {"seeds": seeds, "models": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "confirmation", "both"], default="both")
    args = ap.parse_args()

    if args.split in ("validation", "both"):
        t0 = time.perf_counter()
        res_v = evaluate_suite([201, 202, 203])
        res_v["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
        p = ROOT / "results" / "stage_d_validation.json"
        p.write_text(json.dumps(res_v, indent=2))
        print(f"Saved {p} in {res_v['total_elapsed_s']}s")

    if args.split in ("confirmation", "both"):
        t0 = time.perf_counter()
        res_c = evaluate_suite([301, 302, 303])
        res_c["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
        p = ROOT / "results" / "stage_d_confirmation.json"
        p.write_text(json.dumps(res_c, indent=2))
        print(f"Saved {p} in {res_c['total_elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
