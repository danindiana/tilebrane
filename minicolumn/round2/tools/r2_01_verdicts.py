#!/usr/bin/env python3
"""Apply the FROZEN PROTOCOL-R2-01-REPRO acceptance criteria to a results file. No tuning:
thresholds are copied verbatim from the protocol table."""
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]


def verdict(accept, reject):
    return "ACCEPT" if accept else ("REJECT" if reject else "INCONCLUSIVE")


def main(path):
    d = json.loads(Path(path).read_text())
    st, f3, seeds = d["paired_stats"], d["C3_runs"], [str(s) for s in d["seeds"]]

    def acc(model, field="acc"):
        return np.array([next(r[field] for r in f3 if r["model"] == model and str(r["seed"]) == s) for s in seeds])
    cb = np.array([d["algorithmic"][s]["clue_B_only"] for s in seeds])
    out = {}
    c1 = d["C1"]
    out["C1"] = verdict(all(r["reservoir_acc"] <= r["chance"] + 0.05 for r in c1) and all(r["memory_acc"] >= 0.85 for r in c1),
                        any(r["reservoir_acc"] >= 0.8 * r["memory_acc"] for r in c1))
    c2 = [abs(st[f"C2_{i}_local_minus_bptt"]["mean_diff"]) for i in ("structured", "transformed")]
    out["C2"] = verdict(max(c2) <= 0.02, max(c2) > 0.05)
    mc, gru = acc("mc_delta"), acc("gru")
    out["C3"] = verdict(mc.min() - gru.max() >= 0.30, mc.min() <= gru.max())
    c4 = st["C4_attention_minus_mc_delta"]["mean_diff"]
    out["C4"] = "CONFIRMED (attention >= minicolumn)" if c4 >= 0.05 else ("REFUTED" if c4 <= -0.05 else "INCONCLUSIVE")
    c5 = st["C5_fastweight_minus_clueB"]["mean_diff"]
    out["C5"] = verdict(abs(c5) <= 0.08, c5 >= 0.15)
    c6a = st["C6_intact_minus_cross_lesion"]["mean_diff"]
    out["C6a"] = verdict(c6a <= 0.05, c6a >= 0.15)
    ret = acc("mc_delta", "lesion_retention_acc")
    out["C6b"] = verdict(ret.mean() <= cb.mean() + 0.10, ret.mean() >= mc.mean() - 0.05)
    c6c = st["C6_noA_trained_minus_mc_delta"]["mean_diff"]
    out["C6c"] = verdict(abs(c6c) <= 0.05, c6c <= -0.15)
    summary = {"family": d.get("family"), "seeds": seeds, "verdicts": out,
               "numbers": {"C1_rows": c1, "C2_abs_diffs": c2, "C3_min_mc": float(mc.min()), "C3_max_gru": float(gru.max()),
                           "C4_diff": c4, "C5_diff": c5, "C6a_drop": c6a, "C6b_ret_mean": float(ret.mean()),
                           "C6b_clueB_mean": float(cb.mean()), "C6b_intact_mean": float(mc.mean()), "C6c_diff": c6c,
                           "leak_lesion_mean": float(acc("mc_delta", "lesion_leak_acc").mean()),
                           "memory_lesion_mean": float(acc("mc_delta", "lesion_memory_acc").mean()),
                           "model_means": {m: float(acc(m).mean()) for m in ("mc_delta", "mc_delta_noA", "fastweight_only", "gru", "gru_attention")}},
               "paired_stats": st}
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    s = main(sys.argv[1])
    Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_verdicts.json").write_text(json.dumps(s, indent=1))
