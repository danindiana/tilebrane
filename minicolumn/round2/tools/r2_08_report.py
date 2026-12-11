#!/usr/bin/env python3
"""R2-08 report: tables vs baselines and H2-13a-d verdicts under the thresholds registered in
HYPOTHESES-R2.md before running (decision aids; 2 seeds, exploratory)."""
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]


def main(fam="dev2"):
    d = json.loads((R2 / "results" / f"r2_08_{fam}.json").read_text())
    b2 = json.loads((R2 / "results" / f"r2_02_{fam}_s3000.json").read_text())["runs"]
    b4 = json.loads((R2 / "results" / f"r2_04_{fam}_s4000.json").read_text())["runs"]
    A, B = d["partA_runs"] + b2, d["partB_runs"] + b4

    def a(kind, axis, v):
        return float(np.mean([t["acc"] for r in A if r["kind"] == kind for t in r["tests"] if t["axis"] == axis and t["value"] == v]))

    def b(kind, dd, axis, v):
        return float(np.mean([t["acc"] for r in B if r["kind"] == kind and r["d"] == dd for t in r["tests"] if t["axis"] == axis and t["value"] == v]))
    out = [f"# R2-08 slot skip-write ({fam}, seeds {d['seeds']})\n", "## Part A — assoc2 (R2-02 protocol, d = 32, 1056 floats)\n"]
    kindsA = ["slots_skip_st", "slots_skip_soft", "slots_weakest", "slots_fifo", "slots_gated", "delta", "unbounded"]
    cols = [("P", 4), ("P", 8), ("P", 16), ("P", 24), ("P", 32), ("delay", 4), ("delay", 16), ("delay", 32), ("irrelevant", 16), ("rho", 0.8), ("partial", 0.5)]
    out.append("| kind | " + " | ".join(f"{x}={v}" for x, v in cols) + " |\n|" + "---|" * (len(cols) + 1))
    for k in kindsA:
        out.append(f"| {k} | " + " | ".join(f"{a(k, x, v):.3f}" for x, v in cols) + " |")
    out.append("\n## Part B — MC-03 (R2-04 protocol)\n")
    colsB = [("delay", 2), ("delay", 8), ("delay", 16), ("delay", 32), ("delay", 48), ("extra_load", 8), ("distractors", 8)]
    out.append("| kind | d | " + " | ".join(f"{x}={v}" for x, v in colsB) + " |\n|" + "---|" * (len(colsB) + 2))
    for k in ["slots_skip_st", "slots_skip_soft", "slots", "slots_cand", "delta", "unbounded"]:
        for dd in (16, 24, 32, 48):
            out.append(f"| {k} | {dd} | " + " | ".join(f"{b(k, dd, x, v):.3f}" for x, v in colsB) + " |")
    out.append("\n## Write-weight profile at delay 16 (seed means)\n")
    for key in ("gate_profile_assoc_delay16", "gate_profile_ambig_d32_delay16"):
        out.append(f"**{key}**\n")
        for k, per in d[key].items():
            fields = list(next(iter(per.values())))
            out.append(f"- {k}: " + ", ".join(f"{f} {np.mean([p[f] for p in per.values()]):.3f}" for f in fields))
        out.append("")
    # verdicts
    st, so = "slots_skip_st", "slots_skip_soft"
    v = {}
    a16, a32, small = a(st, "delay", 16), a(st, "delay", 32), min(a(st, "P", p) for p in (4, 8, 16))
    v["H2-13a"] = ("SUPPORTED" if a16 >= 0.90 and a32 >= 0.90 and small >= 0.90 else "CONTRADICTED" if a16 < 0.50 else "INCONCLUSIVE",
                   f"delay16 {a16:.3f}, delay32 {a32:.3f}, min P<=16 {small:.3f}")
    b16 = b(st, 32, "delay", 16)
    v["H2-13b"] = ("SUPPORTED" if b16 >= 0.80 else "CONTRADICTED" if b16 < 0.50 else "INCONCLUSIVE", f"d32 delay16 {b16:.3f}")
    gA = d["gate_profile_assoc_delay16"][st]; gB = d["gate_profile_ambig_d32_delay16"][st]
    dA = np.mean([p["items"] - p["delay_fillers"] for p in gA.values()]); dB = np.mean([p["items"] - p["delay_fillers"] for p in gB.values()])
    v["H2-13c"] = ("SUPPORTED" if min(dA, dB) >= 0.5 else "CONTRADICTED" if max(dA, dB) < 0.2 else "MIXED",
                   f"items-fillers assoc2 {dA:.3f}, MC-03 {dB:.3f}")
    gapA, gapB = a(st, "delay", 16) - a(so, "delay", 16), b(st, 32, "delay", 16) - b(so, 32, "delay", 16)
    v["H2-13d"] = ("SUPPORTED" if max(gapA, gapB) >= 0.05 else "CONTRADICTED" if max(gapA, gapB) <= 0 else "INCONCLUSIVE",
                   f"skip_st - skip_soft at delay16: assoc2 {gapA:+.3f}, MC-03 d32 {gapB:+.3f}")
    out.append("## Verdicts (pre-registered thresholds)\n\n| id | verdict | numbers |\n|---|---|---|")
    for k, (verd, num) in v.items():
        out.append(f"| {k} | **{verd}** | {num} |")
    (R2 / "results" / f"R2-08-TABLES-{fam}.md").write_text("\n".join(out))
    (R2 / "results" / f"r2_08_{fam}_verdicts.json").write_text(json.dumps(v, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
