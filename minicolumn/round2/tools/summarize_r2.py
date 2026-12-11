#!/usr/bin/env python3
"""Summarise round-2 result files into markdown tables (round2/results/R2-TABLES.md).
Means over seeds, with the min..max range. Pareto frontiers are computed on seed-mean accuracy."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
RES = R2 / "results"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def mr(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    return f"{np.mean(xs):.3f}" if len(xs) == 1 or max(xs) - min(xs) < 5e-4 else f"{np.mean(xs):.3f} ({min(xs):.2f}–{max(xs):.2f})"


def pareto(points):
    """points: list of (cost, acc, label) -> labels on the frontier (lower cost, higher acc)."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    front, best = [], -1
    for c, a, lab in pts:
        if a > best + 1e-9:
            front.append((c, a, lab)); best = a
    return front


def r202(d, out):
    out.append(f"## R2-02 memory representations ({d['seed_family']}, seeds {d['seeds']}, {d['steps']} steps)\n")
    runs = d["runs"]
    kinds = list(dict.fromkeys(r["kind"] for r in runs))
    axes = list(d["axes"])
    for ax in axes:
        vals = d["axes"][ax]
        out.append(f"### axis `{ax}` (others at base; * = outside training range)\n")
        hdr = "| kind | floats | " + " | ".join(f"{v}{'*' if next(t['ood'] for t in runs[0]['tests'] if t['axis']==ax and t['value']==v) else ''}" for v in vals) + " |"
        out.append(hdr); out.append("|" + "---|" * (len(vals) + 2))
        for k in kinds:
            rs = [r for r in runs if r["kind"] == k]
            cells = [mr([next(t["acc"] for t in r["tests"] if t["axis"] == ax and t["value"] == v) for r in rs]) for v in vals]
            out.append(f"| {k} | {rs[0]['persistent_floats']} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("### replacement / retention: accuracy by item age at P = 24 (16-slot capacity)\n")
    out.append("| kind | age 0–7 | age 8–15 | age 16–23 |\n|---|---|---|---|")
    for k in kinds:
        rs = [r for r in runs if r["kind"] == k]
        out.append(f"| {k} | " + " | ".join(mr([r["P24_by_age"][a] for r in rs]) for a in ("age_0_7", "age_8_15", "age_16_23")) + " |")
    out.append("\n### write gate: relevant vs irrelevant-source items (irrelevant = 8)\n")
    out.append("| kind | gate_rel | gate_irr |\n|---|---|---|")
    for k in kinds:
        rs = [r for r in runs if r["kind"] == k]
        t = [next(t for t in r["tests"] if t["axis"] == "irrelevant" and t["value"] == 8) for r in rs]
        out.append(f"| {k} | {mr([x['gate_rel'] for x in t])} | {mr([x['gate_irr'] for x in t])} |")
    out.append("")


def r204(d, out):
    out.append(f"## R2-04 matched resources ({d['seed_family']}, seeds {d['seeds']}, {d['steps']} steps)\n")
    runs = d["runs"]
    g = defaultdict(list)
    for r in runs:
        g[(r["kind"], r["d"])].append(r)
    for ax, vals in d["sweeps"].items():
        out.append(f"### sweep `{ax}` — accuracy (* = beyond training range)\n")
        ood = {t["value"]: t["ood"] for t in runs[0]["tests"] if t["axis"] == ax}
        out.append("| kind | d | persistent B (bf16, at base) | " + " | ".join(f"{v}{'*' if ood[v] else ''}" for v in vals) + " |")
        out.append("|" + "---|" * (len(vals) + 3))
        for (k, dd), rs in sorted(g.items()):
            pb = next(t["persistent_bytes"] for t in rs[0]["tests"] if t["axis"] == ax)
            out.append(f"| {k} | {dd} | {pb} | " + " | ".join(mr([next(t["acc"] for t in r["tests"] if t["axis"] == ax and t["value"] == v) for r in rs]) for v in vals) + " |")
        out.append("")
    for ax, v in (("delay", 2), ("delay", 16), ("extra_load", 8), ("distractors", 4), ("delay", 48)):
        pts_b, pts_f, pts_t, pts_x = [], [], [], []
        for (k, dd), rs in g.items():
            ts = [next(t for t in r["tests"] if t["axis"] == ax and t["value"] == v) for r in rs]
            a = float(np.mean([t["acc"] for t in ts]))
            lab = f"{k}/d{dd}"
            pts_b.append((ts[0]["persistent_bytes"], a, lab)); pts_f.append((ts[0]["flops"], a, lab))
            pts_t.append((ts[0]["bytes_touched"], a, lab)); pts_x.append((float(np.mean([r["train_s"] for r in rs])), a, lab))
        out.append(f"### Pareto frontiers at {ax} = {v}\n")
        for name, pts in (("persistent bytes", pts_b), ("FLOPs/tick", pts_f), ("state bytes touched/tick", pts_t), ("training wall s", pts_x)):
            out.append(f"* **{name}**: " + " → ".join(f"{lab} ({c:.0f}, {a:.3f})" for c, a, lab in pareto(pts)))
        out.append("")


def r205(d, out):
    out.append(f"## R2-05 trace compression ({d['seed_family']}, seeds {d['seeds']}, {d['steps']} steps)\n")
    runs = d["runs"]
    tests = list(runs[0]["acc"])
    out.append("| mem | learner | trace floats | bf16 tiles | " + " | ".join(tests) + " | cos(gate w) init | cos(gate w) end | cos(W_K) end | gate rel/irr |")
    out.append("|" + "---|" * (len(tests) + 8))
    for key in dict.fromkeys((r["mem"], r["learner"]) for r in runs):
        rs = [r for r in runs if (r["mem"], r["learner"]) == key]
        c = lambda f, p: mr([(r[f] or {}).get(p) for r in rs]) if rs[0][f] else "—"  # noqa: E731
        out.append(f"| {key[0]} | {key[1]} | {rs[0]['trace_floats']} | {rs[0]['trace_tiles_bf16']} | " + " | ".join(mr([r["acc"][t] for r in rs]) for t in tests)
                   + f" | {c('cos_init', 'w_g.weight')} | {c('cos_end', 'w_g.weight')} | {c('cos_end', 'W_K.weight')} | {mr([r['gate_rel'] for r in rs])} / {mr([r['gate_irr'] for r in rs])} |")
    out.append("")


def r206(d, out):
    out.append(f"## R2-06 collective pilot ({d['seed_family']}, seeds {d['seeds']}, {d['steps']} steps)\n")
    out.append(f"Layout: {d['layout']}\n")
    out.append("| routing | mem | state floats (total) | msg floats/tick | params | base | rows2cols2 | delay8 (ood) | comm lesion | msgs permuted |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    runs = d["runs"]
    for key in dict.fromkeys((r["routing"], r["mem"]) for r in runs):
        rs = [r for r in runs if (r["routing"], r["mem"]) == key]
        out.append(f"| {key[0]} | {key[1]} | {rs[0]['state_floats_total']} | {rs[0]['message_floats_per_tick']} | {rs[0]['n_params']} | "
                   + " | ".join(mr([r.get(f) for r in rs]) for f in ("acc_base", "acc_rows2cols2", "acc_delay8_ood", "acc_base_comm_lesion", "acc_base_msg_permuted")) + " |")
    out.append("")


def r203(d, out):
    out.append(f"## R2-03 candidate preservation ({d['seed_family']}, d = {d['d']}; probes on trained vs untrained same-init models)\n")
    runs = d["runs"]
    fields = ["clueA_row_acc_tA", "clueA_row_acc_tB_minus_1", "candset_jaccard_h_tB_minus_1", "candset_jaccard_h_mem_tB_minus_1",
              "write_fidelity_target_item", "read_probe_acc_clueB", "loss_through_writes", "loss_through_read",
              "cond_candidate_acc", "margin_vs_row_competitors", "margin_vs_col_competitors"]
    out.append("| kind | trained? | " + " | ".join(fields) + " |")
    out.append("|" + "---|" * (len(fields) + 2))
    for k in dict.fromkeys(r["kind"] for r in runs):
        for u in (False, True):
            rs = [r for r in runs if r["kind"] == k and r["untrained"] == u]
            out.append(f"| {k} | {'no' if u else 'yes'} | " + " | ".join(mr([r.get(f) for r in rs]) for f in fields) + " |")
    out.append(f"\nCandidate-set Jaccard chance: {mr([r['candset_jaccard_chance'] for r in runs])}\n")
    out.append("### clue order and timing (trained models)\n")
    keys = list(runs[0]["order_timing"])
    out.append("| kind | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1))
    for k in dict.fromkeys(r["kind"] for r in runs):
        rs = [r for r in runs if r["kind"] == k and not r["untrained"]]
        out.append(f"| {k} | " + " | ".join(mr([r["order_timing"][x] for r in rs]) for x in keys) + " |")
    o = d["oracles"]
    out.append("\nPrivileged references (seed-mean): " + "; ".join(
        f"{c}: " + ", ".join(f"{m} {np.mean([o[s][c][m] for s in o]):.3f}" for m in o[next(iter(o))][c]) for c in o[next(iter(o))]) + "\n")


def main(fam="dev2"):
    out = [f"# Round-2 summary tables ({fam})\n", "Generated by `round2/tools/summarize_r2.py`. Exploratory: 2 seeds, no acceptance thresholds.\n"]
    for pat, fn in (("r2_02_{f}_s3000.json", r202), ("r2_03_{f}_d32.json", r203), ("r2_04_{f}_s4000.json", r204),
                    ("r2_05_{f}_s3000.json", r205), ("r2_06_{f}_s3000.json", r206)):
        d = load(pat.format(f=fam))
        if d:
            fn(d, out)
        else:
            out.append(f"## {pat.format(f=fam)} — not available\n")
    for extra in sorted(RES.glob(f"r2_06_{fam}_s*_*.json")):  # subset re-runs (e.g. oracle positive control)
        out.append(f"_(subset run: `{extra.name}`)_\n")
        r206(json.loads(extra.read_text()), out)
    (RES / f"R2-TABLES-{fam}.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
