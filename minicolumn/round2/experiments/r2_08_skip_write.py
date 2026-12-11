#!/usr/bin/env python3
"""R2-08 — slot memory with a trainable SKIP-WRITE (follow-up to the R2-02/R2-04 slot delay collapse).

Two new slot write policies (r2/memory.py), same state budget as plain slots:
  skip_st    hard write-or-skip in the forward pass, straight-through gradient to the gate
  skip_soft  continuous blend slot <- (1-g) slot + g new
Both evict the weakest slot (lowest decayed retained write weight G).

Part A re-uses the R2-02 job (assoc2, d = 32, identical training mixture, eval streams and seeds).
Part B re-uses the R2-04 job (MC-03 family, d in {16, 24, 32, 48}).
Results are paired against the published R2-02 / R2-04 baselines (same seeds, same eval episodes).
Diagnostic (H2-13c): mean write weight on item ticks vs delay/filler ticks vs clue ticks.
Hypotheses H2-13a-d were registered in HYPOTHESES-R2.md before this script was run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "round2" / "experiments"))
import r2_02_memory_representations as E2  # noqa: E402
import r2_04_matched_resources as E4  # noqa: E402
from round2.r2.column import Column2  # noqa: E402
from round2.r2.common import R2, data_seeds, paired, run_header, save_json  # noqa: E402
from round2.r2.tasks2 import assoc2_batch  # noqa: E402
from src.tasks import ambig_batch  # noqa: E402

NEW = {"slots_skip_st": "skip_st", "slots_skip_soft": "skip_soft"}
for k, pol in NEW.items():  # registered before the pool forks -> visible in workers
    E2.KINDS[k] = ("slots", pol)
_make4 = E4.make


def make4(kind, d):
    if kind in NEW:
        return Column2(E4.BASE.D, E4.BASE.K, mem="slots", d=d, d_h=E4.D_H, policy=NEW[kind])
    return _make4(kind, d)


E4.make = make4
_cost4 = E4.cost


def cost4(kind, d, T):  # same storage and read as plain slots; the skip only removes writes
    return _cost4("slots" if kind in NEW else kind, d, T)


E4.cost = cost4


def runA(args):
    kind, seed, steps = args
    return E2.job((kind, seed, steps))


def runB(args):
    kind, d, seed, steps = args
    return E4.job((kind, d, seed, steps))


def load(path, model):
    model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def gate_profile_assoc(kind, seed, delay=16):
    m = load(R2 / "checkpoints" / "r2_02" / f"{kind}_{seed}.pt", E2.make(kind))
    cfg = replace(E2.BASE, delay=delay)
    x, _, _ = assoc2_batch(cfg, 512, np.random.default_rng([seed, 41]))
    _, rec = m(x, record_steps=set(range(cfg.T)))
    g = torch.stack([rec[t]["info"]["g"].squeeze(-1) for t in range(cfg.T)], 1).numpy()
    n = cfg.P + cfg.irrelevant
    return {"items": float(g[:, :n].mean()), "delay_fillers": float(g[:, n:n + delay].mean()), "query": float(g[:, -1].mean())}


@torch.no_grad()
def gate_profile_ambig(kind, d, seed, delay=16):
    m = load(R2 / "checkpoints" / "r2_04" / f"{kind}_d{d}_{seed}.pt", E4.make(kind, d))
    cfg = replace(E4.BASE, delay=delay)
    x, _, meta = ambig_batch(cfg, 512, np.random.default_rng([seed, 41]))
    _, rec = m(x, record_steps=set(range(cfg.T)))
    g = torch.stack([rec[t]["info"]["g"].squeeze(-1) for t in range(cfg.T)], 1).numpy()
    n, tA, tB = meta["n_items"], meta["tA"], meta["tB"]
    return {"items": float(g[:, :n].mean()), "clueA": float(g[:, tA].mean()), "delay_fillers": float(g[:, tA + 1:tB].mean()),
            "clueB": float(g[:, tB].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    seeds = data_seeds(a.family, a.n)
    out = run_header("R2-08", a.family, seeds, new_policies=NEW, partA="R2-02 job, 3000 steps", partB="R2-04 job, 4000 steps",
                     hypotheses="HYPOTHESES-R2.md H2-13a-d (registered before running)")
    jobsA = [(k, s, 3000) for k in NEW for s in seeds]
    jobsB = [(k, d, s, 4000) for k in NEW for d in E4.DIMS for s in seeds]
    jobsB.sort(key=lambda j: -j[1])
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fa = [ex.submit(runA, j) for j in jobsA]
        fb = [ex.submit(runB, j) for j in jobsB]
        out["partA_runs"] = [f.result() for f in fa]
        out["partB_runs"] = [f.result() for f in fb]
    out["wall_s"] = time.time() - t0
    torch.set_num_threads(8)
    out["gate_profile_assoc_delay16"] = {k: {s: gate_profile_assoc(k, s) for s in seeds} for k in list(NEW) + ["slots_weakest"]}
    out["gate_profile_ambig_d32_delay16"] = {k: {s: gate_profile_ambig(k, 32, s) for s in seeds} for k in list(NEW) + ["slots"]}

    # paired comparisons against the published baselines (same seeds, same eval episodes)
    b2 = json.loads((R2 / "results" / f"r2_02_{a.family}_s3000.json").read_text())["runs"]
    b4 = json.loads((R2 / "results" / f"r2_04_{a.family}_s4000.json").read_text())["runs"]

    def accA(runs, kind, axis, v):
        return [next(t["acc"] for t in next(r for r in runs if r["kind"] == kind and r["seed"] == s)["tests"]
                     if t["axis"] == axis and t["value"] == v) for s in seeds]

    def accB(runs, kind, d, axis, v):
        return [next(t["acc"] for t in next(r for r in runs if r["kind"] == kind and r["d"] == d and r["seed"] == s)["tests"]
                     if t["axis"] == axis and t["value"] == v) for s in seeds]
    cmp = {}
    for k in NEW:
        for axis, v in (("delay", 16), ("delay", 32), ("P", 16), ("P", 24), ("irrelevant", 16), ("rho", 0.8), ("partial", 0.5)):
            cmp[f"A_{k}_minus_slots_weakest_{axis}{v}"] = paired(accA(out["partA_runs"], k, axis, v), accA(b2, "slots_weakest", axis, v))
        for d in E4.DIMS:
            for axis, v in (("delay", 8), ("delay", 16), ("delay", 48), ("extra_load", 8), ("distractors", 8)):
                cmp[f"B_{k}_d{d}_minus_slots_{axis}{v}"] = paired(accB(out["partB_runs"], k, d, axis, v), accB(b4, "slots", d, axis, v))
                cmp[f"B_{k}_d{d}_minus_delta_{axis}{v}"] = paired(accB(out["partB_runs"], k, d, axis, v), accB(b4, "delta", d, axis, v))
    out["paired_vs_baselines"] = cmp
    save_json(R2 / "results" / f"r2_08_{a.family}.json", out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
