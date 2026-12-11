#!/usr/bin/env python3
"""R2-04 — matched-resource scaling on the MC-03 (delayed ambiguity) task family.

Persistent-state budgets S = d*d (+ d_h = 32 working state) with d in {16, 24, 32, 48}:
  slots, hardnn, hebbian, delta, hybrid      bounded, budget-matched (see r2/memory.make_memory)
  slots_cand                                 slots + explicit candidate register (+n floats; R2-03 diagnostic)
  recurrent                                  leaky diagonal recurrent state of S floats (no fast memory)
  unbounded                                  unrestricted attention (one slot per step; state grows with T)
Independent sweeps from BASE (rows=cols=3, delay 4): sequence length (delay), association load
(extra_load), distractors. Reported per model: accuracy, persistent bytes (bf16), FLOPs per tick,
persistent bytes touched per tick, training wall time and analytic training FLOPs.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from round2.r2.column import Column2, RecurrentOnly  # noqa: E402
from round2.r2.common import R2, build, data_seeds, eval_correct, init_seed, run_header, save_checkpoint, save_json, train  # noqa: E402
from round2.r2.memory import ops_per_tick  # noqa: E402
from src.tasks import AmbigCfg, ambig_batch  # noqa: E402

BATCH, D_H = 128, 32
BASE = AmbigCfg(rows=3, cols=3, extra_load=0, delay=4, distractors=0)
SPACE = dict(rows=[2, 3, 4], cols=[2, 3, 4], extra_load=[0, 2, 4, 8], delay=list(range(1, 17)), distractors=[0, 1, 2, 4],
             corruption=[0.0, 0.3], similarity=[0.0, 0.5])
SWEEPS = {"delay": [2, 8, 16, 32, 48], "extra_load": [0, 4, 8, 16], "distractors": [0, 2, 4, 8]}
TRAIN_MAX = {"delay": 16, "extra_load": 8, "distractors": 4}
DIMS = [16, 24, 32, 48]
KINDS = ["slots", "hardnn", "hebbian", "delta", "hybrid", "slots_cand", "recurrent", "unbounded"]


def make(kind, d):
    if kind == "recurrent":
        return RecurrentOnly(BASE.D, BASE.K, S=d * d)
    if kind == "slots_cand":
        return Column2(BASE.D, BASE.K, mem="slots", d=d, d_h=D_H, cand=True)
    return Column2(BASE.D, BASE.K, mem=kind, d=d, d_h=D_H)


def batch_fn(rng):
    kw = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
    kw["delay"] = max(kw["delay"], kw["distractors"])
    return ambig_batch(replace(BASE, **kw), BATCH, rng)[:2]


def cost(kind, d, T):
    """Analytic per-tick FLOPs and persistent bytes (bf16) for one column at sequence length T."""
    Din = BASE.D
    common = 0 if kind == "recurrent" else 3 * 2 * d * (Din + D_H) + 2 * (Din + D_H)  # projections + gate
    if kind == "recurrent":
        S = d * d
        return {"flops": 2 * S * Din + 6 * S, "bytes_touched": 2 * S * 2, "persistent_bytes": 2 * S}
    hu = 2 * D_H * (Din + d + D_H) + 6 * D_H  # working-state update
    mk = {"slots_cand": "slots"}.get(kind, kind)
    o = ops_per_tick(mk, d, T=T)
    extra = (3 * (d // 2)) if kind == "slots_cand" else 0
    pf = o["persistent_floats"] + D_H + (d // 2 if kind == "slots_cand" else 0)
    return {"flops": common + hu + o["flops"] + extra, "bytes_touched": o["bytes_touched_bf16"] + 4 * D_H,
            "persistent_bytes": 2 * pf}


def job(args):
    kind, d, seed, steps = args
    torch.set_num_threads(1)
    m = build(lambda: make(kind, d), init_seed(seed))
    tr = train(m, batch_fn, steps, seed, init_seed(seed), log_every=max(1, steps // 20))
    rows = []
    for axis, vals in SWEEPS.items():
        for v in vals:
            kw = {axis: v}
            if axis == "distractors":
                kw["delay"] = max(BASE.delay, v)
            cfg = replace(BASE, **kw)
            ok = eval_correct(m, lambda rng, cfg=cfg: ambig_batch(cfg, BATCH, rng)[:2], seed + 100000, 8)
            rows.append(dict(axis=axis, value=v, ood=v > TRAIN_MAX[axis], T=cfg.T, acc=float(ok.mean()), **cost(kind, d, cfg.T)))
    T_avg = np.mean([BASE.rows * BASE.cols + 4 + 1 + 8.5 + 1])  # mean training length (approx.)
    train_flops = 3 * cost(kind, d, int(T_avg))["flops"] * T_avg * BATCH * steps
    sha = save_checkpoint(m, R2 / "checkpoints" / "r2_04" / f"{kind}_d{d}_{seed}.pt", {"kind": kind, "d": d, "seed": seed, "init_seed": init_seed(seed)})
    return dict(kind=kind, d=d, seed=seed, init_seed=init_seed(seed), n_params=sum(p.numel() for p in m.parameters()),
                tests=rows, train_s=tr["train_s"], train_flops_est=float(train_flops), curve=tr["history"], ckpt_sha256=sha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dims", default=",".join(map(str, DIMS)))
    ap.add_argument("--kinds", default=",".join(KINDS))
    a = ap.parse_args()
    seeds = data_seeds(a.family, a.n)
    dims = [int(x) for x in a.dims.split(",")]
    out = run_header("R2-04", a.family, seeds, init_seeds=[init_seed(s) for s in seeds], base=BASE.to_dict(),
                     space=SPACE, sweeps=SWEEPS, steps=a.steps, dims=dims)
    jobs = [(k, d, s, a.steps) for k in a.kinds.split(",") for d in dims for s in seeds]
    jobs.sort(key=lambda j: -(j[1] * (3 if j[0] in ("unbounded", "hybrid") else 1)))  # longest first
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(job, jobs))
    out["wall_s"] = time.time() - t0
    save_json(R2 / "results" / f"r2_04_{a.family}_s{a.steps}.json", out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
