#!/usr/bin/env python3
"""R2-02 — competing memory representations in otherwise-matched minicolumns (assoc2 task).

Every model is Column2(d=32, d_h=32, use_A=True) with the SAME projections, gate, working state
and readout; only the memory differs. Bounded kinds hold d*d = 1024 persistent floats:
  slots_weakest / slots_fifo / slots_gated   bounded softmax KV attention, 16 slots, 3 replacement policies
  hardnn                                     16 slots, hard nearest-neighbour read (straight-through)
  hebbian, delta                             32x32 matrix
  hybrid                                     8 slots + 16x32 delta matrix
  unbounded                                  reference: one slot per time step (NOT budget-matched)

Training mixture (one condition sampled per batch): P in 4..24, rho in {0,.3,.6}, partial in
{0,.25,.5}, irrelevant in {0,4,8}, delay in 0..8, corruption 0.2.  P > 16 forces replacement in the
16-slot memories.
Evaluation: one axis varied at a time from BASE; replacement measured by accuracy vs item age.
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
from round2.r2.column import Column2  # noqa: E402
from round2.r2.common import R2, build, data_seeds, init_seed, run_header, save_checkpoint, save_json, train  # noqa: E402
from round2.r2.tasks2 import Assoc2, assoc2_batch  # noqa: E402

BATCH, STEPS, D = 128, 3000, 32
BASE = Assoc2(P=8, rho=0.0, partial=0.0, corruption=0.2, irrelevant=0, delay=2)
SPACE = dict(P=list(range(4, 25)), rho=[0.0, 0.3, 0.6], partial=[0.0, 0.25, 0.5], irrelevant=[0, 4, 8], delay=list(range(0, 9)))
AXES = {"P": [4, 8, 16, 24, 32], "rho": [0.0, 0.3, 0.6, 0.8], "partial": [0.0, 0.25, 0.5, 0.75],
        "irrelevant": [0, 4, 8, 16], "delay": [0, 4, 16, 32]}
TRAIN_RANGE = {"P": (4, 24), "rho": (0, 0.6), "partial": (0, 0.5), "irrelevant": (0, 8), "delay": (0, 8)}
KINDS = {"slots_weakest": ("slots", "weakest"), "slots_fifo": ("slots", "fifo"), "slots_gated": ("slots", "gated"),
         "hardnn": ("hardnn", "weakest"), "hebbian": ("hebbian", None), "delta": ("delta", None),
         "hybrid": ("hybrid", None), "unbounded": ("unbounded", None)}
T_MAX = 48  # >= longest evaluated episode (41 steps)


def make(kind):
    mem, pol = KINDS[kind]
    return Column2(BASE.D, BASE.K, mem=mem, d=D, d_h=32, T_max=T_MAX, policy=pol or "weakest")


def batch_fn(rng):
    kw = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
    return assoc2_batch(replace(BASE, **kw), BATCH, rng)[:2]


@torch.no_grad()
def evaluate(m, cfg, seed, nb=8):
    rng = np.random.default_rng([seed + 100000, 2])
    ok, age, g_rel, g_irr = [], [], [], []
    for _ in range(nb):
        x, y, meta = assoc2_batch(cfg, BATCH, rng)
        logits, rec = m(x, record_steps=set(range(cfg.P + cfg.irrelevant)))
        ok.append((logits.argmax(-1) == y).numpy())
        age.append(meta["age"])
        g = torch.stack([rec[t]["info"]["g"].squeeze(-1) for t in sorted(rec)], 1).numpy()
        g_rel.append(g[meta["is_rel"]]); g_irr.append(g[~meta["is_rel"]])
    ok, age = np.concatenate(ok), np.concatenate(age)
    gi = np.concatenate(g_irr) if cfg.irrelevant else np.array([])
    return dict(acc=float(ok.mean()), ok=ok, age=age, gate_rel=float(np.concatenate(g_rel).mean()),
                gate_irr=float(gi.mean()) if gi.size else None)


def job(args):
    kind, seed, steps = args
    torch.set_num_threads(1)
    m = build(lambda: make(kind), init_seed(seed))
    tr = train(m, batch_fn, steps, seed, init_seed(seed), log_every=150)
    rows = []
    for axis, vals in AXES.items():
        for v in vals:
            ev = evaluate(m, replace(BASE, **{axis: v}), seed)
            lo, hi = TRAIN_RANGE[axis]
            rows.append(dict(axis=axis, value=v, ood=not (lo <= v <= hi), acc=ev["acc"], gate_rel=ev["gate_rel"], gate_irr=ev["gate_irr"]))
    # replacement / retention by item age at P=24 (beyond the 16-slot capacity)
    ev = evaluate(m, replace(BASE, P=24), seed, nb=16)
    by_age = {f"age_{lo}_{hi}": float(ev["ok"][(ev["age"] >= lo) & (ev["age"] <= hi)].mean()) for lo, hi in ((0, 7), (8, 15), (16, 23))}
    sha = save_checkpoint(m, R2 / "checkpoints" / "r2_02" / f"{kind}_{seed}.pt", {"kind": kind, "seed": seed, "init_seed": init_seed(seed)})
    return dict(kind=kind, seed=seed, init_seed=init_seed(seed), persistent_floats=m.persistent_floats(),
                n_params=sum(p.numel() for p in m.parameters()), tests=rows, P24_by_age=by_age,
                curve=tr["history"], train_s=tr["train_s"], ckpt_sha256=sha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    seeds = data_seeds(a.family, a.n)
    out = run_header("R2-02", a.family, seeds, init_seeds=[init_seed(s) for s in seeds], base=BASE.to_dict(),
                     space=SPACE, axes=AXES, steps=a.steps, d=D)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(job, [(k, s, a.steps) for k in KINDS for s in seeds]))
    out["wall_s"] = time.time() - t0
    save_json(R2 / "results" / f"r2_02_{a.family}_s{a.steps}.json", out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
