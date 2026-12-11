#!/usr/bin/env python3
"""R2-05 — forward-local gradient compression (memory-only round-1 column, d_k = d_v = 16).

Task: assoc2 with IRRELEVANT-SOURCE distractors that carry labels (so the write gate matters).
Learners (same model, init, data stream, Adam 3e-3, 3000 steps, batch 128):
  bptt (autograd) | exact | no_gate | meanx | sketch1 | sketch4 | sketch8      on the Hebbian column
  bptt | approx (exact-form traces applied to the delta rule)                    on the delta column
Measured: gradient cosine to autograd per parameter group (at init and at the end of training),
test accuracy (in-distribution and shifted), trace floats and bf16 tiles per column.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from round2.r2.common import R2, build, data_seeds, eval_correct, init_seed, run_header, save_checkpoint, save_json, train  # noqa: E402
from round2.r2.tasks2 import Assoc2, assoc2_batch  # noqa: E402
from round2.r2.traces2 import trace_floats, trace_grads  # noqa: E402
from src.primitives.minicolumn import MCConfig, Minicolumn  # noqa: E402

BATCH, STEPS, DK = 128, 3000, 16
BASE = Assoc2(P=6, irrelevant=8, delay=1, corruption=0.2)
SPACE = dict(P=list(range(4, 11)), irrelevant=[0, 4, 8], rho=[0.0, 0.3], partial=[0.0, 0.25], delay=[0, 1, 2, 3, 4])
TESTS = {"base_irr8": {}, "irr0": {"irrelevant": 0}, "irr16_ood": {"irrelevant": 16}, "P10": {"P": 10}}
LEARNERS = [("hebbian", "bptt"), ("hebbian", "exact"), ("hebbian", "no_gate"), ("hebbian", "meanx"),
            ("hebbian", "sketch1"), ("hebbian", "sketch4"), ("hebbian", "sketch8"), ("delta", "bptt"), ("delta", "approx")]


def make(mem):
    return Minicolumn(MCConfig(d_in=BASE.D, n_out=BASE.K, d_k=DK, d_v=DK, mem=mem, gate="learned", eta=1.0, lam=1.0))


def batch_fn(rng):
    kw = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
    return assoc2_batch(replace(BASE, **kw), BATCH, rng)[:2]


def mode_of(learner):
    if learner.startswith("sketch"):
        return "sketch", int(learner[6:])
    return {"approx": "exact"}.get(learner, learner), 0


def grad_agreement(m, learner, seed, n=6):
    """Cosine between the learner's gradient and autograd, per parameter group, mean over batches."""
    if learner == "bptt":
        return None
    mode, r = mode_of(learner)
    rng = np.random.default_rng([seed, 77])
    gen = torch.Generator().manual_seed(seed)
    cos = {}
    for _ in range(n):
        x, y = batch_fn(rng)
        g, _ = trace_grads(m, x, y, mode, r=r, gen=gen)
        m.zero_grad()
        F.cross_entropy(m(x), y).backward()
        for name, p in m.named_parameters():
            c = F.cosine_similarity(g[name].reshape(-1), p.grad.reshape(-1), dim=0).item() if p.grad.abs().sum() > 0 else float("nan")
            cos.setdefault(name, []).append(c)
    m.zero_grad()
    return {k: float(np.nanmean(v)) for k, v in cos.items()}


def job(args):
    mem, learner, seed, steps = args
    torch.set_num_threads(1)
    m = build(lambda: make(mem), init_seed(seed))
    cos_init = grad_agreement(m, learner, seed)
    gf = None
    if learner != "bptt":
        mode, r = mode_of(learner)
        gen = torch.Generator().manual_seed(init_seed(seed) + 1)
        gf = lambda mod, x, y: trace_grads(mod, x, y, mode, r=r, gen=gen)  # noqa: E731
    tr = train(m, batch_fn, steps, seed, init_seed(seed), grad_fn=gf, log_every=max(1, steps // 20))
    cos_end = grad_agreement(m, learner, seed + 1)
    acc = {}
    for name, over in TESTS.items():
        cfg = replace(BASE, **over)
        acc[name] = float(eval_correct(m, lambda rng, cfg=cfg: assoc2_batch(cfg, BATCH, rng)[:2], seed + 100000, 16).mean())
    with torch.no_grad():  # gate on relevant vs irrelevant items
        x, _, meta = assoc2_batch(BASE, 512, np.random.default_rng([seed, 5]))
        g = torch.sigmoid(m.w_g(x[:, : BASE.P + BASE.irrelevant])).squeeze(-1).numpy()
    mode, r = mode_of(learner)
    floats = 0 if learner == "bptt" else trace_floats(mode, DK, DK, BASE.D, r)
    sha = save_checkpoint(m, R2 / "checkpoints" / "r2_05" / f"{mem}_{learner}_{seed}.pt", {"mem": mem, "learner": learner, "seed": seed})
    return dict(mem=mem, learner=learner, seed=seed, init_seed=init_seed(seed), acc=acc, cos_init=cos_init, cos_end=cos_end,
                gate_rel=float(g[meta["is_rel"]].mean()), gate_irr=float(g[~meta["is_rel"]].mean()),
                trace_floats=floats, trace_tiles_bf16=math.ceil(floats / 1024) if floats else 0,
                curve=tr["history"], train_s=tr["train_s"], ckpt_sha256=sha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    seeds = data_seeds(a.family, a.n)
    out = run_header("R2-05", a.family, seeds, init_seeds=[init_seed(s) for s in seeds], base=BASE.to_dict(), space=SPACE, steps=a.steps)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(job, [(mem, l, s, a.steps) for mem, l in LEARNERS for s in seeds]))
    out["wall_s"] = time.time() - t0
    save_json(R2 / "results" / f"r2_05_{a.family}_s{a.steps}.json", out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
