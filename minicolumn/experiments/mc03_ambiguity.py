#!/usr/bin/env python3
"""MC-03 — delayed ambiguity resolution.

Write phase stores rows x cols items [a_i | b_j | label_ij] (+ extra unrelated items). Clue A
(a_i*) leaves `cols` candidates; after `delay` steps clue B (b_j*) leaves `rows` candidates
on its own; only the conjunction identifies the item. Bindings are fresh every episode.

Models (all trained by BPTT/Adam on the same episode stream, matched ~11k parameters):
  mc_delta        minicolumn: recurrent h (32, multi-timescale) + delta-rule memory, q = W_Q[x;h]
  mc_hebbian      same, Hebbian memory
  fastweight_only memory only (no h): query sees only the current input
  recurrent_only  minicolumn with the memory removed (leaky multi-timescale RNN)
  gru             GRU (hidden 42)
  gru_attention   GRU + softmax attention over all past inputs (conventional attention memory)
Test-time lesions on mc_delta: memory lesion (r = 0), recurrence lesion (A h = 0).
Algorithmic references (privileged channel/step parsing, structured interface only):
  intersection, nearest_neighbor, clue_B_only.

Usage: python experiments/mc03_ambiguity.py --family dev [--steps 4000] [--seeds 3]
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.train import evaluate, train  # noqa: E402
from src.primitives.minicolumn import GRUAttention, GRUBaseline, MCConfig, Minicolumn, n_params  # noqa: E402
from src.provenance import run_header, save_json  # noqa: E402
from src.seeds import FAMILIES  # noqa: E402
from src.tasks import AmbigCfg, ambig_algorithmic, ambig_batch  # noqa: E402

BATCH = 128
BASE = AmbigCfg(rows=3, cols=3, extra_load=0, delay=4, distractors=0, corruption=0.0, similarity=0.0)
TRAIN_SPACE = dict(rows=[2, 3, 4], cols=[2, 3, 4], extra_load=[0, 2, 4], delay=list(range(1, 9)),
                   distractors=[0, 1, 2], corruption=[0.0, 0.3], similarity=[0.0, 0.5])
TEST_AXES = {
    "cols": [2, 3, 4, 6],
    "delay": [1, 4, 8, 16, 32],
    "distractors": [0, 1, 2, 4],
    "corruption": [0.0, 0.3, 0.6],
    "similarity": [0.0, 0.5, 0.8],
    "extra_load": [0, 4, 8],
}
OOD_NOTE = {"cols": [6], "delay": [16, 32], "distractors": [4], "corruption": [0.6], "similarity": [0.8], "extra_load": [8]}


def make_model(name, D, K):
    if name in ("mc_delta", "mc_hebbian", "fastweight_only", "recurrent_only"):
        cfg = MCConfig(d_in=D, n_out=K, d_k=32, d_v=32, d_h=32,
                       mem={"mc_delta": "delta", "mc_hebbian": "hebbian", "fastweight_only": "delta",
                            "recurrent_only": "none"}[name], gate="learned", eta=1.0, lam=1.0)
        if name == "fastweight_only":
            cfg.d_h = 0
        if name == "recurrent_only":
            cfg.d_h = 96  # give the memory-less model the parameter budget instead
        return Minicolumn(cfg)
    if name == "gru":
        return GRUBaseline(D, 42, K)
    if name == "gru_attention":
        return GRUAttention(D, 32, 32, K)
    raise ValueError(name)


MODELS = ["mc_delta", "mc_hebbian", "fastweight_only", "recurrent_only", "gru", "gru_attention"]


def train_batch_fn(interface):
    def fn(rng):
        kw = {k: v[rng.integers(len(v))] for k, v in TRAIN_SPACE.items()}
        cfg = replace(BASE, interface=interface, **kw)
        return ambig_batch(cfg, BATCH, rng)[:2]
    return fn


def test_cfgs(interface):
    for axis, vals in TEST_AXES.items():
        for v in vals:
            kw = {axis: v}
            if axis == "distractors":
                kw["delay"] = max(BASE.delay, v)
            yield axis, v, replace(BASE, interface=interface, **kw)


def run_one(args):
    name, interface, seed, steps = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = make_model(name, BASE.D, BASE.K)
    tr = train(m, train_batch_fn(interface), steps, seed, log_every=max(1, steps // 20))
    res = []
    for axis, v, cfg in test_cfgs(interface):
        fn = lambda rng, cfg=cfg: ambig_batch(cfg, BATCH, rng)[:2]
        row = dict(axis=axis, value=v, ood=v in OOD_NOTE[axis], acc=evaluate(m, fn, seed + 100000, n_batches=8))
        if name == "mc_delta":
            for lesion in ("lesion_memory", "lesion_recurrence"):
                setattr(m.cfg, lesion, True)
                row[lesion] = evaluate(m, fn, seed + 100000, n_batches=8)
                setattr(m.cfg, lesion, False)
        res.append(row)
    return dict(model=name, interface=interface, seed=seed, steps=steps, n_params=n_params(m),
                tests=res, curve=tr["history"], train_s=tr["train_s"])


def algorithmic(seed):
    out = []
    for axis, v, cfg in test_cfgs("structured"):
        rng = np.random.default_rng([seed + 100000, 2])
        accs = {}
        for _ in range(8):
            x, y, meta = ambig_batch(cfg, BATCH, rng)
            for k, pred in ambig_algorithmic(cfg, x, meta).items():
                accs.setdefault(k, []).append(float((pred == y.numpy()).mean()))
        out.append(dict(axis=axis, value=v, **{k: float(np.mean(a)) for k, a in accs.items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev", choices=["dev", "val", "confirm"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    seeds = list(FAMILIES[a.family])[: a.seeds]
    out = run_header("MC-03", a.family, seeds)
    out["base"], out["train_space"], out["test_axes"] = BASE.to_dict(), TRAIN_SPACE, TEST_AXES
    out["algorithmic"] = {s: algorithmic(s) for s in seeds}
    t0 = time.time()
    job = [(m, i, s, a.steps) for m, i, s in itertools.product(a.models.split(","), ["structured", "transformed"], seeds)]
    job.sort(key=lambda j: j[0] != "gru_attention")  # longest first
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(run_one, job))
    out["wall_s"] = time.time() - t0
    path = ROOT / "results" / f"mc03_{a.family}_s{a.steps}.json"
    save_json(path, out)
    print("wrote", path, f"{out['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
