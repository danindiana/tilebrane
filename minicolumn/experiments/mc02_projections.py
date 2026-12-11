#!/usr/bin/env python3
"""MC-02 — can a memory-only minicolumn LEARN its key/value/query projections (and write gate)?

Task: P key->label pairs, then distractor steps (key-like, empty label block), then a corrupted
query key; predict the queried label. Keys and bindings are fresh every episode; no flags.

Learners (identical architecture, optimiser, batch, steps, episode stream):
  fixed_random     random W_K/W_V/W_Q, gate and readout trained (autograd; readout is local anyway)
  hand_designed    W_K=W_Q=key channels, W_V=label channels, gate off; readout trained.
                   On the transformed interface it is applied (a) naively and (b) with the
                   inverse rotation folded in ('oracle_unrotated', PRIVILEGED).
  bptt             autograd through the whole episode (conventional training)
  local_transport  Hebbian only: exact forward-only traces, error delivered as W_O^T e
  local_dfa        Hebbian only: same traces, error delivered through a fixed random matrix
Controls: frozen (untrained), shuffled_supervision (bptt with permuted labels).

Usage: python experiments/mc02_projections.py --family dev [--steps 3000] [--seeds 3]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.traces import hebbian_trace_grads  # noqa: E402
from src.learning.train import evaluate, train  # noqa: E402
from src.primitives.minicolumn import MCConfig, Minicolumn, n_params  # noqa: E402
from src.provenance import run_header, save_json  # noqa: E402
from src.seeds import FAMILIES  # noqa: E402
from src.tasks import AssocCfg, assoc_batch, mixing_matrix  # noqa: E402

TRAIN_TASK = dict(P=6, K=8, dk=16, distractors=2, corruption=0.3)
TEST_TASKS = {
    "in_distribution": dict(P=6, distractors=2, corruption=0.3),
    "higher_load_P10": dict(P=10, distractors=2, corruption=0.3),
    "more_distractors_6": dict(P=6, distractors=6, corruption=0.3),
    "clean_query": dict(P=6, distractors=2, corruption=0.0),
}
D_K = D_V = 16
BATCH = 128


def build(mem, learner, interface):
    tc = AssocCfg(**TRAIN_TASK, interface=interface)
    gate = "none" if learner.startswith("hand_designed") or learner == "oracle_unrotated" else "learned"
    cfg = MCConfig(d_in=tc.D, n_out=tc.K, d_k=D_K, d_v=D_V, mem=mem, gate=gate, eta=1.0)
    m = Minicolumn(cfg)
    if learner in ("hand_designed", "oracle_unrotated"):
        Wk = torch.zeros(D_K, tc.D); Wk[:, : tc.dk] = torch.eye(tc.dk)
        Wv = torch.zeros(D_V, tc.D); Wv[: tc.K, tc.dk : tc.dk + tc.K] = torch.eye(tc.K)
        if learner == "oracle_unrotated":  # x' = Q x  ->  use W Q^T (privileged knowledge of Q)
            Qt = torch.tensor(mixing_matrix(tc.D), dtype=torch.float32)
            Wk, Wv = Wk @ Qt.T, Wv @ Qt.T
        with torch.no_grad():
            m.W_K.weight.copy_(Wk); m.W_Q.weight.copy_(Wk); m.W_V.weight.copy_(Wv)
    return m, tc


def run_one(args):
    mem, learner, interface, seed, steps = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m, tc = build(mem, learner, interface)

    def batch_fn_for(over):
        cfg = AssocCfg(**{**TRAIN_TASK, **over}, interface=interface)
        return lambda rng: assoc_batch(cfg, BATCH, rng)[:2]

    train_fn = batch_fn_for({})
    params, grad_fn, shuffle = None, None, False
    if learner in ("fixed_random", "hand_designed", "oracle_unrotated"):
        params = [p for n, p in m.named_parameters() if n.startswith(("W_O", "w_g"))]
    elif learner == "frozen":
        params = []
    elif learner == "shuffled_supervision":
        shuffle = True
    elif learner == "local_transport":
        grad_fn = lambda mod, x, y: hebbian_trace_grads(mod, x, y, feedback="transport")
    elif learner == "local_dfa":
        B_fb = torch.randn(tc.K, D_V, generator=torch.Generator().manual_seed(seed + 17)) / np.sqrt(tc.K)
        grad_fn = lambda mod, x, y: hebbian_trace_grads(mod, x, y, feedback="dfa", B_fb=B_fb)
    tr = train(m, train_fn, steps, seed, params=params, grad_fn=grad_fn, shuffle_labels=shuffle,
               log_every=max(1, steps // 20))
    res = {name: evaluate(m, batch_fn_for(over), seed + 100000, n_batches=32) for name, over in TEST_TASKS.items()}
    gate_mean = None
    if m.cfg.gate == "learned":  # how strongly are write vs distractor vs query steps gated?
        x, _, _ = assoc_batch(AssocCfg(**TRAIN_TASK, interface=interface), 512, np.random.default_rng(seed + 5))
        with torch.no_grad():
            g = torch.sigmoid(m.w_g(x)).squeeze(-1)
        P, Dn = TRAIN_TASK["P"], TRAIN_TASK["distractors"]
        gate_mean = dict(write=float(g[:, :P].mean()), distractor=float(g[:, P : P + Dn].mean()), query=float(g[:, -1].mean()))
    return dict(mem=mem, learner=learner, interface=interface, seed=seed, steps=steps,
                n_trainable=sum(p.numel() for p in (params if params is not None else m.parameters())),
                n_params_total=n_params(m), acc=res, gate_mean=gate_mean,
                final_train_acc=tr["history"][-1]["acc"] if tr["history"] else None,
                curve=tr["history"], train_s=tr["train_s"], chance=1 / TRAIN_TASK["K"])


def jobs(seeds, steps):
    out = []
    for interface, mem, seed in itertools.product(["structured", "transformed"], ["hebbian", "delta"], seeds):
        learners = ["frozen", "fixed_random", "hand_designed", "bptt", "shuffled_supervision"]
        if interface == "transformed":
            learners.append("oracle_unrotated")
        if mem == "hebbian":
            learners += ["local_transport", "local_dfa"]
        out += [(mem, l, interface, seed, steps) for l in learners]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev", choices=["dev", "val", "confirm"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    seeds = list(FAMILIES[a.family])[: a.seeds]
    out = run_header("MC-02", a.family, seeds)
    out["train_task"], out["test_tasks"], out["d_k"], out["batch"] = TRAIN_TASK, TEST_TASKS, D_K, BATCH
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(run_one, jobs(seeds, a.steps)))
    out["wall_s"] = time.time() - t0
    path = ROOT / "results" / f"mc02_{a.family}_s{a.steps}.json"
    save_json(path, out)
    print("wrote", path, f"{out['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
