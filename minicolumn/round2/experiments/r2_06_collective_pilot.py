#!/usr/bin/env python3
"""R2-06 — early collective-computation pilot: distributed delayed-ambiguity resolution.

8 columns on a ring. The round-1 MC-03 episode is SPLIT across modules:
  column 4 sees only the write phase (items [a | b | label]),
  column 2 sees only clue A, column 6 sees only clue B,
  column 0 is the ONLY decision port and sees no sensory input at all.
No single module observes enough to answer. THINK_TICKS empty ticks follow clue B so messages
can propagate (local routing: clue -> memory holder 2 hops; memory holder -> port 4 hops).
Configurations: routing in {none, oracle (2->4, 6->4, 4->0), local ring, learned content routing}
x memory in {slots, delta}; plus 'centralized' = one column that sees everything with ~8x the
per-column state (matched total persistent floats).
Test-time controls: communication lesion, message permutation across episodes.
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
from round2.r2.common import R2, build, data_seeds, eval_correct, init_seed, run_header, save_checkpoint, save_json, train  # noqa: E402
from round2.r2.population import Population  # noqa: E402
from src.tasks import AmbigCfg, ambig_batch  # noqa: E402

N, MEMCOL, ACOL, BCOL, PORT = 8, 4, 2, 6, 0
THINK_TICKS, BATCH = 8, 64
BASE = AmbigCfg(rows=3, cols=3, extra_load=0, delay=4)
SPACE = dict(rows=[2, 3], cols=[2, 3], delay=[2, 3, 4, 5, 6], extra_load=[0, 2])
ORACLE_EDGES = [(ACOL, MEMCOL), (BCOL, MEMCOL), (MEMCOL, PORT)]
CONFIGS = [(r, m) for r in ("none", "oracle", "local", "learned") for m in ("slots", "delta")] + [("centralized", "slots"), ("centralized", "delta")]


def split(x, meta):
    """(B,T,D) episode -> (B, T+THINK, N, D) per-column inputs."""
    B, T, D = x.shape
    xs = torch.zeros(B, T + THINK_TICKS, N, D, dtype=x.dtype)
    n, tA, tB = meta["n_items"], meta["tA"], meta["tB"]
    xs[:, :n, MEMCOL] = x[:, :n]
    xs[:, tA, ACOL] = x[:, tA]
    xs[:, tB, BCOL] = x[:, tB]
    return xs


def central(x, meta):
    B, T, D = x.shape
    return torch.cat([x, torch.zeros(B, THINK_TICKS, D, dtype=x.dtype)], 1)[:, :, None, :]


def make(routing, mem):
    if routing == "centralized":
        # 8 x (d^2 + d_h) persistent floats: slots d=16 -> 8*(256+16)=2176; one column d=45 (2025) + d_h=128
        return Population(1, BASE.D, BASE.K, d=45, d_h=128, m=16, mem=mem, routing="none", port=0)
    return Population(N, BASE.D, BASE.K, d=16, d_h=16, m=16, mem=mem, routing=routing, edges=ORACLE_EDGES, port=PORT)


def fn_for(routing, cfg=None):
    conv = central if routing == "centralized" else split

    def fn(rng):
        c = cfg if cfg is not None else replace(BASE, **{k: v[rng.integers(len(v))] for k, v in SPACE.items()})
        x, y, meta = ambig_batch(c, BATCH, rng)
        return conv(x, meta), y
    return fn


def job(args):
    routing, mem, seed, steps, eval_only = args
    torch.set_num_threads(1)
    m = build(lambda: make(routing, mem), init_seed(seed))
    ck = R2 / "checkpoints" / "r2_06" / (f"{routing}_{mem}_{seed}.pt" if steps == 3000 else f"{routing}_{mem}_{seed}_s{steps}.pt")
    if eval_only:  # evaluate an existing checkpoint with the identical evaluation code; no training
        m.load_state_dict(torch.load(ck, map_location="cpu")["state_dict"])
        tr = {"history": None, "train_s": None}
    else:
        tr = train(m, fn_for(routing), steps, seed, init_seed(seed), log_every=max(1, steps // 20))
    out = dict(routing=routing, mem=mem, seed=seed, init_seed=init_seed(seed), n_params=sum(p.numel() for p in m.parameters()),
               state_floats_total=m.state_floats_per_column() * m.N, message_floats_per_tick=m.message_floats_per_tick(),
               curve=tr["history"], train_s=tr["train_s"])
    tests = {"base": BASE, "rows2cols2": replace(BASE, rows=2, cols=2), "delay8_ood": replace(BASE, delay=8)}
    for name, cfg in tests.items():
        out[f"acc_{name}"] = float(eval_correct(m, fn_for(routing, cfg), seed + 100000, 16).mean())
    if routing not in ("none", "centralized"):
        m.lesion_comm = True
        out["acc_base_comm_lesion"] = float(eval_correct(m, fn_for(routing, BASE), seed + 100000, 16).mean())
        m.lesion_comm = False
        m.permute_messages = True
        torch.manual_seed(seed)
        out["acc_base_msg_permuted"] = float(eval_correct(m, fn_for(routing, BASE), seed + 100000, 16).mean())
        m.permute_messages = False
    if eval_only:
        import hashlib
        out["ckpt_sha256"] = hashlib.sha256(ck.read_bytes()).hexdigest()
    else:
        out["ckpt_sha256"] = save_checkpoint(m, ck, {"routing": routing, "mem": mem, "seed": seed})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--eval_only", action="store_true", help="evaluate existing checkpoints (no training)")
    ap.add_argument("--configs", default="", help="comma list routing:mem to run a subset (e.g. oracle:slots,oracle:delta)")
    a = ap.parse_args()
    configs = [tuple(c.split(":")) for c in a.configs.split(",")] if a.configs else CONFIGS
    seeds = data_seeds(a.family, a.n)
    out = run_header("R2-06", a.family, seeds, init_seeds=[init_seed(s) for s in seeds], base=BASE.to_dict(), space=SPACE,
                     layout=dict(N=N, memory_holder=MEMCOL, clueA=ACOL, clueB=BCOL, port=PORT, think_ticks=THINK_TICKS, oracle_edges=ORACLE_EDGES),
                     steps=a.steps, eval_only=a.eval_only)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out["runs"] = list(ex.map(job, [(r, m, s, a.steps, a.eval_only) for r, m in configs for s in seeds]))
    out["wall_s"] = time.time() - t0
    save_json(R2 / "results" / (f"r2_06_{a.family}_s{a.steps}" + ("_" + a.configs.replace(":", "-").replace(",", "_") if a.configs else "") + ("_evalonly" if a.eval_only else "") + ".json"), out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
