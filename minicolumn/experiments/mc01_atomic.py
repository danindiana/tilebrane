#!/usr/bin/env python3
"""MC-01 — atomic primitive: storage/retrieval of novel associations, capacity, interference,
stability and cost, for d in {4,8,16,32,64,128}. Float64 NumPy reference only (no training,
except the ridge readout of the recurrent-only control).

Parts
  A  capacity & interference of memory-only variants (state-matched slot memory: d/2 slots)
  B  long-stream stability of matrix memories, checked against Proposition P1
  C  recurrent state alone (random reservoir + optimal ridge readout) vs memory alone
  D  analytic cost (state floats, FLOPs per write/read)

Usage: python experiments/mc01_atomic.py --family dev|val|confirm [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.reference.memory_ref import (MatrixMemory, NormalizedLinearMemory, SlotMemory,  # noqa: E402
                                      delta_rule_frobenius_bound)
from src.seeds import FAMILIES  # noqa: E402
from src.provenance import run_header, save_json  # noqa: E402

DIMS = [4, 8, 16, 32, 64, 128]
LOADS = [0.25, 0.5, 1.0, 2.0, 4.0]


def unit_rows(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def make_memory(name, d):
    if name == "hebbian":
        return MatrixMemory(d, d, "hebbian")
    if name == "delta_eta1":
        return MatrixMemory(d, d, "delta", eta=1.0)
    if name == "delta_eta0.5":
        return MatrixMemory(d, d, "delta", eta=0.5)
    if name == "normlinear":
        return NormalizedLinearMemory(d, d)
    if name == "slots_softmax":
        return SlotMemory(max(1, d // 2), d, d, beta=4.0 * np.sqrt(d))
    if name == "slots_hopfield3":
        return SlotMemory(max(1, d // 2), d, d, beta=4.0 * np.sqrt(d), n_iter=3)
    raise ValueError(name)


VARIANTS = ["hebbian", "delta_eta1", "delta_eta0.5", "normlinear", "slots_softmax", "slots_hopfield3"]


def episode_recall(name, d, P, rng, corruption=0.0):
    K = unit_rows(rng.standard_normal((P, d)))
    V = unit_rows(rng.standard_normal((P, d)))
    m = make_memory(name, d)
    for k, v in zip(K, V):
        m.write(k, v)
    Q = K + corruption * rng.standard_normal((P, d)) / np.sqrt(d)
    R = np.stack([m.read(q) for q in Q])
    Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
    cos_true = np.sum(Rn * V, 1)
    correct = np.argmax(Rn @ V.T, 1) == np.arange(P)  # nearest stored value
    return correct, cos_true


def part_a(seeds, episodes, dims):
    rows = []
    for d in dims:
        for load in LOADS:
            P = max(1, int(round(load * d)))
            for name in VARIANTS:
                for seed in seeds:
                    rng = np.random.default_rng([seed, d, int(load * 100), VARIANTS.index(name)])
                    acc, cos, old, new, acc_noisy = [], [], [], [], []
                    for _ in range(episodes):
                        c, cs = episode_recall(name, d, P, rng)
                        acc.append(c.mean()); cos.append(cs.mean())
                        q = max(1, P // 4)
                        old.append(c[:q].mean()); new.append(c[-q:].mean())
                        cn, _ = episode_recall(name, d, P, rng, corruption=0.5)
                        acc_noisy.append(cn.mean())
                    rows.append(dict(d=d, load=load, P=P, variant=name, seed=seed,
                                     acc=float(np.mean(acc)), cos=float(np.mean(cos)),
                                     acc_oldest_quarter=float(np.mean(old)), acc_newest_quarter=float(np.mean(new)),
                                     acc_query_noise=float(np.mean(acc_noisy)), chance=1.0 / P))
        print(f"  A d={d} done", flush=True)
    return rows


def part_b(seeds, dims):
    rows = []
    for d in dims:
        n = 20 * d
        for rule in ("hebbian", "delta"):
            for lam in (1.0, 0.99, 0.95):
                for seed in seeds:
                    rng = np.random.default_rng([seed, d, int(lam * 1000), rule == "delta"])
                    m = MatrixMemory(d, d, rule, lam=lam, eta=1.0)
                    K = unit_rows(rng.standard_normal((n, d)))
                    V = unit_rows(rng.standard_normal((n, d)))
                    norms = []
                    for k, v in zip(K, V):
                        m.write(k, v)
                        norms.append(np.linalg.norm(m.M))
                    recent = max(1, d // 4)
                    R = K[-recent:] @ m.M.T
                    Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
                    acc_recent = float(np.mean(np.argmax(Rn @ V[-recent:].T, 1) == np.arange(recent)))
                    bound = delta_rule_frobenius_bound(lam, 1.0, 1.0) if rule == "delta" else None
                    rows.append(dict(d=d, rule=rule, lam=lam, seed=seed, n_writes=n,
                                     max_fro=float(max(norms)), final_fro=float(norms[-1]),
                                     p1_bound=bound if bound is None or np.isfinite(bound) else "inf",
                                     p1_holds=None if bound is None else bool(max(norms) <= bound + 1e-9),
                                     acc_most_recent_quarter_d=acc_recent))
    return rows


def reservoir_states(X, A, C):
    B, T, _ = X.shape
    h = np.zeros((B, A.shape[0]))
    for t in range(T):
        h = np.tanh(h @ A.T + X[:, t] @ C.T)
    return h


def part_c(seeds, dims, n_train=3000, n_test=500):
    """Store P pairs as steps [k; v], query step [k_m; 0]; target v_m. Ridge readout from h_T."""
    rows = []
    for d in [x for x in dims if x <= 32]:
        for load in (0.25, 0.5, 1.0):
            P = max(1, int(round(load * d)))
            for n_h_name, n_h in (("d", d), ("d2_state_matched", d * d)):
                for seed in seeds:
                    rng = np.random.default_rng([seed, d, int(load * 100), n_h])
                    A = rng.standard_normal((n_h, n_h))
                    A *= 0.9 / max(abs(np.linalg.eigvals(A)))
                    C = rng.standard_normal((n_h, 2 * d)) / np.sqrt(2 * d) * 1.5

                    def make(n):
                        K = unit_rows(rng.standard_normal((n, P, d)))
                        V = unit_rows(rng.standard_normal((n, P, d)))
                        m = rng.integers(0, P, n)
                        X = np.zeros((n, P + 1, 2 * d))
                        X[:, :P, :d], X[:, :P, d:] = K, V
                        X[:, P, :d] = K[np.arange(n), m]
                        return X, V, m

                    Xtr, Vtr, mtr = make(n_train)
                    Xte, Vte, mte = make(n_test)
                    Htr, Hte = reservoir_states(Xtr, A, C), reservoir_states(Xte, A, C)
                    Ytr = Vtr[np.arange(n_train), mtr]
                    best = None
                    for ridge in (1e-3, 1e-1, 1e1):  # chosen on a held-out slice of TRAIN
                        cut = int(0.8 * n_train)
                        W = np.linalg.solve(Htr[:cut].T @ Htr[:cut] + ridge * np.eye(n_h), Htr[:cut].T @ Ytr[:cut])
                        R = Htr[cut:] @ W
                        sc = np.mean(np.argmax(np.einsum("bd,bpd->bp", R, Vtr[cut:]), 1) == mtr[cut:])
                        if best is None or sc > best[0]:
                            best = (sc, ridge)
                    W = np.linalg.solve(Htr.T @ Htr + best[1] * np.eye(n_h), Htr.T @ Ytr)
                    R = Hte @ W
                    acc = float(np.mean(np.argmax(np.einsum("bd,bpd->bp", R, Vte), 1) == mte))
                    # memory-alone (delta, eta=1) on the identical test episodes
                    mem_acc = []
                    for b in range(n_test):
                        mm = MatrixMemory(d, d, "delta")
                        for p in range(P):
                            mm.write(Xte[b, p, :d], Xte[b, p, d:])
                        r = mm.read(Xte[b, P, :d])
                        mem_acc.append(np.argmax(Vte[b] @ r) == mte[b])
                    rows.append(dict(d=d, load=load, P=P, reservoir=n_h_name, n_h=n_h, seed=seed,
                                     ridge=best[1], reservoir_acc=acc, delta_memory_acc=float(np.mean(mem_acc)),
                                     state_floats_reservoir=n_h, state_floats_memory=d * d, chance=1.0 / P))
        print(f"  C d={d} done", flush=True)
    return rows


def part_d(dims):
    rows = []
    for d in dims:
        n = max(1, d // 2)
        rows.append(dict(d=d,
                         matrix_state_floats=d * d,
                         slot_state_floats=2 * n * d,
                         hebbian_write_flops=2 * d * d,
                         delta_write_flops=4 * d * d,  # M k (2d^2) + outer-product update (2d^2)
                         matrix_read_flops=2 * d * d,
                         slot_read_flops=4 * n * d,
                         note="analytic multiply-add counts (x2); excludes projections"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev", choices=["dev", "val", "confirm"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = list(FAMILIES[a.family])[:5]
    dims = DIMS[:3] if a.quick else DIMS
    episodes = 4 if a.quick else 20
    t0 = time.time()
    out = run_header("MC-01", a.family, seeds)
    print("part A"); out["A_capacity"] = part_a(seeds, episodes, dims)
    print("part B"); out["B_stability"] = part_b(seeds, dims)
    print("part C"); out["C_recurrent_vs_memory"] = part_c(seeds[:3], dims, n_train=800 if a.quick else 3000)
    out["D_cost"] = part_d(dims)
    out["wall_s"] = time.time() - t0
    path = ROOT / "results" / f"mc01_{a.family}{'_quick' if a.quick else ''}.json"
    save_json(path, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
