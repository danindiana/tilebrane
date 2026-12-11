#!/usr/bin/env python3
"""R2-01 — reproduction of the principal round-1 comparisons under the frozen protocol
round2/protocols/PROTOCOL-R2-01-REPRO.md.

Uses the ROUND-1 code unchanged (src/primitives, src/learning/traces, src/tasks,
experiments/mc03_ambiguity constants). Adds: independent init seeds, checkpoints, per-episode
paired evaluation, and the retention-vs-cross-unit lesion distinction (C6).

--family confirm  is refused unless the protocol hash in round2/manifests/FROZEN-PROTOCOLS.json
matches the protocol file on disk.
"""
from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "experiments"))
from round2.r2.common import (R2, build, data_seeds, eval_correct, init_seed, paired, run_header,  # noqa: E402
                              save_checkpoint, save_json, train)
from src.learning.traces import hebbian_trace_grads  # noqa: E402
from src.primitives.minicolumn import GRUAttention, GRUBaseline, MCConfig, Minicolumn, n_params  # noqa: E402
from src.reference.memory_ref import MatrixMemory as RefMatrix  # noqa: E402
from src.tasks import AmbigCfg, AssocCfg, ambig_algorithmic, ambig_batch, assoc_batch  # noqa: E402
import mc02_projections as R1MC02  # noqa: E402
import mc03_ambiguity as R1MC03  # noqa: E402

PROTOCOL = R2 / "protocols" / "PROTOCOL-R2-01-REPRO.md"
FROZEN = R2 / "manifests" / "FROZEN-PROTOCOLS.json"
CKPT = R2 / "checkpoints" / "r2_01"
EVAL_OFFSET = 100000
N_EVAL_BATCHES = 16


class MinicolumnR1Lesions(Minicolumn):
    """Round-1 Minicolumn + test-time lesions that round 1 lacked:
    retention: h := 0 before every step (no temporal state retention);
    leak: drop (1-a)*h but keep A h (self-retention removed, cross-unit recurrence kept)."""

    lesion_retention = False
    lesion_leak = False

    def step(self, x, h, M):
        if self.lesion_retention and h is not None:
            h = torch.zeros_like(h)
        if not self.lesion_leak:
            return super().step(x, h, M)
        c = self.cfg
        z = torch.cat([x, h], -1)
        k, v, q, g = self._proj(z)
        r = self._read(M, q)
        if c.lesion_memory:
            r = torch.zeros_like(r)
        M = self._write(M, k, v, g)
        pre = self.C(x) + (0 if c.lesion_recurrence else self.A(h)) + self.D(r)
        a = torch.sigmoid(self.alpha)
        h = a * torch.tanh(pre)
        return h, M, r


# ----------------------------------------------------------------------------- C1
def c1_reservoir(seed):
    """Round-1 MC-01C logic; reservoir weights from the init seed, episodes from the data seed."""
    rows = []
    for d in (8, 16, 32):
        P = int(0.5 * d)
        n_h = d * d
        wr = np.random.default_rng([init_seed(seed), d])
        A = wr.standard_normal((n_h, n_h)); A *= 0.9 / max(abs(np.linalg.eigvals(A)))
        C = wr.standard_normal((n_h, 2 * d)) / np.sqrt(2 * d) * 1.5
        rng = np.random.default_rng([seed, d])

        def make(n):
            K = rng.standard_normal((n, P, d)); K /= np.linalg.norm(K, axis=-1, keepdims=True)
            V = rng.standard_normal((n, P, d)); V /= np.linalg.norm(V, axis=-1, keepdims=True)
            m = rng.integers(0, P, n)
            X = np.zeros((n, P + 1, 2 * d)); X[:, :P, :d], X[:, :P, d:] = K, V; X[:, P, :d] = K[np.arange(n), m]
            return X, V, m

        def states(X):
            h = np.zeros((len(X), n_h))
            for t in range(X.shape[1]):
                h = np.tanh(h @ A.T + X[:, t] @ C.T)
            return h

        Xtr, Vtr, mtr = make(3000); Xte, Vte, mte = make(500)
        Htr, Hte = states(Xtr), states(Xte)
        Ytr = Vtr[np.arange(3000), mtr]
        best = None
        for ridge in (1e-3, 1e-1, 1e1):
            W = np.linalg.solve(Htr[:2400].T @ Htr[:2400] + ridge * np.eye(n_h), Htr[:2400].T @ Ytr[:2400])
            sc = np.mean(np.argmax(np.einsum("bd,bpd->bp", Htr[2400:] @ W, Vtr[2400:]), 1) == mtr[2400:])
            best = max(best or (sc, ridge), (sc, ridge))
        W = np.linalg.solve(Htr.T @ Htr + best[1] * np.eye(n_h), Htr.T @ Ytr)
        res_ok = np.argmax(np.einsum("bd,bpd->bp", Hte @ W, Vte), 1) == mte
        mem_ok = []
        for b in range(500):
            mm = RefMatrix(d, d, "delta")
            for p in range(P):
                mm.write(Xte[b, p, :d], Xte[b, p, d:])
            mem_ok.append(np.argmax(Vte[b] @ mm.read(Xte[b, P, :d])) == mte[b])
        rows.append(dict(d=d, P=P, seed=seed, reservoir_acc=float(res_ok.mean()), memory_acc=float(np.mean(mem_ok)), chance=1 / P))
    return rows


# ----------------------------------------------------------------------------- C2
def c2_job(args):
    seed, interface, learner = args
    torch.set_num_threads(1)
    tc = AssocCfg(**R1MC02.TRAIN_TASK, interface=interface)
    ctor = lambda: Minicolumn(MCConfig(d_in=tc.D, n_out=tc.K, d_k=R1MC02.D_K, d_v=R1MC02.D_V, mem="hebbian", gate="learned", eta=1.0))  # noqa: E731
    m = build(ctor, init_seed(seed))
    fn = lambda rng: assoc_batch(tc, R1MC02.BATCH, rng)[:2]  # noqa: E731
    gf = (lambda mod, x, y: hebbian_trace_grads(mod, x, y, feedback="transport")) if learner == "local_transport" else None
    tr = train(m, fn, 3000, seed, init_seed(seed), grad_fn=gf, log_every=150)
    ok = eval_correct(m, fn, seed + EVAL_OFFSET, N_EVAL_BATCHES)
    sha = save_checkpoint(m, CKPT / f"c2_{interface}_{learner}_{seed}.pt", {"seed": seed, "init_seed": init_seed(seed), "learner": learner, "interface": interface})
    return dict(claim="C2", seed=seed, init_seed=init_seed(seed), interface=interface, learner=learner, acc=float(ok.mean()),
                correct=ok.astype(np.uint8).tolist(), ckpt_sha256=sha, n_params=n_params(m), curve=tr["history"], train_s=tr["train_s"])


# ----------------------------------------------------------------------------- C3-C6
def mc03_model(name, D, K):
    if name == "mc_delta_noA":
        m = MinicolumnR1Lesions(MCConfig(d_in=D, n_out=K, d_k=32, d_v=32, d_h=32, mem="delta", gate="learned"))
        torch.nn.init.zeros_(m.A.weight)
        m.A.weight.requires_grad_(False)
        return m
    if name == "mc_delta":
        return MinicolumnR1Lesions(MCConfig(d_in=D, n_out=K, d_k=32, d_v=32, d_h=32, mem="delta", gate="learned"))
    if name == "fastweight_only":
        return Minicolumn(MCConfig(d_in=D, n_out=K, d_k=32, d_v=32, d_h=0, mem="delta", gate="learned"))
    if name == "gru":
        return GRUBaseline(D, 42, K)
    if name == "gru_attention":
        return GRUAttention(D, 32, 32, K)
    raise ValueError(name)


def c3_job(args):
    seed, name = args
    torch.set_num_threads(1)
    base = R1MC03.BASE
    m = build(lambda: mc03_model(name, base.D, base.K), init_seed(seed))
    tr = train(m, R1MC03.train_batch_fn("structured"), 4000, seed, init_seed(seed), log_every=200)
    fn = lambda rng: ambig_batch(base, 128, rng)[:2]  # noqa: E731
    out = dict(claim="C3-C6", seed=seed, init_seed=init_seed(seed), model=name, n_params=n_params(m),
               curve=tr["history"], train_s=tr["train_s"])
    ok = eval_correct(m, fn, seed + EVAL_OFFSET, N_EVAL_BATCHES)
    out["acc"], out["correct"] = float(ok.mean()), ok.astype(np.uint8).tolist()
    if name == "mc_delta":
        for les in ("cross", "retention", "leak", "memory"):
            m.cfg.lesion_recurrence = les == "cross"
            m.cfg.lesion_memory = les == "memory"
            m.lesion_retention = les == "retention"
            m.lesion_leak = les == "leak"
            okl = eval_correct(m, fn, seed + EVAL_OFFSET, N_EVAL_BATCHES)
            out[f"lesion_{les}_acc"], out[f"lesion_{les}_correct"] = float(okl.mean()), okl.astype(np.uint8).tolist()
        m.cfg.lesion_recurrence = m.cfg.lesion_memory = False
        m.lesion_retention = m.lesion_leak = False
    out["ckpt_sha256"] = save_checkpoint(m, CKPT / f"c3_{name}_{seed}.pt", {"seed": seed, "init_seed": init_seed(seed), "model": name})
    return out


def clue_b_only(seed):
    base = R1MC03.BASE
    rng = np.random.default_rng([seed + EVAL_OFFSET, 2])
    res = {"clue_B_only": [], "intersection": []}
    for _ in range(N_EVAL_BATCHES):
        x, y, meta = ambig_batch(base, 128, rng)
        p = ambig_algorithmic(base, x, meta)
        for k in res:
            res[k].append(p[k] == y.numpy())
    return {k: np.concatenate(v) for k, v in res.items()}


def check_frozen():
    rec = json.loads(FROZEN.read_text())["PROTOCOL-R2-01-REPRO.md"]
    now = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if rec["sha256"] != now or rec["script_sha256"] != script:
        raise SystemExit("protocol or script changed since freezing - refusing to touch confirm seeds")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["confirm", "dev2", "fixture2"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    frozen = check_frozen() if a.family == "confirm" else None
    seeds = data_seeds(a.family, a.n)
    global CKPT
    if a.family != "confirm":
        CKPT = R2 / "checkpoints" / f"r2_01_{a.family}"
    out = run_header("R2-01", a.family, seeds, init_seeds=[init_seed(s) for s in seeds], frozen_protocol=frozen)
    t0 = time.time()
    if a.quick:
        R1MC03_steps = 20
        globals()["train"] = (lambda f: (lambda m, fn, steps, *r, **k: f(m, fn, min(steps, R1MC03_steps), *r, **k)))(train)
    out["C1"] = [r for s in seeds for r in c1_reservoir(s)] if not a.quick else []
    jobs2 = [(s, i, l) for s in seeds for i in ("structured", "transformed") for l in ("bptt", "local_transport")]
    jobs3 = [(s, m) for s in seeds for m in ("mc_delta", "mc_delta_noA", "fastweight_only", "gru", "gru_attention")]
    with ProcessPoolExecutor(a.workers) as ex:
        f3 = list(ex.map(c3_job, jobs3))
        f2 = list(ex.map(c2_job, jobs2))
    out["C2_runs"], out["C3_runs"] = f2, f3
    alg = {s: clue_b_only(s) for s in seeds}
    out["algorithmic"] = {s: {k: float(v.mean()) for k, v in d.items()} for s, d in alg.items()}

    def acc(model, field="acc"):
        return [next(r[field] for r in f3 if r["model"] == model and r["seed"] == s) for s in seeds]

    stats = {}
    for iface in ("structured", "transformed"):
        a_ = [next(r["acc"] for r in f2 if r["seed"] == s and r["interface"] == iface and r["learner"] == "local_transport") for s in seeds]
        b_ = [next(r["acc"] for r in f2 if r["seed"] == s and r["interface"] == iface and r["learner"] == "bptt") for s in seeds]
        stats[f"C2_{iface}_local_minus_bptt"] = paired(a_, b_)
    stats["C3_mc_delta_minus_gru"] = paired(acc("mc_delta"), acc("gru"))
    stats["C4_attention_minus_mc_delta"] = paired(acc("gru_attention"), acc("mc_delta"))
    cb = [out["algorithmic"][s]["clue_B_only"] for s in seeds]
    stats["C5_fastweight_minus_clueB"] = paired(acc("fastweight_only"), cb)
    stats["C6_intact_minus_cross_lesion"] = paired(acc("mc_delta"), acc("mc_delta", "lesion_cross_acc"))
    stats["C6_intact_minus_retention_lesion"] = paired(acc("mc_delta"), acc("mc_delta", "lesion_retention_acc"))
    stats["C6_intact_minus_leak_lesion"] = paired(acc("mc_delta"), acc("mc_delta", "lesion_leak_acc"))
    stats["C6_retention_lesion_minus_clueB"] = paired(acc("mc_delta", "lesion_retention_acc"), cb)
    stats["C6_noA_trained_minus_mc_delta"] = paired(acc("mc_delta_noA"), acc("mc_delta"))
    out["paired_stats"] = stats
    out["wall_s"] = time.time() - t0
    save_json(R2 / "results" / f"r2_01_{a.family}{'_quick' if a.quick else ''}.json", out)
    print(json.dumps({k: (v["mean_diff"], v["ci95"], v["p_signflip_two_sided"]) for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
