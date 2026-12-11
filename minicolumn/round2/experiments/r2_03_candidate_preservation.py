#!/usr/bin/env python3
"""R2-03 — candidate preservation in delayed ambiguity resolution (instrumentation of the R2-04
d = 32 checkpoints; no training here).

Instrumented at t_A (just after clue A) and t_B - 1 (just before clue B). For every model:
  clueA_row_acc[t]      linear probe h_t -> clue-A vector; row identified by nearest stored a
  candset_jaccard[t]    linear probe (h_t) and (h_t ; memory_t) -> multi-hot of the candidates' labels;
                        top-|C| labels vs true label set (Jaccard); chance computed by shuffling
  cond_candidate_acc    for EVERY candidate j of the cued row, clue B is replaced by b_j: accuracy of
                        the model on label_(i*, j)  (is each candidate still recoverable?)
  margin_row / margin_col  final-logit margin of the correct label over labels of the competing
                        candidates in the same row / same column
  write_fidelity        oracle read: the final memory (t_B - 1) queried with each item's OWN write
                        key; probe r -> label. 1 - fidelity = information lost through writes
  read_probe_acc        the model's actual read at the clue-B step, probe -> correct label;
                        oracle(target) - read = information lost through the read
  order / timing        accuracy for A_then_B, B_then_A, A_before_items and delays 1, 4, 8, 16
All learned models see the same structured interface; the intersection oracle is reported per
variant as the privileged reference.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "round2" / "experiments"))
from round2.r2.common import R2, data_seeds, run_header, save_json  # noqa: E402
from round2.r2.tasks2 import ambig_variant  # noqa: E402
from src.tasks import ambig_algorithmic, ambig_batch  # noqa: E402
import r2_04_matched_resources as R4  # noqa: E402

KINDS = ["slots", "slots_cand", "hardnn", "hebbian", "delta", "hybrid", "unbounded", "recurrent"]
BASE = R4.BASE
N_TRAIN, N_TEST, CH = 2048, 1024, 512


def load(kind, d, seed, untrained=False):
    if untrained:  # probe control: same architecture and init seed, no training
        from round2.r2.common import build, init_seed
        m = build(lambda: R4.make(kind, d), init_seed(seed))
        m.eval()
        return m
    m = R4.make(kind, d)
    ck = torch.load(R2 / "checkpoints" / "r2_04" / f"{kind}_d{d}_{seed}.pt", map_location="cpu")
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def ridge_fit(X, Y, Xv, Yv, score):
    best = None
    for lam in (1e-2, 1.0, 1e2):
        W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
        s = score(Xv @ W, Yv)
        if best is None or s > best[0]:
            best = (s, lam)
    Xa, Ya = np.vstack([X, Xv]), np.vstack([Y, Yv])
    return np.linalg.solve(Xa.T @ Xa + best[1] * np.eye(X.shape[1]), Xa.T @ Ya)


def add1(X):
    return np.hstack([X, np.ones((len(X), 1))])


@torch.no_grad()
def collect(m, seed_stream, n, cfg=BASE):
    rng = np.random.default_rng(seed_stream)
    F = {k: [] for k in ("hA", "hB1", "memB1", "rB", "aTrue", "aRows", "candY", "y", "oracleR", "oracleY", "targetOracleR")}
    for _ in range(n // CH):
        x, y, meta = ambig_batch(cfg, CH, rng)
        n_it, tA, tB = meta["n_items"], meta["tA"], meta["tB"]
        steps = set(range(n_it)) | {tA, tB - 1, tB}
        _, rec = m(x, record_steps=steps)
        B = len(y)
        F["hA"].append(rec[tA]["h"].numpy())
        F["hB1"].append(rec[tB - 1]["h"].numpy())
        st = rec[tB - 1]["mem"]
        if m.has_mem:
            flat = torch.cat([v.reshape(B, -1).float() for k_, v in sorted(_flat(st).items()) if v.dtype.is_floating_point], 1)
            F["memB1"].append(flat.numpy())
            F["rB"].append(rec[tB]["r"].numpy())
        X = x.numpy()
        F["aTrue"].append(X[:, tA, : cfg.da])
        a_all, lab = meta["a"], meta["labels"]
        F["aRows"].append(a_all[:, : cfg.rows])
        # stored-order arrays (write order): item index of each write step
        st_lab = X[:, :n_it, cfg.da + cfg.db: cfg.da + cfg.db + cfg.K].argmax(-1)
        st_a = X[:, :n_it, : cfg.da]
        sa = np.einsum("bnd,bd->bn", st_a, X[:, tA, : cfg.da])
        row_match = sa >= sa.max(1, keepdims=True) - 1e-6
        cand = np.zeros((B, cfg.K))
        for b in range(B):
            cand[b, np.unique(st_lab[b][row_match[b]])] = 1
        F["candY"].append(cand)
        F["y"].append(y.numpy())
        if m.has_mem:
            keys = torch.stack([rec[t]["info"]["k"] for t in range(n_it)], 1)  # B, n, d
            rr = torch.stack([m.mem.read(st, keys[:, j])[0] for j in range(n_it)], 1)  # B, n, d
            F["oracleR"].append(rr.reshape(-1, rr.shape[-1]).numpy())
            F["oracleY"].append(st_lab.reshape(-1))
            st_b = X[:, :n_it, cfg.da: cfg.da + cfg.db]
            tgt = np.argmax(np.einsum("bnd,bd->bn", st_a, X[:, tA, : cfg.da]) + np.einsum("bnd,bd->bn", st_b, X[:, tB, cfg.da: cfg.da + cfg.db]), 1)
            F["targetOracleR"].append(rr[np.arange(B), tgt].numpy())
    return {k: np.concatenate(v) for k, v in F.items() if v}


def _flat(st, prefix=""):
    out = {}
    for k, v in st.items():
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def onehot(y, K):
    o = np.zeros((len(y), K)); o[np.arange(len(y)), y] = 1
    return o


def jaccard_topk(P, Y):
    k = Y.sum(1).astype(int)
    out = []
    for p, t, kk in zip(P, Y, k):
        top = set(np.argsort(-p)[:kk]); tru = set(np.flatnonzero(t))
        out.append(len(top & tru) / len(top | tru))
    return float(np.mean(out))


@torch.no_grad()
def conditional_candidates(m, seed_stream, n=1024, cfg=BASE):
    rng = np.random.default_rng(seed_stream)
    accs, mrow, mcol = [], [], []
    for _ in range(n // CH):
        x, y, meta = ambig_batch(cfg, CH, rng)
        X = x.numpy()
        n_it, tA, tB = meta["n_items"], meta["tA"], meta["tB"]
        st_a, st_b = X[:, :n_it, : cfg.da], X[:, :n_it, cfg.da: cfg.da + cfg.db]
        st_lab = X[:, :n_it, cfg.da + cfg.db: cfg.da + cfg.db + cfg.K].argmax(-1)
        sa = np.einsum("bnd,bd->bn", st_a, X[:, tA, : cfg.da])
        row = sa >= sa.max(1, keepdims=True) - 1e-6
        B = len(y)
        for j in range(cfg.cols):  # for each candidate in the cued row, present ITS b as clue B
            idx = np.array([np.flatnonzero(row[b])[j] for b in range(B)])
            xx = x.clone()
            xx[:, tB, cfg.da: cfg.da + cfg.db] = torch.tensor(st_b[np.arange(B), idx], dtype=x.dtype)
            lg = m(xx).numpy()
            tgt = st_lab[np.arange(B), idx]
            accs.append(lg.argmax(1) == tgt)
            for b in range(B):
                same_row = set(st_lab[b][row[b]]) - {tgt[b]}
                col_b = np.abs(st_b[b] @ st_b[b, idx[b]] - 1) < 1e-6
                same_col = set(st_lab[b][col_b & ~row[b]]) - {tgt[b]}
                if same_row:
                    mrow.append(lg[b, tgt[b]] - max(lg[b, list(same_row)]))
                if same_col:
                    mcol.append(lg[b, tgt[b]] - max(lg[b, list(same_col)]))
    return float(np.mean(np.concatenate(accs))), float(np.mean(mrow)), float(np.mean(mcol))


@torch.no_grad()
def order_timing(m, seed):
    out = {}
    for var in ("A_then_B", "B_then_A", "A_before_items"):
        rng = np.random.default_rng([seed + 100000, 9])
        ok = []
        for _ in range(4):
            x, y, meta = ambig_variant(BASE, CH, rng, var)
            ok.append(m(x).argmax(-1).numpy() == y.numpy())
        out[var] = float(np.concatenate(ok).mean())
    for dl in (1, 4, 8, 16):
        rng = np.random.default_rng([seed + 100000, 10])
        cfg = replace(BASE, delay=dl)
        out[f"delay_{dl}"] = float(np.mean([m(x).argmax(-1).numpy() == y.numpy() for x, y, _ in [ambig_batch(cfg, CH, rng) for _ in range(4)]]))
    return out


def analyse(kind, d, seed, untrained=False):
    torch.set_num_threads(4)
    m = load(kind, d, seed, untrained)
    tr, te = collect(m, [seed, 31], N_TRAIN), collect(m, [seed, 32], N_TEST)
    K = BASE.K
    res = dict(kind=kind, d=d, seed=seed, untrained=untrained)

    for key, name in (("hA", "tA"), ("hB1", "tB_minus_1")):
        Xtr, Xte = add1(tr[key]), add1(te[key])
        cut = int(0.8 * len(Xtr))
        W = ridge_fit(Xtr[:cut], tr["aTrue"][:cut], Xtr[cut:], tr["aTrue"][cut:], lambda P, Y: -np.mean((P - Y) ** 2))
        P = Xte @ W
        true_row = np.argmax(np.einsum("bd,brd->br", te["aTrue"], te["aRows"]), 1)
        res[f"clueA_row_acc_{name}"] = float(np.mean(np.argmax(np.einsum("bd,brd->br", P, te["aRows"]), 1) == true_row))
        W = ridge_fit(Xtr[:cut], tr["candY"][:cut], Xtr[cut:], tr["candY"][cut:], jaccard_topk)
        res[f"candset_jaccard_h_{name}"] = jaccard_topk(Xte @ W, te["candY"])
    res["candset_jaccard_chance"] = jaccard_topk(np.random.default_rng(0).random(te["candY"].shape), te["candY"])
    if "memB1" in tr:
        Xtr, Xte = add1(np.hstack([tr["hB1"], tr["memB1"]])), add1(np.hstack([te["hB1"], te["memB1"]]))
        cut = int(0.8 * len(Xtr))
        W = ridge_fit(Xtr[:cut], tr["candY"][:cut], Xtr[cut:], tr["candY"][cut:], jaccard_topk)
        res["candset_jaccard_h_mem_tB_minus_1"] = jaccard_topk(Xte @ W, te["candY"])
        acc = lambda P, Y: float(np.mean(P.argmax(1) == Y.argmax(1)))  # noqa: E731
        Xo, Yo = add1(tr["oracleR"]), onehot(tr["oracleY"], K)
        cut = int(0.8 * len(Xo))
        W = ridge_fit(Xo[:cut], Yo[:cut], Xo[cut:], Yo[cut:], acc)
        res["write_fidelity_all_items"] = acc(add1(te["oracleR"]) @ W, onehot(te["oracleY"], K))
        res["write_fidelity_target_item"] = acc(add1(te["targetOracleR"]) @ W, onehot(te["y"], K))
        Xr = add1(tr["rB"]); Yr = onehot(tr["y"], K)
        cut = int(0.8 * len(Xr))
        W = ridge_fit(Xr[:cut], Yr[:cut], Xr[cut:], Yr[cut:], acc)
        res["read_probe_acc_clueB"] = acc(add1(te["rB"]) @ W, onehot(te["y"], K))
        res["loss_through_writes"] = 1 - res["write_fidelity_target_item"]
        res["loss_through_read"] = res["write_fidelity_target_item"] - res["read_probe_acc_clueB"]
    res["cond_candidate_acc"], res["margin_vs_row_competitors"], res["margin_vs_col_competitors"] = conditional_candidates(m, [seed, 33])
    res["order_timing"] = order_timing(m, seed)
    return res


def oracle_reference(seed):
    """Privileged-parsing references (src.tasks.ambig_algorithmic) on BASE and the delay variants.
    Clue order does not affect a parser that is told which steps are clues, so order variants
    share the A_then_B value."""
    out = {}
    for name, cfg in [("base", BASE)] + [(f"delay_{dl}", replace(BASE, delay=dl)) for dl in (1, 4, 8, 16)]:
        rng = np.random.default_rng([seed + 100000, 11])
        acc = {}
        for _ in range(4):
            x, y, meta = ambig_batch(cfg, CH, rng)
            for k, p in ambig_algorithmic(cfg, x, meta).items():
                acc.setdefault(k, []).append(p == y.numpy())
        out[name] = {k: float(np.concatenate(v).mean()) for k, v in acc.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev2")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--d", type=int, default=32)
    a = ap.parse_args()
    seeds = data_seeds(a.family, a.n)
    out = run_header("R2-03", a.family, seeds, d=a.d, source_checkpoints="round2/checkpoints/r2_04")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        out["runs"] = list(ex.map(analyse, *zip(*[(k, a.d, s, u) for u in (False, True) for k in KINDS for s in seeds])))
    out["oracles"] = {s: oracle_reference(s) for s in seeds}
    save_json(R2 / "results" / f"r2_03_{a.family}_d{a.d}.json", out)
    print("done")


if __name__ == "__main__":
    main()
