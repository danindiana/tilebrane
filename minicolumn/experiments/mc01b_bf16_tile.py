#!/usr/bin/env python3
"""MC-01b — tile-aligned CPU implementation of the delta/Hebbian memory with bf16 storage.

Hardware sequence step 2. 32 minicolumns (d = 32) are packed so that their keys, values and
queries are the 32 rows of one 32x32 tile, and each column's M is one 32x32 tile. All arithmetic
is emulated on CPU with torch.bfloat16 storage (products accumulated in fp32, then rounded, which
approximates a Tensix FPU without fp32 dest accumulation). Compared against the float64 reference
(src/reference/memory_ref.py). Measures:
  * agreement of retrieved vectors (PCC, max abs error) after P writes,
  * recall accuracy vs eta (write strength) — tests the P6 dead zone,
  * fraction of M entries whose update was lost to rounding on the last write.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.provenance import run_header, save_json  # noqa: E402
from src.reference.memory_ref import MatrixMemory  # noqa: E402
from src.seeds import FAMILIES  # noqa: E402

D = 32          # column width = tile width
NCOL = 32       # columns packed per tile-row block


def bf(x):
    return x.to(torch.bfloat16)


def tile_delta_writes(K, V, eta, rule, store_dtype):
    """K, V: (P, NCOL, D) float64. Returns M (NCOL, D, D) in store_dtype and lost-update fraction."""
    M = torch.zeros(NCOL, D, D, dtype=store_dtype)
    lost = []
    for p in range(K.shape[0]):
        k = K[p].to(store_dtype)
        v = V[p].to(store_dtype)
        Mf = M.float()
        if rule == "delta":
            pred = torch.einsum("cij,cj->ci", Mf, k.float()).to(store_dtype).float()
            upd = eta * (v.float() - pred)[:, :, None] * k.float()[:, None, :]
        else:
            upd = eta * v.float()[:, :, None] * k.float()[:, None, :]
        upd = upd.to(store_dtype).float()
        newM = (Mf + upd).to(store_dtype)
        changed_intended = upd != 0
        lost.append(float(((newM.float() == Mf) & changed_intended).sum() / max(1, int(changed_intended.sum()))))
        M = newM
    return M, float(np.mean(lost[-max(1, len(lost) // 4):]))


def run(seeds, loads=(0.25, 0.5, 1.0), etas=(1.0, 0.5, 0.1, 0.02)):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 11])
        for load in loads:
            P = int(load * D)
            K = rng.standard_normal((P, NCOL, D)); K /= np.linalg.norm(K, axis=-1, keepdims=True)
            V = rng.standard_normal((P, NCOL, D)); V /= np.linalg.norm(V, axis=-1, keepdims=True)
            for rule in ("delta", "hebbian"):
                for eta in etas:
                    # float64 reference, column by column
                    ref_R = np.zeros((P, NCOL, D))
                    for c in range(NCOL):
                        m = MatrixMemory(D, D, rule, eta=eta)
                        for p in range(P):
                            m.write(K[p, c], V[p, c])
                        ref_R[:, c] = K[:, c] @ m.M.T
                    out = dict(seed=seed, load=load, P=P, rule=rule, eta=eta)
                    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
                        M, lost = tile_delta_writes(torch.tensor(K), torch.tensor(V), eta, rule, dt)
                        R = torch.einsum("cij,pcj->pci", M.float(), torch.tensor(K).to(dt).float()).double().numpy()
                        pcc = float(np.corrcoef(R.ravel(), ref_R.ravel())[0, 1])
                        acc = float(np.mean(np.argmax(np.einsum("pcd,qcd->cpq", R, V), -1) == np.arange(P)[None, :]))
                        ref_acc = float(np.mean(np.argmax(np.einsum("pcd,qcd->cpq", ref_R, V), -1) == np.arange(P)[None, :]))
                        out.update({f"{name}_pcc_vs_fp64": pcc, f"{name}_maxabs": float(np.abs(R - ref_R).max()),
                                    f"{name}_acc": acc, f"{name}_lost_update_frac_last_quarter": lost, "fp64_acc": ref_acc})
                    rows.append(out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dev")
    a = ap.parse_args()
    seeds = list(FAMILIES[a.family])[:3]
    out = run_header("MC-01b", a.family, seeds)
    out["note"] = "CPU emulation of bf16 tile storage; not a hardware measurement"
    out["rows"] = run(seeds)
    save_json(ROOT / "results" / f"mc01b_bf16_{a.family}.json", out)
    for r in out["rows"]:
        if r["seed"] == seeds[0]:
            print(f"{r['rule']:7s} load={r['load']:.2f} eta={r['eta']:<5} fp64={r['fp64_acc']:.3f} "
                  f"fp32={r['fp32_acc']:.3f} bf16={r['bf16_acc']:.3f} pcc_bf16={r['bf16_pcc_vs_fp64']:.4f} "
                  f"lost_bf16={r['bf16_lost_update_frac_last_quarter']:.3f}")


if __name__ == "__main__":
    main()
