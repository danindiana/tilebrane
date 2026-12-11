#!/usr/bin/env python3
"""R2-07 — hardware pilot: one L1-resident memory primitive on the e150 (device 0 only).

Primitive, per tick, block of W = 32 rows (tile height):
  delta : Mt (d_k x d_v) persistent.  R = Q Mt;  U = V - K Mt;  Mt <- lam Mt + eta K^T U
          (block-parallel delta rule: the 32 writes of a tick see the same Mt — documented approximation
           of the sequential rule; the fp32 reference implements the SAME block rule.)
  slots : KsT (d x n), Vs (n x d) persistent, n = d/2 (matched floats: 2 n d = d^2).
          R = softmax(beta Q KsT) Vs;  FIFO write: KsT <- [KsT[:, W:] | K^T],  Vs <- [Vs[W:]; V]
Persistent state stays on device in L1 (ttnn interleaved L1 = pages spread over all L1 banks; this is
NOT a single-core allocation and is reported as such). Inputs for all ticks are pre-staged in DRAM before
timing; per-tick transfer = 0 host bytes (input bytes per tick reported separately).
Measures: L1 allocation (MemoryView before/after), usable L1 under the interleaved allocator (greedy fill),
per-tick latency (synchronised) and pipelined throughput, read-only vs read+write cost,
numerical agreement with an fp32 CPU reference of the same block rule, retrieval accuracy (queries are
noisy copies of keys written 1 tick earlier), sustained run (window timing + error drift + temperature).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "<grayskull-build-env>/stress_tests")
from round2.r2.common import R2, run_header, save_json  # noqa: E402

W, LAM, ETA, BETA = 32, 0.95, 0.5, 8.0
TEMP_LIMIT_C = 75.0


def e150_temp():
    import glob
    for p in glob.glob("/sys/class/tenstorrent/tenstorrent!*"):
        if Path(p, "tt_card_type").read_text().strip() == "e150":
            h = glob.glob(p + "/device/hwmon/hwmon*/temp1_input")
            return int(Path(h[0]).read_text()) / 1000 if h else None
    return None


def make_inputs(d, T, seed):
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(T, W, d, generator=g); K = K / K.norm(dim=-1, keepdim=True)
    V = torch.randn(T, W, d, generator=g) / d ** 0.5
    Q = torch.roll(K, 1, 0) + 0.1 * torch.randn(T, W, d, generator=g) / d ** 0.5  # keys of previous tick, noisy
    Q = Q / Q.norm(dim=-1, keepdim=True)
    return K, V, Q


def ref_run(kind, d, K, V, Q, dtype=torch.float32):
    """fp32 reference of the identical block rule. Returns reads per tick and final state."""
    T = K.shape[0]
    n = d // 2
    if kind == "delta":
        Mt = torch.zeros(d, d, dtype=dtype)
    else:
        KsT, Vs = torch.zeros(d, n, dtype=dtype), torch.zeros(n, d, dtype=dtype)
    R = []
    for t in range(T):
        k, v, q = K[t].to(dtype), V[t].to(dtype), Q[t].to(dtype)
        if kind == "delta":
            R.append(q @ Mt)
            Mt = LAM * Mt + ETA * k.T @ (v - k @ Mt)
        else:
            R.append(torch.softmax(BETA * q @ KsT, -1) @ Vs)
            KsT = torch.cat([KsT[:, W:], k.T], 1)
            Vs = torch.cat([Vs[W:], v], 0)
    return torch.stack(R), (Mt,) if kind == "delta" else (KsT, Vs)


def retrieval_acc(R, V):
    """read at tick t should recover V[t-1] rows (queries = noisy K[t-1]); argmax over the 32 candidates."""
    sc = torch.einsum("twd,tud->twu", R[1:].float(), V[:-1].float())
    return float((sc.argmax(-1) == torch.arange(W)).float().mean())


def memview(ttnn, dev):
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    return {a: getattr(mv, a) for a in dir(mv) if not a.startswith("_") and not callable(getattr(mv, a))}


def usable_l1(ttnn, dev, chunk_cols=1024):
    """Greedy fill of interleaved L1 with 32 x chunk_cols bf16 tensors until allocation fails."""
    held, total = [], 0
    try:
        while True:
            t = ttnn.from_torch(torch.zeros(32, chunk_cols), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            held.append(t); total += 32 * chunk_cols * 2
            if total > 200 * 2 ** 20:
                break
    except Exception as e:  # allocation failure is the measurement
        err = str(e).splitlines()[0][:200]
    else:
        err = None
    for t in held:
        ttnn.deallocate(t)
    return {"bytes_allocated_before_failure": total, "chunk_bytes": 32 * chunk_cols * 2, "error": err}


def device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, T, write=True, sync_each=False):
    """Returns reads (host), final state (host), wall, per-tick synced latencies, L1 view mid-run."""
    L1 = ttnn.L1_MEMORY_CONFIG
    n = d // 2
    tt = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)  # noqa: E731
    if kind == "delta":
        st = [tt(torch.zeros(d, d))]
    else:
        st = [tt(torch.zeros(d, n)), tt(torch.zeros(n, d))]
    reads, lat = [], []
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    DR = ttnn.DRAM_MEMORY_CONFIG  # reads leave the primitive: written to DRAM, not kept in L1
    view_live = None
    for t in range(T):
        ts = time.perf_counter()
        k, v, q, kT = Kd[t], Vd[t], Qd[t], KTd[t]
        if kind == "delta":
            Mt = st[0]
            r = ttnn.matmul(q, Mt, memory_config=DR)
            if write:
                p_ = ttnn.matmul(k, Mt, memory_config=L1)
                u = ttnn.subtract(v, p_, memory_config=L1)
                upd = ttnn.matmul(kT, u, memory_config=L1)
                a1 = ttnn.multiply(Mt, LAM, memory_config=L1)
                a2 = ttnn.multiply(upd, ETA, memory_config=L1)
                new = ttnn.add(a1, a2, memory_config=L1)
                for x_ in (Mt, p_, u, upd, a1, a2):
                    ttnn.deallocate(x_)
                st = [new]
        else:
            KsT, Vs = st
            s_ = ttnn.matmul(q, KsT, memory_config=L1)
            sb = ttnn.multiply(s_, BETA, memory_config=L1)
            a = ttnn.softmax(sb, dim=-1, memory_config=L1)
            r = ttnn.matmul(a, Vs, memory_config=DR)
            for x_ in (s_, sb, a):
                ttnn.deallocate(x_)
            if write:
                if n == W:  # FIFO of one block: the whole store is replaced
                    nK = ttnn.to_memory_config(kT, L1)
                    nV = ttnn.to_memory_config(v, L1)
                else:
                    k1, v1 = ttnn.slice(KsT, [0, W], [d, n]), ttnn.slice(Vs, [W, 0], [n, d])
                    nK = ttnn.concat([k1, kT], dim=1, memory_config=L1)
                    nV = ttnn.concat([v1, v], dim=0, memory_config=L1)
                    ttnn.deallocate(k1); ttnn.deallocate(v1)
                ttnn.deallocate(KsT); ttnn.deallocate(Vs)
                st = [nK, nV]
        reads.append(r)
        if sync_each:
            ttnn.synchronize_device(dev)
            lat.append(time.perf_counter() - ts)
        if t == T // 2:
            ttnn.synchronize_device(dev)
            view_live = memview(ttnn, dev)
    ttnn.synchronize_device(dev)
    wall = time.perf_counter() - t0
    R = torch.stack([ttnn.to_torch(r).float() for r in reads])
    for r in reads:
        ttnn.deallocate(r)
    state = [ttnn.to_torch(s).float() for s in st]
    for s in st:
        ttnn.deallocate(s)
    return R, state, wall, lat, view_live


def dispatch_floor(ttnn, dev, n=200):
    """Synchronised latency of ONE trivial op (32x32 add in L1): host dispatch + sync floor."""
    a = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    lat = []
    for i in range(n + 10):
        ts = time.perf_counter()
        b = ttnn.add(a, a, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev)
        if i >= 10:
            lat.append(time.perf_counter() - ts)
        ttnn.deallocate(b)
    ttnn.deallocate(a)
    return {"median_us": 1e6 * float(np.median(lat)), "p95_us": 1e6 * float(np.quantile(lat, 0.95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="64,128,256")
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--sustained_ticks", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=8000)  # hw2 family
    a = ap.parse_args()
    import ttnn
    out = run_header("R2-07", "hw2", [a.seed], device="e150 (device 0)", W=W, lam=LAM, eta=ETA, beta=BETA,
                     ttnn_file=ttnn.__file__, note="interleaved L1: pages striped over all L1 banks, not one core")
    t_start = e150_temp()
    if t_start is None or t_start > TEMP_LIMIT_C:
        raise SystemExit(f"e150 temperature unavailable or above limit: {t_start}")
    out["temp_start_c"] = t_start
    dev = ttnn.open_device(device_id=0)
    try:
        out["l1_view_empty"] = memview(ttnn, dev)
        out["usable_l1"] = usable_l1(ttnn, dev)
        out["dispatch_floor_one_op"] = dispatch_floor(ttnn, dev)
        print(json.dumps({k: out[k] for k in ("l1_view_empty", "usable_l1", "dispatch_floor_one_op")}))
        out["results"] = []
        for d in [int(x) for x in a.dims.split(",")]:
            K, V, Q = make_inputs(d, a.ticks, a.seed + d)
            stage = lambda X: [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for x in X]  # noqa: E731
            Kd, Vd, Qd, KTd = stage(K), stage(V), stage(Q), stage(K.transpose(1, 2).contiguous())
            for kind in ("delta", "slots"):
                Rr, Sr = ref_run(kind, d, K, V, Q)
                Rb, _ = ref_run(kind, d, K.bfloat16().float(), V.bfloat16().float(), Q.bfloat16().float())
                before = memview(ttnn, dev)
                device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, 3)  # warm-up / program cache
                Rd, Sd, wall, _, live = device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, a.ticks)
                _, _, _, lat, _ = device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, min(a.ticks, 100), sync_each=True)
                _, _, wall_ro, lat_ro, _ = device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, min(a.ticks, 100), write=False, sync_each=True)
                after = memview(ttnn, dev)
                rel = lambda x, y: float((x - y).norm() / (y.norm() + 1e-12))  # noqa: E731
                n = d // 2
                out["results"].append(dict(
                    kind=kind, d=d, state_floats=d * d, state_bytes_bf16=2 * d * d,
                    state_tiles=(d * d) // 1024 if kind == "delta" else 2 * (d * n) // 1024,
                    input_bytes_per_tick_bf16=2 * W * d * 4, read_bytes_per_tick_bf16=2 * W * d,
                    l1_bytes_allocated_per_bank_idle=before.get("total_bytes_allocated_per_bank"),
                    l1_bytes_allocated_per_bank_live=(live or {}).get("total_bytes_allocated_per_bank"),
                    l1_bytes_allocated_per_bank_after=after.get("total_bytes_allocated_per_bank"),
                    l1_num_banks=before.get("num_banks"),
                    pipelined_us_per_tick=1e6 * wall / a.ticks,
                    synced_us_per_tick_median=1e6 * float(np.median(lat)), synced_us_per_tick_p95=1e6 * float(np.quantile(lat, 0.95)),
                    readonly_synced_us_median=1e6 * float(np.median(lat_ro)),
                    update_cost_us=1e6 * float(np.median(lat) - np.median(lat_ro)),
                    read_rel_err_vs_fp32=rel(Rd, Rr), read_rel_err_bf16inputs_ref_vs_fp32=rel(Rb, Rr),
                    state_rel_err_vs_fp32=rel(torch.cat([s.flatten() for s in Sd]), torch.cat([s.flatten() for s in Sr])),
                    retrieval_acc_device=retrieval_acc(Rd, V), retrieval_acc_fp32=retrieval_acc(Rr, V)))
                print(json.dumps(out["results"][-1]))
            for X in (Kd, Vd, Qd, KTd):
                for x in X:
                    ttnn.deallocate(x)
        # sustained: largest d, both kinds, many ticks, windowed timing, temperature
        d = max(int(x) for x in a.dims.split(","))
        K, V, Q = make_inputs(d, a.sustained_ticks, a.seed + 7)
        stage = lambda X: [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for x in X]  # noqa: E731
        Kd, Vd, Qd, KTd = stage(K), stage(V), stage(Q), stage(K.transpose(1, 2).contiguous())
        out["sustained"] = []
        for kind in ("delta", "slots"):
            Rr, _ = ref_run(kind, d, K, V, Q)
            Rd, _, wall, lat, live = device_run(ttnn, dev, kind, d, Kd, Vd, Qd, KTd, a.sustained_ticks, sync_each=True)
            win = 250
            errs = [float((Rd[i:i + win] - Rr[i:i + win]).norm() / (Rr[i:i + win].norm() + 1e-12)) for i in range(0, a.sustained_ticks, win)]
            tw = [1e6 * float(np.median(lat[i:i + win])) for i in range(0, a.sustained_ticks, win)]
            out["sustained"].append(dict(kind=kind, d=d, ticks=a.sustained_ticks, wall_s=wall, window_median_us=tw, window_read_rel_err=errs,
                                         retrieval_acc_device=retrieval_acc(Rd, V), retrieval_acc_fp32=retrieval_acc(Rr, V),
                                         l1_view_midrun=live, temp_after_c=e150_temp()))
            print(json.dumps(out["sustained"][-1])[:400])
            if (e150_temp() or 0) > TEMP_LIMIT_C:
                out["aborted"] = "temperature"
                break
        for X in (Kd, Vd, Qd, KTd):
            for x in X:
                ttnn.deallocate(x)
    finally:
        ttnn.close_device(dev)
    out["temp_end_c"] = e150_temp()
    save_json(R2 / "results" / "r2_07_hw_e150.json", out)
    print("saved")


if __name__ == "__main__":
    main()
