#!/usr/bin/env python3
"""Physical Dual-Tenstorrent Grayskull (e150 + e75) Experiments for TILEBRANE-CMS v0.2.0.

Hardware seeds: [601, 602, 603] (strictly disjoint from v0.1.0 & v0.2.0 confirmation seeds).
Fixes ADV-03 & ADV-05 and obeys all Independent Review Addendum hardware requirements:
1. E1_v020: Synthetic kernel throughput (dense matmul vs block-diagonal/sparse microcolumn ops,
            SFPU tanh/mul/add, ttnn.softmax).
2. E2_v020: Numerical agreement vs CPU FP32 INCLUDING g_out, g_in, and g_rec gradient PCC!
3. E3_v020: Shared _enqueue_episode() for solo e150, solo e75, and dual e150+e75 (zero omitted-op
            artifact!) PLUS explicit L1_MEMORY_CONFIG SRAM residency vs DRAM_MEMORY_CONFIG test
            with per-core L1 capacity accounting and actual tensor.memory_config() inspection.
4. E4_v020: True zero-PCIe-roundtrip on-device training loop (dataset preloaded to device;
            softmax, error delta, DFA broadcast, outer-product gradients, and bf16 weight updates
            all executed on Grayskull; 0 bytes/step inner-loop PCIe traffic!).
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "hardware"))

import ttnn  # noqa: E402
from telemetry import ProcessTelemetryRecorder  # noqa: E402
from geometry import build_column_connectivity_mask  # noqa: E402
from tasks_v020 import (  # noqa: E402
    D_IN,
    N_CLASSES,
    make_orthogonal_matrix,
    make_t1_classification,
    make_t4_context_action,
)

HW_SEEDS = [601, 602, 603]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

L1_BYTES_PER_CORE = 1024 * 1024  # 1 MB per Grayskull Tensix core
CORES_BY_DEV = {0: 108, 1: 88}   # e150: 108 cores (12x9), e75: 88 cores (11x8)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if af.std() < 1e-12 or bf.std() < 1e-12:
        return 1.0 if np.allclose(af, bf, atol=1e-4) else 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _to_tt(arr: torch.Tensor, dev, mem_cfg=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        arr.contiguous().to(torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mem_cfg,
    )


def _to_host(t_tt) -> torch.Tensor:
    return ttnn.to_torch(t_tt).float()


def _check_thermal(rec: ProcessTelemetryRecorder) -> None:
    if rec.thermal_tripped:
        raise RuntimeError(f"THERMAL GUARD TRIPPED: {rec.trip_reason}")
    temps = rec.current_temps()
    for did, tc in temps.items():
        if tc >= 72.0:
            time.sleep(2.0)


# =============================================================================
# E1_v020: Synthetic Kernel Throughput (Dense vs Microcolumn Block vs SFPU/Softmax)
# =============================================================================
def run_e1_kernels(dev, dev_name: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    iters = 40
    warmup = 5

    def _bench(fn) -> float:
        for _ in range(warmup):
            fn()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        ttnn.synchronize_device(dev)
        return round((time.perf_counter() - t0) * 1e6 / iters, 2)  # us/op

    # 1. Dense matmul (64x256x256 and 64x1024x1024)
    for D in (256, 1024):
        a = _to_tt(torch.randn(64, D) * 0.1, dev)
        b = _to_tt(torch.randn(D, D) * 0.1, dev)
        out[f"dense_matmul_64x{D}x{D}_us"] = _bench(lambda: ttnn.matmul(a, b))

    # 2. Block-diagonal batched microcolumn matmul: (8 cols, 64, 32) @ (8 cols, 32, 32)
    a_blk = _to_tt(torch.randn(1, 8, 64, 32) * 0.1, dev)
    b_blk = _to_tt(torch.randn(1, 8, 32, 32) * 0.1, dev)
    out["block_diag_8x_64x32x32_us"] = _bench(lambda: ttnn.matmul(a_blk, b_blk))

    # 3. Outer-product update (256x64 @ 64x256 and 1024x64 @ 64x1024)
    for D in (256, 1024):
        lt = _to_tt(torch.randn(D, 64) * 0.1, dev)
        hb = _to_tt(torch.randn(64, D) * 0.1, dev)
        out[f"outer_prod_{D}x64x{D}_us"] = _bench(lambda: ttnn.matmul(lt, hb))

    # 4. SFPU tanh, mul+add, and on-device softmax (64x32 padded 4-class logits!)
    x256 = _to_tt(torch.randn(64, 256) * 0.5, dev)
    y256 = _to_tt(torch.randn(64, 256) * 0.5, dev)
    sm64 = _to_tt(torch.randn(64, 32) * 0.5, dev)
    out["sfpu_tanh_64x256_us"] = _bench(lambda: ttnn.tanh(x256))
    out["sfpu_mul_64x256_us"] = _bench(lambda: ttnn.multiply(x256, y256))
    out["sfpu_softmax_64x32_us"] = _bench(lambda: ttnn.softmax(sm64, dim=-1))

    print(
        f"  [E1 {dev_name}] dense256={out['dense_matmul_64x256x256_us']}us | "
        f"block8x32={out['block_diag_8x_64x32x32_us']}us | "
        f"dense1024={out['dense_matmul_64x1024x1024_us']}us | "
        f"softmax64x32={out['sfpu_softmax_64x32_us']}us"
    )
    return out


# =============================================================================
# E2_v020: Complete Numerical Agreement (Logits + g_out + g_in + g_rec PCC!)
# =============================================================================
def run_e2_numerical_agreement(dev, dev_name: str, seed: int = 601) -> Dict[str, object]:
    """Verify forward logits AND full backward-free DFA gradients (g_out, g_in, g_rec) vs CPU FP32."""
    results = {}
    B, T = 32, 8
    g = torch.Generator().manual_seed(seed)

    for D in (128, 256, 512):
        n_cols = D // 32
        topo = "hilbert_3d_intercol" if n_cols == 8 else "block_sparse_local_remote"
        mask_np, _ = build_column_connectivity_mask(n_cols, 32, topo, 2, seed=seed)
        rec_mask = torch.from_numpy(mask_np)
        W_in = torch.randn(D, D_IN, generator=g) * (1.0 / math.sqrt(D_IN))
        W_rec = (torch.randn(D, D, generator=g) * (0.35 / math.sqrt(96.0))) * rec_mask
        # Pad motor readout to 32 tile width (4 real classes + 28 zero cols)
        W_out_pad = torch.zeros(32, D)
        W_out_pad[:N_CLASSES] = torch.randn(N_CLASSES, D, generator=g) * (1.0 / math.sqrt(D))
        B_dfa_pad = torch.zeros(32, D)
        B_dfa_pad[:N_CLASSES] = torch.randn(N_CLASSES, D, generator=g) * (1.0 / math.sqrt(N_CLASSES))
        lam = torch.exp(torch.linspace(math.log(0.55), math.log(0.985), D)).view(1, D)
        gam = torch.sqrt(torch.clamp(1.0 - lam ** 2, min=1e-4))
        ml = float(lam.mean().item())
        mg = math.sqrt(1.0 - ml ** 2)

        x_seq = torch.randn(B, T, D_IN, generator=g) * 0.6
        y = torch.randint(0, N_CLASSES, (B,), generator=g)
        y_oh_pad = torch.zeros(B, 32)
        y_oh_pad[torch.arange(B), y] = 1.0
        # Mask to zero out columns 4..31 in softmax (set to -1e4 before softmax, then mask)
        sm_mask = torch.zeros(1, 32)
        sm_mask[:, N_CLASSES:] = -1e4
        class_mask = torch.zeros(1, 32)
        class_mask[:, :N_CLASSES] = 1.0

        # --- CPU FP32 Reference ---
        s_c = torch.zeros(B, D)
        h_c = torch.zeros(B, D)
        xb_c = torch.zeros(B, D_IN)
        hb_c = torch.zeros(B, D)
        for t in range(T):
            xt = x_seq[:, t, :]
            u = xt @ W_in.T + h_c @ W_rec.T
            s_c = lam * s_c + gam * u
            h_prev = h_c
            h_c = torch.tanh(s_c)
            xb_c = ml * xb_c + mg * xt
            hb_c = ml * hb_c + mg * h_prev
        logits_c = h_c @ W_out_pad.T
        probs_c = F.softmax(logits_c + sm_mask, dim=-1) * class_mask
        delta_c = (probs_c - y_oh_pad) * (1.0 / B)
        g_out_c = delta_c.T @ h_c
        local_c = (delta_c @ B_dfa_pad) * (1.0 - h_c ** 2)
        g_in_c = local_c.T @ xb_c
        g_rec_c = (local_c.T @ hb_c) * rec_mask

        # --- Grayskull On-Device (100% ttnn ops, including softmax & delta!) ---
        W_in_T_tt = _to_tt(W_in.T, dev)
        W_rec_T_tt = _to_tt(W_rec.T, dev)
        W_out_T_tt = _to_tt(W_out_pad.T, dev)
        B_dfa_tt = _to_tt(B_dfa_pad, dev)
        mask_tt = _to_tt(rec_mask, dev)
        lam_tt = _to_tt(lam.expand(B, D), dev)
        gam_tt = _to_tt(gam.expand(B, D), dev)
        ones_d_tt = _to_tt(torch.ones(B, D), dev)
        sm_mask_tt = _to_tt(sm_mask.expand(B, 32), dev)
        c_mask_tt = _to_tt(class_mask.expand(B, 32), dev)
        y_oh_tt = _to_tt(y_oh_pad, dev)
        x_tt = [_to_tt(x_seq[:, t, :], dev) for t in range(T)]

        s_d = _to_tt(torch.zeros(B, D), dev)
        h_d = _to_tt(torch.zeros(B, D), dev)
        xb_d = _to_tt(torch.zeros(B, D_IN), dev)
        hb_d = _to_tt(torch.zeros(B, D), dev)
        for t in range(T):
            u_d = ttnn.add(ttnn.matmul(x_tt[t], W_in_T_tt), ttnn.matmul(h_d, W_rec_T_tt))
            s_d = ttnn.add(ttnn.multiply(s_d, lam_tt), ttnn.multiply(u_d, gam_tt))
            h_prev_d = h_d
            h_d = ttnn.tanh(s_d)
            xb_d = ttnn.add(ttnn.multiply(xb_d, ml), ttnn.multiply(x_tt[t], mg))
            hb_d = ttnn.add(ttnn.multiply(hb_d, ml), ttnn.multiply(h_prev_d, mg))

        logits_d = ttnn.matmul(h_d, W_out_T_tt)
        probs_d = ttnn.multiply(ttnn.softmax(ttnn.add(logits_d, sm_mask_tt), dim=-1), c_mask_tt)
        delta_d = ttnn.multiply(ttnn.subtract(probs_d, y_oh_tt), 1.0 / B)
        delta_T_d = ttnn.transpose(delta_d, -2, -1)
        g_out_d = ttnn.matmul(delta_T_d, h_d)
        h_sq_d = ttnn.multiply(h_d, h_d)
        dtanh_d = ttnn.subtract(ones_d_tt, h_sq_d)
        local_d = ttnn.multiply(ttnn.matmul(delta_d, B_dfa_tt), dtanh_d)
        local_T_d = ttnn.transpose(local_d, -2, -1)
        g_in_d = ttnn.matmul(local_T_d, xb_d)
        g_rec_d = ttnn.multiply(ttnn.matmul(local_T_d, hb_d), mask_tt)
        ttnn.synchronize_device(dev)

        logits_h = _to_host(logits_d)[:, :N_CLASSES]
        g_out_h = _to_host(g_out_d)[:N_CLASSES]
        g_in_h = _to_host(g_in_d)
        g_rec_h = _to_host(g_rec_d)

        top1_agree = float((logits_h.argmax(dim=-1) == logits_c[:, :N_CLASSES].argmax(dim=-1)).float().mean().item())
        results[f"D={D}"] = {
            "logits_pcc": round(_pcc(logits_c[:, :N_CLASSES].numpy(), logits_h.numpy()), 6),
            "top1_agreement": round(top1_agree, 4),
            "g_out_pcc": round(_pcc(g_out_c[:N_CLASSES].numpy(), g_out_h.numpy()), 6),
            "g_in_pcc": round(_pcc(g_in_c.numpy(), g_in_h.numpy()), 6),
            "g_rec_pcc": round(_pcc(g_rec_c.numpy(), g_rec_h.numpy()), 6),
            "g_in_max_abs_err": round(float((g_in_c - g_in_h).abs().max().item()), 6),
            "g_rec_max_abs_err": round(float((g_rec_c - g_rec_h).abs().max().item()), 6),
        }
        r = results[f"D={D}"]
        print(
            f"  [E2 {dev_name} D={D:3d}] logits_pcc={r['logits_pcc']:.5f} top1={r['top1_agreement']:.3f} | "
            f"g_out_pcc={r['g_out_pcc']:.5f} g_in_pcc={r['g_in_pcc']:.5f} g_rec_pcc={r['g_rec_pcc']:.5f}"
        )
    return results


# =============================================================================
# E3_v020: Shared _enqueue_episode() Solo vs Dual + Explicit L1 SRAM vs DRAM Test
# =============================================================================
class DeviceTilebraneState:
    """Persistent device-side tensors allocated explicitly in DRAM or L1 SRAM."""

    def __init__(self, dev, dev_id: int, D: int, B: int, T: int, mem_cfg, seed: int = 601):
        self.dev = dev
        self.D = D
        self.B = B
        self.T = T
        self.mem_cfg = mem_cfg
        g = torch.Generator().manual_seed(seed)

        self.W_in_T = _to_tt(torch.randn(D_IN, D, generator=g) * (1.0 / math.sqrt(D_IN)), dev, mem_cfg)
        self.W_rec_T = _to_tt(torch.randn(D, D, generator=g) * (0.25 / math.sqrt(D)), dev, mem_cfg)
        self.W_out_T = _to_tt(torch.randn(D, 32, generator=g) * (1.0 / math.sqrt(D)), dev, mem_cfg)
        self.B_dfa = _to_tt(torch.randn(32, D, generator=g) * 0.5, dev, mem_cfg)
        lam = torch.exp(torch.linspace(math.log(0.55), math.log(0.985), D)).view(1, D).expand(B, D)
        gam = torch.sqrt(torch.clamp(1.0 - lam ** 2, min=1e-4))
        self.lam = _to_tt(lam, dev, mem_cfg)
        self.gam = _to_tt(gam, dev, mem_cfg)
        self.ones_d = _to_tt(torch.ones(B, D), dev, mem_cfg)
        sm_m = torch.zeros(B, 32)
        sm_m[:, N_CLASSES:] = -1e4
        c_m = torch.zeros(B, 32)
        c_m[:, :N_CLASSES] = 1.0
        self.sm_mask = _to_tt(sm_m, dev, mem_cfg)
        self.c_mask = _to_tt(c_m, dev, mem_cfg)
        self.y_oh = _to_tt(F.one_hot(torch.randint(0, N_CLASSES, (B,), generator=g), 32).float(), dev, mem_cfg)
        self.x_seq = [_to_tt(torch.randn(B, D_IN, generator=g) * 0.5, dev, mem_cfg) for _ in range(T)]
        self.s0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)
        self.h0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)
        self.xb0 = _to_tt(torch.zeros(B, D_IN), dev, mem_cfg)
        self.hb0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)

        # Exact byte accounting (bf16 = 2 bytes/element)
        total_elems = (
            D_IN * D + D * D + D * 32 + 32 * D  # weights + B_dfa
            + 3 * B * D + 3 * B * 32 + T * B * D_IN + 2 * B * D + B * D_IN + B * D  # state + traces + batch
        )
        self.total_state_bytes = int(total_elems * 2)
        self.bytes_per_core = self.total_state_bytes / float(CORES_BY_DEV[dev_id])
        self.actual_memory_config_str = str(self.W_rec_T.memory_config())


def _enqueue_episode(st: DeviceTilebraneState, lr: float = 0.01) -> None:
    """SINGLE SHARED episode + on-device softmax/delta + DFA weight update used identically
    for solo e150, solo e75, AND dual e150+e75 (eliminates ADV-05 omitted-op artifact!).
    Explicitly deallocates intermediate tensors so L1 SRAM capacity reflects true live working set."""
    mc = st.mem_cfg
    s = st.s0
    h = st.h0
    xb = st.xb0
    hb = st.hb0
    ml, mg = 0.85, math.sqrt(1.0 - 0.85 ** 2)
    temps = []

    for t in range(st.T):
        m_in = ttnn.matmul(st.x_seq[t], st.W_in_T, memory_config=mc)
        m_rec = ttnn.matmul(h, st.W_rec_T, memory_config=mc)
        u = ttnn.add(m_in, m_rec, memory_config=mc)
        ms = ttnn.multiply(s, st.lam, memory_config=mc)
        mu = ttnn.multiply(u, st.gam, memory_config=mc)
        s_next = ttnn.add(ms, mu, memory_config=mc)
        h_prev = h
        h_next = ttnn.tanh(s_next, memory_config=mc)
        mxb = ttnn.multiply(xb, ml, memory_config=mc)
        mxt = ttnn.multiply(st.x_seq[t], mg, memory_config=mc)
        xb_next = ttnn.add(mxb, mxt, memory_config=mc)
        mhb = ttnn.multiply(hb, ml, memory_config=mc)
        mhp = ttnn.multiply(h_prev, mg, memory_config=mc)
        hb_next = ttnn.add(mhb, mhp, memory_config=mc)
        for tmp in (m_in, m_rec, u, ms, mu, mxb, mxt, mhb, mhp):
            tmp.deallocate(True)
        if t > 0:
            for prev in (s, h, xb, hb):
                prev.deallocate(True)
        s, h, xb, hb = s_next, h_next, xb_next, hb_next

    # Full readout + on-device softmax + on-device error + full weight updates!
    logits = ttnn.matmul(h, st.W_out_T, memory_config=mc)
    lg_m = ttnn.add(logits, st.sm_mask, memory_config=mc)
    sm = ttnn.softmax(lg_m, dim=-1, memory_config=mc)
    probs = ttnn.multiply(sm, st.c_mask, memory_config=mc)
    diff = ttnn.subtract(probs, st.y_oh, memory_config=mc)
    delta = ttnn.multiply(diff, 1.0 / st.B, memory_config=mc)
    h_sq = ttnn.multiply(h, h, memory_config=mc)
    dtanh = ttnn.subtract(st.ones_d, h_sq, memory_config=mc)
    dl_b = ttnn.matmul(delta, st.B_dfa, memory_config=mc)
    local = ttnn.multiply(dl_b, dtanh, memory_config=mc)

    h_T = ttnn.transpose(h, -2, -1, memory_config=mc)
    xb_T = ttnn.transpose(xb, -2, -1, memory_config=mc)
    hb_T = ttnn.transpose(hb, -2, -1, memory_config=mc)
    g_out_T = ttnn.matmul(h_T, delta, memory_config=mc)
    g_in_T = ttnn.matmul(xb_T, local, memory_config=mc)
    g_rec_T = ttnn.matmul(hb_T, local, memory_config=mc)

    step_out = ttnn.multiply(g_out_T, lr, memory_config=mc)
    step_in = ttnn.multiply(g_in_T, lr, memory_config=mc)
    step_rec = ttnn.multiply(g_rec_T, lr, memory_config=mc)

    old_out, old_in, old_rec = st.W_out_T, st.W_in_T, st.W_rec_T
    st.W_out_T = ttnn.subtract(old_out, step_out, memory_config=mc)
    st.W_in_T = ttnn.subtract(old_in, step_in, memory_config=mc)
    st.W_rec_T = ttnn.subtract(old_rec, step_rec, memory_config=mc)

    for tmp in (
        s, h, xb, hb, logits, lg_m, sm, probs, diff, delta, h_sq, dtanh, dl_b, local,
        h_T, xb_T, hb_T, g_out_T, g_in_T, g_rec_T, step_out, step_in, step_rec,
        old_out, old_in, old_rec,
    ):
        tmp.deallocate(True)


def run_e3_residency_and_dual(dev0, dev1) -> Dict[str, object]:
    """Benchmark DRAM vs actual L1_MEMORY_CONFIG SRAM residency AND fair solo vs dual scaling."""
    print("\n=== Running E3_v020: Actual L1 SRAM vs DRAM Residency & Fair Solo/Dual Scaling ===")
    B, T = 32, 8
    iters = 20
    res: Dict[str, object] = {"l1_vs_dram_e150": {}, "fair_solo_vs_dual_dram": {}}

    # 1. Explicit L1 SRAM vs DRAM Residency Test on e150 (with capacity accounting!)
    for D in (128, 256, 512, 1024):
        entry: Dict[str, object] = {}
        for cfg_name, mcfg in (("DRAM", ttnn.DRAM_MEMORY_CONFIG), ("L1_INTERLEAVED", ttnn.L1_MEMORY_CONFIG)):
            try:
                st = DeviceTilebraneState(dev0, 0, D, B, T, mcfg, seed=601)
                for _ in range(3):
                    _enqueue_episode(st)
                ttnn.synchronize_device(dev0)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _enqueue_episode(st)
                ttnn.synchronize_device(dev0)
                ms = (time.perf_counter() - t0) * 1e3 / iters
                entry[cfg_name] = {
                    "status": "OK",
                    "ms_per_episode": round(ms, 3),
                    "total_state_kb": round(st.total_state_bytes / 1024.0, 2),
                    "bytes_per_core": round(st.bytes_per_core, 1),
                    "pct_of_1MB_l1_per_core": round(100.0 * st.bytes_per_core / L1_BYTES_PER_CORE, 3),
                    "verified_memory_config": st.actual_memory_config_str,
                }
            except Exception as exc:
                entry[cfg_name] = {"status": "FAILED", "error": str(exc)[:220]}
        res["l1_vs_dram_e150"][f"D={D}"] = entry
        d_ms = entry["DRAM"].get("ms_per_episode", -1)
        l_st = entry["L1_INTERLEAVED"]["status"]
        l_ms = entry["L1_INTERLEAVED"].get("ms_per_episode", -1)
        l_pct = entry["L1_INTERLEAVED"].get("pct_of_1MB_l1_per_core", -1)
        print(
            f"  [E3 L1 vs DRAM e150 D={D:4d}] DRAM={d_ms:.3f} ms | "
            f"L1={l_st} ({l_ms} ms, {l_pct}% of 1MB/core L1)"
        )

    # 2. Fair Solo vs Dual Scaling (IDENTICAL _enqueue_episode() on both cards!)
    for D in (512, 1024, 2048):
        st0 = DeviceTilebraneState(dev0, 0, D, B, T, ttnn.DRAM_MEMORY_CONFIG, seed=601)
        st1 = DeviceTilebraneState(dev1, 1, D, B, T, ttnn.DRAM_MEMORY_CONFIG, seed=602)

        # Warmup
        for _ in range(3):
            _enqueue_episode(st0)
            _enqueue_episode(st1)
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)

        # Solo e150
        t0 = time.perf_counter()
        for _ in range(iters):
            _enqueue_episode(st0)
        ttnn.synchronize_device(dev0)
        e150_ms = (time.perf_counter() - t0) * 1e3 / iters
        e150_eps = 1000.0 / e150_ms

        # Solo e75
        t0 = time.perf_counter()
        for _ in range(iters):
            _enqueue_episode(st1)
        ttnn.synchronize_device(dev1)
        e75_ms = (time.perf_counter() - t0) * 1e3 / iters
        e75_eps = 1000.0 / e75_ms

        # Dual async lockstep running exact same _enqueue_episode() on both devices (zero thread contention!)
        t0 = time.perf_counter()
        for _ in range(iters):
            _enqueue_episode(st0)
            _enqueue_episode(st1)
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)
        dual_wall_s = time.perf_counter() - t0
        dual_agg_eps = (2.0 * iters) / dual_wall_s
        scaling_eff = dual_agg_eps / (e150_eps + e75_eps)
        speedup_vs_e150 = dual_agg_eps / e150_eps

        res["fair_solo_vs_dual_dram"][f"D={D}"] = {
            "e150_ms": round(e150_ms, 3),
            "e75_ms": round(e75_ms, 3),
            "e150_eps_per_s": round(e150_eps, 2),
            "e75_eps_per_s": round(e75_eps, 2),
            "dual_agg_eps_per_s": round(dual_agg_eps, 2),
            "speedup_vs_e150": round(speedup_vs_e150, 3),
            "scaling_efficiency_vs_sum": round(scaling_eff, 4),
            "inner_loop_pcie_bytes_per_step": 0,
        }
        print(
            f"  [E3 Fair Dual D={D:4d}] e150={e150_ms:.2f}ms ({e150_eps:.1f} ep/s) | "
            f"e75={e75_ms:.2f}ms ({e75_eps:.1f} ep/s) | "
            f"dual={dual_agg_eps:.1f} ep/s ({speedup_vs_e150:.2f}x e150, eff={scaling_eff*100:.1f}%)"
        )

    return res


# =============================================================================
# E4_v020: True Zero-PCIe-Roundtrip On-Device Training Loop (Seeds [601..603])
# =============================================================================
def run_e4_true_on_device_training(dev, dev_id: int, dev_name: str, mem_cfg, cfg_label: str) -> Dict[str, object]:
    """Train Tilebrane-CMS v0.2.0 on T1_rot and T4_ctx_rot with 0 bytes/step inner-loop PCIe!

    - Entire dataset is preloaded onto Grayskull ONCE before training begins.
    - Every training step executes forward recurrence, ttnn.softmax, on-device error delta,
      DFA broadcast, outer-product gradients, and bf16 weight updates 100% on Grayskull!
    - ZERO D2H or H2D transfers occur during the training loop!
    """
    print(f"\n=== Running E4_v020 True On-Device Training [{dev_name} | {cfg_label}] seeds={HW_SEEDS} ===")
    D = 256
    B = 32
    epochs = 26
    lr = 0.045
    task_results: Dict[str, object] = {}

    for tname in ("T1_rot", "T4_ctx_rot"):
        per_seed = []
        for seed in HW_SEEDS:
            q_rot = make_orthogonal_matrix(D_IN, seed + 60000)
            if tname == "T1_rot":
                tr, te = make_t1_classification(seed, n_train=384, n_test=192, q_rot=q_rot)
            else:
                tr, te = make_t4_context_action(seed, n_train=448, n_test=192, q_rot=q_rot)

            T = tr.x.shape[1]
            n_batches = tr.x.shape[0] // B
            g = torch.Generator().manual_seed(seed + 77)
            mask_np, _ = build_column_connectivity_mask(D // 32, 32, "hilbert_3d_intercol", 2, seed=seed)
            rec_mask = torch.from_numpy(mask_np)

            # Initialize weights & fixed broadcast on device
            W_in_T = _to_tt(torch.randn(D_IN, D, generator=g) * (1.0 / math.sqrt(D_IN)), dev, mem_cfg)
            W_rec_T = _to_tt((torch.randn(D, D, generator=g) * (0.35 / math.sqrt(96.0))) * rec_mask, dev, mem_cfg)
            W_out_T_init = torch.zeros(D, 32)
            W_out_T_init[:, :N_CLASSES] = torch.randn(D, N_CLASSES, generator=g) * (1.0 / math.sqrt(D))
            W_out_T = _to_tt(W_out_T_init, dev, mem_cfg)
            B_dfa_init = torch.zeros(32, D)
            B_dfa_init[:N_CLASSES, :] = torch.randn(N_CLASSES, D, generator=g) * (1.0 / math.sqrt(N_CLASSES))
            B_dfa = _to_tt(B_dfa_init, dev, mem_cfg)
            mask_tt = _to_tt(rec_mask, dev, mem_cfg)

            lam = torch.exp(torch.linspace(math.log(0.55), math.log(0.985), D)).view(1, D).expand(B, D)
            gam = torch.sqrt(torch.clamp(1.0 - lam ** 2, min=1e-4))
            lam_tt = _to_tt(lam, dev, mem_cfg)
            gam_tt = _to_tt(gam, dev, mem_cfg)
            ones_d = _to_tt(torch.ones(B, D), dev, mem_cfg)
            sm_m = torch.zeros(B, 32)
            sm_m[:, N_CLASSES:] = -1e4
            c_m = torch.zeros(B, 32)
            c_m[:, :N_CLASSES] = 1.0
            sm_mask_tt = _to_tt(sm_m, dev, mem_cfg)
            c_mask_tt = _to_tt(c_m, dev, mem_cfg)
            s0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)
            h0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)
            xb0 = _to_tt(torch.zeros(B, D_IN), dev, mem_cfg)
            hb0 = _to_tt(torch.zeros(B, D), dev, mem_cfg)

            # PRELOAD ALL TRAINING BATCHES TO DEVICE ONCE (measured preload bytes)
            preload_bytes = 0
            dev_batches = []
            for bi in range(n_batches):
                xb = tr.x[bi * B:(bi + 1) * B]
                yb = tr.y[bi * B:(bi + 1) * B]
                y_oh = torch.zeros(B, 32)
                y_oh[torch.arange(B), yb] = 1.0
                xt_list = [_to_tt(xb[:, t, :], dev, mem_cfg) for t in range(T)]
                y_tt = _to_tt(y_oh, dev, mem_cfg)
                dev_batches.append((xt_list, y_tt))
                preload_bytes += int((xb.numel() + y_oh.numel()) * 2)  # bf16 bytes

            ttnn.synchronize_device(dev)
            ml = float(lam.mean().item())
            mg = math.sqrt(1.0 - ml ** 2)

            # === TRUE ZERO-PCIE-ROUNDTRIP INNER TRAINING LOOP ===
            total_steps = epochs * n_batches
            t_train0 = time.perf_counter()
            for _ep in range(epochs):
                for xt_list, y_tt in dev_batches:
                    s = s0
                    h = h0
                    xb_tr = xb0
                    hb_tr = hb0
                    for t in range(T):
                        m_in = ttnn.matmul(xt_list[t], W_in_T, memory_config=mem_cfg)
                        m_rec = ttnn.matmul(h, W_rec_T, memory_config=mem_cfg)
                        u = ttnn.add(m_in, m_rec, memory_config=mem_cfg)
                        ms = ttnn.multiply(s, lam_tt, memory_config=mem_cfg)
                        mu = ttnn.multiply(u, gam_tt, memory_config=mem_cfg)
                        s_next = ttnn.add(ms, mu, memory_config=mem_cfg)
                        h_prev = h
                        h_next = ttnn.tanh(s_next, memory_config=mem_cfg)
                        mxb = ttnn.multiply(xb_tr, ml, memory_config=mem_cfg)
                        mxt = ttnn.multiply(xt_list[t], mg, memory_config=mem_cfg)
                        xb_next = ttnn.add(mxb, mxt, memory_config=mem_cfg)
                        mhb = ttnn.multiply(hb_tr, ml, memory_config=mem_cfg)
                        mhp = ttnn.multiply(h_prev, mg, memory_config=mem_cfg)
                        hb_next = ttnn.add(mhb, mhp, memory_config=mem_cfg)
                        for tmp in (m_in, m_rec, u, ms, mu, mxb, mxt, mhb, mhp):
                            tmp.deallocate(True)
                        if t > 0:
                            for prev in (s, h, xb_tr, hb_tr):
                                prev.deallocate(True)
                        s, h, xb_tr, hb_tr = s_next, h_next, xb_next, hb_next

                    # 100% ON-DEVICE softmax + error delta + DFA + outer-product updates!
                    logits = ttnn.matmul(h, W_out_T, memory_config=mem_cfg)
                    lg_m = ttnn.add(logits, sm_mask_tt, memory_config=mem_cfg)
                    sm = ttnn.softmax(lg_m, dim=-1, memory_config=mem_cfg)
                    probs = ttnn.multiply(sm, c_mask_tt, memory_config=mem_cfg)
                    diff = ttnn.subtract(probs, y_tt, memory_config=mem_cfg)
                    delta = ttnn.multiply(diff, 1.0 / B, memory_config=mem_cfg)
                    h_sq = ttnn.multiply(h, h, memory_config=mem_cfg)
                    dtanh = ttnn.subtract(ones_d, h_sq, memory_config=mem_cfg)
                    dl_b = ttnn.matmul(delta, B_dfa, memory_config=mem_cfg)
                    local = ttnn.multiply(dl_b, dtanh, memory_config=mem_cfg)

                    h_T = ttnn.transpose(h, -2, -1, memory_config=mem_cfg)
                    xb_T = ttnn.transpose(xb_tr, -2, -1, memory_config=mem_cfg)
                    hb_T = ttnn.transpose(hb_tr, -2, -1, memory_config=mem_cfg)
                    g_out_T = ttnn.matmul(h_T, delta, memory_config=mem_cfg)
                    g_in_T = ttnn.matmul(xb_T, local, memory_config=mem_cfg)
                    g_rec_raw = ttnn.matmul(hb_T, local, memory_config=mem_cfg)
                    g_rec_T = ttnn.multiply(g_rec_raw, mask_tt, memory_config=mem_cfg)

                    step_out = ttnn.multiply(g_out_T, lr, memory_config=mem_cfg)
                    step_in = ttnn.multiply(g_in_T, lr, memory_config=mem_cfg)
                    step_rec = ttnn.multiply(g_rec_T, lr, memory_config=mem_cfg)

                    o_out, o_in, o_rec = W_out_T, W_in_T, W_rec_T
                    W_out_T = ttnn.subtract(o_out, step_out, memory_config=mem_cfg)
                    W_in_T = ttnn.subtract(o_in, step_in, memory_config=mem_cfg)
                    W_rec_T = ttnn.subtract(o_rec, step_rec, memory_config=mem_cfg)

                    for tmp in (
                        s, h, xb_tr, hb_tr, logits, lg_m, sm, probs, diff, delta, h_sq, dtanh, dl_b, local,
                        h_T, xb_T, hb_T, g_out_T, g_in_T, g_rec_raw, g_rec_T, step_out, step_in, step_rec,
                        o_out, o_in, o_rec,
                    ):
                        tmp.deallocate(True)

            ttnn.synchronize_device(dev)
            train_wall_s = time.perf_counter() - t_train0

            # Evaluate on held-out test split (single readback at end of training)
            n_eval_b = te.x.shape[0] // B
            correct = 0
            total = 0
            nan_cnt = 0
            eval_bytes = 0
            for bi in range(n_eval_b):
                xb = te.x[bi * B:(bi + 1) * B]
                yb = te.y[bi * B:(bi + 1) * B]
                s = s0
                h = h0
                for t in range(T):
                    xt_d = _to_tt(xb[:, t, :], dev, mem_cfg)
                    u = ttnn.add(ttnn.matmul(xt_d, W_in_T, memory_config=mem_cfg),
                                 ttnn.matmul(h, W_rec_T, memory_config=mem_cfg), memory_config=mem_cfg)
                    s = ttnn.add(ttnn.multiply(s, lam_tt, memory_config=mem_cfg),
                                 ttnn.multiply(u, gam_tt, memory_config=mem_cfg), memory_config=mem_cfg)
                    h = ttnn.tanh(s, memory_config=mem_cfg)
                lg_h = _to_host(ttnn.matmul(h, W_out_T, memory_config=mem_cfg))[:, :N_CLASSES]
                nan_cnt += int(torch.isnan(lg_h).sum().item() + torch.isinf(lg_h).sum().item())
                correct += int((lg_h.argmax(dim=-1) == yb).sum().item())
                total += B
                eval_bytes += int((xb.numel() + B * 32) * 2)

            acc = correct / float(total)
            ms_per_step = (train_wall_s * 1e3) / total_steps
            samples_per_s = (total_steps * B) / train_wall_s
            per_seed.append({
                "seed": seed,
                "test_acc": round(acc, 4),
                "train_wall_s": round(train_wall_s, 3),
                "total_steps": total_steps,
                "complete_training_ms_per_step": round(ms_per_step, 3),
                "complete_training_samples_per_s": round(samples_per_s, 1),
                "inner_loop_pcie_bytes_per_step": 0,
                "preload_pcie_bytes": preload_bytes,
                "eval_pcie_bytes": eval_bytes,
                "nan_inf_count": nan_cnt,
                "verified_weight_memory_config": str(W_rec_T.memory_config()),
            })

        accs = [r["test_acc"] for r in per_seed]
        ms_list = [r["complete_training_ms_per_step"] for r in per_seed]
        task_results[tname] = {
            "mean_test_acc": round(float(np.mean(accs)), 4),
            "std_test_acc": round(float(np.std(accs, ddof=1)), 4),
            "per_seed_acc": accs,
            "mean_complete_ms_per_step": round(float(np.mean(ms_list)), 3),
            "inner_loop_pcie_bytes_per_step": 0,
            "per_seed": per_seed,
        }
        print(
            f"  [E4 {dev_name} {cfg_label} {tname:10s}] acc={np.mean(accs):.4f} +- {np.std(accs, ddof=1):.4f} "
            f"per_seed={accs} | {np.mean(ms_list):.2f} ms/step | inner_PCIe=0 B/step"
        )
    return task_results


def main() -> None:
    t_all = time.perf_counter()
    telem_csv = RESULTS_DIR / "stage_e_v020_telemetry.csv"
    rec = ProcessTelemetryRecorder(csv_path=telem_csv, interval_s=0.5, thermal_limit_c=72.0, hard_limit_c=75.0)
    rec.start()
    devs = None
    try:
        devs = ttnn.CreateDevices([0, 1])
        dev0, dev1 = devs[0], devs[1]
        dev0.enable_program_cache()
        dev1.enable_program_cache()

        _check_thermal(rec)
        print("=== Running E1_v020 Synthetic Kernel Throughput ===")
        e1_e150 = run_e1_kernels(dev0, "e150")
        e1_e75 = run_e1_kernels(dev1, "e75")

        _check_thermal(rec)
        print("\n=== Running E2_v020 Numerical Agreement (Logits + g_out + g_in + g_rec) ===")
        e2_e150 = run_e2_numerical_agreement(dev0, "e150")
        e2_e75 = run_e2_numerical_agreement(dev1, "e75")

        _check_thermal(rec)
        e3 = run_e3_residency_and_dual(dev0, dev1)

        _check_thermal(rec)
        # Run true zero-roundtrip E4 in DRAM on both e150 and e75, AND in L1_INTERLEAVED on e150!
        e4_e150_dram = run_e4_true_on_device_training(dev0, 0, "e150", ttnn.DRAM_MEMORY_CONFIG, "DRAM")
        e4_e150_l1 = run_e4_true_on_device_training(dev0, 0, "e150", ttnn.L1_MEMORY_CONFIG, "L1_INTERLEAVED")
        e4_e75_dram = run_e4_true_on_device_training(dev1, 1, "e75", ttnn.DRAM_MEMORY_CONFIG, "DRAM")

        rows = rec.stop_and_save()
        telem_summary = {}
        for did in (0, 1):
            sub = [r for r in rows if r["device_id"] == did and r["temp_c"] is not None]
            if sub:
                telem_summary[f"dev{did}"] = {
                    "card_type": sub[0]["card_type"],
                    "samples": len(sub),
                    "peak_temp_c": round(max(r["temp_c"] for r in sub), 2),
                    "peak_power_w": round(max((r["power_w"] or 0.0) for r in sub), 2),
                }
        payload = {
            "release": "TILEBRANE-CMS-v0.2.0",
            "hardware_seeds": HW_SEEDS,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
            "telemetry_summary": telem_summary,
            "metric_separation_note": (
                "Explicitly separates (1) synthetic kernel throughput (E1), (2) full gradient numerical agreement (E2), "
                "(3) actual L1_MEMORY_CONFIG SRAM vs DRAM residency & fair solo/dual scaling (E3), and "
                "(4) complete end-to-end training throughput, algorithmic accuracy, and 0-byte inner-loop PCIe traffic (E4)."
            ),
            "E1_synthetic_kernel_throughput": {"e150": e1_e150, "e75": e1_e75},
            "E2_full_gradient_numerical_agreement": {"e150": e2_e150, "e75": e2_e75},
            "E3_residency_and_fair_dual_scaling": e3,
            "E4_true_on_device_training": {
                "e150_DRAM": e4_e150_dram,
                "e150_L1_INTERLEAVED": e4_e150_l1,
                "e75_DRAM": e4_e75_dram,
            },
        }
        out_path = RESULTS_DIR / "stage_e_v020_grayskull.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved {out_path} in {payload['elapsed_s']:.1f}s | telemetry={telem_summary}")
    finally:
        if devs is not None:
            ttnn.CloseDevices(devs)
        try:
            rec.stop_and_save()
        except Exception:
            pass


if __name__ == "__main__":
    main()
