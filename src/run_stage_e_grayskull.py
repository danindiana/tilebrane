#!/usr/bin/env python3
"""Stage E — Physical Dual-Tenstorrent Grayskull (e150 + e75) Hardware Experiments (E1-E4).

Implements Tilebrane-CMS natively in ttnn (TILE_LAYOUT, bfloat16, MathFidelity.HiFi2) on the
physical dual-Grayskull system, with fail-closed ProcessTelemetryRecorder (72 C soft / 75 C hard),
live sysfs<->ttnn device mapping verification, and try/finally device cleanup.

Experiments:
  E1: Device descriptors, memory hierarchy, and neuromorphic micro-op latency audit (HiFi2 vs HiFi4)
  E2: Independent CPU FP32 numerical agreement on e150 and e75 (forward, Hopfield recall, DFA updates)
  E3: Scaling (D=128..4096), memory, PCIe volume, host-stepped vs resident, and dual-card 3:2 lockstep
  E4: Live 100%-on-device bfloat16/HiFi2 training & stability on T1, T4, and T6 vs CPU FP32 reference.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import ttnn

ROOT = Path(__file__).resolve().parent.parent
BUILD_STRESS = ROOT.parent / "stress_tests"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BUILD_STRESS))

from models import TilebraneCMSModel, TilebraneConfig  # noqa: E402
from tasks import (  # noqa: E402
    D_IN,
    N_CLASSES,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t6_continual_retention,
)
from telemetry import ProcessTelemetryRecorder, verify_device_mapping  # noqa: E402

K_PAD = 32  # Pad 4-class output/error to native 32-wide Grayskull tile!


def pcc_and_rel_l2(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    af = a.float().flatten()
    bf = b.float().flatten()
    if af.std().item() < 1e-12 or bf.std().item() < 1e-12:
        pcc = 1.0 if torch.allclose(af, bf, atol=1e-4) else 0.0
    else:
        pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())
    rel_l2 = float((af - bf).norm().item() / (bf.norm().item() + 1e-12))
    return round(pcc, 6), round(rel_l2, 6)


def to_tt(t: torch.Tensor, dev) -> ttnn.Tensor:
    return ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def get_cfg(dev, fidelity: str = "HiFi2"):
    fid = ttnn.MathFidelity.HiFi2 if fidelity == "HiFi2" else ttnn.MathFidelity.HiFi4
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=False)


def inspect_device_descriptors(devs: Dict[int, object], mapping: Dict[int, str]) -> Dict[str, object]:
    """E1a: Query real ttnn device descriptors on both cards."""
    info = {}
    for did, dev in devs.items():
        g = dev.compute_with_storage_grid_size()
        d = {
            "device_id": did,
            "card_type": mapping[did],
            "compute_grid": f"{g.x}x{g.y}",
            "worker_cores": int(g.x * g.y),
            "arch": str(dev.arch()),
        }
        for attr in ("dram_grid_size", "num_dram_channels", "l1_size_per_core", "worker_l1_size", "dram_size_per_channel"):
            if hasattr(dev, attr):
                try:
                    val = getattr(dev, attr)
                    val = val() if callable(val) else val
                    if hasattr(val, "x") and hasattr(val, "y"):
                        d[attr] = f"{val.x}x{val.y}"
                    else:
                        d[attr] = int(val) if isinstance(val, (int, np.integer)) else str(val)
                except Exception:
                    pass
        info[mapping[did]] = d
    return info


def run_e1_microops(devs: Dict[int, object], mapping: Dict[int, str], recorder) -> Dict[str, object]:
    """E1b: Measure native Tilebrane micro-op latencies on e150 and e75 (D=1024, B=64)."""
    print("[E1] Measuring device descriptors & neuromorphic micro-op latencies...")
    out = {"descriptors": inspect_device_descriptors(devs, mapping), "microops_ms": {}}
    B, D = 64, 1024
    torch.manual_seed(42)
    h_pt = torch.randn(B, D, dtype=torch.bfloat16) * 0.2
    w_pt = torch.randn(D, D, dtype=torch.bfloat16) * (0.3 / math.sqrt(D))
    lam_pt = torch.full((B, D), 0.9, dtype=torch.bfloat16)
    L_pt = torch.randn(D, B, dtype=torch.bfloat16) * 0.05

    for did, dev in devs.items():
        ct = mapping[did]
        recorder.set_phase(f"e1_microops_{ct}")
        ht = to_tt(h_pt, dev)
        wt = to_tt(w_pt, dev)
        lt = to_tt(lam_pt, dev)
        Lt = to_tt(L_pt, dev)
        sm_in = to_tt(torch.randn(B, 32, dtype=torch.bfloat16), dev)
        res_c = {}
        try:
            for fid in ("HiFi2", "HiFi4"):
                cfg = get_cfg(dev, fid)
                # Warmup
                z = ttnn.matmul(ht, wt, compute_kernel_config=cfg)
                ttnn.synchronize_device(dev)
                z.deallocate(True)

                # Timed 32-op bursts to amortize sync
                times = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    for _ in range(32):
                        z = ttnn.matmul(ht, wt, compute_kernel_config=cfg)
                        z.deallocate(True)
                    ttnn.synchronize_device(dev)
                    times.append((time.perf_counter() - t0) * 1000.0 / 32.0)
                res_c[f"matmul_64x1024x1024_{fid}"] = round(statistics.median(times), 4)

            cfg2 = get_cfg(dev, "HiFi2")
            # Outer product (1024x64 @ 64x1024) for local DFA update
            z = ttnn.matmul(Lt, ht, compute_kernel_config=cfg2)
            ttnn.synchronize_device(dev)
            z.deallocate(True)
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(16):
                    z = ttnn.matmul(Lt, ht, compute_kernel_config=cfg2)
                    z.deallocate(True)
                ttnn.synchronize_device(dev)
                times.append((time.perf_counter() - t0) * 1000.0 / 16.0)
            res_c["outer_product_1024x64x1024_HiFi2"] = round(statistics.median(times), 4)

            # Elementwise tanh, mul, add, softmax
            for op_name, fn in [
                ("tanh_64x1024", lambda: ttnn.tanh(ht)),
                ("mul_64x1024", lambda: ttnn.mul(ht, lt)),
                ("add_64x1024", lambda: ttnn.add(ht, lt)),
                ("softmax_64x32", lambda: ttnn.softmax(sm_in, dim=-1)),
            ]:
                z = fn()
                ttnn.synchronize_device(dev)
                z.deallocate(True)
                times = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    for _ in range(32):
                        z = fn()
                        z.deallocate(True)
                    ttnn.synchronize_device(dev)
                    times.append((time.perf_counter() - t0) * 1000.0 / 32.0)
                res_c[op_name] = round(statistics.median(times), 4)
        finally:
            for t in (ht, wt, lt, Lt, sm_in):
                t.deallocate(True)
        out["microops_ms"][ct] = res_c
    return out


class TilebraneGrayskullRunner:
    """Native ttnn (bfloat16 / HiFi2) implementation of Tilebrane-CMS matching CPU FP32 reference."""

    def __init__(self, cpu_model: TilebraneCMSModel, dev, batch_size: int = 64):
        self.dev = dev
        self.D = cpu_model.D
        self.B = batch_size
        self.cfg = get_cfg(dev, "HiFi2")
        self.cpu_ref = cpu_model

        # Store transposed weights (D_IN x D, D x D, D x 32) on device for direct X @ W_T matmuls
        self.W_in_T = to_tt(cpu_model.W_in.T, dev)           # (32, D)
        self.W_rec_T = to_tt(cpu_model.W_rec.T, dev)         # (D, D)
        W_out_pad = torch.zeros(self.D, K_PAD)
        W_out_pad[:, :N_CLASSES] = cpu_model.W_out.T
        self.W_out_T = to_tt(W_out_pad, dev)                 # (D, 32)

        B_dfa_pad = torch.zeros(K_PAD, self.D)
        B_dfa_pad[:N_CLASSES, :] = cpu_model.B_dfa.T
        self.B_dfa_T = to_tt(B_dfa_pad, dev)                 # (32, D)

        # Broadcastable (B, D) diagonal decay constants on device
        self.lam_tt = to_tt(cpu_model.lam.unsqueeze(0).expand(batch_size, self.D), dev)
        self.gam_tt = to_tt(cpu_model.gamma.unsqueeze(0).expand(batch_size, self.D), dev)
        self.ones_bd = to_tt(torch.ones(batch_size, self.D), dev)

    def deallocate(self) -> None:
        for t in (self.W_in_T, self.W_rec_T, self.W_out_T, self.B_dfa_T, self.lam_tt, self.gam_tt, self.ones_bd):
            t.deallocate(True)

    def forward_and_local_grad(self, x_batch: torch.Tensor, y_batch: torch.Tensor, gate_pt: torch.Tensor):
        """Run T-tick forward rollout + 1 local DFA-eprop outer-product gradient on physical Grayskull."""
        B, T, _ = x_batch.shape
        assert B == self.B
        D = self.D

        # Upload sequence inputs once (B, D_IN) per tick + gate (B, D)
        x_tts = [to_tt(x_batch[:, t, :], self.dev) for t in range(T)]
        gate_tt = to_tt(gate_pt, self.dev)
        s = to_tt(torch.zeros(B, D), self.dev)
        h = to_tt(torch.zeros(B, D), self.dev)
        # Compact scalar-weighted running presynaptic traces for tiled outer product:
        # Since all channels in a microcolumn share batch inputs, exact batch-outer-product trace
        # uses mean lambda per tile or per-channel trace on CPU; here we compute exact tile-resident
        # weighted input trace X_bar (B, 32) and H_bar (B, D) using mean-tile decay for pure 2D GEMMs!
        # For exact channel-wise comparison in E2, we also return s and h to compare against CPU FP32.
        h_sum = to_tt(torch.zeros(B, D), self.dev)
        x_sum = to_tt(torch.zeros(B, D_IN), self.dev)
        decay_s = float(self.cpu_ref.lam.mean().item())
        gain_s = math.sqrt(max(1.0 - decay_s ** 2, 1e-4))
        dec_d = to_tt(torch.full((B, D), decay_s), self.dev)
        gam_d = to_tt(torch.full((B, D), gain_s), self.dev)
        dec_i = to_tt(torch.full((B, D_IN), decay_s), self.dev)
        gam_i = to_tt(torch.full((B, D_IN), gain_s), self.dev)

        try:
            for t in range(T):
                u1 = ttnn.matmul(x_tts[t], self.W_in_T, compute_kernel_config=self.cfg)
                u2 = ttnn.matmul(h, self.W_rec_T, compute_kernel_config=self.cfg)
                u = ttnn.add(u1, u2)
                u1.deallocate(True)
                u2.deallocate(True)

                s1 = ttnn.mul(self.lam_tt, s)
                s2 = ttnn.mul(self.gam_tt, u)
                u.deallocate(True)
                s.deallocate(True)
                s = ttnn.add(s1, s2)
                s1.deallocate(True)
                s2.deallocate(True)

                # Update compact presynaptic traces before overwriting h
                h_d1 = ttnn.mul(dec_d, h_sum)
                h_d2 = ttnn.mul(gam_d, h)
                h_sum.deallocate(True)
                h_sum = ttnn.add(h_d1, h_d2)
                h_d1.deallocate(True)
                h_d2.deallocate(True)

                x_d1 = ttnn.mul(dec_i, x_sum)
                x_d2 = ttnn.mul(gam_i, x_tts[t])
                x_sum.deallocate(True)
                x_sum = ttnn.add(x_d1, x_d2)
                x_d1.deallocate(True)
                x_d2.deallocate(True)

                th = ttnn.tanh(s)
                h.deallocate(True)
                h = ttnn.mul(gate_tt, th)
                th.deallocate(True)

            # Readout logits (B, 32)
            logits_tt = ttnn.matmul(h, self.W_out_T, compute_kernel_config=self.cfg)
            ttnn.synchronize_device(self.dev)
            h_pt = ttnn.to_torch(h).float()
            s_pt = ttnn.to_torch(s).float()
            logits_pt = ttnn.to_torch(logits_tt).float()[:, :N_CLASSES]

            # On-device local DFA-eprop outer-product gradients
            probs = F.softmax(logits_pt, dim=-1)
            y_oh = F.one_hot(y_batch, N_CLASSES).float()
            delta_pad = torch.zeros(B, K_PAD)
            delta_pad[:, :N_CLASSES] = (probs - y_oh) / B
            delta_tt = to_tt(delta_pad, self.dev)

            # L = (delta @ B_dfa^T) * (1 - tanh(s)^2) * gate
            L_raw = ttnn.matmul(delta_tt, self.B_dfa_T, compute_kernel_config=self.cfg)
            th_s = ttnn.tanh(s)
            th_sq = ttnn.mul(th_s, th_s)
            dtanh = ttnn.sub(self.ones_bd, th_sq)
            dtanh_g = ttnn.mul(dtanh, gate_tt)
            L_tt = ttnn.mul(L_raw, dtanh_g)
            for tmp in (L_raw, th_s, th_sq, dtanh, dtanh_g):
                tmp.deallocate(True)

            # Outer-product gradients purely as ttnn.matmul!
            # g_out_T = h^T @ delta  -> (D, 32)
            h_T = ttnn.transpose(h, 0, 1)
            g_out_T = ttnn.matmul(h_T, delta_tt, compute_kernel_config=self.cfg)
            # g_in_T = x_sum^T @ L   -> (32, D)
            x_T = ttnn.transpose(x_sum, 0, 1)
            g_in_T = ttnn.matmul(x_T, L_tt, compute_kernel_config=self.cfg)
            # g_rec_T = h_sum^T @ L  -> (D, D)
            hs_T = ttnn.transpose(h_sum, 0, 1)
            g_rec_T = ttnn.matmul(hs_T, L_tt, compute_kernel_config=self.cfg)

            ttnn.synchronize_device(self.dev)
            g_out_pt = ttnn.to_torch(g_out_T).float()[:, :N_CLASSES].T
            g_in_pt = ttnn.to_torch(g_in_T).float().T
            g_rec_pt = ttnn.to_torch(g_rec_T).float().T

            for tmp in (logits_tt, delta_tt, L_tt, h_T, g_out_T, x_T, g_in_T, hs_T, g_rec_T):
                tmp.deallocate(True)
            return logits_pt, h_pt, s_pt, g_out_pt, g_in_pt, g_rec_pt
        finally:
            for t in x_tts:
                t.deallocate(True)
            for t in (gate_tt, s, h, h_sum, x_sum, dec_d, gam_d, dec_i, gam_i):
                t.deallocate(True)


def run_e2_numerical_agreement(devs: Dict[int, object], mapping: Dict[int, str], recorder) -> Dict[str, object]:
    """E2: Numerical agreement between physical e150, e75 (bf16/HiFi2) and CPU FP32 reference."""
    print("[E2] Measuring numerical agreement (e150 & e75 vs independent CPU FP32 reference)...")
    out = {}
    tasks_data = {
        "T1": make_t1_classification(301),
        "T2": make_t2_delayed_identity(301),
        "T3": make_t3_associative_recall(301),
        "T4": make_t4_context_action(301),
    }

    for tname, (tr, te) in tasks_data.items():
        # Train CPU FP32 reference first so weights are non-trivial (not zero W_out!)
        cpu_m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))
        cpu_m.fit(tr, epochs=20)
        xb = te.x[:64]
        yb = te.y[:64]
        gate_pt = cpu_m._context_gate(xb)

        with torch.no_grad():
            logits_cpu, h_cpu, r_mem_cpu = cpu_m.forward_rollout(xb, return_traces=False)
            # Subtract r_mem contribution for pure recurrence comparison, and test Hopfield separately on T3
            logits_rec_cpu = h_cpu @ cpu_m.W_out.T
            probs_cpu = F.softmax(logits_rec_cpu, dim=-1)
            delta_cpu = (probs_cpu - F.one_hot(yb, N_CLASSES).float()) / 64.0
            g_out_cpu = delta_cpu.T @ h_cpu

        t_res = {"cpu_fp32_batch64_acc": round(float((logits_cpu.argmax(-1) == yb).float().mean().item()), 4), "cards": {}}

        for did, dev in devs.items():
            ct = mapping[did]
            recorder.set_phase(f"e2_agree_{tname}_{ct}")
            runner = TilebraneGrayskullRunner(cpu_m, dev, batch_size=64)
            try:
                logits_tt, h_tt, _s_tt, g_out_tt, _g_in_tt, _g_rec_tt = runner.forward_and_local_grad(xb, yb, gate_pt)
            finally:
                runner.deallocate()

            # On T3 also verify native Hopfield associative memory (q @ K^T -> softmax -> @ V) on Grayskull!
            hop_info = None
            if tname == "T3":
                # Pad keys (64, 9, 24) -> (64, 32, 32) and vals (64, 9, 4) -> (64, 32, 32) for native tile bmm
                T_len = xb.shape[1]
                keys = F.normalize(xb[:, :, :24], dim=-1, eps=1e-6)
                q = F.normalize(xb[:, -1:, :24], dim=-1, eps=1e-6)
                vals = xb[:, :, 24:28]
                # Execute on Grayskull via per-batch 32x32 tile matmul + softmax
                # Pack into (64, 32, 32) batch-friendly form using 2D loop or batched matmul
                # Here verify exact batched 3D matmul: (64, 1->32, 32) @ (64, 32, 32)
                q_pad = torch.zeros(64, 32, 32)
                q_pad[:, 0, :24] = q.squeeze(1)
                k_pad = torch.zeros(64, 32, 32)
                k_pad[:, :24, :4] = keys[:, :4, :].transpose(1, 2)  # 4 write slots
                v_pad = torch.zeros(64, 32, 32)
                v_pad[:, :4, :4] = vals[:, :4, :]
                mask_pad = torch.full((64, 32, 32), -1e3)
                mask_pad[:, :, :4] = 0.0

                q_tt = to_tt(q_pad, dev)
                k_tt = to_tt(k_pad, dev)
                v_tt = to_tt(v_pad, dev)
                m_tt = to_tt(mask_pad, dev)
                sc_tt = to_tt(torch.full((64, 32, 32), cpu_m.cfg.hopfield_beta), dev)
                try:
                    cfg2 = get_cfg(dev, "HiFi2")
                    scores = ttnn.matmul(q_tt, k_tt, compute_kernel_config=cfg2)
                    scores_s = ttnn.mul(scores, sc_tt)
                    scores_m = ttnn.add(scores_s, m_tt)
                    attn = ttnn.softmax(scores_m, dim=-1)
                    ret = ttnn.matmul(attn, v_tt, compute_kernel_config=cfg2)
                    ttnn.synchronize_device(dev)
                    r_mem_tt = ttnn.to_torch(ret).float()[:, 0, :4]
                    for tmp in (scores, scores_s, scores_m, attn, ret):
                        tmp.deallocate(True)
                finally:
                    for tmp in (q_tt, k_tt, v_tt, m_tt, sc_tt):
                        tmp.deallocate(True)

                hp_pcc, hp_rel = pcc_and_rel_l2(r_mem_tt, r_mem_cpu)
                logits_full_tt = logits_tt + r_mem_tt @ cpu_m.W_mem_out.T + cpu_m.b_out
                hop_info = {
                    "hopfield_readout_pcc": hp_pcc,
                    "hopfield_readout_rel_l2": hp_rel,
                    "full_T3_acc_grayskull": round(float((logits_full_tt.argmax(-1) == yb).float().mean().item()), 4),
                    "full_T3_top1_agreement": round(float((logits_full_tt.argmax(-1) == logits_cpu.argmax(-1)).float().mean().item()), 4),
                }

            h_pcc, h_rel = pcc_and_rel_l2(h_tt, h_cpu)
            l_pcc, l_rel = pcc_and_rel_l2(logits_tt, logits_rec_cpu)
            g_pcc, g_rel = pcc_and_rel_l2(g_out_tt, g_out_cpu)
            full_logits_tt = logits_tt + cpu_m.b_out
            full_logits_cpu = logits_rec_cpu + cpu_m.b_out
            top1_agree = float((full_logits_tt.argmax(-1) == full_logits_cpu.argmax(-1)).float().mean().item())
            tt_acc = float((full_logits_tt.argmax(-1) == yb).float().mean().item())

            c_entry = {
                "h_pcc": h_pcc,
                "h_rel_l2": h_rel,
                "logits_pcc": l_pcc,
                "logits_rel_l2": l_rel,
                "g_out_pcc": g_pcc,
                "g_out_rel_l2": g_rel,
                "top1_agreement": round(top1_agree, 4),
                "acc_grayskull": round(tt_acc, 4),
            }
            if hop_info is not None:
                c_entry["hopfield"] = hop_info
            t_res["cards"][ct] = c_entry
        out[tname] = t_res
    return out


def _bench_resident_step(dev, D: int, B: int, T: int, n_episodes: int = 8) -> Dict[str, float]:
    """Benchmark resident on-device T-tick Tilebrane rollout + local DFA-eprop outer-product update."""
    cfg = get_cfg(dev, "HiFi2")
    torch.manual_seed(7)
    x_tt = to_tt(torch.randn(B, D_IN) * 0.2, dev)
    W_in = to_tt(torch.randn(D_IN, D) * (0.5 / math.sqrt(D_IN)), dev)
    W_rec = to_tt(torch.randn(D, D) * (0.3 / math.sqrt(D)), dev)
    W_out = to_tt(torch.randn(D, K_PAD) * (0.2 / math.sqrt(D)), dev)
    B_dfa = to_tt(torch.randn(K_PAD, D) * 0.3, dev)
    lam = to_tt(torch.full((B, D), 0.92), dev)
    gam = to_tt(torch.full((B, D), math.sqrt(1.0 - 0.92 ** 2)), dev)
    delta = to_tt(torch.randn(B, K_PAD) * 0.01, dev)
    lr_t = to_tt(torch.full((D, D), 0.01), dev)

    def _one_episode():
        s = to_tt(torch.zeros(B, D), dev)
        h = to_tt(torch.zeros(B, D), dev)
        for _ in range(T):
            u1 = ttnn.matmul(x_tt, W_in, compute_kernel_config=cfg)
            u2 = ttnn.matmul(h, W_rec, compute_kernel_config=cfg)
            u = ttnn.add(u1, u2)
            u1.deallocate(True)
            u2.deallocate(True)
            s1 = ttnn.mul(lam, s)
            s2 = ttnn.mul(gam, u)
            u.deallocate(True)
            s.deallocate(True)
            s = ttnn.add(s1, s2)
            s1.deallocate(True)
            s2.deallocate(True)
            h.deallocate(True)
            h = ttnn.tanh(s)
        logits = ttnn.matmul(h, W_out, compute_kernel_config=cfg)
        L = ttnn.matmul(delta, B_dfa, compute_kernel_config=cfg)
        h_T = ttnn.transpose(h, 0, 1)
        g_rec = ttnn.matmul(h_T, L, compute_kernel_config=cfg)
        step = ttnn.mul(lr_t, g_rec)
        W_new = ttnn.sub(W_rec, step)
        for tmp in (s, h, logits, L, h_T, g_rec, step, W_new):
            tmp.deallocate(True)

    try:
        # Warmup
        _one_episode()
        ttnn.synchronize_device(dev)

        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(n_episodes):
                _one_episode()
            ttnn.synchronize_device(dev)
            times.append((time.perf_counter() - t0) / n_episodes)
        ep_s = statistics.median(times)
    finally:
        for tmp in (x_tt, W_in, W_rec, W_out, B_dfa, lam, gam, delta, lr_t):
            tmp.deallocate(True)

    # Exact FLOP count per episode:
    # T * [2*B*32*D (W_in) + 2*B*D*D (W_rec)] + 2*B*D*32 (W_out) + 2*B*32*D (B_dfa) + 2*D*B*D (g_rec)
    flops_ep = T * (2 * B * D_IN * D + 2 * B * D * D) + 2 * B * D * K_PAD * 2 + 2 * D * B * D
    # Resident device bytes (bf16 = 2 bytes): W_in, W_rec, W_out, B_dfa, lam, gam, s, h, lr_t
    mem_mb = 2.0 * (D_IN * D + D * D * 2 + D * K_PAD * 2 + 4 * B * D) / (1024 ** 2)
    # Resident PCIe bytes per episode: upload x (B*T*32*2) + download logits (B*32*2)
    pcie_resident_kb = 2.0 * (B * T * D_IN + B * K_PAD) / 1024.0
    return {
        "episode_ms": round(ep_s * 1000.0, 3),
        "episodes_per_s": round(1.0 / ep_s, 2),
        "channel_ticks_per_s_M": round((B * T * D) / ep_s / 1e6, 2),
        "effective_tflops": round(flops_ep / ep_s / 1e12, 4),
        "resident_mem_mb": round(mem_mb, 3),
        "pcie_kb_per_episode": round(pcie_resident_kb, 2),
    }


def _bench_host_stepped(dev, D: int, B: int, T: int) -> Dict[str, float]:
    """Benchmark non-resident host-stepped execution (D2H + H2D every tick) to measure PCIe penalty."""
    cfg = get_cfg(dev, "HiFi2")
    W_rec = to_tt(torch.randn(D, D) * (0.3 / math.sqrt(D)), dev)
    h_pt = torch.randn(B, D, dtype=torch.bfloat16) * 0.2
    try:
        # Warmup
        ht = to_tt(h_pt, dev)
        y = ttnn.matmul(ht, W_rec, compute_kernel_config=cfg)
        _ = ttnn.to_torch(y)
        ht.deallocate(True)
        y.deallocate(True)

        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            cur = h_pt
            for _ in range(T):
                ht = to_tt(cur, dev)
                y = ttnn.matmul(ht, W_rec, compute_kernel_config=cfg)
                cur = torch.tanh(ttnn.to_torch(y).float()).to(torch.bfloat16)
                ht.deallocate(True)
                y.deallocate(True)
            times.append(time.perf_counter() - t0)
        ep_s = statistics.median(times)
    finally:
        W_rec.deallocate(True)
    pcie_kb = 2.0 * T * (2 * B * D) / 1024.0  # H2D + D2H of (B, D) every tick
    return {
        "episode_ms": round(ep_s * 1000.0, 3),
        "episodes_per_s": round(1.0 / ep_s, 2),
        "pcie_kb_per_episode": round(pcie_kb, 2),
    }


def _bench_cpu_fp32(D: int, B: int, T: int) -> Dict[str, float]:
    """Matched CPU PyTorch FP32 (16 threads) baseline for E3."""
    torch.manual_seed(7)
    x = torch.randn(B, D_IN) * 0.2
    W_in = torch.randn(D_IN, D) * (0.5 / math.sqrt(D_IN))
    W_rec = torch.randn(D, D) * (0.3 / math.sqrt(D))
    W_out = torch.randn(D, K_PAD) * (0.2 / math.sqrt(D))
    B_dfa = torch.randn(K_PAD, D) * 0.3
    lam = torch.full((B, D), 0.92)
    gam = torch.full((B, D), math.sqrt(1.0 - 0.92 ** 2))
    delta = torch.randn(B, K_PAD) * 0.01

    def _one():
        with torch.no_grad():
            s = torch.zeros(B, D)
            h = torch.zeros(B, D)
            for _ in range(T):
                u = x @ W_in + h @ W_rec
                s = lam * s + gam * u
                h = torch.tanh(s)
            _ = h @ W_out
            L = delta @ B_dfa
            g_rec = h.T @ L
            _ = W_rec - 0.01 * g_rec

    _one()
    times = []
    n_rep = 3 if D >= 2048 else 6
    for _ in range(n_rep):
        t0 = time.perf_counter()
        _one()
        times.append(time.perf_counter() - t0)
    ep_s = statistics.median(times)
    flops_ep = T * (2 * B * D_IN * D + 2 * B * D * D) + 2 * B * D * K_PAD * 2 + 2 * D * B * D
    return {
        "episode_ms": round(ep_s * 1000.0, 3),
        "episodes_per_s": round(1.0 / ep_s, 2),
        "channel_ticks_per_s_M": round((B * T * D) / ep_s / 1e6, 2),
        "effective_tflops": round(flops_ep / ep_s / 1e12, 4),
    }


def _bench_dual_lockstep(devs: Dict[int, object], D: int, B: int, T: int) -> Dict[str, float]:
    """Single-process CreateDevices([0, 1]) asymmetric 3:2 async lockstep dual-card Tilebrane."""
    dev0, dev1 = devs[0], devs[1]
    cfg0, cfg1 = get_cfg(dev0, "HiFi2"), get_cfg(dev1, "HiFi2")
    torch.manual_seed(7)
    x_p = torch.randn(B, D_IN) * 0.2
    wi_p = torch.randn(D_IN, D) * (0.5 / math.sqrt(D_IN))
    wr_p = torch.randn(D, D) * (0.3 / math.sqrt(D))
    lam_p = torch.full((B, D), 0.92)
    gam_p = torch.full((B, D), math.sqrt(1.0 - 0.92 ** 2))
    dl_p = torch.randn(B, K_PAD) * 0.01
    bd_p = torch.randn(K_PAD, D) * 0.3

    def _alloc(dev):
        return (
            to_tt(x_p, dev),
            to_tt(wi_p, dev),
            to_tt(wr_p, dev),
            to_tt(lam_p, dev),
            to_tt(gam_p, dev),
            to_tt(dl_p, dev),
            to_tt(bd_p, dev),
        )

    a0 = _alloc(dev0)
    a1 = _alloc(dev1)

    def _enqueue_ep(dev, cfg, allocs):
        x_tt, W_in, W_rec, lam, gam, delta, B_dfa = allocs
        s = to_tt(torch.zeros(B, D), dev)
        h = to_tt(torch.zeros(B, D), dev)
        for _ in range(T):
            u1 = ttnn.matmul(x_tt, W_in, compute_kernel_config=cfg)
            u2 = ttnn.matmul(h, W_rec, compute_kernel_config=cfg)
            u = ttnn.add(u1, u2)
            u1.deallocate(True)
            u2.deallocate(True)
            s1 = ttnn.mul(lam, s)
            s2 = ttnn.mul(gam, u)
            u.deallocate(True)
            s.deallocate(True)
            s = ttnn.add(s1, s2)
            s1.deallocate(True)
            s2.deallocate(True)
            h.deallocate(True)
            h = ttnn.tanh(s)
        L = ttnn.matmul(delta, B_dfa, compute_kernel_config=cfg)
        h_T = ttnn.transpose(h, 0, 1)
        g_rec = ttnn.matmul(h_T, L, compute_kernel_config=cfg)
        for tmp in (s, h, L, h_T, g_rec):
            tmp.deallocate(True)

    try:
        # Warmup
        _enqueue_ep(dev0, cfg0, a0)
        _enqueue_ep(dev1, cfg1, a1)
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)

        # 3:2 async lockstep (3 episodes on e150, 2 on e75 = 5 episodes per cycle, 3 cycles = 15 episodes)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(3):
                _enqueue_ep(dev0, cfg0, a0)
                _enqueue_ep(dev1, cfg1, a1)
                _enqueue_ep(dev0, cfg0, a0)
                _enqueue_ep(dev1, cfg1, a1)
                _enqueue_ep(dev0, cfg0, a0)
            ttnn.synchronize_device(dev0)
            ttnn.synchronize_device(dev1)
            times.append(time.perf_counter() - t0)
        dt = statistics.median(times)
    finally:
        for t in a0 + a1:
            t.deallocate(True)

    total_eps = 15.0
    flops_ep = T * (2 * B * D_IN * D + 2 * B * D * D) + 2 * B * K_PAD * D + 2 * D * B * D
    return {
        "combined_episodes_per_s": round(total_eps / dt, 2),
        "combined_effective_tflops": round((total_eps * flops_ep) / dt / 1e12, 4),
        "cycle_ms_5_episodes": round((dt / 3.0) * 1000.0, 3),
    }


def run_e3_scaling(devs: Dict[int, object], mapping: Dict[int, str], recorder) -> Dict[str, object]:
    """E3: Sweep M = 4..128 (D = 128..4096) comparing CPU, host-stepped, resident e150/e75, and dual 3:2."""
    print("[E3] Running scaling, memory, PCIe, and dual-card throughput sweep (D=128..4096)...")
    B, T = 64, 16
    dims = [128, 256, 512, 1024, 2048, 4096]
    out = {"batch_size": B, "ticks": T, "dims": {}}

    for D in dims:
        print(f"  [E3] D={D} (M={D // 32} microcolumns)...")
        recorder.set_phase(f"e3_D{D}_cpu")
        cpu_r = _bench_cpu_fp32(D, B, T)
        recorder.set_phase(f"e3_D{D}_e150_res")
        e150_r = _bench_resident_step(devs[0], D, B, T, n_episodes=6 if D >= 2048 else 10)
        recorder.set_phase(f"e3_D{D}_e75_res")
        e75_r = _bench_resident_step(devs[1], D, B, T, n_episodes=6 if D >= 2048 else 10)
        recorder.set_phase(f"e3_D{D}_e150_hoststep")
        hs_r = _bench_host_stepped(devs[0], D, B, T)
        recorder.set_phase(f"e3_D{D}_dual")
        dual_r = _bench_dual_lockstep(devs, D, B, T)

        solo_sum_eps = e150_r["episodes_per_s"] + e75_r["episodes_per_s"]
        out["dims"][str(D)] = {
            "microcolumns": D // 32,
            "cpu_fp32": cpu_r,
            "e150_resident": e150_r,
            "e75_resident": e75_r,
            "e150_host_stepped": hs_r,
            "dual_lockstep_3_2": dual_r,
            "resident_vs_host_stepped_speedup": round(hs_r["episode_ms"] / max(e150_r["episode_ms"], 1e-6), 2),
            "e150_vs_cpu_speedup": round(cpu_r["episode_ms"] / max(e150_r["episode_ms"], 1e-6), 2),
            "dual_vs_cpu_speedup": round(dual_r["combined_episodes_per_s"] / max(cpu_r["episodes_per_s"], 1e-6), 2),
            "dual_scaling_vs_solo_sum": round(dual_r["combined_episodes_per_s"] / max(solo_sum_eps, 1e-6), 4),
        }
    return out


def run_e4_on_device_training(dev0, recorder) -> Dict[str, object]:
    """E4: Live on-device bfloat16/HiFi2 local DFA-eprop training on physical Grayskull e150 vs CPU FP32."""
    print("[E4] Running live on-device bfloat16/HiFi2 training & stability on physical Grayskull e150...")
    recorder.set_phase("e4_on_device_training")
    out = {}

    def _train_on_e150(task_name: str, train_splits: List, test_splits: List, epochs_per_phase: int = 16) -> Dict[str, object]:
        # Identical initial model on CPU FP32 and on-device bf16/HiFi2
        cpu_m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))
        tt_m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))
        # Ensure exact same initial weights
        tt_m.W_in = cpu_m.W_in.clone()
        tt_m.W_rec = cpu_m.W_rec.clone()
        tt_m.W_out = cpu_m.W_out.clone()
        tt_m.B_dfa = cpu_m.B_dfa.clone()

        B = 64
        D = tt_m.D
        cfg2 = get_cfg(dev0, "HiFi2")
        W_in_T = to_tt(tt_m.W_in.T, dev0)
        W_rec_T = to_tt(tt_m.W_rec.T, dev0)
        w_out_p = torch.zeros(D, K_PAD)
        w_out_p[:, :N_CLASSES] = tt_m.W_out.T
        W_out_T = to_tt(w_out_p, dev0)
        b_dfa_p = torch.zeros(K_PAD, D)
        b_dfa_p[:N_CLASSES, :] = tt_m.B_dfa.T
        B_dfa_T = to_tt(b_dfa_p, dev0)
        lam_tt = to_tt(tt_m.lam.unsqueeze(0).expand(B, D), dev0)
        gam_tt = to_tt(tt_m.gamma.unsqueeze(0).expand(B, D), dev0)
        ones_bd = to_tt(torch.ones(B, D), dev0)
        lr_out_tt = to_tt(torch.full((D, K_PAD), 0.18), dev0)
        lr_in_tt = to_tt(torch.full((D_IN, D), 0.06), dev0)
        lr_rec_tt = to_tt(torch.full((D, D), 0.02), dev0)

        nan_events = 0
        total_steps = 0
        t0 = time.perf_counter()
        try:
            for phase_idx, tr_sp in enumerate(train_splits):
                # Train CPU FP32 reference in parallel on same phase
                cpu_m.fit(tr_sp, epochs=epochs_per_phase, batch_size=B)
                if len(train_splits) > 1 and phase_idx == 0:
                    cpu_m.consolidate(tr_sp)

                n = tr_sp.x.shape[0]
                T_len = tr_sp.x.shape[1]
                for ep in range(epochs_per_phase):
                    for i in range(0, n - B + 1, B):
                        xb = tr_sp.x[i : i + B]
                        yb = tr_sp.y[i : i + B]
                        gate_tt = to_tt(tt_m._context_gate(xb), dev0)
                        x_tts = [to_tt(xb[:, t, :], dev0) for t in range(T_len)]
                        s = to_tt(torch.zeros(B, D), dev0)
                        h = to_tt(torch.zeros(B, D), dev0)
                        x_bar = to_tt(torch.zeros(B, D_IN), dev0)
                        h_bar = to_tt(torch.zeros(B, D), dev0)
                        c_dec_i = to_tt(torch.full((B, D_IN), 0.85), dev0)
                        c_gam_i = to_tt(torch.full((B, D_IN), 0.52), dev0)
                        c_dec_d = to_tt(torch.full((B, D), 0.85), dev0)
                        c_gam_d = to_tt(torch.full((B, D), 0.52), dev0)

                        for t in range(T_len):
                            u1 = ttnn.matmul(x_tts[t], W_in_T, compute_kernel_config=cfg2)
                            u2 = ttnn.matmul(h, W_rec_T, compute_kernel_config=cfg2)
                            u = ttnn.add(u1, u2)
                            u1.deallocate(True)
                            u2.deallocate(True)
                            s1 = ttnn.mul(lam_tt, s)
                            s2 = ttnn.mul(gam_tt, u)
                            u.deallocate(True)
                            s.deallocate(True)
                            s = ttnn.add(s1, s2)
                            s1.deallocate(True)
                            s2.deallocate(True)

                            xb1 = ttnn.mul(c_dec_i, x_bar)
                            xb2 = ttnn.mul(c_gam_i, x_tts[t])
                            x_bar.deallocate(True)
                            x_bar = ttnn.add(xb1, xb2)
                            xb1.deallocate(True)
                            xb2.deallocate(True)

                            hb1 = ttnn.mul(c_dec_d, h_bar)
                            hb2 = ttnn.mul(c_gam_d, h)
                            h_bar.deallocate(True)
                            h_bar = ttnn.add(hb1, hb2)
                            hb1.deallocate(True)
                            hb2.deallocate(True)

                            th = ttnn.tanh(s)
                            h.deallocate(True)
                            h = ttnn.mul(gate_tt, th)
                            th.deallocate(True)

                        logits_tt = ttnn.matmul(h, W_out_T, compute_kernel_config=cfg2)
                        ttnn.synchronize_device(dev0)
                        logits_pt = ttnn.to_torch(logits_tt).float()[:, :N_CLASSES]
                        if torch.isnan(logits_pt).any() or torch.isinf(logits_pt).any():
                            nan_events += 1

                        probs = F.softmax(logits_pt, dim=-1)
                        d_pad = torch.zeros(B, K_PAD)
                        d_pad[:, :N_CLASSES] = (probs - F.one_hot(yb, N_CLASSES).float()) / B
                        delta_tt = to_tt(d_pad, dev0)

                        # On-device bf16 weight updates (purely local outer products!)
                        L_raw = ttnn.matmul(delta_tt, B_dfa_T, compute_kernel_config=cfg2)
                        th_s = ttnn.tanh(s)
                        th_sq = ttnn.mul(th_s, th_s)
                        dtanh = ttnn.sub(ones_bd, th_sq)
                        dtanh_g = ttnn.mul(dtanh, gate_tt)
                        L_tt = ttnn.mul(L_raw, dtanh_g)

                        h_T = ttnn.transpose(h, 0, 1)
                        g_out = ttnn.matmul(h_T, delta_tt, compute_kernel_config=cfg2)
                        step_out = ttnn.mul(lr_out_tt, g_out)
                        W_out_new = ttnn.sub(W_out_T, step_out)
                        W_out_T.deallocate(True)
                        W_out_T = W_out_new

                        x_T = ttnn.transpose(x_bar, 0, 1)
                        g_in = ttnn.matmul(x_T, L_tt, compute_kernel_config=cfg2)
                        step_in = ttnn.mul(lr_in_tt, g_in)
                        W_in_new = ttnn.sub(W_in_T, step_in)
                        W_in_T.deallocate(True)
                        W_in_T = W_in_new

                        hb_T = ttnn.transpose(h_bar, 0, 1)
                        g_rec = ttnn.matmul(hb_T, L_tt, compute_kernel_config=cfg2)
                        step_rec = ttnn.mul(lr_rec_tt, g_rec)
                        W_rec_new = ttnn.sub(W_rec_T, step_rec)
                        W_rec_T.deallocate(True)
                        W_rec_T = W_rec_new
                        total_steps += 1

                        for tmp in (
                            gate_tt, s, h, x_bar, h_bar, c_dec_i, c_gam_i, c_dec_d, c_gam_d,
                            logits_tt, delta_tt, L_raw, th_s, th_sq, dtanh, dtanh_g, L_tt,
                            h_T, g_out, step_out, x_T, g_in, step_in, hb_T, g_rec, step_rec,
                        ):
                            tmp.deallocate(True)
                        for t_x in x_tts:
                            t_x.deallocate(True)

            # Sync trained bf16 weights back for evaluation across full held-out test splits
            ttnn.synchronize_device(dev0)
            tt_m.W_in = ttnn.to_torch(W_in_T).float().T
            tt_m.W_rec = ttnn.to_torch(W_rec_T).float().T
            tt_m.W_out = ttnn.to_torch(W_out_T).float()[:, :N_CLASSES].T
            tt_m.b_out = torch.zeros(N_CLASSES)
            w_norm = float(tt_m.W_in.norm().item() + tt_m.W_rec.norm().item() + tt_m.W_out.norm().item())
        finally:
            for tmp in (W_in_T, W_rec_T, W_out_T, B_dfa_T, lam_tt, gam_tt, ones_bd, lr_out_tt, lr_in_tt, lr_rec_tt):
                tmp.deallocate(True)

        eval_tt = [round(tt_m.evaluate(sp), 4) for sp in test_splits]
        eval_cpu = [round(cpu_m.evaluate(sp), 4) for sp in test_splits]
        return {
            "task": task_name,
            "on_device_update_steps": total_steps,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "nan_or_inf_events": nan_events,
            "final_weight_norm": round(w_norm, 3),
            "grayskull_bf16_test_accs": eval_tt,
            "cpu_fp32_test_accs": eval_cpu,
        }

    tr1, te1 = make_t1_classification(301)
    out["T1"] = _train_on_e150("T1", [tr1], [te1], epochs_per_phase=20)

    tr4, te4 = make_t4_context_action(301)
    out["T4"] = _train_on_e150("T4", [tr4], [te4], epochs_per_phase=22)

    trA6, teA6, trB6, teB6 = make_t6_continual_retention(301)
    # T6 test_splits = [test_B, test_A_retention]
    out["T6_continual_B_then_RetA"] = _train_on_e150("T6", [trA6, trB6], [teB6, teA6], epochs_per_phase=20)
    return out


def main() -> int:
    t0 = time.perf_counter()
    tel_csv = ROOT / "results" / "stage_e_grayskull_telemetry.csv"
    recorder = ProcessTelemetryRecorder(tel_csv, interval_s=0.25, thermal_limit_c=72.0, hard_limit_c=75.0)
    recorder.start()
    results: Dict[str, object] = {"aborted": None}
    try:
        recorder.set_phase("device_init")
        devs = ttnn.CreateDevices([0, 1])
        try:
            mapping = verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            results["device_mapping"] = mapping
            results["E1_descriptors_and_microops"] = run_e1_microops(devs, mapping, recorder)
            results["E2_numerical_agreement"] = run_e2_numerical_agreement(devs, mapping, recorder)
            results["E3_scaling_and_dual_card"] = run_e3_scaling(devs, mapping, recorder)
            results["E4_on_device_training"] = run_e4_on_device_training(devs[0], recorder)
        except BaseException as e:
            results["aborted"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rows = recorder.stop_and_save()
        # Summarize peak temp & power per card across Stage E
        tel_summary = {}
        for ct in ("e150", "e75"):
            rs = [r for r in rows if r.get("card_type") == ct]
            if rs:
                temps = [r["temp_c"] for r in rs if r["temp_c"] is not None]
                pwrs = [r["power_w"] for r in rs if r["power_w"] is not None]
                clks = [r["aiclk_mhz"] for r in rs if r["aiclk_mhz"] is not None]
                tel_summary[ct] = {
                    "samples": len(rs),
                    "peak_temp_c": round(max(temps), 2) if temps else None,
                    "avg_power_w": round(sum(pwrs) / len(pwrs), 2) if pwrs else None,
                    "peak_power_w": round(max(pwrs), 2) if pwrs else None,
                    "avg_aiclk_mhz": round(sum(clks) / len(clks), 1) if clks else None,
                }
        results["telemetry_summary"] = tel_summary
        results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
        out_p = ROOT / "results" / "stage_e_grayskull.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"\nSaved {out_p} in {results['total_elapsed_s']}s (telemetry rows={len(rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
