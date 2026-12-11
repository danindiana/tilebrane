#!/usr/bin/env python3
"""Generate publication-grade empirical plots for TILEBRANE-CMS v0.2.0."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.color": "#30363d",
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
})


def plot_01_adv08_11_13():
    d = json.loads((RESULTS / "phase1_adv08_adv11_adv13.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    fig.suptitle("TILEBRANE-CMS v0.2.0 — Phase 1 Discriminating Experiments: ADV-08, ADV-11 & ADV-13 (Dev Seeds [401..403])",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: ADV-08 Dale vs Free-Signed x Fan-In (Budget Preserved)
    ax = axes[0]
    ks = [3, 9, 32, 128, 384]
    x = np.arange(len(ks))
    cells = d["adv08"]["cells"]
    series = [
        ("motor_delta|dale_fixed|preserved", "Motor Delta (Dale-Fixed, Preserved)", "#22d3ee", "o-"),
        ("motor_delta|free_signed|preserved", "Motor Delta (Free-Signed, Preserved)", "#10b981", "s--"),
        ("scalar_reward|dale_fixed|preserved", "Scalar Reward (Dale-Fixed, Preserved)", "#f59e0b", "^-"),
        ("disp_matched_rand|dale_fixed|preserved", "Displacement-Matched Random Control", "#ef4444", "x:"),
    ]
    for pat, lbl, col, fmt in series:
        rule, sm, bm = pat.split("|")
        ys = [cells[f"{rule}|k={k}|{sm}|{bm}"]["mean_acc"] * 100 for k in ks]
        ax.plot(x, ys, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Motor Fan-In (k)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(10, 106)
    ax.set_title("A. ADV-08: Dale Sign Preservation × Fan-In", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel B: ADV-11 Numerical Semantics across LR
    ax = axes[1]
    lrs = ["lr=0.0001", "lr=0.0005", "lr=0.005", "lr=0.05"]
    x2 = np.arange(len(lrs))
    regs = d["adv11"]["regimes"]
    reg_cfg = [
        ("fp32", "FP32", "#f8fafc", "o-"),
        ("quant_weights_and_state", "Quant W+State (Q12)", "#22d3ee", "s-"),
        ("exact_q12_rne", "Exact Int Q12 (RNE)", "#a855f7", "^--"),
        ("exact_q12_stochastic", "Exact Int Q12 (Stoch)", "#10b981", "D-"),
        ("exact_q12_trunc", "Exact Int Q12 (Trunc)", "#f59e0b", "v:"),
        ("bf16", "Native BF16", "#ef4444", "x--"),
    ]
    for rk, lbl, col, fmt in reg_cfg:
        ys = [regs[rk][lr]["mean_acc"] * 100 for lr in lrs]
        ax.plot(x2, ys, fmt, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xticks(x2)
    ax.set_xticklabels(["1e-4", "5e-4", "5e-3", "5e-2"])
    ax.set_xlabel("Learning Rate η")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(15, 106)
    ax.set_title("B. ADV-11: Exact Q12 vs. BF16 vs. FP32", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel C: ADV-13 Common-Mode Norm vs Recurrent Lateral Inhibition
    ax = axes[2]
    agg = d["adv13"]["aggregate"]
    cats = ["Static Flip\n(CM Norm)", "Static Flip\n(Lat. Inh.)", "Distractor\nFinal Tick", "Distractor\nCum. Sum", "Distractor\nRec. WTA"]
    vals = [
        agg["static_flip_cm_sub"] * 100,
        agg["static_flip_lat_asym"] * 100,
        agg["distractor_acc_final_raw"] * 100,
        agg["distractor_acc_sum_raw"] * 100,
        agg["distractor_acc_recurrent_wta"] * 100,
    ]
    cols = ["#64748b", "#a855f7", "#ef4444", "#22d3ee", "#10b981"]
    bars = ax.bar(np.arange(len(cats)), vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Rate / Accuracy (%)")
    ax.set_ylim(0, 62)
    ax.set_title("C. ADV-13: Common-Mode Norm vs. Lateral Inh.", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS / "01_adv08_adv11_adv13_discriminating.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_02_adv09_10_12():
    d = json.loads((RESULTS / "phase1_adv09_adv10_adv12.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.5), dpi=180)
    fig.suptitle("TILEBRANE-CMS v0.2.0 — Phase 1 Discriminating Experiments: ADV-09, ADV-10 & ADV-12 (Dev Seeds [401..403])",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: ADV-09 Microcolumn Topologies
    ax = axes[0]
    topos = [
        ("dense_full", "Dense\n(65k,1792f)"),
        ("dense_param_matched", "Dense-PM\n(24k,0f)"),
        ("block_diag", "BlockDiag\n(8k,0f)"),
        ("hilbert_3d_intercol", "Hilbert3D\n(24k,512f)"),
        ("grid_3d_intercol", "Grid3D\n(24k,512f)"),
        ("random_placement", "Random\n(24k,512f)"),
    ]
    x = np.arange(len(topos))
    w = 0.25
    t_cfg = [("T2", "#22d3ee", -w), ("T2b_dist", "#10b981", 0.0), ("T4", "#a855f7", w)]
    td = d["adv09"]["topologies"]
    for tk, col, off in t_cfg:
        ys = [td[k]["tasks"][tk]["mean_acc"] * 100 for k, _ in topos]
        ax.bar(x + off, ys, width=w, color=col, label=tk)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in topos], fontsize=7.6)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("A. ADV-09: Microcolumn Topologies (Matched Params/Comm)", fontsize=10.4, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel B: ADV-10 Streaming Associative Memory (128f state)
    ax = axes[1]
    regimes = ["clean_4pairs", "rotated_Q_4pairs", "overflow_6pairs_recent4", "interference_corr065"]
    rlbls = ["Clean\n4 pairs", "Rotated Q\n4 pairs", "Overflow\n6>4 slots", "Interf.\ncorr=0.65"]
    models = [
        ("StreamingHopfield_FIFO", "Hopfield FIFO", "#22d3ee"),
        ("StreamingHopfield_SimOW", "Hopfield SimOW", "#10b981"),
        ("StreamingLinearHebbian", "Linear Hebbian", "#f59e0b"),
        ("StreamingNearestNeighborKV", "Nearest-Neighbor KV", "#a855f7"),
        ("BPTT_GRU_128", "BPTT-GRU (128f)", "#ef4444"),
    ]
    x2 = np.arange(len(regimes))
    w2 = 0.15
    md = d["adv10"]["models"]
    for idx, (mk, mlbl, col) in enumerate(models):
        ys = [md[mk]["regimes"][rk]["mean_acc"] * 100 for rk in regimes]
        ax.bar(x2 + (idx - 2) * w2, ys, width=w2, color=col, label=mlbl)
    ax.set_xticks(x2)
    ax.set_xticklabels(rlbls, fontsize=8.0)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("B. ADV-10: Streaming Memory (128-Float State)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.4, loc="upper right")

    # Panel C: ADV-12 True 3D Hilbert vs Morton Communication Volume
    ax = axes[2]
    dec = d["adv12"]["decomposition"]
    keys = [
        ("curve1D_graph + hilbert_part + dist_delay", "Curve1D\nHilbert"),
        ("curve1D_graph + morton_part + dist_delay", "Curve1D\nMorton"),
        ("spatial3D_graph + hilbert_part + dist_delay", "Spatial3D\nHilbert"),
        ("spatial3D_graph + grid_part + dist_delay", "Spatial3D\nGrid"),
        ("spatial3D_graph + random_part + dist_delay", "Spatial3D\nRandom"),
        ("erdos_renyi + hilbert_part + random_delay", "Erdos-\nRenyi"),
    ]
    vals = [dec[k]["hop_weighted_bytes_per_tick"] / 1000.0 for k, _ in keys]
    cuts = [dec[k]["cut_edge_frac"] * 100 for k, _ in keys]
    cols = ["#10b981", "#f59e0b", "#22d3ee", "#a855f7", "#ef4444", "#fb7185"]
    bars = ax.bar(np.arange(len(keys)), vals, color=cols, width=0.60)
    for b, v, c in zip(bars, vals, cuts):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}KB\n({c:.0f}%)",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.8)
    ax.set_ylabel("Hop-Weighted Cross-Worker Traffic (KB/tick)")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("C. ADV-12: 3D Hilbert vs. Morton Physical Traffic", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS / "02_adv09_adv10_adv12_topology_memory_geometry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_03_confirmation_heatmap():
    d = json.loads((RESULTS / "v020_benchmark_confirm.json").read_text())
    models = list(d["models"].keys())
    cols = [
        ("T1_rot", "T1\nRot Q"),
        ("T1_OOD_rot", "T1\nOOD Q"),
        ("T2_delay", "T2\nDelay"),
        ("T2b_dist", "T2b\nDistract"),
        ("T3_stream", "T3\nStream"),
        ("T4_ctx_rot", "T4\nCtx Rot"),
        ("T5_adapt", "T5\nAdapt"),
        ("T6_new", "T6\nNew(8c)"),
        ("T6_ret", "T6\nRet(8c)"),
    ]
    mat = np.zeros((len(models), len(cols)), dtype=np.float32)
    ann = [["" for _ in cols] for _ in models]
    for i, m in enumerate(models):
        agg = d["models"][m]["aggregate"]
        ps = d["models"][m]["per_seed_pass_counts"]
        for j, (ck, _) in enumerate(cols):
            mean_v = agg[ck]["mean"] * 100
            std_v = agg[ck]["std"] * 100
            mat[i, j] = mean_v
            if ck in ps:
                ann[i][j] = f"{mean_v:.1f}±{std_v:.1f}\n({ps[ck]}/5)"
            else:
                ann[i][j] = f"{mean_v:.1f}±{std_v:.1f}"

    fig, ax = plt.subplots(figsize=(14.5, 8.2), dpi=180)
    im = ax.imshow(mat, cmap="viridis", vmin=20, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=9.5, fontweight="bold")
    ylabels = [
        f"{m}  [{d['models'][m]['tasks_passed_aggregate_of_7']}/7 agg | {d['models'][m]['seeds_passing_all_7_of_n']} seeds]"
        for m in models
    ]
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(ylabels, fontsize=9.0, fontweight="bold")

    for i in range(len(models)):
        for j in range(len(cols)):
            tc = "#0b1020" if mat[i, j] >= 72 else "#f8fafc"
            ax.text(j, i, ann[i][j], ha="center", va="center", color=tc, fontsize=7.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Test Accuracy (%)", fontsize=10)
    ax.set_title("TILEBRANE-CMS v0.2.0 — Untouched 5-Seed Confirmation [701..705] (Mean ± Std & Per-Seed Pass Count k/5)",
                 fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    out = PLOTS / "03_v020_confirmation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_04_grayskull_v020():
    d = json.loads((RESULTS / "stage_e_v020_grayskull.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    fig.suptitle("TILEBRANE-CMS v0.2.0 — Physical Dual-Grayskull (e150 + e75) Verification (Hardware Seeds [601..603])",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: E2 Full Gradient PCC
    ax = axes[0]
    ds = ["D=128", "D=256", "D=512"]
    x = np.arange(len(ds))
    w = 0.20
    e2 = d["E2_full_gradient_numerical_agreement"]["e150"]
    for idx, (k, lbl, col) in enumerate([
        ("logits_pcc", "Logits PCC", "#22d3ee"),
        ("g_out_pcc", "g_out PCC", "#10b981"),
        ("g_in_pcc", "g_in PCC", "#a855f7"),
        ("g_rec_pcc", "g_rec PCC", "#f59e0b"),
    ]):
        ys = [e2[dn][k] for dn in ds]
        ax.bar(x + (idx - 1.5) * w, ys, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(ds)
    ax.set_ylim(0.985, 1.001)
    ax.set_ylabel("Pearson Correlation vs. CPU FP32")
    ax.set_title("A. E2: Full Forward + Gradient PCC (e150 = e75)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel B: E3 L1 SRAM vs DRAM Residency + Fair Solo/Dual Scaling
    ax = axes[1]
    e3_dual = d["E3_residency_and_fair_dual_scaling"]["fair_solo_vs_dual_dram"]
    ds3 = ["D=512", "D=1024", "D=2048"]
    x3 = np.arange(len(ds3))
    w3 = 0.25
    e150_v = [e3_dual[k]["e150_eps_per_s"] for k in ds3]
    e75_v = [e3_dual[k]["e75_eps_per_s"] for k in ds3]
    dual_v = [e3_dual[k]["dual_agg_eps_per_s"] for k in ds3]
    ax.bar(x3 - w3, e150_v, width=w3, color="#22d3ee", label="e150 Solo")
    ax.bar(x3, e75_v, width=w3, color="#f59e0b", label="e75 Solo")
    b_dual = ax.bar(x3 + w3, dual_v, width=w3, color="#10b981", label="Dual Lockstep (Shared Op)")
    for b, k in zip(b_dual, ds3):
        sp = e3_dual[k]["speedup_vs_e150"]
        eff = e3_dual[k]["scaling_efficiency_vs_sum"] * 100
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"{sp:.2f}×\n({eff:.0f}%)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#10b981")
    ax.set_xticks(x3)
    ax.set_xticklabels(ds3)
    ax.set_ylabel("Complete Episode Throughput (ep/s)")
    ax.set_ylim(0, max(max(e150_v), max(dual_v)) * 1.32)
    ax.set_title("B. E3: Fair Solo vs. Dual Scaling (0-Omitted Ops)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: E4 Complete On-Device Training (DRAM vs L1 SRAM, 0 B/step PCIe)
    ax = axes[2]
    e4 = d["E4_true_on_device_training"]
    cfgs = [
        ("e150_DRAM", "e150\nDRAM", "#22d3ee"),
        ("e150_L1_INTERLEAVED", "e150\nL1 SRAM", "#10b981"),
        ("e75_DRAM", "e75\nDRAM", "#f59e0b"),
    ]
    x4 = np.arange(len(cfgs))
    w4 = 0.34
    t1_ms = [e4[k]["T1_rot"]["mean_complete_ms_per_step"] for k, _, _ in cfgs]
    t4_ms = [e4[k]["T4_ctx_rot"]["mean_complete_ms_per_step"] for k, _, _ in cfgs]
    b1 = ax.bar(x4 - w4 / 2, t1_ms, width=w4, color="#22d3ee", label="T1_rot (100.0% acc)")
    b2 = ax.bar(x4 + w4 / 2, t4_ms, width=w4, color="#a855f7", label="T4_ctx_rot (100.0% acc)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03,
                    f"{b.get_height():.2f}ms\n0B PCIe", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, lbl, _ in cfgs])
    ax.set_ylabel("Complete Training Latency (ms / step)")
    ax.set_ylim(0, 1.95)
    ax.set_title("C. E4: True On-Device Training (0 B/step Inner PCIe)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS / "04_v020_grayskull_l1_dual_e4.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_01_adv08_11_13()
    plot_02_adv09_10_12()
    plot_03_confirmation_heatmap()
    plot_04_grayskull_v020()
