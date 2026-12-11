#!/usr/bin/env python3
"""Generate publication-quality 180-DPI plots for Stage A, Stage D, and Stage E findings."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PLOTS = ROOT / "plots"

plt.rcParams.update({
    "figure.facecolor": "#0B1020",
    "axes.facecolor": "#131A2E",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#E2E8F0",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "text.color": "#F8FAFC",
    "grid.color": "#26324A",
    "legend.facecolor": "#0F172A",
    "legend.edgecolor": "#334155",
    "font.size": 9.5,
})

C_CYAN = "#00E5FF"
C_AMBER = "#FF7A18"
C_GREEN = "#22C55E"
C_RED = "#EF4444"
C_PURPLE = "#A855F7"
C_SLATE = "#94A3B8"


def plot_01_stage_a() -> None:
    p = RES / "stage_a_discriminating.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    fig.suptitle(
        "Stage A — Discriminating Falsification Experiments (H01–H04) on Hilbertbrane-Mini (Validation Seeds 201–203)",
        fontsize=12.5, fontweight="bold",
    )

    # Panel 1: D-H01 Credit assignment
    ax = axes[0, 0]
    h1 = d["D-H01"]
    rules = ["none", "shuffled_3f", "three_factor", "motor_delta", "dfa"]
    labels = ["Untrained", "Shuffled\n3-Factor", "True Scalar\n3-Factor", "Motor Vector\nDelta", "DFA Vector\nBroadcast"]
    m_vals = [h1[r]["motor_action_acc"]["mean"] * 100 for r in rules]
    m_err = [h1[r]["motor_action_acc"]["std"] * 100 for r in rules]
    i_vals = [h1[r]["interior_linear_acc"]["mean"] * 100 for r in rules]
    x = np.arange(len(rules))
    ax.bar(x - 0.18, i_vals, 0.36, color=C_SLATE, alpha=0.75, label="Interior Linear Decode")
    ax.bar(x + 0.18, m_vals, 0.36, yerr=m_err, capsize=3, color=C_CYAN, label="Motor Action Selection")
    ax.axhline(25.0, color=C_RED, ls="--", lw=1.0, label="Chance (25%)")
    for xi, mv in zip(x, m_vals):
        ax.text(xi + 0.18, mv + 2.5, f"{mv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_CYAN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("D-H01: Scalar 3-Factor SNR Collapse vs Vector Credit", loc="left")
    ax.grid(True, axis="y", ls="--", lw=0.5)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel 2: D-H02 Fan-in sweep
    ax = axes[0, 1]
    h2 = d["D-H02"]
    ks = [3, 6, 9, 32, 128, 384]
    kx = np.arange(len(ks))
    int_v = [h2[str(k)]["interior_linear_acc"]["mean"] * 100 for k in ks]
    fix_v = [h2[str(k)]["fixed_motor_action_acc"]["mean"] * 100 for k in ks]
    dec_v = [h2[str(k)]["fixed_motor_linear_decode_acc"]["mean"] * 100 for k in ks]
    trn_v = [h2[str(k)]["trained_motor_delta_acc"]["mean"] * 100 for k in ks]
    ax.plot(kx, int_v, "s--", color=C_SLATE, lw=1.6, label="Interior Linear Decode")
    ax.plot(kx, fix_v, "o-", color=C_RED, lw=2.0, label="Fixed Random Motor Sum (Obs. 6 & 9)")
    ax.plot(kx, dec_v, "^-", color=C_AMBER, lw=1.8, label="Linear Decode of Motor Pool (Obs. 5)")
    ax.plot(kx, trn_v, "D-", color=C_GREEN, lw=2.2, label="Trained Motor Vector Delta")
    ax.axhline(25.0, color=C_RED, ls=":", lw=1.0)
    ax.set_xticks(kx)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylim(15, 108)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("D-H02: Motor Fan-In & Sign-Aligned Readout Bottleneck", loc="left")
    ax.grid(True, ls="--", lw=0.5)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 3: D-H03 Q12 dead-zone stall
    ax = axes[1, 0]
    h3 = d["D-H03"]
    lrs = ["0.0001", "0.0005", "0.002", "0.01", "0.05"]
    lx = np.arange(len(lrs))
    for prec, col, mk, lbl in [
        ("fp32", C_GREEN, "o-", "FP32"),
        ("bf16", C_CYAN, "s--", "BF16"),
        ("q12_sr", C_PURPLE, "^-.", "Q12 Stochastic Rounding"),
        ("q12_det", C_RED, "D-", "Q12 Deterministic (Hilbertbrane)"),
    ]:
        vals = [h3[prec][lr]["motor_action_acc"]["mean"] * 100 for lr in lrs]
        ax.plot(lx, vals, mk, color=col, lw=2.0, label=lbl)
    ax.set_xticks(lx)
    ax.set_xticklabels(["1e-4", "5e-4", "2e-3", "1e-2", "5e-2"])
    ax.set_xlabel("Learning Rate (η)")
    ax.set_ylabel("Held-Out Motor Accuracy (%)")
    ax.set_ylim(15, 108)
    ax.set_title("D-H03: Q12 Deterministic Dead-Zone Collapse vs BF16 / Q12-SR", loc="left")
    ax.grid(True, ls="--", lw=0.5)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 4: D-H04 Post-stimulus memory decay
    ax = axes[1, 1]
    h4 = d["D-H04"]
    taus = [0, 4, 8, 16, 24]
    cols = [C_RED, C_AMBER, C_PURPLE, C_SLATE]
    for lam, col in zip(["0.7", "0.85", "0.95", "0.985"], cols):
        vals = [h4["hilbertbrane_leak_sweep"][lam][str(t)]["mean"] * 100 for t in taus]
        ax.plot(taus, vals, "o--", color=col, lw=1.8, label=f"Hilbertbrane LIF λ={lam}")
    lru_vals = [h4["tilebrane_multitimescale_lru"][str(t)]["mean"] * 100 for t in taus]
    ax.plot(taus, lru_vals, "D-", color=C_CYAN, lw=2.5, label="Tilebrane Multi-Timescale LRU")
    ax.axhline(25.0, color=C_RED, ls=":", lw=1.0)
    ax.set_xlabel("Post-Stimulus Noise Delay τ (ticks)")
    ax.set_ylabel("Held-Out Linear Decoding (%)")
    ax.set_ylim(15, 108)
    ax.set_title("D-H04: Fading Memory Horizon vs Multi-Timescale Recurrence", loc="left")
    ax.grid(True, ls="--", lw=0.5)
    ax.legend(fontsize=8.0, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS / "01_stage_a_diagnostics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_02_stage_d_heatmap() -> None:
    p = RES / "stage_d_confirmation.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    models = list(d["models"].keys())
    cols = [
        ("T1_classification", "T1\n4-Class"),
        ("T2_delayed_identity", "T2\nDelay-16"),
        ("T3_associative_recall", "T3\nAssoc-50%"),
        ("T4_context_action", "T4\nCtx-XOR"),
        ("T5_post_reversal_B", "T5\nReversal"),
        ("T6_B_acc", "T6-B\nNew Task"),
        ("T6_A_retention", "T6-RetA\nRetention"),
    ]
    mat = np.zeros((len(models), len(cols)), dtype=np.float64)
    for i, m in enumerate(models):
        for j, (k, _) in enumerate(cols):
            mat[i, j] = d["models"][m][k]["mean"] * 100.0

    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    im = ax.imshow(mat, cmap="viridis", vmin=20.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=9.2)
    for i in range(len(models)):
        for j in range(len(cols)):
            v = mat[i, j]
            txt_col = "#0B1020" if v > 70 else "#F8FAFC"
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Held-Out Accuracy (%) — Untouched Confirmation Seeds [301, 302, 303]")
    ax.set_title(
        "Stage D — Complete 6-Task Behavioral Suite & Ablations (Mean Accuracy %, Untouched Confirmation Seeds)",
        fontsize=11.8, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    out = PLOTS / "02_stage_d_6task_heatmap.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_03_stability_plasticity() -> None:
    p = RES / "stage_d_confirmation.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["models"]
    selected = [
        ("Hilbertbrane_Mini", C_RED, "X"),
        ("BPTT_GRU", C_SLATE, "o"),
        ("BPTT_GRU_EWC", C_PURPLE, "s"),
        ("EProp_ALIF", C_AMBER, "^"),
        ("Tilebrane_no_XdG", "#F472B6", "v"),
        ("Tilebrane_no_Cons", "#38BDF8", "P"),
        ("Tilebrane_CMS", C_GREEN, "*"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle(
        "Stability–Plasticity Frontier on Untouched Confirmation Seeds [301, 302, 303]",
        fontsize=12.2, fontweight="bold",
    )

    offsets = {
        "Hilbertbrane_Mini": (8, 4),
        "Tilebrane_no_XdG": (8, -2),
        "Tilebrane_CMS": (-108, -4),
        "Tilebrane_no_Cons": (-124, -18),
        "BPTT_GRU": (-92, 18),
        "BPTT_GRU_EWC": (-118, 6),
        "EProp_ALIF": (-88, 30),
    }
    for name, col, mk in selected:
        if name not in d:
            continue
        x = d[name]["T6_B_acc"]["mean"] * 100
        y = d[name]["T6_A_retention"]["mean"] * 100
        ax1.scatter(x, y, s=160 if mk == "*" else 95, color=col, marker=mk, label=name, zorder=4)
        dx, dy = offsets.get(name, (5, 5))
        ax1.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color=col, fontweight="bold" if mk == "*" else "normal")
    ax1.axvline(85, color=C_GREEN, ls="--", lw=1.0, alpha=0.6)
    ax1.axhline(85, color=C_GREEN, ls="--", lw=1.0, alpha=0.6)
    ax1.set_xlim(15, 110)
    ax1.set_ylim(-5, 108)
    ax1.set_xlabel("T6 New Task B Accuracy (%)")
    ax1.set_ylabel("T6 Old Task A Retention — Zero Replay (%)")
    ax1.set_title("T6 Continual Learning: New Learning vs Old Retention", loc="left")
    ax1.grid(True, ls="--", lw=0.5)

    names = [n for n, _, _ in selected if n in d]
    t5 = [d[n]["T5_post_reversal_B"]["mean"] * 100 for n in names]
    fgt = [d[n]["T6_forgetting_drop"]["mean"] * 100 for n in names]
    ix = np.arange(len(names))
    ax2.bar(ix - 0.18, t5, 0.36, color=C_CYAN, label="T5 Post-Reversal Acc (%) ↑")
    ax2.bar(ix + 0.18, fgt, 0.36, color=C_RED, alpha=0.85, label="T6 Forgetting Drop (pp) ↓")
    ax2.set_xticks(ix)
    ax2.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.8)
    ax2.set_ylabel("Percent / Percentage Points")
    ax2.set_title("Rapid Reversal Plasticity (T5) vs Catastrophic Forgetting (T6)", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS / "03_continual_plasticity_vs_retention.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_04_stage_e_grayskull() -> None:
    p = RES / "stage_e_grayskull.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    e3 = d.get("E3_scaling_and_dual_card", {}).get("dims", {})
    e4 = d.get("E4_on_device_training", {})
    if not e3:
        return

    dims = sorted(int(k) for k in e3.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    fig.suptitle(
        "Stage E — Physical Dual Tenstorrent Grayskull (e150 + e75) Tilebrane-CMS Hardware Benchmarks",
        fontsize=12.2, fontweight="bold",
    )

    cpu_ms = [e3[str(D)]["cpu_fp32"]["episode_ms"] for D in dims]
    hs_ms = [e3[str(D)]["e150_host_stepped"]["episode_ms"] for D in dims]
    e150_ms = [e3[str(D)]["e150_resident"]["episode_ms"] for D in dims]
    e75_ms = [e3[str(D)]["e75_resident"]["episode_ms"] for D in dims]
    dual_eps = [e3[str(D)]["dual_lockstep_3_2"]["combined_episodes_per_s"] for D in dims]
    cpu_eps = [e3[str(D)]["cpu_fp32"]["episodes_per_s"] for D in dims]
    e150_eps = [e3[str(D)]["e150_resident"]["episodes_per_s"] for D in dims]
    e75_eps = [e3[str(D)]["e75_resident"]["episodes_per_s"] for D in dims]

    ax1.loglog(dims, cpu_ms, "o--", color=C_SLATE, lw=2.0, label="Host CPU FP32 (16T)")
    ax1.loglog(dims, hs_ms, "x:", color=C_RED, lw=2.0, label="e150 Host-Stepped (PCIe/tick)")
    ax1.loglog(dims, e75_ms, "^-", color=C_AMBER, lw=2.0, label="e75 Resident (bf16/HiFi2)")
    ax1.loglog(dims, e150_ms, "s-", color=C_CYAN, lw=2.2, label="e150 Resident (bf16/HiFi2)")
    ax1.set_xticks(dims)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Microcolumn State Dimension D (32 × M)")
    ax1.set_ylabel("Episode Latency: 16 Ticks + Local Update (ms, log)")
    ax1.set_title("E3: Resident vs Host-Stepped vs CPU Episode Latency", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.45)
    ax1.legend(fontsize=8.2)

    x = np.arange(len(dims))
    w = 0.2
    ax2.bar(x - 1.5 * w, cpu_eps, w, color=C_SLATE, label="CPU FP32")
    ax2.bar(x - 0.5 * w, e75_eps, w, color=C_AMBER, label="e75 Resident")
    ax2.bar(x + 0.5 * w, e150_eps, w, color=C_CYAN, label="e150 Resident")
    ax2.bar(x + 1.5 * w, dual_eps, w, color=C_GREEN, label="Dual e150+e75 (3:2 Lockstep)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D={D}\n(M={D//32})" for D in dims], fontsize=8.2)
    ax2.set_ylabel("Throughput (64-sample Episodes / sec, log)")
    ax2.set_title("E3: Throughput & Single-Process Dual-Card Scaling", loc="left")
    ax2.grid(True, axis="y", which="both", ls="--", lw=0.45)
    ax2.legend(fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS / "04_stage_e_grayskull_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_01_stage_a()
    plot_02_stage_d_heatmap()
    plot_03_stability_plasticity()
    plot_04_stage_e_grayskull()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
