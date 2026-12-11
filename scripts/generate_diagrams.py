#!/usr/bin/env python3
"""
Generate publication-grade architecture, diagnosis, execution-boundary, and
adversarial-roadmap diagrams for the Tilebrane-CMS v0.1.0 repository.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)

BG = "#0b1020"
PANEL = "#121a2f"
BORDER_CYAN = "#22d3ee"
BORDER_GREEN = "#10b981"
BORDER_AMBER = "#f59e0b"
BORDER_PURPLE = "#a855f7"
BORDER_RED = "#ef4444"
BORDER_SLATE = "#64748b"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
TEXT_SOFT = "#cbd5e1"


def _setup_canvas(w=15, h=8.5, title="", subtitle=""):
    fig, ax = plt.subplots(figsize=(w, h), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    if title:
        ax.text(w / 2, h - 0.42, title, ha="center", va="center",
                color=TEXT_MAIN, fontsize=17.5, fontweight="bold", family="DejaVu Sans")
    if subtitle:
        ax.text(w / 2, h - 0.84, subtitle, ha="center", va="center",
                color=TEXT_MUTED, fontsize=10.8, family="DejaVu Sans")
    return fig, ax


def _box(ax, x, y, w, h, title="", body="", edgecolor=BORDER_CYAN, facecolor=PANEL,
         title_color=TEXT_MAIN, body_color=TEXT_SOFT, title_size=11.5, body_size=8.9,
         lw=2.0, pad=0.14, title_offset=0.42):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.20",
        linewidth=lw, edgecolor=edgecolor, facecolor=facecolor, zorder=2
    )
    ax.add_patch(patch)
    if title and body:
        ty = y + h - title_offset
        ax.text(x + w / 2, ty, title, ha="center", va="top",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=3)
        # center body in remaining space below title
        n_title_lines = title.count("\n") + 1
        body_top = ty - (0.34 * n_title_lines) - 0.14
        body_mid = (y + 0.14 + body_top) / 2.0
        ax.text(x + w / 2, body_mid, body, ha="center", va="center",
                color=body_color, fontsize=body_size, linespacing=1.36, zorder=3)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=3)
    elif body:
        ax.text(x + w / 2, y + h / 2, body, ha="center", va="center",
                color=body_color, fontsize=body_size, linespacing=1.34, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color=BORDER_CYAN, label="", lx=None, ly=None,
           ls="-", lw=2.2, rad=0.0, lcolor=None, zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.32,head_length=0.52",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}"
        ),
        zorder=zorder
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center",
                color=lcolor or color, fontsize=8.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=BG, edgecolor="none", alpha=0.92),
                zorder=zorder + 1)


def make_diagram_01():
    fig, ax = _setup_canvas(
        15, 8.8,
        title="Tilebrane-CMS v0.1.0 — Tile-Native Cortical Microcolumn Architecture",
        subtitle="Zero BPTT · Zero Weight Transport · Native 32×32 Grayskull Tile Primitives (D = 32 × M Microcolumns)"
    )

    # 1. Sensory Input
    _box(ax, 0.45, 4.45, 2.55, 2.55,
         title="Sensory Input x(t)",
         body="D_IN = 32 (1 Tile)\n• Stimulus / Keys [0..23]\n• Values [24..27]\n• Flags / Ctx [28..29]*",
         edgecolor=BORDER_CYAN, facecolor="#0e2136", title_offset=0.35)

    # 2. Multi-Timescale LRU
    _box(ax, 3.85, 4.75, 4.35, 2.45,
         title="Microcolumn Recurrence (LRU)",
         body="M × 32 channels (D = 128..4096)\n• u(t) = W_in x(t) + W_rec h(t-1)\n• s(t) = λ ⊙ s(t-1) + γ ⊙ u(t)\n• λ ∈ [0.50, 0.992], γ = √(1 − λ²)",
         edgecolor=BORDER_CYAN, facecolor="#10253f", title_offset=0.32)

    # 3. Context Gate (XdG)
    _box(ax, 8.75, 5.05, 2.65, 1.85,
         title="Context Gate (XdG)",
         body="h(t) = g^(c) ⊙ tanh(s(t))\nDisjoint 50% masks*\n(0 pp T6 forgetting)",
         edgecolor=BORDER_PURPLE, facecolor="#1e1638", title_offset=0.28)

    # 4. Motor Readout
    _box(ax, 11.90, 3.85, 2.75, 2.65,
         title="Motor Readout (WTA)",
         body="ŷ = W_out h(T)\n+ W_mem r_mem + b\np = softmax(ŷ)\nHigh Fan-In (k = D)",
         edgecolor=BORDER_GREEN, facecolor="#0f2922", title_offset=0.35)

    # 5. Fast Hopfield Memory Bank (shifted right slightly so L(t) green line goes cleanly on the left!)
    _box(ax, 4.25, 2.15, 4.30, 2.00,
         title="Fast Hopfield Memory (M_fast)",
         body="Episode-Local KV Slots (Pure Tile Ops)\n• Write: K_mem, V_mem on write ticks*\n• Read: r = softmax(β · q K^T) V\n• 1-step partial-cue recall (T3)",
         edgecolor=BORDER_AMBER, facecolor="#291c11", title_offset=0.26)

    # 6. Local Forward-Only Credit Assignment + Consolidation
    _box(ax, 3.35, 0.58, 11.30, 1.15,
         title="Forward-Local Vector Credit Assignment (DFA-eprop + Online Consolidation)",
         body="δ = p − y* (4-D error)  →  Fixed Random Broadcast L = (δ B_dfa^T) ⊙ (1 − tanh² s) ⊙ g^(c)\n"
              "Local Outer Products: ΔW_in ∝ L ⊗ e_in(t),  ΔW_rec ∝ L ⊗ e_rec(t),  ΔW_out ∝ δ ⊗ h(T)  +  λ_cons Ω ⊙ (W − W*)",
         edgecolor=BORDER_GREEN, facecolor="#11222d", title_size=11.0, body_size=8.6, title_offset=0.20)

    # Forward arrows
    _arrow(ax, 3.14, 5.85, 3.72, 5.85, color=BORDER_CYAN, label="W_in", lx=3.43, ly=6.18)
    _arrow(ax, 8.34, 5.95, 8.62, 5.95, color=BORDER_CYAN)
    _arrow(ax, 11.54, 5.85, 11.78, 5.45, color=BORDER_GREEN, label="W_out", lx=11.72, ly=6.05)

    # Recurrent feedback h(t-1) -> LRU
    _arrow(ax, 9.85, 4.91, 6.45, 4.61, color=BORDER_CYAN, ls="--", rad=-0.20,
           label="h(t-1) → W_rec", lx=8.45, ly=4.44)

    # Sensory -> Hopfield
    _arrow(ax, 2.55, 4.31, 4.10, 3.25, color=BORDER_AMBER, label="K, V, q", lx=3.15, ly=3.95)
    # Hopfield -> Motor
    _arrow(ax, 8.69, 3.15, 11.76, 4.55, color=BORDER_AMBER, label="W_mem_out", lx=10.22, ly=3.55)

    # Motor -> Error -> Credit box
    _arrow(ax, 13.28, 3.71, 13.28, 1.88, color=BORDER_GREEN, ls="-.", label="δ = p − y*", lx=13.98, ly=2.82)

    # Credit box -> LRU routed cleanly to the LEFT of Hopfield box (x=3.58)
    ax.plot([3.58, 3.58], [1.88, 4.52], color=BORDER_GREEN, ls=":", lw=2.2, zorder=4)
    _arrow(ax, 3.58, 4.42, 3.85, 4.68, color=BORDER_GREEN, ls=":", label="L(t) Broadcast", lx=2.68, ly=2.75)

    # Credit box -> Hopfield readout
    _arrow(ax, 6.40, 1.87, 6.40, 2.02, color=BORDER_GREEN, ls=":")

    # Honesty footnote
    ax.text(7.5, 0.17,
            "*See ADVERSARIAL-AUDIT.md (ADV-01, ADV-02): v0.1.0 uses hardcoded channel priors & disjoint 50/50 XdG masks; v0.2.0 targets learned projections & overlapping contexts.",
            ha="center", va="center", color=BORDER_AMBER, fontsize=8.3, style="italic")

    out = os.path.join(OUT_DIR, "01_tilebrane_cms_architecture.png")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


def make_diagram_02():
    fig, ax = _setup_canvas(
        15, 8.6,
        title="Stage A Empirical Diagnosis — Confirmed Bottlenecks vs. Falsified Hypotheses",
        subtitle="Controlled Discriminating Micro-Experiments (D-H01..D-H10) on Hilbertbrane-Mini (Seeds 201–203)"
    )

    # Left top: Symptom
    _box(ax, 0.35, 4.55, 3.75, 2.65,
         title="Observed Hilbertbrane Failure",
         body="• Interior decode: 65–78% (Obs. 4)\n"
              "• Motor decode: ~30% (Obs. 5)\n"
              "• Action selection: 25–29% (Obs. 6)\n"
              "• 3-Factor = Shuffled (Obs. 7)\n"
              "• Fan-in 3→6→9 flat (Obs. 9)",
         edgecolor=BORDER_RED, facecolor="#26131c", title_offset=0.35)

    # Left bottom: Falsified hypotheses
    _box(ax, 0.35, 0.65, 3.75, 3.45,
         title="Falsified / Non-Dominant",
         body="✗ H06 Delays (1–8 ticks): FALSIFIED\n  Actually HELPED memory (+5.4 pp!)\n\n"
              "✗ H09 Motor WTA alone: FALSIFIED\n  30.0% vs 30.4% under Poisson noise\n\n"
              "✗ H10 Hilbert locality: FALSIFIED\n  Random rewiring WORSE (74→55%)\n\n"
              "△ H03 Q12 Dead-Zone: REGIME ONLY\n  100% stall @ 1e-4, matches FP32 @ 1e-2",
         edgecolor=BORDER_SLATE, facecolor="#181f30", title_size=11.0, body_size=8.3, title_offset=0.25)

    # Middle column: Confirmed bottlenecks
    _box(ax, 4.70, 5.10, 4.95, 2.15,
         title="THE DOUBLE LOCK (Primary)",
         body="Lock A — H01 Scalar 3F SNR Collapse:\n"
              "3-Factor 28.5% vs Vector DFA 87.5% (+60 pp)\n"
              "Lock B — H02 Low Fan-In + Unaligned Sum:\n"
              "k=3 trained: 38.2% → k=384 trained: 98.8%\n"
              "(Fixing EITHER alone fails!)",
         edgecolor=BORDER_AMBER, facecolor="#291c11", title_offset=0.26)

    _box(ax, 4.70, 2.85, 4.95, 1.90,
         title="MEMORY BOTTLENECKS (H04 + H07)",
         body="• H04 Fast LIF Leak (λ=0.70–0.85):\n"
              "  τ=16: 52–55%, τ=24: 29% → LRU: 100%\n"
              "• H07 No Fast Associative Primitive:\n"
              "  T3 partial-cue: ALIF/GRU 25% → Hopfield 87–98%",
         edgecolor=BORDER_CYAN, facecolor="#10253f", title_offset=0.26)

    _box(ax, 4.70, 0.65, 4.95, 1.85,
         title="TRANSFORMATION & CONTINUAL (H05 + H08)",
         body="• H05 Weak Context Mixing:\n"
              "  Frozen LIF T1 100% → T4 XOR 76.2%\n"
              "• H08 Shared-Weight Forgetting (T6):\n"
              "  BPTT-GRU & +EWC: 0.0% RetA (100 pp drop)",
         edgecolor=BORDER_PURPLE, facecolor="#1e1638", title_offset=0.26)

    # Right column: Tilebrane-CMS Primitives
    _box(ax, 10.25, 5.10, 4.40, 2.15,
         title="Primitive 1: Vector DFA-eprop\n+ High-Fan-In Tile Readout",
         body="Replaces scalar reward & k=3 fan-in\n"
              "• Pure tiled matmul broadcast\n"
              "• Zero BPTT, zero weight transport\n"
              "• T1/T4/T5: 25% → 100.0%",
         edgecolor=BORDER_GREEN, facecolor="#0f2922", title_size=10.6, title_offset=0.22)

    _box(ax, 10.25, 2.85, 4.40, 1.90,
         title="Primitive 2 & 3: Multi-Timescale LRU\n+ Fast Hopfield Memory Bank",
         body="• Log-spaced λ ∈ [0.50, 0.992] (T2: 100%)\n"
              "• Fast KV softmax(β q K^T) V (T3: 86.8%)\n"
              "• Both native Grayskull tile ops",
         edgecolor=BORDER_CYAN, facecolor="#0e2535", title_size=10.6, title_offset=0.22)

    _box(ax, 10.25, 0.65, 4.40, 1.85,
         title="Primitive 4: Context Gating (XdG)\n+ Local Consolidation Anchor",
         body="• Orthogonal/sparse subspace routing\n"
              "• T6: 100% B / 100% RetA (0 pp drop)\n"
              "• v0.2.0: scale to overlapping contexts",
         edgecolor=BORDER_PURPLE, facecolor="#132524", title_size=10.6, title_offset=0.22)

    # Arrows Left -> Middle
    _arrow(ax, 4.24, 6.18, 4.56, 6.18, color=BORDER_RED)
    _arrow(ax, 4.24, 5.40, 4.56, 3.85, color=BORDER_RED)
    _arrow(ax, 4.24, 5.05, 4.56, 1.60, color=BORDER_RED)

    # Arrows Middle -> Right
    _arrow(ax, 9.79, 6.18, 10.11, 6.18, color=BORDER_GREEN)
    _arrow(ax, 9.79, 3.80, 10.11, 3.80, color=BORDER_CYAN)
    _arrow(ax, 9.79, 1.58, 10.11, 1.58, color=BORDER_PURPLE)

    out = os.path.join(OUT_DIR, "02_seven_bottleneck_diagnosis.png")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


def make_diagram_03():
    fig, ax = _setup_canvas(
        15, 8.6,
        title="Stage E (v0.1.0) — Honest Host CPU vs. Grayskull Device DRAM & L1 SRAM Execution Map",
        subtitle="Directly Visualizing HOST-VS-DEVICE-EXECUTION.md & ADV-03 (No Hidden Host Steps!)"
    )

    # PCIe Banner cleanly above panels
    ax.text(5.45, 7.38, "PCIe Gen4 ×16 (e150)  /  Gen3 ×4 (e75)", ha="center", va="center",
            color=BORDER_AMBER, fontsize=10.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#291c11", edgecolor=BORDER_AMBER, lw=1.2), zorder=5)

    # Outer containers (y=0.45..7.00 so top never collides with PCIe banner)
    _box(ax, 0.35, 0.45, 4.50, 6.45, edgecolor=BORDER_RED, facecolor="#18121f", lw=2.2)
    ax.text(2.60, 6.62, "HOST CPU (Ryzen 7 7700)", ha="center", va="center",
            color="#f87171", fontsize=11.8, fontweight="bold", zorder=3)

    _box(ax, 6.05, 0.45, 4.45, 6.45, edgecolor=BORDER_CYAN, facecolor="#0e1b2c", lw=2.2)
    ax.text(8.27, 6.62, "DEVICE DRAM (LPDDR4 Interleaved)", ha="center", va="center",
            color=BORDER_CYAN, fontsize=11.5, fontweight="bold", zorder=3)
    ax.text(8.27, 6.26, "Default ttnn.DRAM_MEMORY_CONFIG (NOT L1-pinned!)", ha="center", va="center",
            color=BORDER_AMBER, fontsize=8.4, fontweight="bold", zorder=3)

    _box(ax, 10.95, 0.45, 3.75, 6.45, edgecolor=BORDER_GREEN, facecolor="#0e211b", lw=2.2)
    ax.text(12.82, 6.62, "TENSIX CORES (108 / 88)", ha="center", va="center",
            color=BORDER_GREEN, fontsize=11.5, fontweight="bold", zorder=3)
    ax.text(12.82, 6.26, "Ephemeral 1 MB/Core L1 CBs", ha="center", va="center",
            color=TEXT_MUTED, fontsize=8.5, zorder=3)

    # PCIe Boundary dashed vertical line
    ax.plot([5.45, 5.45], [0.40, 7.08], color=BORDER_AMBER, ls="--", lw=2.4, zorder=1)

    # Host sub-boxes
    _box(ax, 0.65, 4.62, 3.90, 1.50,
         title="Batch Prep & XdG Lookup",
         body="xb, yb slicing + _context_gate(xb)\n(L442–446: runs on Host CPU)",
         edgecolor=BORDER_PURPLE, facecolor="#1c1630", title_size=10.3, body_size=8.4, title_offset=0.22)

    _box(ax, 0.65, 2.65, 3.90, 1.65,
         title="E4 Softmax & Error Step",
         body="to_torch(logits) → F.softmax()\nδ = (probs − y_oh) / B\n(L485–492: Host CPU EVERY STEP!)",
         edgecolor=BORDER_AMBER, facecolor="#291915", title_size=10.3, body_size=8.4, title_offset=0.22)

    _box(ax, 0.65, 0.72, 3.90, 1.60,
         title="Python Op Dispatch & Guard",
         body="~100 ttnn ops/ep (1.0–1.2 ms floor)\nProcessTelemetryRecorder (OS proc)\n72 °C soft / 75 °C hard hwmon guard",
         edgecolor=BORDER_SLATE, facecolor="#171f2e", title_size=10.3, body_size=8.3, title_offset=0.22)

    # DRAM sub-boxes
    _box(ax, 6.32, 4.30, 3.90, 1.68,
         title="Persistent Weights & Traces",
         body="W_in, W_rec, W_out, B_dfa\ns(t), h(t), x_bar, h_bar (bf16)\nD=4096 → 66.75 MB total",
         edgecolor=BORDER_CYAN, facecolor="#11263d", title_size=10.3, body_size=8.4, title_offset=0.22)

    _box(ax, 6.32, 2.38, 3.90, 1.62,
         title="On-Device Weight Updates",
         body="W_new = W − lr · g (bf16 SGD)\nStays in Device DRAM across steps\n(0 NaN/Inf across 558 live steps)",
         edgecolor=BORDER_GREEN, facecolor="#102b24", title_size=10.3, body_size=8.4, title_offset=0.22)

    _box(ax, 6.32, 0.72, 3.90, 1.38,
         title="Resident vs. Host-Stepped (E3)",
         body="Resident DRAM: 68 KB/ep PCIe\nHost-Stepped: up to 16,384 KB/ep\n(2.0–5.2× faster, 241× less PCIe)",
         edgecolor=BORDER_CYAN, facecolor="#102238", title_size=10.0, body_size=8.2, title_offset=0.18)

    # Tensix Core sub-boxes
    _box(ax, 11.20, 4.30, 3.25, 1.68,
         title="FPU Matrix Engine (32×32)",
         body="bmm_large_block_zm (HiFi2)\n• 64×1024²: 35.3 µs (e150)\n• Outer prod: 73.1 µs\n• 12.0× CPU @ D=4096",
         edgecolor=BORDER_GREEN, facecolor="#102c22", title_size=10.0, body_size=8.2, title_offset=0.20)

    _box(ax, 11.20, 2.38, 3.25, 1.62,
         title="SFPU Vector Unit",
         body="eltwise_sfpu / softmax\n• tanh: 8.1 µs\n• mul/add: 11.6 µs\n• softmax: 12.7 µs",
         edgecolor=BORDER_CYAN, facecolor="#0e2536", title_size=10.0, body_size=8.2, title_offset=0.20)

    _box(ax, 11.20, 0.72, 3.25, 1.38,
         title="v0.2.0 Target (Speculative)",
         body="Pin s, h, W in L1_SHARDED\n+ On-device ttnn.softmax\n(True 0-PCIe training loop)",
         edgecolor=BORDER_PURPLE, facecolor="#1d1633", title_size=9.8, body_size=8.1, title_offset=0.18)

    # Cross-boundary arrows
    _arrow(ax, 4.68, 5.40, 6.20, 5.18, color=BORDER_AMBER, label="H2D x, gate", lx=5.45, ly=5.65)
    _arrow(ax, 6.20, 3.68, 4.68, 3.68, color=BORDER_RED, label="D2H logits (E4)", lx=5.45, ly=4.00)
    _arrow(ax, 4.68, 3.12, 6.20, 3.12, color=BORDER_AMBER, label="H2D δ (E4)", lx=5.45, ly=2.82)

    # DRAM <-> Tensix arrows
    _arrow(ax, 10.35, 5.18, 11.08, 5.18, color=BORDER_GREEN, label="CB stream", lx=10.72, ly=5.55)
    _arrow(ax, 11.08, 3.18, 10.35, 3.18, color=BORDER_CYAN, label="Writeback", lx=10.72, ly=2.82)

    out = os.path.join(OUT_DIR, "03_host_vs_device_execution_map.png")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


def make_diagram_04():
    fig, ax = _setup_canvas(
        16, 8.6,
        title="Adversarial Audit Findings (v0.1.0 Frozen) → Revision Roadmap (v0.2.0)",
        subtitle="Zero Defects Silently Repaired in v0.1.0 — Every Attack Mapped to an Explicit Falsifiable Revision Experiment"
    )

    # Column headers
    ax.text(1.38, 7.36, "AUDIT ID", ha="center", va="center", color=TEXT_MUTED, fontsize=9.2, fontweight="bold")
    ax.text(5.25, 7.36, "FROZEN v0.1.0 DEFECT (UNREPAIRED)", ha="center", va="center", color=TEXT_MUTED, fontsize=9.2, fontweight="bold")
    ax.text(9.40, 7.36, "REVISION", ha="center", va="center", color=TEXT_MUTED, fontsize=9.2, fontweight="bold")
    ax.text(13.15, 7.36, "FALSIFIABLE v0.2.0 EXPERIMENT", ha="center", va="center", color=TEXT_MUTED, fontsize=9.2, fontweight="bold")

    rows = [
        ("ADV-01\nCRITICAL", BORDER_RED,
         "Hardcoded channel indices [0..23], [24..27], ch 28/29\n(threshold shortcuts 1.15 / 1.2; non-rotated inputs)",
         "REV-01",
         "Random orthogonal input rotation Q ∈ O(32)\n+ learned P_K, P_Q, P_V & write/context gates"),
        ("ADV-02\nCRITICAL", BORDER_RED,
         "Strictly disjoint 50/50 XdG masks (m0·m1 = 0);\nBPTT-GRU & EProp controls lacked XdG gating",
         "REV-02",
         "Add BPTT-GRU+XdG & EProp+XdG matched controls;\nscale to 8–16 overlapping & implicit contexts"),
        ("ADV-03\nCRITICAL", BORDER_RED,
         "Host CPU softmax & error round-trip every step in E4;\ntensors live in Device DRAM, not L1 SRAM",
         "REV-03",
         "Pre-load dataset; move softmax & δ onto Grayskull;\nbenchmark L1_SHARDED vs DRAM resident loop"),
        ("ADV-04\nHIGH", BORDER_AMBER,
         "Budget & optimizer mismatches (HB 2ep, EProp SGD vs\nCMS RMSprop, non-causal MLP pooling on T2)",
         "REV-04",
         "Equalize budgets & RMSprop across all learners;\nstrictly causal baselines; sweep EWC λ & Fisher"),
        ("ADV-05\nHIGH", BORDER_AMBER,
         "E3 dual omitted W_out & weight subtraction (1.2× artifact);\nE2 omitted g_in / g_rec gradient PCC verification",
         "REV-05",
         "Shared _enqueue_episode() for solo & dual E3;\nreport full g_in/g_rec PCC; fused on-device T3"),
        ("ADV-06 & 07\nMEDIUM", BORDER_PURPLE,
         "T3 seed 301 scored 76% (std 8.8% vs 13.7% typo in doc);\nceiling saturation; seed 301 reused from Stage E",
         "REV-06/07",
         "Harder non-saturated tasks + learned h / r_mem gate;\nfresh untouched 5-seed confirmation [501..505]"),
    ]

    y = 6.20
    dy = 1.10
    h = 0.80
    for adv_id, col, defect, rev_id, fix in rows:
        _box(ax, 0.35, y, 2.05, h, title=adv_id, edgecolor=col, facecolor="#1f1520",
             title_color=col, title_size=9.5, lw=1.8, pad=0.09)
        _box(ax, 2.68, y, 5.15, h, body=defect, edgecolor=BORDER_SLATE, facecolor="#161d2e",
             body_color=TEXT_MAIN, body_size=8.3, lw=1.4, pad=0.09)
        _arrow(ax, 7.98, y + h / 2, 8.50, y + h / 2, color=BORDER_GREEN, lw=2.0)
        _box(ax, 8.65, y, 1.50, h, title=rev_id, edgecolor=BORDER_GREEN, facecolor="#0f2820",
             title_color=BORDER_GREEN, title_size=9.6, lw=1.8, pad=0.09)
        _box(ax, 10.42, y, 5.25, h, body=fix, edgecolor=BORDER_CYAN, facecolor="#0e2235",
             body_color=TEXT_MAIN, body_size=8.3, lw=1.6, pad=0.09)
        y -= dy

    out = os.path.join(OUT_DIR, "04_v010_to_v020_roadmap.png")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_diagram_01()
    make_diagram_02()
    make_diagram_03()
    make_diagram_04()
