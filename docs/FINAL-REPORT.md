# Final Research Report — Hilbertbrane Computational Morphogenesis

**Date:** `2026-12-10`  
**Workspace:** `hilbertbrane_research/`  
**Physical Accelerator System:** Dual Tenstorrent Grayskull (`Device 0: e150`, `Device 1: e75`, `tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`)

---

## 1. Executive Answer to the Central Research Question

**The existing Hilbertbrane architecture does NOT fail for a single monolithic reason — it fails because four distinct functional bottlenecks are simultaneously broken, with a "double lock" between scalar credit assignment and low-fan-in motor expression preventing even basic sensorimotor behavior:**

1. **Dominant Bottleneck #1 — Credit Assignment (`H01`, Confirmed):** Broadcasting a 1-bit scalar reward across $E \sim 5\times 10^5$ synapses suffers $\mathcal{O}(1/E_{\text{el}})$ policy-gradient SNR collapse. On the *exact same* spiking Hilbertbrane graph (`D-H01`), scalar 3-factor reward (`28.5%`) is statistically indistinguishable from shuffled reward (`27.5%`), whereas replacing the scalar third factor with a **vector local error broadcast (`motor_delta` / `DFA`)** jumps accuracy to **`83.8%–87.5%`** (+60 pp) with zero BPTT.
2. **Dominant Bottleneck #2 — Behavioral Expression (`H02`, Confirmed):** Even when the associative interior encodes stimuli cleanly, a sparse motor fan-in of $k_m \in \{3, 6, 9\}$ samples an infinitesimal random subspace, and untuned fixed-sum motor pools cancel signed features to chance (`26.5%–33.2%`, reproducing Obs. 6 & 9). **Crucially, `H01` and `H02` form a double lock (`D-H02`):** fixing credit assignment at $k_m=3$ yields only `38.2%`, and raising fan-in to $k_m=384$ without aligned credit stays at `27.5%`; fixing **both** lifts accuracy monotonically to **`98.8%`**.
3. **Dominant Bottleneck #3 — Persistent & Associative Memory (`H04`, `H07`, Confirmed):** Subcritical leaky LIF dynamics ($\lambda \approx 0.70\text{–}0.85$) lose stimulus identity by $\tau=16\text{–}24$ ticks (`D-H04`: `52% → 29%`), and single-timescale recurrent states cannot perform one-shot partial-cue associative recall (`D-H07`: both `EProp-ALIF` and `BPTT-GRU` fail at `25%` chance on T3). Solving both requires **two distinct memory mechanisms**: (a) variance-normalized multi-timescale recurrence ($\lambda_d \in [0.50, 0.992]$, lifting T2 to `100.0%`), and (b) a fast outer-product / continuous Hopfield key-value memory primitive (lifting T3 from `24.3%` to `86.8%–97.7%`).
4. **Dominant Bottleneck #4 — Continual Adaptation vs. Retention (`H08`, Confirmed):** Shared unconstrained weights — even under exact BPTT or BPTT+EWC — suffer **100% catastrophic forgetting** (`0.0%` retention) on conflicting stimulus-action mappings (T6). Context-dependent microcolumn gating (`XdG`) solves both T4 (context XOR) and T6 (**`100.0%` Task B + `100.0%` Task A retention, `0.0 pp` forgetting**).

### Equally Important: What Is *NOT* the Dominant Bottleneck (Falsified Hypotheses)
- **Synaptic Delays (`H06` — FALSIFIED):** Heterogeneous 1–8 tick delays did **not** hurt `EProp-ALIF`; they acted as a built-in delay line that *improved* delayed-match accuracy (`87.8% → 93.2%`, +5.4 pp).
- **Motor WTA Alone (`H09` — FALSIFIED):** Divisive normalization / baseline subtraction (`30.0%` vs `30.4%`) cannot rescue motor pools whose pre-synaptic SNR is already buried below Poisson noise.
- **Hilbert Spatial Locality (`H10` — FALSIFIED):** Randomizing Hilbert-clustered topology at fixed $(E, k_m=6)$ actually *degraded* motor linear decoding (`74.5% → 55.3%`). The issue is motor fan-in and unaligned weights, not 3D Hilbert clustering itself.
- **Q12 Quantization Alone (`H03` — REGIME-DEPENDENT):** Deterministic Q12 causes a real `100.0%` dead-zone stall at tiny learning rates ($\eta = 10^{-4}$), yet matches FP32 (`94.0%` vs `94.0%`) once $\eta \ge 0.01$ or with stochastic rounding.

---

## 2. Decomposition Across the Seven Required Functional Dimensions

| Dimension | Status in Current Hilbertbrane | Dominant Bottleneck? | Required Computational Mechanism (Evidence-Backed) |
|---|---|---|---|
| **1. Information Accessibility** | Partially functional (65–78% interior decode) | Secondary | Preserved by balanced E/I or variance-normalized recurrence |
| **2. Information Preservation** | Broken beyond ~8–12 ticks (Obs. 3, 10) | **Primary (for memory)** | Multi-timescale diagonal linear recurrence ($\lambda_d \to 0.992$, $\gamma_d = \sqrt{1-\lambda_d^2}$) (`D-H04`, `-MultiTS` ablation: `100% → 50.7%`) |
| **3. Information Transformation** | Weak nonlinear context mixing (`D-H05`: `76.2%` on T4) | Secondary-to-Primary | Dense tile-level microcolumn mixing + multiplicative context gating (`XdG`) |
| **4. Credit Assignment** | **Catastrophically broken** (Obs. 7; `D-H01`: `28.5%`) | **Primary (Double-Lock A)** | Vector-valued local broadcast error (`DFA` + forward-only `e-prop` eligibility traces); zero BPTT, zero weight transport |
| **5. Behavioral Expression** | **Catastrophically broken** (Obs. 5, 6, 9; `D-H02`: `26.5%`) | **Primary (Double-Lock B)** | High-fan-in ($k \ge 32\text{–}D$) sign-aligned motor readout weights (`D-H02`: `27.5% → 98.8%`) |
| **6. Persistent & Associative Memory** | Absent (Obs. 10; `D-H07`: `25%` chance) | **Primary (for recall)** | Dual-timescale split: fast continuous Hopfield / outer-product associative memory bank (`-Hopfield` ablation: `86.8% → 24.3%`) |
| **7. Continual Adaptation & Retention** | Broken (all shared-weight models forget `100 pp` on T6) | **Primary (for continual)** | Context-dependent microcolumn gating (`XdG`) + local synaptic importance consolidation for overlapping contexts (`-XdG` ablation: `100/100 → 71/34%`) |

**Key Structural Deduction:** These seven functions **cannot** be satisfied by a single homogeneous leaky-synapse mechanism. They naturally factor into **four complementary, hardware-aligned primitives**:
1. Multi-timescale variance-normalized recurrence (preservation),
2. Block-dense `32×32` microcolumn mixing + `XdG` gating (transformation & continual subspace routing),
3. Fast outer-product / continuous Hopfield key-value memory (one-shot associative recall), and
4. Forward-local vector `DFA-eprop` outer-product plasticity + local importance anchor (credit assignment & motor expression).

---

## 3. Challenging Hilbertbrane's Core Assumptions: `Tilebrane-CMS` on Physical Grayskull

Our hardware-informed investigation directly challenges five foundational assumptions of the current Hilbertbrane substrate:

| Current Hilbertbrane Assumption | Evidence-Backed Challenge | Resulting `Tilebrane-CMS` Primitive |
|---|---|---|
| 1:1 point-neuron ↔ scalar-synapse mapping ($32{,}768$ LIF neurons, $\bar{k}=16$) | Wastes $>99.9\%$ of Grayskull's `32×32` Tensix FPU tiles and creates the `D-H02` fan-in bottleneck | **`32`-wide cortical microcolumn tiles** ($D = 32 M$ coupled continuous channels) |
| Host-stepped / irregular sparse graph | Crossing PCIe per tick incurs **`2.0×–5.2×` latency** and **`7.5×–241×` PCIe volume penalty** (`E3`) | **100% resident on-device rollouts + local outer-product updates** (`68 KB/ep` flat PCIe) |
| Global scalar 3-factor reward modulation | $\mathcal{O}(1/E_{\text{el}})$ SNR collapse (`D-H01`: `28.5%` vs `87.5%` DFA) | **Vector `DFA-eprop`** (single `matmul` broadcast + tiled outer product, zero BPTT) |
| Single slow synaptic matrix for memory & skill | Cannot support both one-shot partial-cue recall and slow skill retention (`D-H07`, `D-H08`) | **Dual-timescale split**: fast continuous Hopfield memory + slow `XdG`-gated weights |
| Q12 fixed-point arithmetic | Dead-zone stall below $\eta \sim 10^{-3}$ (`D-H03`) and mismatched to Grayskull FPU | **Native `bfloat16 / HiFi2`** (`E2`: `PCC >= 0.9976`, `100%` top-1 agreement; `E4`: `100%` on-device T1/T4/T6 training, `0` NaN/Inf) |

### Summary of Confirmed Performance (Untouched Confirmation Seeds `[301, 302, 303]` & Live Silicon)
- **Stage D Confirmation (`6/6` Frozen Criteria):** `Tilebrane-CMS` is the **only** evaluated architecture — including `BPTT-GRU` (`4/6`), `BPTT-GRU+EWC` (`4/6`), and spiking `EProp-ALIF` (`3/6`) — to pass all 6 frozen behavioral criteria (`T1=100%`, `T2=100%`, `T3=86.8%`, `T4=100%`, `T5=100%`, `T6=100% B / 100% RetA`, `0.0 pp` forgetting) using **strictly forward-local learning with zero BPTT**.
- **Stage E Physical Dual-Grayskull Verification (`e150` + `e75`):**
  - Numerical agreement vs. independent CPU FP32: `logits_pcc = 0.9976–0.99996`, `hopfield_pcc = 0.99990`, `100.0%` top-1 agreement, identical across `e150` and `e75`.
  - Scaling: Crossover vs. 16-thread CPU at $D=512$ (`1.84×`), reaching **`11.98×` solo `e150`** (`16.28 ms` vs `195.09 ms`) and `142.1` 64-sample episodes/s dual-card at $D=4096$ (`M=128` microcolumns, `66.75 MB` footprint, `241×` less PCIe traffic than host-stepped).
  - Live 100%-on-device `bf16 / HiFi2` training on `e150`: **`100.0%` on T1, T4, and T6 (both B and RetA)** with `0` NaN/Inf in `<3 s` per task (`35.5 °C` peak).

---

## 4. Epistemic Distinction, Uncertainties & Open Limitations

To uphold strict scientific rigor, we explicitly bound what has and has **not** been proven:

1. **Disjoint 2-Context `XdG` vs. Many Overlapping Contexts:** On 2-context T6, strictly disjoint 50/50 `XdG` masks made consolidation redundant (`Tilebrane_no_Cons = 100% / 100%`). When scaling to $C \gg 2$ contexts where microcolumn masks must overlap (or when context cues are implicit/inferred rather than provided on explicit channels), online context inference + synaptic consolidation will both be tested much harder.
2. **Explicit Write/Query Flags on T3:** In T3, `Tilebrane-CMS` learned its memory-readout gate `W_mem_out` locally, but used the episode's `write_flag` / `query_flag` channels to gate Hopfield slot writes/reads. Replacing explicit flags with a **learned autonomous write/gate controller** (trained via local DFA-eprop) is an open next step.
3. **Interference Between Slow Recurrence and Hopfield Readout on T3:** Removing multi-timescale slow decay (`Tilebrane_no_MultiTS`) raised T3 from `86.8%` to `97.7%` while collapsing T2 (`50.7%`). Decoupling recurrent-state readout from associative-memory readout via a learned gating scalar should yield `~98–100%` on **both** T2 and T3 simultaneously.
4. **Dispatch Overhead Below $D=512$ & Custom C++ Kernels:** Under Python `ttnn` op-by-op dispatch, `Tilebrane-CMS` only beats a 16-thread CPU at $D \ge 512$ (`M >= 16`). Fusing the multi-tick microcolumn rollout into a single custom C++/SFPI Tensix kernel resident in `1 MB/core` L1 SRAM is a promising **speculative** next step, not yet implemented or measured.
5. **Dual-Card Benchmark Op-Count Note (`E3`):** As documented in `HARDWARE-FINDINGS.md`, `_bench_dual_lockstep` omitted the final `D×D` weight subtraction present in `_bench_resident_step`; apples-to-apples dual scaling should be referenced to our `v1.0.0` audited `92.8%–96.4%` single-process `CreateDevices([0, 1])` lockstep scaling.
6. **True Reinforcement Learning (Delayed Scalar Reward Only):** Our experiments establish that vector error signals (`DFA-eprop`) solve the credit-assignment collapse on supervised/sensorimotor action tasks. In pure RL environments where only a delayed scalar reward exists, combining an **actor-critic value baseline + low-dimensional latent motor bottleneck ($K \ll E$) + DFA into the interior** (so scalar TD-error only drives $K$ motor logits while vector TD-weighted actor error broadcasts via DFA!) is the mathematically principled bridge — and a prime candidate for Phase 2 experiments.

---

## 5. Recommended Next Steps (Concrete Engineering & Research Roadmap)

1. **Adopt `Tilebrane-CMS` (`32`-wide Microcolumn Tiles) as the Next-Generation Hilbertbrane Substrate:** Retire 1:1 irregular sparse point-neuron + scalar 3-factor reward for hardware deployment; scale `Tilebrane-CMS` to $D = 2048\text{–}4096$ ($M = 64\text{–}128$ microcolumns) resident on `e150` + `e75` via single-process `CreateDevices([0, 1])` `3:2` lockstep.
2. **Add Learned Context Inference & Autonomous Memory Gating:** Test $C = 8\text{–}16$ overlapping contexts (where `XdG + consolidation` synergy is genuinely stressed) and replace explicit T3 write/query channels with learned local gate projections.
3. **Bridge to Pure Scalar-Reward RL via Actor-Critic + DFA:** Restrict scalar TD-error $\delta_{\text{TD}}$ strictly to a compact $K$-dimensional policy/value head, then broadcast the resulting $K$-dimensional policy-gradient vector $\nabla_{\hat{y}} \log \pi(a|s)\, \delta_{\text{TD}}$ into microcolumns via fixed DFA matrices $B$.
4. **Custom Fused TT-Metalium C++/SFPI Microcolumn Kernel:** Prototype a fused L1-resident multi-tick `Tilebrane` kernel using our working `tt-metal v0.55.0` + `SFPI v6.0.0` toolchain to eliminate Python dispatch latency and exploit direct 2D NoC microcolumn-to-microcolumn communication across all 108 (`e150`) / 88 (`e75`) Tensix cores.
