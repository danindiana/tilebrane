<p align="center">
  <img src="assets/logo.png" alt="Tilebrane — Tile-Native Neuromorphic Morphogenesis" width="100%" />
</p>

<h1 align="center">TILEBRANE — Tile-Native Neuromorphic Morphogenesis</h1>

<p align="center">
  <strong>Frozen Research Release <code>TILEBRANE-CMS-v0.1.0</code></strong><br/>
  <em>First-principles diagnosis of neuromorphic credit-assignment &amp; memory bottlenecks, tile-native cortical microcolumn architecture (zero BPTT, zero weight transport), physical dual Tenstorrent Grayskull (<code>e150</code> + <code>e75</code>) verification, and full adversarial self-audit.</em>
</p>

<p align="center">
  <a href="https://github.com/danindiana/tilebrane/releases/tag/v0.1.0"><img src="https://img.shields.io/github/v/release/danindiana/tilebrane?style=for-the-badge&color=00d4ff" alt="Release v0.1.0" /></a>
  <a href="https://github.com/danindiana/tilebrane/commits/main"><img src="https://img.shields.io/github/last-commit/danindiana/tilebrane?style=for-the-badge&color=10b981" alt="Last Commit" /></a>
  <a href="https://github.com/danindiana/tilebrane"><img src="https://img.shields.io/github/repo-size/danindiana/tilebrane?style=for-the-badge&color=6366f1" alt="Repo Size" /></a>
  <a href="https://github.com/danindiana/tilebrane/stargazers"><img src="https://img.shields.io/github/stars/danindiana/tilebrane?style=for-the-badge&color=f59e0b" alt="GitHub Stars" /></a>
  <a href="https://github.com/danindiana/tilebrane/issues"><img src="https://img.shields.io/github/issues/danindiana/tilebrane?style=for-the-badge&color=ec4899" alt="GitHub Issues" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Learning_Rule-Forward--Local_DFA--eprop_(Zero_BPTT)-00b4d8?style=flat-square" alt="Zero BPTT" />
  <img src="https://img.shields.io/badge/Silicon-Dual_Tenstorrent_Grayskull_(e150_%2B_e75)-10b981?style=flat-square" alt="Dual Grayskull" />
  <img src="https://img.shields.io/badge/Stack-tt--metal_v0.55.0_%7C_PyTorch_2.2.1-f59e0b?style=flat-square" alt="tt-metal v0.55.0" />
  <img src="https://img.shields.io/badge/Unit_Tests-7%2F7_Passing-22c55e?style=flat-square" alt="7/7 Tests Passing" />
  <img src="https://img.shields.io/badge/Audit-Adversarial_Self--Audit_Included_(ADV--01..07)-ef4444?style=flat-square" alt="Adversarial Audit" />
  <img src="https://img.shields.io/badge/Reproducibility-CPU--Only_%2B_Grayskull_%2B_SHA--256_Manifest-a855f7?style=flat-square" alt="Reproducible" />
</p>

<p align="center">
  <a href="#-scientific-honesty--frozen-v010-audit-disclosure">Audit Disclosure</a> •
  <a href="#-executive-summary">Executive Summary</a> •
  <a href="#-architecture-tilebrane-cms-v010">Architecture</a> •
  <a href="#-stage-a-empirical-bottleneck-diagnosis">Stage A Diagnosis</a> •
  <a href="#-stage-d-confirmation-benchmark--ablations">Stage D Results</a> •
  <a href="#-stage-e-physical-dual-grayskull-experiments">Stage E Silicon</a> •
  <a href="#-quick-start-reproduction">Quick Start</a> •
  <a href="#-repository-map">Repo Map</a> •
  <a href="#-v020-revision-roadmap">v0.2.0 Roadmap</a>
</p>

---

> [!IMPORTANT]
> ## Scientific Honesty & Frozen `v0.1.0` Audit Disclosure
>
> **`TILEBRANE-CMS-v0.1.0` is an immutable, frozen research snapshot.** Rather than silently patching flaws before publication, we froze the exact code, checkpoints, and raw JSON outputs and subjected them to an adversarial audit ([`ADVERSARIAL-AUDIT.md`](ADVERSARIAL-AUDIT.md)) that actively attempts to invalidate our strongest claims.
>
> | Claim Category | What **Survived** Adversarial Audit | Open `v0.1.0` Defects (Unrepaired Here — Targeted for `v0.2.0`) |
> |---|---|---|
> | **Stage A Bottleneck Diagnosis** | The **Double Lock** (`H01` scalar three-factor SNR collapse + `H02` low fan-in unaligned readout), fast-leak memory collapse (`H04`), and falsification of `H06`/`H09`/`H10` are robust, clean, and reproducible. | `Hilbertbrane_Mini` received `2` epochs vs. `120`–`400` steps for modern learners (`ADV-04`). |
> | **Stage D Task Suite (`T1`–`T6`)** | Forward-local `DFA-eprop` + multi-timescale LRU solves `T1`, `T2`, `T4`, `T5` (`100.0%`, zero BPTT); fast Hopfield solves `T3` (`86.8 ± 8.8%`) where `BPTT_GRU` fails (`25.2%`). | **`ADV-01` (Critical):** Hardcoded channel slices (`[0..23]`, `[24..27]`, `ch 28/29` thresholds) in `Tilebrane_CMS` Hopfield/XdG.<br/>**`ADV-02` (Critical):** Strictly disjoint `50/50` XdG masks (`m₀·m₁ = 0`) make `T6` trivially non-interfering, and `BPTT_GRU` lacked an `+XdG` control.<br/>**`ADV-06` (Medium):** Seed `301` scored `76.0%` on `T3` (below `80%` threshold; std is `8.78%`, misprinted `13.7%` in `docs/RESULTS.md`); `LinearRidge`/`MLP_2Layer` used non-causal whole-episode mean pooling on `T2`. |
> | **Stage E Dual Grayskull Silicon** | Native `32×32` `bf16`/`HiFi2` tile kernels match CPU FP32 (`PCC = 0.9976–0.99996`, `100%` top-1 agreement on both `e150` and `e75`); resident `D = 4096` `e150` execution is **`11.98×` faster than CPU** (`16.28 ms` vs `195.09 ms`) with **`241×` less PCIe** (`68 KB` vs `16,384 KB/ep`); live `E4` training reaches `100.0%` on `T1`/`T4`/`T6` with `0` NaN/Inf (`35.5 °C` peak `e150`). | **`ADV-03` (Critical):** `E4` executes `softmax`, `δ`, and `_context_gate` on the **Host CPU** every step (D2H+H2D round-trip) and uses plain `bf16` SGD rather than CPU RMSprop+consolidation; all tensors live in **Device DRAM** (`ttnn.DRAM_MEMORY_CONFIG`), **not** persistent L1 SRAM.<br/>**`ADV-05` (High):** `E3` dual-card omitted `W_out` & weight subtraction (`1.15–1.27×` artifact); `E2` did not verify `g_in`/`g_rec` gradient PCC.<br/>**`ADV-07` (Medium):** Seed `301` was run in Stage E before Stage D confirmation. |
>
> **Bottom line:** Read [`ADVERSARIAL-AUDIT.md`](ADVERSARIAL-AUDIT.md), [`HOST-VS-DEVICE-EXECUTION.md`](HOST-VS-DEVICE-EXECUTION.md), [`DATA-AND-SIGNAL-PROVENANCE.md`](DATA-AND-SIGNAL-PROVENANCE.md), and [`BASELINE-ACCOUNTING.md`](BASELINE-ACCOUNTING.md) alongside the headline metrics. Every claim in this repository is explicitly separated into *measured results*, *mechanistic hypotheses*, and *speculative `v0.2.0` targets*.

---

## Executive Summary

This project began with an empirical mystery observed in **Hilbertbrane**, a 32,768-neuron sparse 3D Hilbert-lattice LIF substrate with 518,144 synapses, Q12 fixed-point dynamics, 1–8 tick transmission delays, and scalar reward-modulated three-factor plasticity:

- Sensory information propagated into the associative interior (`65–78%` diagnostic decoding on a 4-class task),
- Yet motor population decoding (`~30%`) and motor action selection (`25–29%` vs. `25%` chance) collapsed,
- Scalar three-factor plasticity showed **no advantage over shuffled rewards**,
- Increasing motor fan-in (`3 → 6 → 9`) while holding total weight constant produced **no behavioral gain**, and
- Post-stimulus working memory, partial-cue associative recall, and continual retention did not emerge.

Through **10 controlled discriminating micro-experiments (Stage A)**, **15 verified primary-source mechanisms (Stage B)**, **8 competing architectures + 4 structural ablations across a 6-task cognitive suite (Stages C–D)**, and **4 physical silicon experiments on dual Tenstorrent Grayskull accelerators (`e150` + `e75`, Stage E)**, we uncovered:

1. **The Double Lock (Primary Failure Mechanism):** Motor control failed because **two bottlenecks locked together**:
   - **Lock A (`H01`):** Scalar three-factor reward modulation suffers an $O(1/\sqrt{N})$ credit-assignment SNR collapse (`28.5%` vs `27.5%` shuffled reward, vs `87.5%` with vector Direct Feedback Alignment).
   - **Lock B (`H02`):** Low motor fan-in (`k = 3..9`) with unaligned positive weights suppresses stimulus variance; fixing *either* lock alone fails (untrained fan-in `k = 384` stays at `33.2%`; trained `k = 3` reaches only `38.2%`), whereas unlocking **both** jumps accuracy to **`98.8%`**.
2. **Falsified Intuition:** Three plausible neuromorphic explanations were **empirically falsified**:
   - Synaptic transmission delays (`1–8` ticks, `H06`) **helped** delayed memory (`87.8% → 93.2%`), rather than hurting it.
   - Lateral motor WTA competition alone (`H09`) failed (`30.0%` vs `30.4%`).
   - Randomizing 3D Hilbert spatial locality (`H10`) **degraded** motor decoding (`74.5% → 55.3%`).
3. **Hardware-Informed Rethink (`Tilebrane-CMS`):** Mapping individual biological spikes to Tenstorrent Grayskull Tensix cores fights the silicon's native **`32×32` FPU tile matrix engine** (`bmm_large_block_zm`) and **SFPU vector unit** (`eltwise_sfpu`). Instead, **Tilebrane-CMS** treats each **32-channel cortical microcolumn** as one native hardware tile width, combining:
   - **Multi-timescale Linear Recurrent Units (LRU)** (`λ ∈ [0.50, 0.992]`) for working memory (`T2`),
   - **Episode-local Fast Hopfield KV Memory** (`softmax(β q K^T) V`) for single-exposure partial-cue recall (`T3`),
   - **Context-dependent Subspace Gating (XdG)** + local consolidation for zero-replay continual learning (`T6`), and
   - **Forward-local Vector DFA-eprop** (zero BPTT, zero symmetric weight transport) implemented as outer-product tile matmuls.
4. **Physical Dual-Grayskull Verification (`e150` + `e75`):** At `D = 4096` (`M = 128` microcolumns, `66.75 MB` state), resident `bf16`/`HiFi2` execution on a single legacy Grayskull `e150` runs **`11.98×` faster than a 16-thread Ryzen 7 7700 CPU** (`16.28 ms` vs `195.09 ms`) while cutting PCIe traffic **`241×`** (`68 KB` vs `16,384 KB/episode`), and live `E4` training converges to **`100.0%`** on `T1`, `T4`, and `T6` with zero NaN/Inf.

---

## Architecture: Tilebrane-CMS v0.1.0

<p align="center">
  <img src="diagrams/01_tilebrane_cms_architecture.png" alt="Tilebrane-CMS v0.1.0 Architecture" width="100%" />
</p>

### Formal Discrete-Time Equations (See [`docs/FORMAL-MODELS.md`](docs/FORMAL-MODELS.md))

For a network of $M$ cortical microcolumns ($D = 32M$; $M = 4 \Rightarrow D = 128$ in CPU Stage D, $M \in \{4, 16, 32, 64, 128\} \Rightarrow D \in \{128\ldots 4096\}$ on Grayskull Stage E):

1. **Multi-Timescale Diagonal LRU Microcolumn State** (preserving variance via $\gamma_j = \sqrt{1 - \lambda_j^2}$):
   $$u(t) = W_{\text{in}} x(t) + W_{\text{rec}} h(t-1), \qquad s(t) = \lambda \odot s(t-1) + \gamma \odot u(t)$$
   with log-spaced retention constants $\lambda_j \in [0.50, 0.992]$.

2. **Context-Dependent Subspace Gating (XdG)**:
   $$h(t) = g^{(c)} \odot \tanh(s(t))$$
   where $g^{(c)} \in \{0, 1\}^D$ selects an active subspace for context $c$ *(note `ADV-02`: disjoint `50/50` masks in `v0.1.0`)*.

3. **Fast Episode-Local Modern Hopfield Associative Bank**:
   $$r_{\text{mem}} = \operatorname{softmax}\!\left(\beta \, q K_{\text{mem}}^\top\right) V_{\text{mem}}$$
   storing $(k_i, v_i)$ pairs within an episode and retrieving via 1-step attention *(note `ADV-01`: fixed channel slices in `v0.1.0`)*.

4. **High-Fan-In Motor Readout**:
   $$\hat{y} = W_{\text{out}} h(T) + W_{\text{mem}} r_{\text{mem}} + b_{\text{out}}, \qquad p = \operatorname{softmax}(\hat{y})$$

5. **Forward-Only Vector DFA-eprop + Online Consolidation (Zero BPTT, Zero Weight Transport)**:
   Maintain causal eligibility traces online without storing forward activations across time:
   $$e_{\text{in}}(t) = \lambda \odot e_{\text{in}}(t-1) + \gamma \odot x(t), \qquad e_{\text{rec}}(t) = \lambda \odot e_{\text{rec}}(t-1) + \gamma \odot h(t-1)$$
   At decision time $T$, compute motor error $\delta = p - y^* \in \mathbb{R}^4$, broadcast through a **fixed random matrix** $B_{\text{dfa}} \in \mathbb{R}^{4 \times D}$:
   $$L(T) = (\delta B_{\text{dfa}}^\top) \odot \bigl(1 - \tanh^2(s(T))\bigr) \odot g^{(c)}$$
   and update weights via pure local outer products + online consolidation anchor:
   $$\Delta W_{\text{in}} \propto L(T) \otimes e_{\text{in}}(T), \qquad \Delta W_{\text{rec}} \propto L(T) \otimes e_{\text{rec}}(T), \qquad \Delta W_{\text{out}} \propto \delta \otimes h(T)$$

Every operation above is a dense `32×32`-aligned tile matmul (`W_in`, `W_rec`, `W_out`, `B_dfa`, outer products, Hopfield `q K^T`) or elementwise SFPU vector op (`tanh`, `mul`, `add`, `softmax`).

---

## Stage A: Empirical Bottleneck Diagnosis

<p align="center">
  <img src="diagrams/02_seven_bottleneck_diagnosis.png" alt="Stage A Empirical Bottleneck Diagnosis" width="100%" />
</p>

All 10 discriminating micro-experiments (`D-H01`–`D-H10`) were executed on `Hilbertbrane-Mini` across development seeds `[201, 202, 203]` ([`results/stage_a_discriminating.json`](results/stage_a_discriminating.json), [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md)):

| Test | Hypothesis | Measured Result (Mean, 3 Seeds) | Verdict |
|---|---|---|---|
| `D-H01` | Scalar 3-Factor SNR Collapse | 3-Factor `28.5%` vs. Shuffled `27.5%` vs. Motor Delta `83.8%` / Vector DFA `87.5%` | **CONFIRMED** (Lock A) |
| `D-H02` | Low Fan-In + Unaligned Motor Sum | Fixed sum `k=3..384`: `26.5%–33.2%`; Trained delta `k=3: 38.2%` → `k=384: 98.8%` | **CONFIRMED** (Lock B) |
| `D-H03` | Q12 Fixed-Point Dead-Zone | `100%` stalled updates at `η=1e-4`, `87.7%` at `5e-4`; matches FP32 (`94.0%`) at `η=0.05` | **REGIME-DEPENDENT** |
| `D-H04` | Fast Membrane Leak Destroys Memory | LIF `τ=16: 52–55%`, `τ=24: 29%` vs. Multi-timescale LRU `100.0%` | **CONFIRMED** |
| `D-H05` | Weak Nonlinear Context Mixing | Frozen LIF `T1=100.0%` → `T4 XOR=76.2%` | **CONFIRMED** |
| `D-H06` | Synaptic Delays (`1–8` ticks) Hurt Learning | `EProp-ALIF` delayed memory **improved** `87.8% → 93.2%` with delays | **FALSIFIED** |
| `D-H07` | Missing Fast Associative Memory Primitive | `T3` partial-cue: ALIF/no-Hopfield `21–29%` vs. Hopfield `75.8–97.8%` | **CONFIRMED** |
| `D-H08` | Catastrophic Forgetting in Shared Weights | Zero-replay `T6`: `BPTT-GRU` & `+EWC` `0.0%` RetA vs. `Tilebrane_CMS` `100.0%` | **CONFIRMED** |
| `D-H09` | Motor Competition (WTA) Alone Fixes Readout | WTA `30.0%` vs. non-WTA `30.4%` under Poisson noise | **FALSIFIED** |
| `D-H10` | 3D Hilbert Spatial Locality Restricts Routing | Random rewiring **hurt** motor decode (`74.5% → 55.3%`) | **FALSIFIED** |

<p align="center">
  <img src="plots/01_stage_a_diagnostics.png" alt="Stage A Diagnostic Plots" width="96%" />
</p>

---

## Stage D: Confirmation Benchmark & Ablations

Evaluated across **6 distinct cognitive tasks** (`T1` 4-class stimulus, `T2` 24-tick delayed stimulus identity, `T3` partial-cue associative recall, `T4` XOR context-dependent action, `T5` mapping-reversal adaptation, `T6` zero-replay continual learning & retention) on confirmation seeds **`[301, 302, 303]`** ([`results/stage_d_confirmation.json`](results/stage_d_confirmation.json), [`BASELINE-ACCOUNTING.md`](BASELINE-ACCOUNTING.md)):

| Model / Variant | Learnable Params | Zero BPTT? | `T1` Stim | `T2` Delay | `T3` Assoc | `T4` Ctx | `T5` Adapt | `T6-B` New | `T6-RetA` Retain | Mean Criteria Passed |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`Tilebrane_CMS`** | **21,012** | **Yes** | **100.0%** | **100.0%** | **86.8 ± 8.8%*** | **100.0%** | **100.0%** | **100.0%** | **100.0%†** | **6 / 6** |
| `BPTT_GRU` (Control) | 62,724 | No | 100.0% | 100.0% | 25.2% | 100.0% | 100.0% | 100.0% | 0.0% | 4 / 6 |
| `BPTT_GRU_EWC` | 62,724 | No | 100.0% | 100.0% | 25.2% | 100.0% | 100.0% | 100.0% | 0.0% | 4 / 6 |
| `EProp_ALIF` (Spiking) | 20,996 | Yes | 100.0% | 55.8% | 25.3% | 100.0% | 100.0% | 100.0% | 0.0% | 3 / 6 |
| `MLP_2Layer` (Pooled‡) | 4,740 | Yes | 100.0% | 100.0%‡ | 26.8% | 100.0% | 100.0% | 100.0% | 0.0% | 4 / 6‡ |
| `LinearRidge` (Pooled‡) | 132 | Yes | 100.0% | 100.0%‡ | 25.0% | 24.3% | 100.0% | 100.0% | 0.0% | 3 / 6‡ |
| `Hilbertbrane_Mini` | 6,336 syn | Yes | 24.5% | 24.7% | 23.3% | 26.2% | 31.3% | 25.8% | 25.3% | 0 / 6 |
| `Chance` | 0 | — | 24.5% | 23.3% | 26.8% | 23.8% | 24.3% | 26.0% | 25.3% | 0 / 6 |
| **Ablation:** `-Hopfield` | 20,996 | Yes | 100.0% | 100.0% | **24.3%** ↓ | 100.0% | 100.0% | 100.0% | 100.0% | 5 / 6 |
| **Ablation:** `-MultiTS` | 21,012 | Yes | 100.0% | **50.7%** ↓ | 97.7% | 100.0% | 100.0% | 100.0% | 100.0% | 5 / 6 |
| **Ablation:** `-XdG` | 21,012 | Yes | 100.0% | 100.0% | 87.3% | 100.0% | 100.0% | **71.3%** ↓ | **33.8%** ↓ | 5 / 6 |
| **Ablation:** `-Cons` | 21,012 | Yes | 100.0% | 100.0% | 86.8% | 100.0% | 100.0% | 100.0% | 100.0%† | 6 / 6 |

- \* Per-seed `T3` for `Tilebrane_CMS`: `[76.0%, 97.5%, 87.0%]` (mean `86.8%`, sample std `10.75%`, pop std `8.78%`; seed `301` was below `80%`, see `ADV-06`). Notice `-MultiTS` reached `97.7%` on `T3` because disabling slow LRU recurrence reduced interference between `W_out h(T)` and `W_mem r_mem`.
- † `T6-RetA = 100.0%` holds even in `-Cons` because `v0.1.0` uses disjoint `50/50` XdG masks (`m₀·m₁ = 0`); see `ADV-02`.
- ‡ `LinearRidge` and `MLP_2Layer` received non-causal whole-episode `x.mean(dim=1)` pooling on `T2`; a strictly causal final-tick-only MLP scored **`27.8%`** on `T2` (documented in [`ADVERSARIAL-AUDIT.md`](ADVERSARIAL-AUDIT.md)).

<p align="center">
  <img src="plots/02_stage_d_6task_heatmap.png" alt="Stage D Confirmation 6-Task Heatmap" width="96%" />
</p>

<p align="center">
  <img src="plots/03_continual_plasticity_vs_retention.png" alt="Stage D Continual Plasticity vs. Retention and Ablations" width="96%" />
</p>

---

## Stage E: Physical Dual-Grayskull Experiments

All hardware measurements were collected on our physical dual-Grayskull workstation (**Device 0:** Grayskull `e150`, 108 Tensix cores, 1200 MHz, 8 GB LPDDR4, PCIe Gen4 ×16; **Device 1:** Grayskull `e75`, 88 Tensix cores, 1000 MHz, 8 GB LPDDR4, PCIe Gen3 ×4; `tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`, active `72 °C` soft / `75 °C` hard thermal guard).

<p align="center">
  <img src="diagrams/03_host_vs_device_execution_map.png" alt="Stage E Honest Host vs. Device Execution Map" width="100%" />
</p>

### E1 — Native Tile Primitive Microbenchmarks ([`results/stage_e_grayskull.json`](results/stage_e_grayskull.json))

| Kernel Primitive (`bf16` / `HiFi2`) | `e150` (108 cores) | `e75` (88 cores) | Invoked TT-Metal Kernel Source (`hardware/tt_metal_kernels/`) |
|---|---:|---:|---|
| `matmul(64×1024×1024)` (LRU recurrence) | **`35.3 µs`** | `43.6 µs` | [`bmm_large_block_zm_fused_bias_activation.cpp`](hardware/tt_metal_kernels/bmm_large_block_zm_fused_bias_activation.cpp) |
| `outer_product(1024×64×1024)` (DFA-eprop update) | **`73.1 µs`** | `85.8 µs` | [`bmm_large_block_zm_fused_bias_activation.cpp`](hardware/tt_metal_kernels/bmm_large_block_zm_fused_bias_activation.cpp) |
| `tanh(64×1024)` (SFPU activation) | **`8.1 µs`** | `8.7 µs` | [`eltwise_sfpu.cpp`](hardware/tt_metal_kernels/eltwise_sfpu.cpp) |
| `mul/add(64×1024)` (LRU state & trace decay) | **`11.6 µs`** | `11.8 µs` | [`eltwise_binary_kernel.cpp`](hardware/tt_metal_kernels/eltwise_binary_kernel.cpp) |
| `softmax(64×32)` (Hopfield attention) | **`12.7 µs`** | `14.1 µs` | [`softmax.cpp`](hardware/tt_metal_kernels/softmax.cpp) |

### E2 — Numerical Agreement vs. CPU FP32 Reference ([`results/stage_e_grayskull.json`](results/stage_e_grayskull.json))

- Forward logits Pearson correlation (`D ∈ {128, 512, 1024}`): **`PCC = 0.9976–0.99996`**
- Fast Hopfield readout correlation: **`PCC = 0.99990`**
- Top-1 motor decision agreement vs. CPU FP32: **`100.0%`** (identical on both `e150` and `e75`; note `ADV-05`: `g_in`/`g_rec` gradient PCC was not checked in `v0.1.0`).

### E3 — Scaling Sweep & Resident Device-DRAM vs. Host-Stepped Comparison

| Width `D` (`M` cols) | Total State | CPU FP32 (ms/ep) | `e150` Resident DRAM (ms/ep) | `e150` vs. CPU | `e150` Host-Stepped (ms/ep) | PCIe Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| `128` (`4`) | `0.15 MB` | `0.87 ms` | `2.60 ms` | `0.34×` (dispatch floor) | `5.32 ms` | `1.8×` |
| `512` (`16`) | `1.19 MB` | `4.77 ms` | **`2.59 ms`** | **`1.84×`** | `6.14 ms` | `7.5×` |
| `1024` (`32`) | `4.38 MB` | `14.08 ms` | **`3.21 ms`** | **`4.38×`** | `8.98 ms` | `22.6×` |
| `2048` (`64`) | `16.88 MB` | `50.95 ms` | **`5.97 ms`** | **`8.53×`** | `23.51 ms` | `60.2×` |
| **`4096` (`128`)** | **`66.75 MB`** | **`195.09 ms`** | **`16.28 ms`** | **`11.98×`** | **`84.71 ms`** | **`241×` (`68 KB` vs `16,384 KB`)** |

*Note `ADV-05`: Dual-card E3 aggregate numbers (`1.15–1.27×`) omitted `W_out` and weight subtraction in the dual helper and are excluded from headline claims until fixed in `REV-05`.*

### E4 — Live Hybrid Device-DRAM Training on Physical Grayskull (`e150` + `e75`)

| Task (`D = 128`, `bf16` SGD) | `e150` Test Acc | `e150` Wall Time | `e75` Test Acc | `e75` Wall Time | NaN / Inf | Peak Temp (`e150` / `e75`) |
|---|---:|---:|---:|---:|:---:|:---:|
| `T1` 4-Class Stimulus | **100.0%** | `1.45 s` | **100.0%** | `1.65 s` | `0` | `35.5 °C` / `43.7 °C` |
| `T4` Context-Dependent Action | **100.0%** | `2.27 s` | **100.0%** | `2.65 s` | `0` | `35.5 °C` / `43.7 °C` |
| `T6` Zero-Replay Continual (`B` / `RetA`) | **100.0% / 100.0%** | `2.82 s` | **100.0% / 100.0%** | `3.15 s` | `0` | `35.5 °C` / `43.7 °C` |

*Honesty note (`ADV-03`): Weights and traces remain resident in Device DRAM across all 558 live steps, while `softmax`, `δ`, and `_context_gate` execute on Host CPU each step. Moving those 3 ops onto Grayskull and pinning state in `L1_SHARDED` SRAM is explicitly deferred to `REV-03` (`v0.2.0`).*

<p align="center">
  <img src="plots/04_stage_e_grayskull_scaling.png" alt="Stage E Grayskull Hardware Scaling and Telemetry" width="96%" />
</p>

---

## Quick Start & Reproduction

Full step-by-step instructions (including legacy Grayskull `tt-metal v0.55.0` + `SFPI v6.0.0` recovery) live in [`REPRODUCE.md`](REPRODUCE.md).

### 1. CPU-Only Reproduction (No Accelerator Required)

```bash
git clone https://github.com/danindiana/tilebrane.git
cd tilebrane

# Recommended: isolated venv with PyTorch 2.2.1+cpu, NumPy <2, Matplotlib, Pytest
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.1+cpu
pip install "numpy<2" matplotlib==3.7.1 pytest==7.2.2

# Single-threaded BLAS avoids OpenBLAS 16-thread contention on sparse 1x512 matmuls
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Verify frozen unit tests (7/7 passing)
python3 -m pytest tests/test_suite.py -v

# 2. Verify SHA-256 package integrity
python3 -c '
import hashlib, json
files = json.load(open("SHA256-MANIFEST.json"))["files"]
bad = [p for p, info in files.items() if hashlib.sha256(open(p,"rb").read()).hexdigest() != info["sha256"]]
print(f"Verified {len(files) - len(bad)}/{len(files)} files, mismatches={len(bad)}")
assert not bad
'

# 3. Run full CPU-only reproduction (unit tests + Stage A + Stage D + checkpoints + plots)
./repro_cpu.sh

# Or run individual stages manually:
python3 -u src/run_stage_a_discriminating.py            # Stage A (D-H01..D-H10, ~5 min)
python3 -u src/run_stage_d_benchmark.py --split confirm # Stage D confirmation [301..303] (~8 min)
python3 src/plot_research_results.py                    # Empirical plots (plots/01..04)
python3 scripts/generate_diagrams.py                    # Architecture diagrams (diagrams/01..04)
```

### 2. Inspect a Frozen Seed-`301` Checkpoint Directly

```python
import sys, torch
sys.path.insert(0, "src")
from models import TilebraneCMSModel, TilebraneConfig
from tasks import make_t1_classification

ckpt = torch.load("checkpoints/tilebrane_cms_T1_seed301.pt", map_location="cpu")
model = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))
for k in ("W_in", "W_rec", "W_out", "b_out", "W_mem_out", "B_dfa", "lam", "gamma"):
    setattr(model, k, ckpt[k])

_, test_split = make_t1_classification(seed=301)
print(f"Reloaded T1 test_acc={model.evaluate(test_split):.4f} (saved={ckpt['test_acc']:.4f})")
```

### 3. Physical Tenstorrent Grayskull Reproduction (`e150` / `e75`, `tt-metal v0.55.0`)

```bash
# Point TT_ENV_SH to your built tt-metal v0.55.0 env.sh (see hardware/BUILD-INSTRUCTIONS.md)
TT_ENV_SH=/path/to/tt-metal-env.sh ./repro_grayskull.sh
```

---

## Repository Map

```text
tilebrane/ (TILEBRANE-CMS-v0.1.0)
├── README.md                          # This file
├── REPRODUCE.md                       # Complete CPU-only & physical Grayskull reproduction runbook
├── ADVERSARIAL-AUDIT.md               # Self-attack audit documenting ADV-01..ADV-07 & REV-01..REV-07
├── DATA-AND-SIGNAL-PROVENANCE.md      # Exact origin & availability of every input, key, value, context & error signal
├── HOST-VS-DEVICE-EXECUTION.md        # Line-by-line Host CPU vs. Device DRAM vs. Tensix L1 execution audit
├── BASELINE-ACCOUNTING.md             # Parameter counts, memory, training budget & supervision table for all models
├── SEEDS.json                         # Frozen dev / validation / untouched confirmation seed registry
├── SHA256-MANIFEST.json               # Full cryptographic integrity manifest
├── repro_cpu.sh                       # One-command CPU-only reproduction script
├── repro_grayskull.sh                 # One-command physical dual-Grayskull reproduction script
├── assets/
│   └── logo.png                       # Custom TILEBRANE 16:9 hero banner
├── diagrams/                          # High-DPI architecture, diagnosis, execution & roadmap diagrams + Mermaid
│   ├── README.md
│   ├── 01_tilebrane_cms_architecture.png
│   ├── 02_seven_bottleneck_diagnosis.png
│   ├── 03_host_vs_device_execution_map.png
│   └── 04_v010_to_v020_roadmap.png
├── scripts/
│   ├── export_frozen_checkpoints_and_metrics.py  # Read-only checkpoint & accounting exporter
│   └── generate_diagrams.py                      # Reproducible generator for diagrams/*.png
├── src/                               # FROZEN v0.1.0 source code (byte-for-byte identical to Stage A-E runs)
│   ├── tasks.py                       # 6 synthetic sensorimotor/memory/continual tasks (T1..T6)
│   ├── hilbertbrane_mini.py           # 512-neuron sparse 3D Hilbert-lattice LIF diagnostic model
│   ├── models.py                      # TilebraneCMSModel, EPropALIFModel, BPTTGRUModel (+EWC), MLP, Ridge
│   ├── run_stage_a_discriminating.py  # D-H01..D-H10 discriminating micro-experiments
│   ├── run_stage_d_benchmark.py       # Multi-seed validation [201..203] & confirmation [301..303] + 4 ablations
│   ├── run_stage_e_grayskull.py       # Physical Grayskull E1..E4 ttnn kernels, telemetry & thermal guard
│   └── plot_research_results.py       # Reproducible generator for plots/01..04
├── tests/
│   └── test_suite.py                  # 7/7 frozen unit & task-contract tests
├── checkpoints/                       # 10 trained seed-301 checkpoints + CHECKPOINT-INDEX.json
├── docs/                              # Full Stages A-E research deliverables (RESEARCH-LOG..FINAL-REPORT)
├── hardware/                          # Legacy Grayskull build guide, sanitized device descriptors, 5 C++ kernels
│   ├── BUILD-INSTRUCTIONS.md
│   ├── DEPENDENCIES.txt
│   ├── DEVICE-DESCRIPTORS.json
│   ├── env.sh / setup.sh / verify_hardware.py
│   ├── patches/tt-metal-v0.55.0-sfpi-guard.patch
│   ├── stress_tests_readonly/telemetry.py
│   └── tt_metal_kernels/              # 5 invoked tt-metal v0.55.0 C++ Tensix kernels (FPU/SFPU/softmax/transpose)
├── logs/                              # Verified unit test, checkpoint reload & benchmark summary logs
├── results/                           # Raw JSON/CSV experimental outputs (Stage A, D, E + baseline accounting)
└── plots/                             # 4 empirical result figures (01..04)
```

---

## `v0.2.0` Revision Roadmap

Every defect surfaced in [`ADVERSARIAL-AUDIT.md`](ADVERSARIAL-AUDIT.md) maps to a concrete, falsifiable revision experiment for the next non-frozen branch (`v0.2.0`):

<p align="center">
  <img src="diagrams/04_v010_to_v020_roadmap.png" alt="v0.1.0 Adversarial Audit to v0.2.0 Roadmap" width="100%" />
</p>

1. **`REV-01` (Fixes `ADV-01`):** Apply random orthogonal input rotation $Q \in O(32)$ and replace hardcoded channel slices with learned projections $P_K, P_Q, P_V$ and learned write/context gates.
2. **`REV-02` (Fixes `ADV-02`):** Add `BPTT_GRU + XdG` and `EProp_ALIF + XdG` matched controls; scale continual learning to `8–16` overlapping (`25–50%` shared neurons) and implicit/inferred contexts so online consolidation (`Ω`) is genuinely stress-tested.
3. **`REV-03` (Fixes `ADV-03`):** Pre-load episode batches into device memory, move `softmax`, `δ`, and context gating onto Grayskull (`ttnn.softmax` + on-device one-hot subtraction), implement on-device RMSprop, and benchmark `L1_SHARDED` SRAM vs. `DRAM` residency.
4. **`REV-04` (Fixes `ADV-04`):** Equalize training budgets and optimizers across all learners, enforce strictly causal baselines on `T2`, and sweep EWC $\lambda$ / Fisher normalization.
5. **`REV-05` (Fixes `ADV-05`):** Unify solo and dual `E3` via a shared `_enqueue_episode()` path, add `g_in`/`g_rec` gradient PCC checks to `E2`, and implement fused on-device `T3` Hopfield execution.
6. **`REV-06` & `REV-07` (Fixes `ADV-06`, `ADV-07`):** Design non-saturated harder cognitive tasks (longer delays, distractors, multi-slot associative recall), learn an explicit `h / r_mem` fusion gate to stabilize `T3`, and evaluate on fresh untouched 5-seed confirmation `[501..505]`.

---

## Related Repository

- Legacy Tenstorrent Grayskull build environment, recovered `SFPI v6.0.0`, 15 audited stress tests (`v1.0.0`, `63/63` tests), and initial research workspace: [`danindiana/tenstorrent-grayskull-build-env`](https://github.com/danindiana/tenstorrent-grayskull-build-env).

## Citation

If you reproduce or build upon `TILEBRANE-CMS-v0.1.0` or its adversarial audit methodology, please cite:

```bibtex
@misc{tilebrane_cms_v010,
  title  = {Tilebrane-CMS v0.1.0: Tile-Native Cortical Microcolumn Substrate, Dual Tenstorrent Grayskull Verification, and Adversarial Self-Audit},
  author = {Tilebrane Research},
  year   = {2026},
  url    = {https://github.com/danindiana/tilebrane},
  note   = {Frozen independent reproduction release v0.1.0}
}
```
