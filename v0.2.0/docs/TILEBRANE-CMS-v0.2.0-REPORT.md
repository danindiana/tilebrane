# TILEBRANE-CMS v0.2.0 — Independent Review Revision Report

**Date:** 2026-12-10  
**`v0.1.0` Preservation:** ``..` (`TILEBRANE-CMS-v0.1.0`)` (`commit 06e0035`, tag `v0.1.0`) is **100% untouched** (`git status` clean, zero modified files).  
**Seed Families (`SEEDS-v0.2.0.json`, zero overlap with `v0.1.0`):**
- `dev`: `[401, 402, 403]` — Phase 1 discriminating experiments (`ADV-08`..`ADV-13`) & sanity checks
- `validation`: `[501, 502, 503]` — Model selection & protocol freeze
- `hardware`: `[601, 602, 603]` — Physical dual-Grayskull (`e150` + `e75`) experiments (`E1`–`E4`)
- `confirmation`: `[701, 702, 703, 704, 705]` — **Single untouched 5-seed final evaluation**

---

## Executive Summary of New Findings & Audit Resolutions

Every item from the Independent Review Addendum (`ADV-08`–`ADV-13` + both audit corrections) and the original `v0.1.0` adversarial audit (`REV-01`–`REV-07`) was investigated first via small, isolated discriminating micro-experiments, then integrated into **`TilebraneCMSv020`** and evaluated on untouched 5-seed confirmation (`[701..705]`) and physical dual-Grayskull silicon (`[601..603]`):

1. **`ADV-08` (Synaptic Sign Preservation — Dale × Fan-In Interaction):**
   - Under strict Dale sign preservation (`0` violations) and preserved incoming L1 weight budget, the Double Lock **still holds** (`k = 3`: `SR = 20%`, `MD = 26%`, `DFA = 26%`, `Rnd = 21%` → `k = 128`: `MD = 100%`, `DFA = 100%`, `Rnd = 28%`).
   - **New finding missed in `v0.1.0`:** At intermediate fan-in (`k = 9, 32`), strict Dale sign preservation **reduces** accuracy by **`12–22 pp`** relative to free-signed weights (`k = 9`: `46%` vs `68%`; `k = 32`: `84%` vs `96%`), disappearing once fan-in reaches `k ≥ 128` where the E/I pool spans both signs without sign flips.
2. **`ADV-09` (Actual Microcolumn Topology — Block-Sparse Beats Dense by `+51.8 pp` on `T2b_dist`):**
   - At matched parameter & communication budgets (`24,576` recurrent params, `512` floats/tick inter-column traffic), **`hilbert_3d_intercol`** (`M = 8` microcolumns × `32` channels) outperforms **`dense_full`** (`65,536` params, `1,792` floats/tick) across `T2` (`84.4%` vs `32.1%`), `T2b_dist`, and `T4` (`99.5%` vs `46.7%`).
   - On untouched 5-seed confirmation (`[701..705]`), replacing block-sparse microcolumns (`Tilebrane_v020`) with dense recurrence (`v020_DenseRec`, `2.67×` more recurrent params) collapses `T2b_dist` from **`86.2%` (`4/5` seeds)** to **`34.4%` (`0/5` seeds, `-51.8 pp`)** because dense global mixing smears fast distractors directly into slow memory columns.
   - **Hardware caveat (`E1`):** On Grayskull at small `D = 256`, batched `8×32×32` block-diagonal matmul (`26.8 µs`) is currently `1.9×` slower than a single dense `256×256` matmul (`14.1 µs`) due to kernel dispatch overhead; block-sparse hardware acceleration requires fused/larger-`D` block-sparse kernels.
3. **`ADV-10` (Strictly Streaming Bounded-State Associative Memory — `128`-Float State):**
   - Enforcing strict tick-by-tick causality (`step(x_t, state) -> (logits_t, next_state)`, verified by unit test against future-tick perturbation!) and `128`-float matched state reveals a clean **overflow crossover**:
     - `StreamingLinearHebbian` excels on low-load rotated 4-pair recall (`83.2%`), **but degrades under capacity overflow (`53.5%` on 6 pairs)** due to linear superposition crosstalk.
     - Bounded-slot `StreamingHopfield (FIFO / SimOW)` maintains **`84.4%–85.2%` under capacity overflow (`+31.7 pp` over Hebbian, `+42.6 pp` over `BPTT_GRU`)**.
   - In `Tilebrane_v020`, a rotation-equivariant bounded circular FIFO slot buffer (`K = 6` slots, **zero hardcoded channel indices**, zero BPTT) solves rotated streaming `T3_stream` at **`92.9 ± 1.3%` (`5/5` confirmation seeds)** vs. `26.3%` for `BPTT_GRU_XdG` and `26.8%` for `EProp_ALIF_XdG`.
4. **`ADV-11` (Exact Numerical Semantics — Exact Integer Q12 vs. BF16 vs. FP32):**
   - At the critical mid-range learning rate (`η = 5×10⁻³`), `exact_q12_rne` (`88.7%`) and `exact_q12_stochastic` (`88.7%`) closely track `FP32` (`89.8%`), whereas **`exact_q12_trunc` drops `-14.4 pp` (`75.4%`)** and **native `BF16` drops `-15.2 pp` (`74.6%`, `79%` stall rate)** because BF16's 7-bit mantissa has a coarser ULP near `|w| ≈ 0.25` than Q12's `2⁻¹²`. At `η = 5×10⁻⁴`, `exact_q12_stochastic` (`29.6%`) is the only quantized regime tracking `FP32` (`29.8%`).
5. **`ADV-12` (True 3D Hilbert vs. Morton Geometry Decomposition on $N = 512 = 8^3$):**
   - Exact Skilling 3D Hilbert curve achieves **`100.0%` unit steps (`max L1 = 1.0`)**, whereas `v0.1.0`'s Morton curve has only **`50.1%` unit steps (`max L1 = 15.0`)**.
   - Decoupling graph topology from partitioning proves: (a) on `curve_1d_local` graphs, true 3D Hilbert cuts physical hop-weighted traffic by **`2.54×` vs. Morton (`1.67 KB` vs. `4.25 KB/tick`)** at identical `5.5%` cut fraction; (b) on `spatial_3d_knn` graphs with `P = 8` octants, Hilbert and Morton both achieve `19.8%` cut (`3.17 KB/tick`) vs. `52.1%` for row-major grid and `87.7%` for random; (c) Erdős–Rényi random graphs improve late decoding (`44.5%` vs. `29.2%`) at **`19.1×` higher physical communication (`60.6 KB/tick`)**.
6. **`ADV-13` (True Recurrent Lateral Inhibition vs. Common-Mode Normalization):**
   - Common-mode subtraction and division yield **`0.00%` argmax flips** (mathematically order-preserving).
   - True recurrent lateral inhibition flips **`8.20%`** of static logits (with realistic inhibitory asymmetry) and **`22.0%`** of decisions relative to a linear integrator on distractor Poisson trains, beating final-tick readout by **`+24.1 pp`** (`43.0%` vs `18.9%`) while honestly exhibiting a premature-commitment trade-off vs. unconstrained cumulative sum (`45.8%`).
7. **Both Audit Corrections Verified:**
   - **Correction 1 (`Q_train` vs. `Q_OOD`):** Retraining under common orthogonal $Q_{\text{train}} \in O(32)$ yields `99.9%` (`Tilebrane_v020`), `99.9%` (`BPTT_GRU_XdG`), and `99.3%` (`EProp_ALIF_XdG`), while evaluating unchanged models under unseen $Q_{\text{OOD}}$ drops **every** model to chance (`24.3%–29.0%`).
   - **Correction 2 (Causal Running-Average Baseline Retained):** `CausalAvg_Linear` (`95.7%`, `5/5`) and `CausalAvg_MLP` (`94.2%`, `5/5`) legitimately solve `T2_delay`, while exact-canceling `T2b_dist` collapses both to pure chance (`25.2%` / `26.2%`, `0/5`).
8. **Physical Dual-Grayskull Hardware (`[601..603]`, Four Metrics Strictly Separated):**
   - **`E2` Full Gradient Agreement:** `logits_pcc = 0.9969–0.9977`, `g_out_pcc = 0.9963–0.9967`, **`g_in_pcc = 0.9953–0.9958`**, **`g_rec_pcc = 0.9935–0.9938`** (identical across `e150` and `e75`).
   - **`E3` Verified Persistent `L1_MEMORY_CONFIG` SRAM Residency & Fair Solo/Dual Scaling:**
     - Actual `L1_INTERLEAVED` SRAM execution verified (`BufferType.L1`) on `e150` for `D ∈ {128, 256, 512, 1024}` consuming `0.116%` to `2.394%` of `1 MB/core` L1 (`1.135 ms` in L1 vs `1.221 ms` in DRAM at `D = 1024`; `~1.05 ms` Python host dispatch floor below `D = 512`).
     - Shared `_enqueue_episode()` solo vs. dual scaling (zero omitted ops!) reaches **`1.66× e150` (`89.8%` scaling efficiency, `564.3 ep/s`) at `D = 2048`**, while honestly showing host-dispatch saturation at `D = 512` (`1.00×`, `60.8%`).
   - **`E4` True Zero-PCIe-Roundtrip On-Device Training:** Dataset preloaded once; `softmax`, `δ`, DFA broadcast, outer-product gradients, and `bf16` weight updates run 100% on Grayskull with **`0 bytes/step` inner-loop PCIe traffic** — achieving **`100.0 ± 0.0%` (`3/3` seeds `[601..603]`)** on `T1_rot` and `T4_ctx_rot` in **`1.06 ms/step` (`e150` L1 SRAM)**, **`1.07 ms/step` (`e150` DRAM)**, and **`1.47 ms/step` (`e75` DRAM)**, `0` NaN/Inf, peak `33.92 °C` (`e150`) / `42.30 °C` (`e75`).

---

## Untouched 5-Seed Confirmation Results (`[701, 702, 703, 704, 705]`)

Raw data: [`results/v020_benchmark_confirm.json`](../results/v020_benchmark_confirm.json).  
Both **aggregate criteria** (`mean ± sample std`) and **per-seed pass counts** (`k/5`) are reported separately as required:

| Model / Variant | `T1_rot` (OOD) | `T2_delay` | `T2b_dist` | `T3_stream` | `T4_ctx` | `T5_adapt` | `T6_overlap` New / Ret | Agg Pass | All-7 Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`Tilebrane_v020`** | **99.9±0.2%** (25.8%) [5/5] | **100.0±0.0%** [5/5] | **86.2±19.1%** [4/5]* | **92.9±1.3%** [5/5] | **100.0±0.0%** [5/5] | **99.6±0.2%** [5/5] | **100.0 / 100.0%** [5/5] | **7 / 7** | **4 / 5** |
| `v020_no_StreamMem` | 99.8% (24.0%) [5/5] | 100.0% [5/5] | 87.0% [4/5] | **26.5%** ↓ [0/5] | 100.0% [5/5] | 99.8% [5/5] | 100.0 / 100.0% [5/5] | 6 / 7 | 0 / 5 |
| `v020_no_MultiTS` | 99.9% (23.3%) [5/5] | **66.3%** ↓ [0/5] | **66.6%** ↓ [0/5] | 92.7% [5/5] | 100.0% [5/5] | 99.5% [5/5] | 100.0 / 100.0% [5/5] | 5 / 7 | 0 / 5 |
| `v020_no_XdG` | 100.0% (24.8%) [5/5] | 99.6% [5/5] | **66.2%** ↓ [1/5] | 91.9% [5/5] | 99.6% [5/5] | 99.4% [5/5] | 93.8 / **19.9%** ↓ [0/5] | 5 / 7 | 0 / 5 |
| `v020_no_Cons` | 99.9% (25.8%) [5/5] | 100.0% [5/5] | 86.2% [4/5] | 92.9% [5/5] | 100.0% [5/5] | 99.6% [5/5] | 100.0 / **90.6%** ↓ [5/5] | 7 / 7 | 4 / 5 |
| `v020_DenseRec` | 99.7% (24.3%) [5/5] | 99.9% [5/5] | **34.4%** ↓ [0/5] | 92.7% [5/5] | 99.9% [5/5] | 97.8% [5/5] | 99.9 / 99.9% [5/5] | 6 / 7 | 0 / 5 |
| `BPTT_GRU` | 100.0% (26.5%) [5/5] | 99.9% [5/5] | 100.0% [5/5] | 26.6% [0/5] | 99.7% [5/5] | 100.0% [5/5] | 100.0 / 14.3% [0/5] | 5 / 7 | 0 / 5 |
| `BPTT_GRU_EWC` | 100.0% (26.5%) [5/5] | 99.9% [5/5] | 100.0% [5/5] | 26.6% [0/5] | 99.7% [5/5] | 100.0% [5/5] | 100.0 / 14.5% [0/5] | 5 / 7 | 0 / 5 |
| `BPTT_GRU_XdG` | 99.9% (27.6%) [5/5] | 100.0% [5/5] | 94.8% [4/5] | 26.3% [0/5] | 100.0% [5/5] | 100.0% [5/5] | 100.0 / **96.6%** [5/5] | 6 / 7 | 0 / 5 |
| `EProp_ALIF` | 99.4% (28.2%) [5/5] | 100.0% [5/5] | 51.3% [0/5] | 26.1% [0/5] | 99.7% [5/5] | 99.6% [5/5] | 99.8 / 19.0% [0/5] | 4 / 7 | 0 / 5 |
| `EProp_ALIF_XdG` | 99.3% (29.0%) [5/5] | 100.0% [5/5] | 46.8% [0/5] | 26.8% [0/5] | 99.9% [5/5] | 99.7% [5/5] | 100.0 / **83.5%** [4/5] | 4 / 7 | 0 / 5 |
| `CausalAvg_Linear` | 99.9% (28.8%) [5/5] | **95.7%** [5/5] | **25.2%** [0/5] | 27.0% [0/5] | 49.8% [0/5] | 99.9% [5/5] | 100.0 / 14.3% [0/5] | 3 / 7 | 0 / 5 |
| `CausalAvg_MLP` | 99.7% (26.4%) [5/5] | **94.2%** [5/5] | **26.2%** [0/5] | 24.4% [0/5] | 99.8% [5/5] | 99.2% [5/5] | 100.0 / 20.6% [0/5] | 3 / 7 | 0 / 5 |

*\*Per-seed `Tilebrane_v020` on `T2b_dist`: `[53.1%, 99.0%, 89.1%, 99.5%, 90.1%]` (`4/5` pass `≥ 80%`; seed `701` fell to `53.1%`, while `BPTT_GRU_XdG` also had 1 seed dip to `74.0%`: `[74.0%, 100.0%, 100.0%, 100.0%, 100.0%]`).*

### Key Scientific Takeaways from `v0.2.0` Confirmation
- **Honest Continual Learning Attribution (`ADV-02`):** Once given matched per-tick overlapping XdG gating, `BPTT_GRU_XdG` also achieves `96.6%` 8-context retention and `EProp_ALIF_XdG` achieves `83.5%`. On overlapping contexts (`~25%` pairwise neuron sharing), online consolidation (`Ω`) genuinely provides **`+9.4 pp` retention (`90.6% → 100.0%`)**, closing the `v0.1.0` disjoint-mask loophole.
- **Why Block-Sparse Microcolumns Matter (`ADV-09`):** `Tilebrane_v020` (`hilbert_3d_intercol`) outperforms `v020_DenseRec` by **`+51.8 pp` on `T2b_dist` (`86.2%` vs. `34.4%`)** with `2.67×` fewer recurrent parameters.
- **Open Limitations Remaining for `v0.3.0`:**
  1. Seed `701` variance on `T2b_dist` (`53.1%` vs. `89.1–99.5%` on seeds `702–705`) reflects the absence of a multiplicative input gate in linear-state LRU.
  2. `E4` on Grayskull used plain `bf16` SGD without on-device RMSprop or on-device streaming Hopfield `T3` fusion, and small-`D` latency remains bounded by the `~1.05 ms` Python host op-dispatch floor (motivating C++ trace-capture / fused multi-tick kernels in `v0.3.0`).
  3. `BPTT_GRU_EWC` still struggled on 8-context label-permutation interference (`14.5%`) because diagonal Fisher penalty without context-specific readout subspaces cannot prevent conflicting output-head permutations.

---

## Empirical Figures

- [`plots/01_adv08_adv11_adv13_discriminating.png`](../plots/01_adv08_adv11_adv13_discriminating.png)
- [`plots/02_adv09_adv10_adv12_topology_memory_geometry.png`](../plots/02_adv09_adv10_adv12_topology_memory_geometry.png)
- [`plots/03_v020_confirmation_heatmap.png`](../plots/03_v020_confirmation_heatmap.png)
- [`plots/04_v020_grayskull_l1_dual_e4.png`](../plots/04_v020_grayskull_l1_dual_e4.png)
