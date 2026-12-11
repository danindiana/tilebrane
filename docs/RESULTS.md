# Complete Experimental Results — Positive & Negative Findings (`RESULTS.md`)

All experiments were executed strictly under the frozen protocols in [`EXPERIMENTS.md`](EXPERIMENTS.md). Validation seeds `[201, 202, 203]` were used for Stage A discriminating experiments and Stage D validation; final Stage D benchmark comparisons use **untouched confirmation seeds `[301, 302, 303]`** executed once with frozen hyperparameters. Raw JSON/CSV logs reside in `results/`.

---

## 1. Stage A — Discriminating Hypothesis Tests (`D-H01`–`D-H10`, Seeds `[201, 202, 203]`)

![Stage A Discriminating Diagnostics](plots/01_stage_a_diagnostics.png)

| Test | Hypothesis | Key Quantitative Measurement (Mean ± Std) | Verdict |
|---|---|---|---|
| `D-H01` | **H01** — Scalar 3-factor SNR collapse | Untrained `27.5%`, Shuffled 3F `27.5%`, True Scalar 3F `28.5% ± 6.1%` vs. Motor Vector Delta **`83.8% ± 9.7%`** (+55.3 pp) & DFA Broadcast **`87.5% ± 4.4%`** (+60.0 pp) on the exact same spiking graph | **STRONGLY CONFIRMED** |
| `D-H02` | **H02** — Low motor fan-in & unaligned readout | Fixed constant-weight-sum motor action stays `26.5%–33.2%` across `k=3..384` (reproducing Obs. 6 & 9!). Trained motor delta rises monotonically: `k=3: 38.2% → k=6: 42.0% → k=9: 55.3% → k=32: 85.3% → k=128: 96.8% → k=384: 98.8%` | **STRONGLY CONFIRMED** *(Double-Lock with H01!)* |
| `D-H03` | **H03** — Q12 fixed-point dead-zone stall | At `η=1e-4` and `5e-4`, Q12-det truncates **`100.0%`** and **`87.7%`** of updates to zero (BF16: `99.8%` / `72.5%`). **However**, at `η=0.01` (`86.8%` vs `87.3%` FP32) and `η=0.05` (`94.0%` vs `94.0%` FP32), Q12-det matches FP32 | **PARTIALLY CONFIRMED** *(Regime-dependent secondary hazard; NOT dominant when η ≥ 0.01)* |
| `D-H04` | **H04** — Subcritical leak fading memory | On `Hilbertbrane-Mini`, $\tau=16$ decoding collapses to `55.3%` ($\lambda=0.70$) / `52.4%` ($\lambda=0.85$) and `29.1–38.2%` at $\tau=24$. Raising $\lambda \to 0.985$ lifts $\tau=16$ to `66.9%` (+11.6 pp); `Tilebrane` multi-timescale LRU holds **`100.0%`** at all $\tau \le 24$ | **STRONGLY CONFIRMED** |
| `D-H05` | **H05** — Weak nonlinear context mixing | Frozen `Hilbertbrane-Mini` linear probe scores `100.0%` on T1 but drops to **`76.2% ± 2.7%`** on T4 context XOR (below 85% threshold), vs. `100.0%` for `Tilebrane` microcolumns | **CONFIRMED** |
| `D-H06` | **H06** — Delay dispersion hurts learning | In `EProp-ALIF` (T2 delay=12): `d=1` (`87.8%`) < `d∈{1..8} unaware` (**`91.2%`**) < `d∈{1..8} aware` (**`93.2%`**). Heterogeneous 1–8 tick delays **helped** memory by acting as a physical delay line (+5.4 pp)! | **FALSIFIED** *(Negative result: delays are an asset, not a bug!)* |
| `D-H07` | **H07** — Missing fast associative memory | On T3 partial-cue recall (distractors `0, 4, 12`): `EProp-ALIF` (`24.3%, 26.7%, 29.0%`) and `Tilebrane (-Hopfield)` (`25.0%, 21.7%, 21.0%`) sit at chance; `Tilebrane (+Hopfield)` achieves **`75.8%, 87.5%, 97.8%`** | **STRONGLY CONFIRMED** |
| `D-H08` | **H08** — Stability-plasticity interference | On T6 (zero replay): `BPTT-GRU` (`0.0%` ret), `BPTT-GRU+EWC` (`0.0%` ret), `Tilebrane (-XdG,-Cons)` (`0.0%` ret) all suffer 100% catastrophic forgetting; `Tilebrane_full` achieves **`100.0%` Task B & `100.0%` Task A retention (`0.0%` forgetting)** | **STRONGLY CONFIRMED** |
| `D-H09` | **H09** — Motor WTA rescues noisy pools | Under Poisson noise (`bg=5..15`, signal `+0.5`): `baseline_calibrated_WTA` (`30.0%`) vs. `raw_spike_argmax` (`30.4%`, `-0.4 pp`). Divisive normalization cannot recover signal buried below Poisson noise floor | **FALSIFIED** *(Negative result: SNR must be raised upstream via H01+H02)* |
| `D-H10` | **H10** — Hilbert spatial locality hurts motor | At fixed `(N=512, E, k_m=6)`, shortening path length `hilbert (3.03) → small_world (2.94) → random (2.85)` **decreased** motor linear decode `74.5% → 71.0% → 55.3%`, while fixed action stayed `22.0%–29.7%` across all topologies | **FALSIFIED** *(Negative result: Hilbert locality helps correlated clusters; fan-in + credit dominate)* |

---

## 2. Stage D — Complete 6-Task Benchmark & Ablations (Untouched Confirmation Seeds `[301, 302, 303]`)

![Stage D 6-Task Confirmation Heatmap](plots/02_stage_d_6task_heatmap.png)
![Stability-Plasticity Frontier](plots/03_continual_plasticity_vs_retention.png)

Frozen acceptance criteria (`EXPERIMENTS.md`): `T1 ≥ 90%`, `T2 ≥ 85%`, `T3 ≥ 85%`, `T4 ≥ 90%`, `T5 ≥ 85%`, `T6: both B ≥ 85% and RetA ≥ 85%`.

| Model / Variant | T1 (4-Class) | T2 (Delay-16) | T3 (Assoc-50%) | T4 (Ctx-XOR) | T5 (Reversal) | T6-B (New) | T6-RetA (Old) | T6 Forget ↓ | Criteria Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Chance` | `25.0 ± 2.9%` | `27.2 ± 2.5%` | `19.8 ± 1.0%` | `26.2 ± 1.6%` | `26.3 ± 2.5%` | `21.5 ± 3.9%` | `23.8 ± 2.1%` | — | `0 / 6` |
| `LinearRidge` *(non-causal pool)*† | `100.0 ± 0.0%` | `100.0%`† | `27.2 ± 3.3%` | `51.5 ± 1.1%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | **`0.0 ± 0.0%`** | `100.0 pp` | `3 / 6` (2 causal) |
| `MLP_2Layer` *(non-causal pool)*† | `100.0 ± 0.0%` | `100.0%`† | `22.3 ± 1.9%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | **`0.0 ± 0.0%`** | `100.0 pp` | `4 / 6` (3 causal) |
| `Hilbertbrane_Mini` *(existing)* | `24.7 ± 1.8%` | `26.0 ± 1.1%` | `23.8 ± 4.0%` | `26.2 ± 2.9%` | `23.7 ± 1.6%` | `23.3 ± 4.5%` | `31.3 ± 3.2%` | — | **`0 / 6`** |
| `BPTT_GRU` *(Cand. 1a)* | `100.0 ± 0.0%` | `100.0 ± 0.0%` | **`25.2 ± 0.5%`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `99.7 ± 0.5%` | **`0.0 ± 0.0%`** | `100.0 pp` | `4 / 6` |
| `BPTT_GRU_EWC` *(Cand. 1b)* | `100.0 ± 0.0%` | `100.0 ± 0.0%` | **`25.2 ± 0.5%`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `99.7 ± 0.5%` | **`0.0 ± 0.0%`** | `100.0 pp` | `4 / 6` |
| `EProp_ALIF` *(Cand. 2, Spiking)* | `100.0 ± 0.0%` | **`55.8 ± 11.4%`** | **`25.3 ± 2.3%`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | **`0.0 ± 0.0%`** | `100.0 pp` | `3 / 6` |
| **`Tilebrane_CMS` *(Cand. 3)*** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`86.8 ± 13.7%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`0.0 pp`** | **`6 / 6`** |
| *Ablation:* `Tilebrane_no_Hopfield` | `100.0%` | `100.0%` | **`24.3%`** (-62.5) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0 pp` | `5 / 6` |
| *Ablation:* `Tilebrane_no_XdG` | `100.0%` | `100.0%` | `86.8%` | `100.0%` | `100.0%` | **`71.3%`** | **`33.8%`** | `66.2 pp` | `5 / 6` |
| *Ablation:* `Tilebrane_no_Cons` | `100.0%` | `100.0%` | `86.8%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0 pp` | `6 / 6`‡ |
| *Ablation:* `Tilebrane_no_MultiTS` | `100.0%` | **`50.7%`** (-49.3) | `97.7%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0 pp` | `5 / 6` |

### Critical Negative Results & Methodological Notes (Section 6 Rigor)
- **†Non-Causal Pooling Caveat on `LinearRidge` / `MLP_2Layer` for T2:** Both feedforward baselines received whole-episode mean `x.mean(dim=1)` (offline non-causal pooling across all 21 ticks), which leaks `(4/21)` of the zero-mean-noise stimulus into the temporal average. An independent causal final-tick-only `MLP` control seeing only `x[:, -1, :]` scored **`27.8%`** (`[28.0%, 25.0%, 30.5%]`) on confirmation seeds `[301..303]` — confirming T2 strictly requires genuine temporal memory for causal/online architectures.
- **‡Honest Ablation Finding (`Tilebrane_no_Cons`):** On 2-context T6 with **strictly disjoint** 50/50 `XdG` microcolumn masks, `XdG` alone eliminated 100% of cross-context gradient interference, making the consolidation term redundant (`100% / 100%` without it). Conversely, without `XdG` (`Tilebrane_no_XdG`), consolidation alone could only compromise (`71.3%` B / `33.8%` RetA) because conflicting targets share the same weights. Consolidation becomes essential once context count exceeds disjoint partition capacity (overlapping subnetworks).
- **Interesting Tradeoff in `Tilebrane_no_MultiTS` on T3 (`97.7%` vs. `86.8%`):** Removing slow recurrence ($\lambda=0.78$) **improved** T3 (`86.8% → 97.7%`, reducing seed variance) while collapsing T2 (`100.0% → 50.7%`). Why? On T3, slow persistent hidden state `h(t)` carried stale encoding-tick noise into `W_out @ h(T)` that partially competed with the Hopfield readout `W_mem_out @ r_mem`, whereas fast decay cleanly cleared `h(T)` before query time! This suggests gating/resetting recurrent `h` on explicit query ticks (or decoupling memory-readout channels) as an immediate next-generation improvement.
- **BPTT-GRU & EWC Failure Modes:** Even exact BPTT (`BPTT_GRU`, 128 hidden units) failed T3 novel partial-cue recall (`25.2%`, chance) within 28 epochs because generic RNNs struggle to synthesize one-shot key-value matching without an explicit outer-product/attention primitive, and **both** `BPTT_GRU` and `BPTT_GRU_EWC` suffered **100% catastrophic forgetting** (`0.0%` RetA) on T6's conflicting-mapping continual learning without subspace gating!

---

## 3. Stage E — Physical Dual-Grayskull Hardware Results Summary (`E1`–`E4`)

![Stage E Physical Grayskull Benchmarks](plots/04_stage_e_grayskull_scaling.png)

- **Numerical Agreement (`E2`):** `logits_pcc = 0.9976–0.99996`, `hopfield_readout_pcc = 0.99990`, **`100.0%` top-1 agreement**, `0.00 pp` accuracy delta vs. independent CPU FP32 reference across `T1`–`T4` on **both** `e150` and `e75` (identical across cards).
- **Scaling & Communication (`E3`):** Crossover vs. 16-thread CPU FP32 occurs at $D = 512$ (`1.84×`); at $D = 4096$ ($M = 128$ microcolumns, `66.75 MB`), resident `e150` runs **`11.98×` faster than CPU** (`16.28 ms` vs `195.09 ms`) and cuts PCIe traffic **`241×`** (`68 KB` vs `16,384 KB/episode`) relative to host-stepped execution. Below $D=512$, Python op-dispatch latency (`~1.0–1.2 ms`) makes CPU faster (`0.43×–0.78×`).
- **Live On-Device Training (`E4`):** 100%-on-device `bfloat16 / HiFi2` `DFA-eprop` updates on physical `e150` achieved **`100.0%` on T1** (120 steps, `1.45 s`), **`100.0%` on T4** (198 steps, `2.27 s`), and **`100.0%` B / `100.0%` RetA on T6** (240 steps, `2.82 s`) with **`0` NaN/Inf events** and peak `35.5 °C` (`e150`) / `43.7 °C` (`e75`).
