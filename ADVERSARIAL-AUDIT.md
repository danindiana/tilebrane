# Independent Adversarial Audit of `TILEBRANE-CMS-v0.1.0` (`ADVERSARIAL-AUDIT.md`)

**Target Release:** `TILEBRANE-CMS-v0.1.0` (frozen unmodified from commit `f6d5736`)  
**Audit Posture:** Red-team invalidation review. Every strongest claim made in `docs/RESULTS.md`, `docs/HARDWARE-FINDINGS.md`, and `docs/FINAL-REPORT.md` is attacked for data leakage, architectural shortcuts, hidden supervision, baseline unfairness, context-mask orthogonality, confirmation-set contamination, and numerical/benchmarking inconsistencies.  
**Freeze Rule:** **ZERO defects below have been repaired in `v0.1.0`.** All findings are documented verbatim with exact file-and-line citations and paired with concrete revision experiments for a future `v0.2.0`.

---

## Executive Verdict of the Adversarial Audit

| Claim in `v0.1.0` Reports | Adversarial Verdict | Severity | Audit ID |
|---|---|---|---|
| *"Tilebrane-CMS uniquely solves T3 (associative recall) & T4/T6 (context/continual) where BPTT-GRU fails"* | **SUBSTANTIALLY UNDERMINED BY ARCHITECTURAL SHORTCUTS** — `Tilebrane-CMS` hardcodes exact task channel indices (`[0..23]`, `[24..27]`, `ch 28`, `ch 29`) and amplitude thresholds (`1.15` vs `1.2`) that no baseline receives. | **CRITICAL** | `ADV-01` |
| *"0.0 pp catastrophic forgetting on T6 proves Tilebrane's continual learning beats BPTT+EWC"* | **TRIVIALLY CONSTRUCTED BY DISJOINT MASKS** — `xdg_masks[0]` and `xdg_masks[1]` are strictly orthogonal halves (`m0 · m1 = 0`), reducing T6 to two isolated single-task networks; `BPTT-GRU` was denied `XdG`. | **CRITICAL** | `ADV-02` |
| *"100%-on-device bfloat16/HiFi2 training on physical Grayskull e150 (E4)"* | **FALSE AS STATED** — Softmax, target error `delta`, context-gate calculation, and per-batch uploads execute on **HOST CPU** with D2H+H2D PCIe round-trips every step; all tensors reside in **Device DRAM**, not persistent L1 SRAM; `E4` uses plain SGD instead of CPU's RMSprop+consolidation. | **CRITICAL** | `ADV-03` |
| *"Fair comparison against Hilbertbrane-Mini, EProp-ALIF, BPTT-GRU+EWC, and MLP baselines"* | **UNFAIR ON MULTIPLE AXES** — `Hilbertbrane-Mini` gets 12.5× fewer sample presentations; `EProp-ALIF` uses plain SGD while `Tilebrane` uses RMSprop; `BPTT-GRU+EWC` has an unswept `λ=400`; `LinearRidge`/`MLP` cheat T2 via non-causal mean pooling. | **HIGH** | `ADV-04` |
| *"Stage E E2 numerical agreement & E3 scaling (16.2× / 27.7× dual-card speedup)"* | **CONTAINS BENCHMARKING & GRADIENT-AUDIT GAPS** — `E3` dual benchmark omits `W_out` & weight-subtraction ops present in solo (producing spurious `1.15–1.27×` scaling); `E2` omits `g_in_pcc`/`g_rec_pcc` (where scalar-decay approximation diverges from CPU per-channel traces) and combines T3 Hopfield readout on CPU. | **HIGH** | `ADV-05` |
| *"Tilebrane-CMS passes T3 (86.8%) and saturates T1/T2/T4/T5/T6 at 100%"* | **CEILING SATURATION & T3 PER-SEED FAILURE + REPORTING TYPO** — Seed `301` scored **`76.0%`** on T3 (below the frozen `85%` criterion!) with non-monotonic epoch drift (`98.4%` at 20 ep in `E2` vs `76.0%` at 28 ep in Stage D); `RESULTS.md` misprinted T3 confirmation std as `13.7%` instead of actual `8.78%`; T1/T2/T4/T5/T6 are too easy (QR orthogonal prototypes saturate at 100%). | **MEDIUM-HIGH** | `ADV-06` |
| *"Confirmation seeds [301, 302, 303] were untouched"* | **PARTIAL HYGIENE VIOLATION ON SEED `301`** — `tests/test_suite.py:114` and `src/run_stage_e_grayskull.py:224,513` executed on seed `301` prior to Stage D confirmation (though no hyperparameters were changed, and `302`/`303` were untouched). | **MEDIUM** | `ADV-07` |

### What **SURVIVES** Adversarial Attack (Robust Core Findings)
Even under maximum skepticism, four findings from `v0.1.0` survive intact:
1. **Stage A `D-H01` + `D-H02` Double Lock:** On the *exact same* spiking `Hilbertbrane-Mini` graph with identical budgets, scalar 3-factor reward (`28.5%`) fails to beat shuffled reward (`27.5%`), while vector credit + adequate motor fan-in jumps to `87.5%–98.8%`. No channel shortcut is involved in `D-H01`/`D-H02`.
2. **Stage A Falsifications (`H06`, `H09`, `H10`) & `H03` Regime Nuance:** Synaptic delays (`1..8` ticks) help `EProp-ALIF` (`+5.4 pp`), WTA alone fails (`-0.4 pp`), Hilbert locality beats random rewiring at fixed `k=6`, and Q12 dead-zone is real at $\eta \le 5\times 10^{-4}$ yet benign at $\eta \ge 0.01$.
3. **Stage A `D-H04` Multi-Timescale Preservation:** Variance-normalized diagonal recurrence genuinely preserves signal over $\tau=16\text{–}24$ ticks without channel shortcuts (confirmed by `-MultiTS` collapsing T2 from `100%` to `50.7%`).
4. **Stage E `E1`/`E2`/`E3` Single-Card Hardware Compute & Residency:** Grayskull `e150` genuinely achieves `35.3 µs` `64×1024×1024` matmul, `PCC >= 0.9976` forward agreement with FP32, `11.98×` solo speedup over 16-thread CPU at $D=4096$, and `2.0–5.2×` speedup / `241×` PCIe reduction from keeping recurrent state on-device in DRAM instead of stepping across PCIe.

---

## Detailed Defect Breakdown & Proposed `v0.2.0` Revision Experiments

### `ADV-01` — Hardcoded Task-Specific Channel Shortcuts in `Tilebrane-CMS` (CRITICAL)
- **Exact Evidence:**
  - `src/models.py:308-314` (`_context_gate`): Explicitly inspects `x[:, :, 28].mean(dim=1) > 1.2` and `x[:, :, 29].mean(dim=1) > 1.2` to switch context masks.
  - `src/models.py:326-339` (`_hopfield_memory_pass`): Explicitly tests `(x[:, :, 28] > 0.5) & (x[:, :, 28] < 1.15)` for write ticks, `(x[:, :, 29] > 0.5) & (x[:, :, 29] < 1.15)` for query ticks, and hard-slices `keys = x[:, :, :24]` and `vals = x[:, :, 24:28]`.
  - **Why this invalidates naive model comparisons:** `Tilebrane-CMS` was hand-wired to the exact channel schema AND numeric amplitude conventions (`1.0` flag vs. `1.5` context cue) of `src/tasks.py`. If the input channels of `T3` or `T4`/`T6` were randomly permuted by an orthogonal matrix $Q \in O(32)$ (which leaves `BPTT_GRU`, `MLP_2Layer`, and `EProp_ALIF` **100% invariant**!), `Tilebrane-CMS`'s T3 and T6 performance would **immediately collapse to chance**!
- **Proposed `v0.2.0` Revision Experiment (`REV-01`):**
  1. Apply a random orthogonal channel rotation $x' = x Q$ ($Q \in O(32)$) to all tasks so NO model knows which coordinates carry keys, values, flags, or contexts.
  2. Replace hardcoded slicing in `Tilebrane-CMS` with **learned projection matrices** $P_K, P_Q, P_V$ and learned scalar write/read/context gates trained strictly via local `DFA-eprop` (or evaluate a fair baseline `BPTT-GRU + Attention/Hopfield` with identical priors).

### `ADV-02` — Trivial Context-Mask Orthogonality & Unfair Continual-Learning Control (CRITICAL)
- **Exact Evidence:**
  - `src/models.py:295-301` (`_build_xdg_masks`): Splits $D=128$ into strictly disjoint halves `m0[:64]=1, m1[64:]=1` (`m0 · m1 = 0`).
  - `results/stage_d_confirmation.json`: `Tilebrane_no_Cons` scores `100.0% / 100.0%` on T6, while `Tilebrane_no_XdG` drops to `71.3% / 33.8%` (`66.2 pp` forgetting).
  - **Why this undermines the continual-learning claim:** Because `m0` and `m1` share **zero** hidden units and **zero** columns of `W_out`, Context 0 and Context 1 never modify any common weights except the 4-element bias `b_out`. `T6` therefore tests two completely separate 64-unit subnetworks selected by an oracle channel switch — NOT continual learning inside a shared plastic substrate! Furthermore, `BPTT_GRU` was never tested with the same `XdG` mask.
- **Proposed `v0.2.0` Revision Experiment (`REV-02`):**
  1. Add `BPTT_GRU + XdG` and `EProp_ALIF + XdG` controls to isolate the value of `XdG` from `Tilebrane-CMS`.
  2. Scale T6 to **$C = 8$ or $16$ contexts** with **overlapping sparse masks** (e.g., 50% active units per context, random overlap ~25%) AND an **implicit-context regime** (no explicit context channel; context inferred from reward/transition history), where synaptic consolidation (`omega`) is genuinely required.

### `ADV-03` — Overstated "100%-On-Device Training" & DRAM vs. L1 SRAM Confusion (CRITICAL)
- **Exact Evidence:**
  - `src/run_stage_e_grayskull.py:445-446`: Uploads `gate_tt` and `x_tts` from host CPU every batch.
  - `src/run_stage_e_grayskull.py:485-492`: Calls `ttnn.to_torch(logits_tt)` to host CPU, runs PyTorch `F.softmax` and `(probs - y_oh)/B` on host CPU, and re-uploads `delta_tt` via PCIe **on every single training step**.
  - `src/run_stage_e_grayskull.py:57-58`: Uses default `DRAM_MEMORY_CONFIG` (`LPDDR4`), NOT `L1_MEMORY_CONFIG` or sharded L1 SRAM.
  - `src/run_stage_e_grayskull.py:502-520`: Uses plain SGD without RMSprop or consolidation, differing algorithmically from CPU `TilebraneCMSModel.fit()`.
- **Proposed `v0.2.0` Revision Experiment (`REV-03`):**
  1. Pre-upload the entire training dataset (`X_train`, `Y_train_oh`) to Grayskull DRAM once before epoch 0.
  2. Move `softmax(logits)`, `sub(probs, y_oh)`, and `mul(delta, 1/B)` onto Grayskull via `ttnn.softmax` + `ttnn.sub` + `ttnn.mul`, executing **zero `to_torch()` / `from_torch()` calls** across all `200+` training steps!
  3. Explicitly benchmark `L1_MEMORY_CONFIG` (and `BLOCK_SHARDED` L1) vs. `DRAM_MEMORY_CONFIG` and log `tensor.memory_config()` directly into `stage_e_grayskull.json`.

### `ADV-04` — Baseline Unfairness Across Budgets, Optimizers & Causality (HIGH)
- **Exact Evidence:**
  - `src/run_stage_d_benchmark.py:66`: Caps `Hilbertbrane_Mini` at `min(epochs, 2)` (`800`–`1,600` sample presentations) vs. `10,000`–`20,000` for all other models (`11×–14×` budget mismatch).
  - `src/models.py:216-237` vs. `407-416`: `EProp_ALIF` uses unnormalized plain SGD with gradient clamping `[-1, 1]`, whereas `Tilebrane_CMS` uses adaptive per-synapse RMSprop (likely inflating `Tilebrane`'s speed/stability advantage over `EProp_ALIF` on T2!).
  - `src/models.py:29, 49`: `LinearRidge` and `MLP_2Layer` receive non-causal whole-episode `x.mean(dim=1)`, artificially scoring `100%` on T2 (causal final-tick MLP scored `27.8%`).
  - `src/run_stage_d_benchmark.py:92`: `BPTT_GRU_EWC` tested only one arbitrary `ewc_lambda=400.0` (and `BPTT_GRU` on T3 only ran 28 epochs / ~525 steps).
- **Proposed `v0.2.0` Revision Experiment (`REV-04`):**
  1. Match exact sample presentations and optimizer class (e.g., RMSprop for both `EProp_ALIF` and `Tilebrane_CMS`; also test `Hilbertbrane_Mini` at full 25 epochs to confirm scalar 3-factor still fails at matched budget).
  2. Replace non-causal `LinearRidge`/`MLP` pooling with strictly causal tick-by-tick baselines on T2/T3.
  3. Sweep `ewc_lambda ∈ {1, 10, 100, 10^3, 10^4, 10^5}` for `BPTT_GRU_EWC` and train `BPTT_GRU` on T3 for `500` epochs (plus add a `BPTT-Transformer` / `GRU+Attention` positive control on T3!).

### `ADV-05` — Stage E Benchmarking & Gradient Verification Gaps (HIGH)
- **Exact Evidence:**
  - `src/run_stage_e_grayskull.py:292-302` vs. `369-388`: `_bench_resident_step` executes `W_out` matmul + `step = lr * g_rec` + `W_new = W_rec - step`, whereas `_bench_dual_lockstep` omits those three ops, causing artificial `dual_scaling_vs_solo_sum = 1.15–1.27` at `D=2048, 4096`.
  - `src/run_stage_e_grayskull.py:309`: `pcie_kb_per_episode = 68.0` is an analytical formula, not measured via PCIe counters, and `_bench_resident_step` reuses a single pre-uploaded `x_tt` across all 16 ticks.
  - `src/run_stage_e_grayskull.py:282-290`: `E2` records `g_out_pcc` (`0.982–0.997`), but **drops `_g_in_tt` and `_g_rec_tt`** without comparing them to CPU FP32 (where Grayskull's scalar mean decay `decay_s` diverges from CPU's per-channel $\lambda_d$ traces!).
  - `src/run_stage_e_grayskull.py:272`: On T3 in `E2`, `logits_full_tt = logits_tt + r_mem_tt @ cpu_m.W_mem_out.T + cpu_m.b_out` was fused on **HOST CPU** rather than on Grayskull.
- **Proposed `v0.2.0` Revision Experiment (`REV-05`):**
  1. Factor a single shared `_enqueue_episode()` function used identically by solo `e150`, solo `e75`, and dual `3:2` lockstep (including real `T`-tick input indexing and `W_rec` update).
  2. Report exact `g_in_pcc` and `g_rec_pcc` in `E2` (and either align CPU & device to the same trace rule or implement per-channel `lam` traces on device).
  3. Execute the T3 `r_mem @ W_mem_out.T` addition completely on Grayskull.

### `ADV-06` — Benchmark Ceiling Saturation, T3 Single-Seed Failure & Reporting Typo (MEDIUM-HIGH)
- **Exact Evidence:**
  - `results/stage_d_confirmation.json`: `Tilebrane_CMS` T3 per-seed accuracies are `[0.76, 0.975, 0.87]` (`mean = 0.8683`, **`std = 0.0878`**). Seed `301` individually **failed** the `>= 85%` threshold (`76.0%`), and `docs/RESULTS.md` misprinted std as `13.7%` instead of `8.78%`.
  - Furthermore, `run_stage_e_grayskull.py` (`E2`, 20 epochs on seed `301`) got `98.44%` on `te.x[:64]`, while `stage_d_confirmation` (28 epochs on seed `301`) got `76.0%` on `te.x[:200]` — demonstrating **overfitting / non-monotonic interference** between slow `W_out @ h` noise and `W_mem_out @ r_mem` during extended T3 training (corroborated by `Tilebrane_no_MultiTS` jumping to `97.7 ± 0.85%` on T3!).
  - On T1, T2, T4, T5, T6, QR-orthogonalized prototypes with `noise_std=0.65` over 8 ticks yield effective SNR $>12$, causing trivial `100.0%` ceiling saturation across nearly every working model and masking real algorithmic differences.
- **Proposed `v0.2.0` Revision Experiment (`REV-06`):**
  1. Increase task difficulty (`noise_std` sweep `0.65 → 1.5 → 2.5`, non-orthogonal correlated prototypes, 8–16 classes, longer delays $\tau = 32\text{–}64$, 8–16 associative pairs in T3) so no model saturates at 100%, exposing true generalization curves.
  2. Add a learned scalar/vector gate balancing recurrent `h` vs. associative `r_mem` readouts so T2 (`100%`) and T3 (`>97%`, low seed variance) no longer trade off.

### `ADV-07` — Confirmation-Set Seed Hygiene (`301` Used in Stage E & Unit Test) (MEDIUM)
- **Exact Evidence:**
  - `tests/test_suite.py:114` calls `make_t1_classification(301)` (solely to check tensor inequality vs. seed `101`, no model evaluated).
  - `src/run_stage_e_grayskull.py:224, 513` evaluated `E2` and `E4` on seed `301` **before** `run_stage_d_benchmark.py --split confirmation` ran. Although zero hyperparameters were modified after observing `E2`/`E4` and seeds `302`/`303` were completely untouched, strict confirmation-set isolation requires never running any pre-confirmation script on a confirmation seed.
- **Proposed `v0.2.0` Revision Experiment (`REV-07`):**
  1. Restrict unit tests strictly to dev seeds `[101, 102]`, Stage E hardware tests to dedicated hardware seeds `[401, 402, 403]`, and lock a brand-new untouched confirmation block `[501, 502, 503, 504, 505]` (5 seeds) run strictly last.
