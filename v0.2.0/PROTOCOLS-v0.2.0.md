# TILEBRANE-CMS v0.2.0 — Pre-Registered Experimental Protocols & Acceptance Criteria

**Status:** Pre-registered before running Phase 1 discriminating experiments (`ADV-08`–`ADV-13`) and locked prior to Phase 2 confirmation (`[701..705]`).  
**v0.1.0 Preservation:** ``..` (`TILEBRANE-CMS-v0.1.0`)` (commit `06e0035`, tag `v0.1.0`) is completely untouched.

---

## 1. Seed Families (Zero Overlap with `v0.1.0`)

| Split | Seeds | Permitted Usage |
|---|---|---|
| `v0.1.0` retired | `[101..103]`, `[201..203]`, `[301..303]` | Never used in `v0.2.0` |
| `v0.2.0` development | `[401, 402, 403]` | Debugging, discriminating micro-experiments, hyperparameter selection |
| `v0.2.0` validation | `[501, 502, 503]` | Model selection, ablation verification, protocol freeze check |
| `v0.2.0` hardware | `[601, 602, 603]` | Physical dual-Grayskull (`e150` + `e75`) kernel, memory, communication & live training runs |
| `v0.2.0` confirmation | `[701, 702, 703, 704, 705]` | **Single untouched final evaluation** after protocol freeze |

---

## 2. Phase 1: Small Discriminating Experiments (`ADV-08` through `ADV-13`)

Every discriminating experiment runs on `dev` (`[401, 402, 403]`) with matched initializations, matched budgets, and explicit negative/randomized controls:

1. **`EXP-ADV08` — Synaptic Sign Preservation (Factorial):**
   - Factors: `learning_rule ∈ {scalar_reward, motor_delta, dfa}` × `motor_fan_in ∈ {3, 9, 32, 128, 384}` × `sign_mode ∈ {dale_fixed, free_signed}` × `weight_budget ∈ {preserved, relaxed}`.
   - Matched controls per `(fan_in, sign_mode, weight_budget)`: `unchanged` (zero updates) AND `displacement_matched_random` (same $\|\Delta W\|_F$ in random direction obeying `sign_mode` & `weight_budget`).
   - Primary question: Does the Double Lock (`H01` + `H02`) hold under **strict Dale sign preservation** and **strict incoming weight-budget conservation**, or did `v0.1.0` rely on Dale-violating sign flips?

2. **`EXP-ADV09` — Actual Microcolumn Topology (Matched Parameters & Matched Communication):**
   - Topologies (`M = 8` microcolumns of `32` channels, `D = 256` total, plus width-matched dense control `D_dense_param_matched` with identical nonzero parameter count):
     `dense_full`, `dense_param_matched`, `block_diag`, `block_sparse_local_remote`, `hilbert_3d_intercol`, `morton_3d_intercol`, `grid_3d_intercol`, `random_placement`.
   - Measured separately: (a) task accuracy (`T1`, `T2`, `T4`, `T2b_distractor`), (b) nonzero parameter count, (c) inter-column communication volume (floats/tick crossing column boundaries).

3. **`EXP-ADV10` — Strictly Streaming Associative Memory:**
   - Strict causal streaming contract: at tick `t`, model sees ONLY `(x_t, state_{t-1}) -> (logits_t, state_t)` with explicit bounded memory capacity `K_slots` (no access to full episode tensor `X[:, :T, :]`).
   - Tasks: `T3_stream_clean` (`4` pairs, `K_slots=4`), `T3_stream_overflow` (`6` pairs > `K_slots=4`, tests FIFO/overwrite replacement), `T3_stream_interference` (`4` correlated non-orthogonal keys, cosine similarity `0.65`, tests interference).
   - Models (matched storage budget & identical input-schema knowledge): `StreamingHopfield (learned P_K/P_Q/P_V + FIFO/overwrite)`, `StreamingNearestNeighborKV`, `StreamingLinearHebbian (bounded M_t = γ M_{t-1} + v k^T)`, `BPTT_GRU`, `Tilebrane_LRU_NoMem`.

4. **`EXP-ADV11` — Numerical Semantics (FP32 vs. BF16 vs. Quantized Weights vs. Quantized State vs. Exact Integer Q12):**
   - Regimes: `fp32`, `bf16`, `quant_weights_only`, `quant_weights_and_state`, `exact_q12_rne` (int32/int64 Q12 arithmetic, round-to-nearest-even, explicit saturation), `exact_q12_stochastic` (int32/int64 Q12 with stochastic rounding), `exact_q12_trunc` (floor truncation).
   - Sweep across learning rates `η ∈ {1e-4, 5e-4, 5e-3, 5e-2}` measuring accuracy, zero-update stall rate, saturation event rate, and signed rounding bias.

5. **`EXP-ADV12` — True 3D Hilbert vs. Morton Spatial Geometry Decomposition:**
   - Implement exact mathematical **3D Hilbert space-filling curve** (unit-step verified: $\|\mathbf{p}(i+1) - \mathbf{p}(i)\|_1 = 1$ for 100% of adjacent indices) vs. **3D Morton (Z-order)** curve (`max jump >> 1`).
   - Decouple 4 variables: `curve_order ∈ {hilbert_3d, morton_3d, grid_rowmajor, random}`, `connectivity ∈ {spatial_3d_knn, curve_1d_local, erdos_renyi}`, `delay_model ∈ {uniform_1, spatial_dist_1_8, random_1_8}`, `partitioning ∈ {hilbert_contiguous, morton_contiguous, random_partition}` across `P = 8` logical workers.
   - Report BOTH functional accuracy/decoding AND cross-worker communication volume (cut-edge fraction & hop-weighted message volume).

6. **`EXP-ADV13` — True Recurrent Lateral Inhibition vs. Common-Mode Normalization:**
   - Demonstrate mathematically & empirically that common-mode normalization (`z - mean(z)` or `z / sum(z)`) has **exact 0.0% argmax flip rate** (strictly order-preserving).
   - Implement genuine **recurrent lateral inhibition** ($m_i(t) = \text{ReLU}(\alpha m_i(t-1) + u_i(t) - \beta \sum_{j \neq i} m_j(t-1))$) and **asymmetric inhibitory pool competition** across:
     (a) static single-tick logits, (b) noisy multi-tick Poisson spike trains (temporal evidence accumulation + lateral suppression), and (c) trained readout + lateral inhibition.

---

## 3. Phase 2: Combined `Tilebrane-CMS v0.2.0` Architectural Campaign (`REV-01`–`REV-07` + Corrections)

### Audit Corrections Explicitly Incorporated
1. **Orthogonal Rotation Control (`REV-01` + Correction 1):**
   - For every task, evaluate **both**:
     - **Common-rotation retraining (`Q_train`):** all models (Tilebrane-v0.2.0, BPTT-GRU, BPTT-GRU+XdG, EProp-ALIF, EProp-ALIF+XdG) are trained from scratch under the *same* fixed random orthogonal rotation $Q \in O(32)$ so zero hardcoded channel indices can be exploited.
     - **Out-of-distribution rotation test (`Q_OOD`):** evaluate unchanged trained models under a *fresh unseen* orthogonal rotation $Q_{\text{OOD}} \neq Q_{\text{train}}$ (expected to drop to near chance for all non-rotation-equivariant learners, explicitly confirming that retraining under $Q$ tests schema-agnostic learning, not OOD invariance!).
2. **Causal Running-Average Baseline Retained (`REV-04` + Correction 2):**
   - Retain `CausalRunningAvgLinear` and `CausalRunningAvgMLP` (maintaining bounded streaming state $\bar{x}_t = \frac{t-1}{t}\bar{x}_{t-1} + \frac{1}{t}x_t$) as legitimate causal baselines on `T2` (delayed identity), AND add **`T2b_distractor`** (stimulus at tick 0, adversarial opposite-class distractors during delay ticks, recall at tick 20) where a simple running average fails (`~25%`) while temporal-gating / multi-timescale recurrent models succeed!
3. **Fair Overlapping Continual Learning (`REV-02`):**
   - Replace disjoint `50/50` 2-context `T6` with **`T6_overlap` (8 sequential/interleaved contexts with `50%` active neurons per context and `~25%` pairwise neuron overlap)**, evaluated across **`Tilebrane_CMS_v020`**, **`Tilebrane_v020 -Cons`**, **`Tilebrane_v020 -XdG`**, **`BPTT_GRU`**, **`BPTT_GRU + EWC (tuned λ)`**, **`BPTT_GRU + XdG`**, **`EProp_ALIF`**, and **`EProp_ALIF + XdG`** with matched epochs & optimizer (RMSprop).

### Pre-Registered Confirmation Acceptance Criteria (`[701, 702, 703, 704, 705]`)

Both **per-seed criteria** (must report pass count `k/5` individually) AND **aggregate criteria** (mean ± sample std across all 5 seeds) are reported separately:

| Task | Description | Per-Seed Pass Threshold | Aggregate Mean Threshold |
|---|---|---:|---:|
| `T1_rot` | 4-class stimulus under random $Q \in O(32)$ (retrained) | `≥ 90.0%` | `≥ 95.0%` |
| `T2_delay` | 20-tick delayed stimulus identity (causal running-avg retained) | `≥ 90.0%` | `≥ 95.0%` |
| `T2b_dist` | Delayed identity with adversarial delay distractors (breaks running avg) | `≥ 80.0%` | `≥ 85.0%` |
| `T3_stream` | Strictly streaming bounded-slot associative recall (`Q`-rotated, learned `P_K/P_Q/P_V`) | `≥ 75.0%` | `≥ 80.0%` |
| `T4_ctx_rot` | XOR context-action under random $Q \in O(32)$ | `≥ 90.0%` | `≥ 95.0%` |
| `T5_adapt` | Mapping reversal adaptation (`post_B` after shift) | `≥ 85.0%` | `≥ 90.0%` |
| `T6_overlap` | 8-context overlapping continual learning (`50%` active, `~25%` overlap): mean new-task acc & mean prior-task retention | New `≥ 85%`, Ret `≥ 80%` | New `≥ 90%`, Ret `≥ 85%` |

---

## 4. Phase 3: Physical Dual-Grayskull Hardware Protocol (`[601, 602, 603]`)

Report **four strictly separated metrics** (never conflated):
1. **Algorithmic learning performance:** Converged test accuracy (per-seed + aggregate) for true on-device `E4_v020` training (`0` per-step PCIe round-trips; dataset preloaded on device; `softmax`, `δ`, and gating executed on Grayskull!).
2. **Synthetic kernel throughput:** Isolated `E1` primitive latencies (dense matmul vs. block-diagonal / block-sparse microcolumn matmul, SFPU ops, `ttnn.softmax`).
3. **Complete training throughput:** End-to-end wall-clock `ms/step` and `samples/s` including all dispatch, synchronization, and periodic metric readouts.
4. **Measured communication volume & real memory residency:**
   - Exact Host↔Device PCIe bytes/step (comparing `v0.1.0` hybrid vs. `v0.2.0` preloaded zero-roundtrip inner loop).
   - Actual `ttnn.L1_MEMORY_CONFIG` / `ttnn.create_sharded_memory_config` SRAM residency test with explicit per-core L1 capacity accounting (`1 MB` / core × `108` cores on `e150`, `88` cores on `e75`), logging exact `tensor.memory_config()` and honestly reporting success, speedup, or L1 overflow / fallback!
   - Fixed `E2` (including `g_in`, `g_rec`, `g_out` gradient PCC) and fixed `E3` (shared `_enqueue_episode()` across solo `e150`, solo `e75`, and dual `e150 + e75`).
