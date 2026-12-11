# Data, Task & Learning-Signal Provenance Audit (`DATA-AND-SIGNAL-PROVENANCE.md`)

**Frozen Release:** `TILEBRANE-CMS-v0.1.0`  
**Source Files Audited:** `src/tasks.py`, `src/models.py`, `src/hilbertbrane_mini.py`, `src/run_stage_d_benchmark.py`, `src/run_stage_e_grayskull.py`.

This document audits the **exact origin, tensor channel encoding, temporal availability, and model visibility** of every input, target, context identifier, memory key, memory value, and learning signal in the frozen release.

---

## 1. Per-Task Sensory Tensor Layout (`D_IN = 32`, `N_CLASSES = 4`)

All tasks emit `TaskSplit(x: float32[N, T, 32], y: int64[N], ctx: int64[N], meta: dict)`. Note that **`split.ctx` is NOT passed into any model's `fit()` or `evaluate()` method** — every model receives ONLY `(split.x, split.y)` during `fit()` and ONLY `split.x` during `evaluate()`. However, context cues and memory flags ARE embedded inside specific channels of `split.x` as documented below:

| Task | Shape `(N_tr, N_te, T)` | Channels `[0..23]` | Channels `[24..27]` | Channel `28` | Channel `29` | Channels `[30..31]` | Target `y` Origin |
|---|---|---|---|---|---|---|---|
| **T1** (`make_t1_classification`) | `400 / 200`, `T=8` | QR-orthogonalized 32-D class prototype (`y`) + $\mathcal{N}(0, 0.65^2)$ across all `32` channels, ticks `0..7` | *(same 32-D prototype)* | *(same)* | *(same)* | *(same)* | Uniform `y ∈ {0..3}` |
| **T2** (`make_t2_delayed_identity`) | `600 / 200`, `T=21` | QR-orthogonalized 31-D prototype (`y`) + $\mathcal{N}(0, 0.55^2)$ on ticks `0..3`; $\mathcal{N}(0, 0.35^2)$ on ticks `4..20` | *(same 31-D prototype)* | *(same)* | *(same)* | `ch 30`: proto/noise; **`ch 31`**: `0.0` on ticks `0..19`, **`1.5` go-cue** on tick `20` | Uniform `y ∈ {0..3}` |
| **T3** (`make_t3_associative_recall`) | `600 / 200`, `T=9` | **Ticks `0..3`:** 4 fresh QR-orthogonal 24-D keys $k_m + \mathcal{N}(0, 0.05^2)$. **Ticks `4..7`:** distractor $\mathcal{N}(0, 0.25^2)$. **Tick `8`:** 50%-masked $k_{m^*} + \mathcal{N}(0, 0.15^2)$ | **Ticks `0..3`:** 4-D one-hot bound value $v_m$ (random permutation per episode!). **Ticks `4..8`:** `0.0` | **`write_flag`**: `1.0` on ticks `0..3`, `0.0` on ticks `4..8` | **`query_flag`**: `0.0` on ticks `0..7`, `1.0` on tick `8` | `0.0` | $v_{m^*}$ (bound value of queried key $m^*$) |
| **T4** (`make_t4_context_action`) | `600 / 200`, `T=8` | QR-orthogonalized 28-D stimulus $s$ + $\mathcal{N}(0, 0.65^2)$ across `[0..27]`, ticks `0..7` | *(same 28-D stimulus)* | **`ctx 0` cue**: `1.5` all ticks if $c=0$, else `0.0` | **`ctx 1` cue**: `1.5` all ticks if $c=1$, else `0.0` | `0.0` | $y = s$ ($c=0$) or $(s+2)\bmod 4$ ($c=1$) |
| **T5** (`make_t5_reversal_adaptation`) | `400 / 120 / 200`, `T=8` | Same 32-D QR prototypes in Phase 1 & Phase 2 + $\mathcal{N}(0, 0.65^2)$ | *(same)* | *(same)* | *(same)* | *(same)* | Phase 1: $s$; Phase 2: $(s+1)\bmod 4$ (NO context cue) |
| **T6** (`make_t6_continual_retention`) | `400+400 / 200+200`, `T=8` | Shared 28-D QR prototypes across Phase 1 & Phase 2 + $\mathcal{N}(0, 0.65^2)$ | *(same)* | **`1.5`** all ticks in Phase 1 (`ctx 0`), `0.0` in Phase 2 | **`1.5`** all ticks in Phase 2 (`ctx 1`), `0.0` in Phase 1 | `0.0` | Phase 1: $s$; Phase 2: $(s+2)\bmod 4$ |

---

## 2. Permitted vs. Actual Signal Consumption by Each Model

| Signal / Prior | `LinearRidge` / `MLP_2Layer` | `Hilbertbrane_Mini` | `BPTT_GRU` / `+EWC` | `EProp_ALIF` | `Tilebrane_CMS` (`v0.1.0`) |
|---|---|---|---|---|---|
| **Raw sensory `x[b, t, 0..31]`** | Non-causal `x.mean(dim=1)` + `x[:, -1, :]` *(leaks T2 zero-mean delay!)* | Causal tick-by-tick `x[:, t, :]` | Causal tick-by-tick `x[:, t, :]` | Causal tick-by-tick `x[:, t, :]` | Causal tick-by-tick `x[:, t, :]` |
| **Context identifier (`ch 28, 29`)** | Treated as ordinary input features | Treated as ordinary input features | Treated as ordinary input features | Treated as ordinary input features | **HARDCODED CHANNEL PARSER (`models.py:303-315`)**: `mean(ch28) > 1.2` selects `xdg_masks[0]`; `mean(ch29) > 1.2` selects `xdg_masks[1]` |
| **Memory key (`ch 0..23`), value (`ch 24..27`), write/query flags (`ch 28, 29`)** | Treated as ordinary input features | Treated as ordinary input features | Treated as ordinary input features | Treated as ordinary input features | **HARDCODED CHANNEL PARSER (`models.py:317-340`)**: `ch28 ∈ (0.5, 1.15)` gates Hopfield writes; `ch29 ∈ (0.5, 1.15)` gates Hopfield read; `ch[0..23]` = keys; `ch[24..27]` = values |
| **Task-boundary signal (`consolidate()`)** | Not used (no-op) | Not used (no-op) | Used by `BPTT_GRU_EWC` only on T6 Phase 1→2 | Not used (no-op) | Used on T6 Phase 1→2 (`consolidate(trA6)`), though `-Cons` ablation shows disjoint `XdG` did not require it |
| **Target / Learning Signal** | Exact 4-D one-hot `y` (closed-form Ridge / Adam CE backprop) | **1-bit scalar reward** $R = \mathbb{I}[\hat{y}=y] \in \{0,1\}$ minus baseline | Exact 4-D CE **full BPTT** through all `T` ticks via Adam | **4-D vector error** $\delta = \operatorname{softmax}(\hat{y}) - y_{\text{oh}}$ via fixed random `B_dfa` + forward eligibility traces (SGD) | **4-D vector error** $\delta = \operatorname{softmax}(\hat{y}) - y_{\text{oh}}$ via fixed random `B_dfa` + forward eligibility traces (per-synapse RMSprop on CPU; plain SGD in Stage E `E4`) |

---

## 3. Summary of Provenance Asymmetries (Flagged for `ADVERSARIAL-AUDIT.md`)

1. **Asymmetric Channel-Layout Priors:** `Tilebrane_CMS` inspects hardcoded indices `[0..23]`, `[24..27]`, `28`, `29` and relies on the exact amplitude separation (`1.0` episodic flag vs. `1.5` context cue) produced by `src/tasks.py`, whereas all competing recurrent models receive raw unstructured 32-D vectors.
2. **Asymmetric Temporal Causality:** `LinearRidge` and `MLP_2Layer` receive whole-episode non-causal `x.mean(dim=1)`, giving them an artificial `100%` score on T2 (causal final-tick-only MLP scores `27.8%`).
3. **Asymmetric Supervision Bandwidth:** `Hilbertbrane_Mini` receives only 1-bit scalar reward $R \in \{0,1\}$ (by design, to test Hypothesis `H01`), whereas `BPTT_GRU`, `EProp_ALIF`, and `Tilebrane_CMS` receive 4-D vector error $\delta \in \mathbb{R}^4$.
