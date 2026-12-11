# Complete Baseline & Ablation Resource Accounting (`BASELINE-ACCOUNTING.md`)

**Frozen Release:** `TILEBRANE-CMS-v0.1.0`  
**Source Data:** Programmatically generated from unmodified `src/models.py` and `src/hilbertbrane_mini.py` via `scripts/export_frozen_checkpoints_and_metrics.py` → [`results/baseline_accounting.json`](results/baseline_accounting.json).

---

## 1. Parameters, Memory Capacity & Compute Cost per Model

All recurrent models use hidden width $H = D = 128$ (`M=4` microcolumns × `32` channels in `Tilebrane-CMS`), sensory dimension $D_{\text{IN}} = 32$, and $K = 4$ action outputs (except `Hilbertbrane-Mini`, which uses $N = 8^3 = 512$ sparse LIF neurons: 64 sensory, 384 interior, 64 motor).

| Model | Learnable Params | Fixed Structural Params | Optimizer / Consolidation State Params | Dynamic State / Sample (floats) | Eligibility / BPTT Trace / Sample (floats) | Forward FLOPs / Sample (`T=8`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Chance`** | `0` | `0` | `0` | `0` | `0` | `0` |
| **`LinearRidge`** | `260` | `0` | `0` | `64` | `0` | `520` |
| **`MLP_2Layer`** | `8,836` | `0` | `17,672` *(Adam `m,v`)* | `128` | `0` | `17,408` |
| **`Hilbertbrane_Mini`** | `6,336` *(sparse E/I synapses)* | `8,384` *(2,048 `w_sens` + 6,336 `delays`)* | `1` *(reward baseline)* | `4,608` *(`v` + 8-tick spike ring)* | `6,336` *(sparse `e_ij`)* | `134,144` |
| **`BPTT_GRU`** | `62,724` | `0` | `125,448` *(Adam `m,v`)* | `128` | `2,688` *(at `T=21` BPTT tape)* | `984,064` |
| **`BPTT_GRU_EWC`** | `62,724` | `0` | `250,896` *(Adam + Fisher + anchor)* | `128` | `2,688` *(at `T=21` BPTT tape)* | `984,064` |
| **`EProp_ALIF`** | `20,996` | `640` *(`512 B_dfa` + `128 b_hid`)* | `0` *(plain SGD)* | `388` *(`v, a, z, y_out`)* | `20,768` *(`eps_in, eps_rec, bars`)* | `335,872` |
| **`Tilebrane_CMS`** | **`21,012`** *(`4,096 W_in` + `16,384 W_rec` + `512 W_out` + `4 b_out` + `16 W_mem_out`)* | `1,152` *(`512 B_dfa` + `256 lam/gam` + `128 b_hid` + `256 xdg`)* | `62,992` *(`21,008` RMSprop `v` + `41,984` `omega/star`)* | `368` *(`256 s,h` + `112` Hopfield KV slots)* | `20,480` *(`e_in, e_rec`)* | `328,704` |

### Ablation Parameter Deltas (`Tilebrane-CMS`)
- `Tilebrane_no_Hopfield`: Identical parameter count (`W_mem_out` unused, `r_mem ≡ 0`, dynamic state drops from `368` → `256` floats/sample).
- `Tilebrane_no_XdG`: Identical learnable params; `gate ≡ 1` (removes `256` fixed mask entries).
- `Tilebrane_no_Cons`: Identical learnable params; consolidation state unused (`-41,984` state floats).
- `Tilebrane_no_MultiTS`: Identical parameter count; replaces log-spaced $\lambda_d \in [0.50, 0.992]$ with uniform $\lambda_d = 0.78$.

---

## 2. Training Examples, Epochs & Optimization Steps per Task (`Stage D`)

Batch size is `B = 32` for `MLP_2Layer`, `BPTT_GRU`, `BPTT_GRU_EWC`, `EProp_ALIF`, and `Tilebrane_CMS` (`ceil(N / 32)` mini-batch steps per epoch). `LinearRidge` solves closed-form in 1 step. **`Hilbertbrane_Mini` runs `B = 1` online updates capped at `min(epochs, 2)` epochs (`src/run_stage_d_benchmark.py:66`) — an explicit baseline budget mismatch flagged in `ADVERSARIAL-AUDIT.md` (`ADV-04`).**

| Task | Train Examples ($N_{\text{tr}}$) | Test Examples ($N_{\text{te}}$) | `MLP` / `GRU` / `EProp` / `Tilebrane` Epochs (Steps) | `Hilbertbrane_Mini` Epochs (Trial Steps) | Total Sample Presentations (Others vs. `Hilbertbrane`) |
|---|---:|---:|---:|---:|---:|
| **T1** (4-Class) | `400` | `200` | `25` epochs (`325` steps) | `2` epochs (`800` trials) | `10,000` vs. `800` (**12.5×** gap) |
| **T2** (Delay-16) | `600` | `200` | `28` epochs (`532` steps) | `2` epochs (`1,200` trials) | `16,800` vs. `1,200` (**14.0×** gap) |
| **T3** (Assoc-50%) | `600` | `200` | `28` epochs (`532` steps) | `2` epochs (`1,200` trials) | `16,800` vs. `1,200` (**14.0×** gap) |
| **T4** (Ctx-XOR) | `600` | `200` | `28` epochs (`532` steps) | `2` epochs (`1,200` trials) | `16,800` vs. `1,200` (**14.0×** gap) |
| **T5** (Reversal) | `400` + `120` | `200` + `200` | `25` + `12` epochs (`325` + `48` steps) | `2` + `2` epochs (`800` + `240` trials) | `11,440` vs. `1,040` (**11.0×** gap) |
| **T6** (Continual) | `400` + `400` | `200` + `200` | `25` + `25` epochs (`325` + `325` steps) | `2` + `2` epochs (`800` + `800` trials) | `20,000` vs. `1,600` (**12.5×** gap) |

---

## 3. Supervision & Optimizer Summary

| Model | Supervision Type | Temporal Credit Mechanism | Optimizer | Continual Mechanism |
|---|---|---|---|---|
| `LinearRidge` | 4-D one-hot target | Closed-form linear least squares (non-causal pool) | Direct solve | None |
| `MLP_2Layer` | 4-D cross-entropy | Exact backprop (non-causal pool) | Adam (`lr=3e-3`) | None |
| `Hilbertbrane_Mini` | 1-bit scalar reward | Post-synaptic × pre-synaptic trace (Q12-det) | Online SGD (`lr=5e-3`) | None |
| `BPTT_GRU` | 4-D cross-entropy | Exact BPTT across all `T` ticks | Adam (`lr=4e-3`, clip `2.0`) | None |
| `BPTT_GRU_EWC` | 4-D cross-entropy + task boundary | Exact BPTT across all `T` ticks | Adam (`lr=4e-3`, clip `2.0`) | Diagonal empirical Fisher (`λ=400`) |
| `EProp_ALIF` | 4-D vector error | Forward-local ALIF eligibility + fixed random `B_dfa` | Plain SGD (`lr_out=0.04, lr_hid=0.015`, clamp `1.0`) | None |
| `Tilebrane_CMS` (CPU) | 4-D vector error + channel priors + task boundary | Forward-local LRU eligibility + fixed random `B_dfa` | Local per-synapse RMSprop (`lr_out=0.06, lr_hid=0.025`) | Hardcoded disjoint `XdG` + local importance anchor (`λ=12`) |
| `Tilebrane_CMS` (Grayskull `E4`) | 4-D vector error (computed on Host CPU) + channel priors | Scalar-decay (`0.85`) forward trace + fixed random `B_dfa` | Plain SGD (`lr_out=0.18, lr_in=0.06, lr_rec=0.02`) | Hardcoded disjoint `XdG` only (no consolidation penalty) |
