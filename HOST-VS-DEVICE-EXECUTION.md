# Host-Side vs. Device-Side Execution & Memory Residency Audit (`HOST-VS-DEVICE-EXECUTION.md`)

**Frozen Release:** `TILEBRANE-CMS-v0.1.0`  
**Audited Code:** `src/run_stage_e_grayskull.py` (lines 1–569, unmodified from commit `f6d5736`)  
**Hardware:** Physical Dual Tenstorrent Grayskull (`Device 0: e150`, `Device 1: e75`, `tt-metal v0.55.0`).

---

## 1. Explicit Audit of the "100%-On-Device Training" Claim (`E4`)

> **CRITICAL FINDING:** Earlier summaries in `docs/RESULTS.md` and `docs/HARDWARE-FINDINGS.md` referred to Stage E `E4` as *"100%-on-device training"*. **A strict line-by-line code audit of `src/run_stage_e_grayskull.py` (lines 401–520) falsifies the "100%" qualifier.** `E4` is accurately characterized as **hybrid device-compute / host-error-step training resident in Device DRAM**, NOT 100% on-device training and NOT persistent L1 SRAM training.

### Line-by-Line Host vs. Device Breakdown of `E4` (`run_e4_on_device_training`)

| Step Inside Each Mini-Batch (`B=64`) | Executed Where? | Exact Code Line (`src/run_stage_e_grayskull.py`) | PCIe Transfer? |
|---|---|---|---|
| Batch slicing (`xb`, `yb`) & `XdG` context-gate lookup (`tt_m._context_gate(xb)`) | **HOST CPU** | `L442–445` | **H2D upload** of `gate_tt` `(64, 128)` `bf16` |
| Input sequence upload (`x_tts = [to_tt(xb[:, t, :], dev0) for t in range(T)]`) | **HOST CPU → Device DRAM** | `L446` | **H2D upload** of `T` tensors `(64, 32)` `bf16` |
| Allocate zero state/trace tensors (`s, h, x_bar, h_bar`) & scalar constants (`0.85`, `0.52`) | **HOST CPU → Device DRAM** | `L447–454` | **H2D upload** every batch! |
| $T$-tick forward recurrence (`matmul`, `add`, `mul`, `tanh`, trace updates, `XdG` gate `mul`) | **GRAYSKULL DEVICE (FPU + SFPU)** | `L456–482` | None (stays in Device DRAM between ops) |
| Readout projection (`logits_tt = ttnn.matmul(h, W_out_T)`) | **GRAYSKULL DEVICE (FPU)** | `L484` | None |
| **Logits readback, NaN check, Softmax & Target Error $\delta = (\text{softmax}(y) - y_{\text{oh}})/B$** | **HOST CPU** | `L485–492` | **D2H download** `(64, 32)` + **H2D upload** `delta_tt (64, 32)` **EVERY STEP** |
| Local DFA broadcast (`delta @ B_dfa_T`), `dtanh`, `L_tt` | **GRAYSKULL DEVICE (FPU + SFPU)** | `L495–500` | None |
| Outer-product gradients (`g_out`, `g_in`, `g_rec`) via `transpose` + `matmul` | **GRAYSKULL DEVICE (FPU)** | `L502–516` | None |
| Weight updates (`W_new = W - lr * g`) in `bfloat16` | **GRAYSKULL DEVICE (SFPU)** | `L504–519` | None (updated weights stay in Device DRAM across steps!) |
| Final evaluation (`tt_m.evaluate(sp)`) after all epochs | **HOST CPU** (after syncing trained `bf16` weights D2H) | `L530–539` | One-time D2H of `W_in, W_rec, W_out` at end of task |

### Additional Divergences Between `E4` (Grayskull) and CPU `TilebraneCMSModel.fit()`
1. **Optimizer Difference:** CPU `TilebraneCMSModel.fit()` uses **per-synapse RMSprop** (`v_out, v_in, v_rec`) plus `b_out` updates and optional consolidation penalty (`cons_lambda * omega * (W - star)`). `E4` on Grayskull uses **plain SGD** (`W -= lr * g`) with `b_out = 0` and **no consolidation penalty** (relying solely on `XdG` disjoint masks for `T6`).
2. **Trace Approximation:** CPU `TilebraneCMSModel.fit()` maintains exact per-channel decay traces $e_{\text{in}}[d, i]$ using each channel's own $\lambda_d \in [0.50, 0.992]$. Both `E2` and `E4` approximate presynaptic traces with a **single scalar decay** (`decay_s = lam.mean()` in `E2`, fixed `0.85` in `E4`) so the outer-product gradient collapses to a single 2D `ttnn.matmul(x_bar.T, L)`.

---

## 2. Explicit Host vs. Device Breakdown Across `E1`, `E2`, and `E3`

| Experiment | Device-Side Compute (Grayskull) | Host-Side Compute (Ryzen 7700) |
|---|---|---|
| **`E1` Micro-ops** | `matmul` (`HiFi2`/`HiFi4`), outer-product `matmul`, `tanh`, `mul`, `add`, `softmax` | Tensor initialization, Python op dispatch loop, `synchronize_device()` timing |
| **`E2` Numerical Agreement** | Full $T$-tick forward recurrence (`s, h, logits`), local `DFA` broadcast + `g_out/g_in/g_rec` matmuls, and **3D batched Hopfield attention** (`q @ K^T → mul → add mask → softmax → @ V`) on T3 | Context-gate lookup, `softmax(logits)` & `delta` computation, **T3 final readout combination `logits_tt + r_mem_tt @ W_mem_out.T + b_out`**, and PCC/rel-L2 metric evaluation |
| **`E3` Scaling (`D=128..4096`)** | All $T=16$ ticks of `matmul`/`add`/`mul`/`tanh` + `L` + `g_rec` (+ `W_out` & `W_rec - lr*g_rec` in solo `_bench_resident_step`) | Python op-dispatch loop (~100 ops/episode), `synchronize_device()` barrier, and **in `_bench_host_stepped`**, `to_torch()` + `torch.tanh()` + `from_torch()` every tick |

---

## 3. Local Tensix L1 SRAM vs. Device DRAM Residency (Exact Evidence)

Inspect `to_tt()` in `src/run_stage_e_grayskull.py:57-58`:
```python
def to_tt(t: torch.Tensor, dev) -> ttnn.Tensor:
    return ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
```

1. **Persistent Residency Between Ops = Device DRAM (LPDDR4), NOT Persistent L1 SRAM:**
   - Because `memory_config` is omitted, `ttnn.from_torch` and all `ttnn.*` ops allocate output tensors using TT-NN's default **`ttnn.DRAM_MEMORY_CONFIG`** (`TensorMemoryLayout.INTERLEAVED`, `BufferType.DRAM`), distributed across Grayskull's `8×1` LPDDR4 DRAM channels (`3700 MHz` on `e150`, `3200 MHz` on `e75`).
   - This is directly corroborated by the runtime kernel warnings captured in the Stage E execution logs: `reader_unary_interleaved_start_id`, `writer_unary_interleaved_start_id`, `reader_bmm_tile_layout_in0_sender_padding` — all standard DRAM-interleaved circular-buffer readers/writers.
2. **Role of Local Tensix L1 SRAM in `v0.1.0`:**
   - Each Tensix core's `1 MB` local L1 SRAM is used **ephemerally inside each kernel invocation** as TT-Metalium circular buffers (`cb_in0`, `cb_in1`, `cb_out`, etc.) to tile-stream operands from DRAM into the FPU/SFPU registers and write tile outputs back to DRAM.
   - **No tensor in `TILEBRANE-CMS-v0.1.0` is persistently pinned in `L1_MEMORY_CONFIG` or `HEIGHT/WIDTH/BLOCK_SHARDED` L1 SRAM across ticks.**
3. **Capacity Feasibility Check (Analytical Only, Not Yet Measured in L1):**
   - At $D \le 2048$ (`17.38 MB` total weights + states) and even $D = 4096$ (`66.75 MB`), the working set is smaller than `e150`'s aggregate `108 MB` (`108 × 1 MB`) worker L1 SRAM, making persistent L1-sharded execution feasible in a future custom kernel (`v0.2.0`), **but `v0.1.0` executes strictly out of Device DRAM**.
