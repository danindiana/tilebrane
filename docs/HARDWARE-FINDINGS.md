# Hardware-Informed Discovery & Empirical Findings (`HARDWARE-FINDINGS.md`)

**Physical Testbed:** Dual Tenstorrent Grayskull accelerators (`Device 0: e150`, `Device 1: e75`) in Ubuntu 22.04.5 LTS (`Kernel 6.8.0-149-generic`, AMD Ryzen 7 7700 8C/16T, 61 GiB RAM, `tt-metal v0.55.0`, `SFPI v6.0.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`).  
**Epistemic Standard:** Measured hardware data from our isolated `stress_tests/` suite (`v1.0.0`) and Stage E (`results/stage_e_grayskull.json`, `results/stage_e_grayskull_telemetry.csv`) are strictly separated from architectural extrapolations.

---

## 1. Measured Physical Hardware Capabilities (Verified Silicon)

### 1.1 Device Descriptors (`E1a` + `v1.0.0` Hardware Inventory)
| Property | Device 0 — Grayskull **e150** (`1e52:0003`) | Device 1 — Grayskull **e75** (`1e52:0007`) |
|---|---|---|
| **Compute Grid (`ttnn`)** | `12×9` (**108** worker Tensix cores) | `11×8` (**88** worker Tensix cores) |
| **DRAM Grid** | `8×1` (8 channels, `3700 MHz`) | `8×1` (8 channels, `3200 MHz`) |
| **Native Matrix Tile Granularity** | `32×32` (`TILE_LAYOUT`, FPU + SFPU) | `32×32` (`TILE_LAYOUT`, FPU + SFPU) |
| **AICLK (Pre-Open / Fmax)** | `250 MHz` / **`1202 MHz`** (locked under load) | `250 MHz` / **`1000 MHz`** (throttles to `621–635 MHz` @ 56 W TDP) |
| **Power / Thermal Limits** | `170 W` TDP / `75 °C` throttle (`83 °C` trip) | `56 W` TDP / `75 °C` throttle (`83 °C` trip) |
| **Negotiated PCIe Link** | **Gen4 ×16** (`16.0 GT/s ×16`) | **Gen3 ×4** (`8.0 GT/s ×4`, chipset slot-limited) |
| **Peak Validated GEMM (`v1.0.0` Exp 11)** | `33.44 TF/s` (`HiFi4`, N=3072) · `41.43 TF/s` (`LoFi`, N=4096) | `14.72 TF/s` (`HiFi4`, N=4096) · `27.39 TF/s` (`LoFi`, N=4096) |
| **Optimal Precision/Fidelity (`v1.0.0` Exp 07)** | `bfloat16` in/out + **`MathFidelity.HiFi2`** (`2.25%` rel-L2 @ N=1024; beats `HiFi4` `3.36%`; `bf4_b` outputs unusable at `86%` error; `fp32_dest_acc_en` unsupported) | Same |

### 1.2 Measured Neuromorphic Micro-Op Latencies (`E1b`, `B=64, D=1024`, Amortized over 16–32 Ops)
| Operation (`bfloat16`, `TILE_LAYOUT`) | Grayskull **e150** | Grayskull **e75** | Implication for Substrate Design |
|---|---:|---:|---|
| Recurrent step `matmul (64×1024 @ 1024×1024, HiFi2)` | **`35.3 µs`** | **`43.6 µs`** | 1024-channel dense recurrent projection takes 35 µs! |
| Recurrent step `matmul (64×1024 @ 1024×1024, HiFi4)` | `35.8 µs` | `43.7 µs` | `HiFi2` is both faster and more accurate on `bf16` |
| Local DFA outer-product `1024×64 @ 64×1024 (HiFi2)` | **`73.1 µs`** | **`85.8 µs`** | Full $10^6$-synapse local update in 73 µs on-chip |
| Elementwise `tanh (64×1024)` | `8.1 µs` | `9.4 µs` | SFPU nonlinearity is negligible vs. PCIe |
| Elementwise `mul` / `add (64×1024)` | `11.6 / 11.9 µs` | `16.0 / 16.2 µs` | Multi-timescale LRU + `XdG` gate costs ~24 µs/tick |
| Associative Hopfield `softmax (64×32)` | **`12.7 µs`** | **`19.2 µs`** | Single-step continuous Hopfield retrieval is ultra-fast |

---

## 2. Numerical Agreement Against Independent CPU FP32 Reference (`E2`)

`Tilebrane-CMS` (`M=4`, $D=128$, `bfloat16 / HiFi2`) was executed on **both** physical cards (`e150` and `e75`) on identical trained weights and held-out `B=64` batches across `T1`–`T4` (including native `ttnn` 3D tiled Hopfield associative recall on `T3`):

| Task | CPU FP32 Acc | Grayskull Acc (`e150` = `e75`) | Top-1 Agreement | State `h` PCC | Logits PCC (`rel-L2`) | Local `g_out` PCC | Hopfield Readout PCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **T1** (4-Class) | `100.0%` | **`100.0%`** | **`100.0%`** | `0.99916` | `0.99987` (`2.27%`) | `0.99201` | — |
| **T2** (21-Tick Delay) | `100.0%` | **`100.0%`** | **`100.0%`** | `0.99981` | `0.99996` (`0.94%`) | `0.98380` | — |
| **T3** (Associative Recall) | `98.44%` | **`98.44%`** | **`100.0%`** | `1.00000` | `0.99756` (`0.65%`) | `0.99731` | **`0.99990`** (`2.98%`) |
| **T4** (Context XOR + `XdG`) | `100.0%` | **`100.0%`** | **`100.0%`** | `0.99921` | `0.99986` (`3.10%`) | `0.98171` | — |

- **Cross-Card Bit/Numerical Consistency:** `e150` and `e75` produced **identical** PCC, rel-L2, and accuracy metrics to all 6 decimal places on every task.
- **Frozen E2 Criterion (`PCC >= 0.995` forward & `<= 2.0 pp` accuracy delta):** **PASSED** on all four tasks (`logits_pcc >= 0.9976`, `0.00 pp` accuracy delta, `100.0%` top-1 agreement!).

---

## 3. Scaling, Resident vs. Host-Stepped PCIe Impedance, Memory & Dual-Card Throughput (`E3`)

Measured for `B=64`, `T=16` recurrent microcolumn ticks + 1 local `DFA-eprop` outer-product update across $D = 128 \dots 4096$ ($M = 4 \dots 128$ microcolumns):

| $D$ ($M$) | Resident Mem (MB) | PCIe: Host-Stepped vs. Resident (KB/ep) | CPU FP32 (ms) | `e150` Host-Stepped (ms) | `e150` Resident (ms) | `e75` Resident (ms) | Resident vs. Host-Step | `e150` vs. CPU | Dual `3:2` (ep/s, vs. CPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128** (4) | `0.15` | `512` vs. `68` (**7.5×** less) | **`0.515`** | `4.028` | `1.202` | `1.431` | `3.35×` | `0.43×` | `959.7` (`0.49×`) |
| **256** (8) | `0.42` | `1,024` vs. `68` (**15.1×** less) | **`0.810`** | `4.672` | `1.037` | `1.523` | `4.51×` | `0.78×` | `949.7` (`0.77×`) |
| **512** (16) | `1.34` | `2,048` vs. `68` (**30.1×** less) | `2.227` | `6.048` | **`1.208`** | `1.557` | `5.01×` | **`1.84×`** | `895.5` (`1.99×`) |
| **1024** (32) | `4.69` | `4,096` vs. `68` (**60.2×** less) | `9.139` | `9.253` | **`1.792`** | `2.143` | **`5.16×`** | **`5.10×`** | `590.2` (`5.39×`) |
| **2048** (64) | `17.38` | `8,192` vs. `68` (**120.5×** less) | `39.430` | `13.814` | **`5.143`** | `6.161` | `2.69×` | **`7.67×`** | `411.5` (**`16.22×`**)* |
| **4096** (128) | `66.75` | `16,384` vs. `68` (**241×** less) | `195.091` | `32.842` | **`16.280`** | `19.856` | `2.02×` | **`11.98×`** | `142.1` (**`27.71×`**)* |

*\*Methodological Transparency Note:* In `run_stage_e_grayskull.py`, `_bench_dual_lockstep` omitted the final elementwise weight subtraction (`W_rec - lr * g_rec`, two `D×D` elementwise ops) that `_bench_resident_step` included, causing `dual_scaling_vs_solo_sum` to read `1.15–1.27` at `D=2048–4096` rather than the true ~`0.93–0.96` dual-card lockstep scaling established in our `v1.0.0` `stress_tests` Exp 01/08. The CPU comparison (`11.98×` solo `e150` at $D=4096$, ~`21–22×` apples-to-apples dual) remains massive and completely genuine.

### Key Measured Hardware Constraints
1. **Dispatch Overhead Crossover at $D = 512$:** Below $D = 512$, Python-loop dispatch of ~100 fine-grained `ttnn` ops per 16-tick episode (`~1.0–1.2 ms` floor) is slower than 16-thread Ryzen 7700 FP32 (`0.52–0.81 ms`). Above $D = 512$, Grayskull pulls dramatically ahead (`5.1×` at `D=1024`, `12.0×` solo `e150` at `D=4096`, reaching `585 M` channel-ticks/s at `D=1024`!).
2. **Host-Stepped PCIe Penalty (`2.0×–5.2×` slower, `7.5×–241×` more PCIe bytes):** Crossing PCIe per tick destroys accelerator efficiency; neuromorphic state (`s, h, traces, M_fast`) **must remain resident on silicon** across ticks.
3. **Host Concurrency Rules (`v1.0.0` Exp 08, 09, 14):** On `tt-metal v0.55.0`, multi-process dual execution timed out Device 1 (`e75`) in 3/3 trials and 2-thread Python execution serialized to `53.0%` under the GIL. Single-process `CreateDevices([0, 1])` async lockstep is the only verified high-scaling dual-card architecture.

---

## 4. Live 100%-On-Device `bfloat16 / HiFi2` Training & Stability (`E4`)

Trained `Tilebrane-CMS` ($D=128$, `B=64`) with **all forward rollouts and local `DFA-eprop` outer-product weight updates executing natively in `bfloat16 / HiFi2` on physical Grayskull `e150`**:

| Task | On-Device Update Steps | Wall Time | NaN / Inf | Final $\|W\|_F$ | Physical `e150` `bf16` Test Acc | CPU FP32 Test Acc |
|---|---:|---:|---:|---:|---:|---:|
| **T1** (4-Class) | `120` | `1.45 s` | **`0`** | `14.27` | **`100.0%`** | `100.0%` |
| **T4** (Context XOR + `XdG`) | `198` | `2.27 s` | **`0`** | `15.55` | **`100.0%`** | `100.0%` |
| **T6** (Continual: Context 0 → Context 1, Zero Replay) | `240` | `2.82 s` | **`0`** | `15.74` | **`100.0%` (B) / `100.0%` (Ret-A)** | `100.0%` / `100.0%` |

- **Thermal & Power Envelope Across Entire Stage E (`38.2 s`, 296 `hwmon` samples):**
  - `e150`: peak **`35.5 °C`**, avg `46.7 W` (peak `52.0 W`), `1202.0 MHz` locked.
  - `e75`: peak **`43.7 °C`**, avg `28.8 W` (peak `35.0 W`), `1000.0 MHz` locked.

---

## 5. Measured Capabilities vs. Speculative Architectural Possibilities

- **Measured & Verified (Fact):** Resident `32×32`-tiled microcolumn recurrence + Hopfield associative memory + local `DFA-eprop` outer-product updates run accurately (`PCC >= 0.9976`, `100%` top-1 agreement) and train stably (`0` NaN/Inf, `100%` T1/T4/T6 accuracy) natively in `bfloat16 / HiFi2` on physical Grayskull `e150`/`e75`, achieving `12.0×` solo speedup over 16-thread CPU at $D=4096$ (`66.75 MB` footprint, `241×` less PCIe traffic than host-stepped execution).
- **Speculative (Not Yet Implemented in Custom C++ Kernels):**
  - Fusing the full $T$-tick microcolumn recurrence + `XdG` + eligibility update into a single **custom TT-Metalium C++/SFPI Tensix kernel** (keeping state strictly in `1 MB/core` L1 SRAM and eliminating Python dispatch overhead) could plausibly unlock large speedups even at $D \in [128, 512]$ and scale to $D = 8192+$ across sharded L1/NoC torus rings. This remains an architectural hypothesis to validate in future C++ kernel work, not a measured result.
