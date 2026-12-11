# Chronological Research Log — Hilbertbrane Computational Morphogenesis

**Workspace:** `hilbertbrane_research/`  
**Started:** `2026-12-10 17:40 CST`  
**Hardware Substrate:** AMD Ryzen 7 7700 (8C/16T, 61 GiB RAM) + Physical Dual Tenstorrent Grayskull Accelerators (`Device 0: e150`, `Device 1: e75`, `tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`, isolated from existing stress-test repo).

---

## Entry 001 — 2026-12-10 17:40 CST — Workspace Creation & Hardware/Material Inventory

- Created isolated research workspace containing `src/`, `tests/`, `results/`, `plots/`.
- Verified system inventory:
  - **CPU/RAM:** AMD Ryzen 7 7700 (16 logical CPUs), 61 GiB RAM (47 GiB available), Ubuntu 22.04.5 LTS, Kernel `6.8.0-149-generic`.
  - **CUDA GPU:** None active (`nvidia-smi` reports no driver). All Stage D CPU experiments will run on 16-thread PyTorch `2.2.1+cpu` / NumPy; all Stage E accelerator experiments will run on the physical dual Tenstorrent Grayskull cards.
  - **Physical Tenstorrent Cards (verified idle & cool via sysfs):**
    - `Device 0` (`/dev/tenstorrent/0`): Grayskull **e150**, `12×9 = 108` worker Tensix cores, `1202 MHz` fmax, `170 W` TDP, PCIe Gen4 ×16 (`16.0 GT/s ×16`), idle `29.0 °C`.
    - `Device 1` (`/dev/tenstorrent/1`): Grayskull **e75**, `11×8 = 88` worker Tensix cores, `1000 MHz` fmax, `56 W` TDP, PCIe Gen3 ×4 (`8.0 GT/s ×4` slot-limited), idle `37.8 °C`.
  - **Existing Empirical Hardware Data (read-only reference):** 14 verified stress-test datasets in `../stress_tests/data/` (`v1.0.0`, 63/63 harness tests passing). Nothing in that directory will be modified.

---

## Entry 002 — 2026-12-10 17:44 CST — Stage A (Hypotheses) & Stage B (Verified Literature)

- Completed first-principles mathematical decomposition of Hilbertbrane's 10 empirical observations across the 7 required dimensions (accessibility, preservation, transformation, credit assignment, behavioral expression, persistent memory, continual adaptation).
- Formulated **12 distinct, falsifiable hypotheses (`H01`–`H12`)** in [`HYPOTHESES.md`](HYPOTHESES.md), ranked by expected information gain per unit of compute cost.
- Conducted verified web literature search across AI, computational neuroscience, control theory, dynamical systems, distributed/neuromorphic engineering, and unconventional computation; compiled **15 verified sources** (all DOIs/arXiv IDs checked) with extracted computational mechanisms in [`LITERATURE.md`](LITERATURE.md).
- Next: Formalize mathematical models (`FORMAL-MODELS.md`) and freeze all Stage A/D/E experimental protocols and seeds (`EXPERIMENTS.md`) **before** executing any experiments.

---

## Entry 003 — 2026-12-10 17:48 CST — Stage C Formal Models & Frozen Protocols

- Formalized all baseline and competing architectures symbolically in [`FORMAL-MODELS.md`](FORMAL-MODELS.md): `Hilbertbrane-Mini`, `LinearRidge`, `MLP-2Layer`, `BPTT-GRU` (+ `EWC`), spiking `EProp-ALIF` (zero BPTT), and hardware-native `Tilebrane-CMS` (32-wide microcolumn tiles, variance-normalized multi-timescale LRU recurrence, `XdG` context gating, continuous Hopfield associative memory, forward-local `DFA-eprop` + online local consolidation).
- Froze all experimental protocols, seed splits (`dev [101..103]`, `val [201..203]`, `confirmation [301..303]`), and quantitative acceptance/falsification criteria in [`EXPERIMENTS.md`](EXPERIMENTS.md) **prior** to running any code.

---

## Entry 004 — 2026-12-10 18:15 CST — Stage A & Stage D Validation Execution (and OpenBLAS Fix)

- Implemented `src/tasks.py`, `src/hilbertbrane_mini.py`, `src/models.py`, `src/run_stage_a_discriminating.py`, `src/run_stage_d_benchmark.py`, and `tests/test_suite.py`.
- Unit test `test_t3_and_t4_defeat_linear_classifier` caught an analytical nuance in 2-context XOR (`s -> (s+2) mod 4`): knowing `s` eliminates 2 of 4 classes, yielding an exact `50%` linear ceiling (rather than `25%`). Documented mathematically and verified `7/7` unit tests passing (`1.44 s`).
- Diagnosed and resolved an OpenBLAS/OpenMP 16-thread contention bottleneck on `1×512` online trials (`1.46 s` with `OPENBLAS_NUM_THREADS=1` vs. `>10 min` under 16-thread thrashing).
- Executed all 10 Stage A discriminating tests (`D-H01`–`D-H10`, `300.9 s`): **6 confirmed** (`H01`, `H02`, `H04`, `H05`, `H07`, `H08`), **1 regime-dependent** (`H03`), and **3 cleanly falsified** (`H06` delays helped memory, `H09` WTA alone cannot overcome Poisson noise, `H10` random rewiring degraded motor decoding relative to Hilbert locality).
- Executed Stage D validation (`[201, 202, 203]`, `499.6 s`): `Tilebrane-CMS` passed all 6 criteria (`100% / 100% / 88.0% / 100% / 100% / 100% B & 100% RetA`), with ablations isolating every component (`-Hopfield` broke T3, `-MultiTS` broke T2, `-XdG` broke T6; `-Cons` revealed disjoint 2-context `XdG` needs no consolidation alone). Also identified and measured causal final-tick-only MLP control on T2 (`27.8%` vs. `100%` for non-causal whole-episode temporal mean pooling).

---

## Entry 005 — 2026-12-10 18:25 CST — Stage E Physical Dual-Grayskull & Stage D Untouched Confirmation

- Executed Stage E (`src/run_stage_e_grayskull.py`) on physical dual Tenstorrent Grayskull (`e150` + `e75`, `38.23 s`, `296` `hwmon` telemetry samples, peak `35.5 °C` `e150` / `43.7 °C` `e75`, `0` aborts):
  - `E1`: Measured native micro-op latencies (`matmul 64×1024×1024 HiFi2 = 35.3 µs` on `e150`, `43.6 µs` on `e75`; outer-product `73.1 µs` / `85.8 µs`; `softmax 64×32 = 12.7 µs`).
  - `E2`: Verified numerical agreement vs. CPU FP32 across T1–T4 (`logits_pcc = 0.9976–0.99996`, `hopfield_pcc = 0.99990`, `100.0%` top-1 agreement, bit-identical across `e150` and `e75`).
  - `E3`: Measured CPU crossover at $D=512$ (`1.84×`), reaching `11.98×` solo `e150` speedup at $D=4096$ (`66.75 MB`, `241×` less PCIe than host-stepped). Noted minor op-count asymmetry in dual vs. solo microbenchmark transparently.
  - `E4`: Verified 100%-on-device `bf16 / HiFi2` local `DFA-eprop` training on `e150` (`100.0%` on T1, T4, and T6 B & RetA, `0` NaN/Inf).
- Executed frozen Stage D untouched confirmation split (`[301, 302, 303]`, `518.26 s`): fully replicated validation results (`Tilebrane-CMS` `6/6` passed: `100% / 100% / 86.8% / 100% / 100% / 100% B & 100% RetA`; `Hilbertbrane-Mini` `0/6`; `BPTT-GRU` & `+EWC` `4/6`; `EProp-ALIF` `3/6`).

---

## Entry 006 — 2026-12-10 18:30 CST — Plots, Reports, Reproducibility Manifest & Final Verification

- Generated and visually verified all 4 180-DPI plots (`plots/01_stage_a_diagnostics.png` through `plots/04_stage_e_grayskull_scaling.png`, fixing scatter label overlap in Plot 03).
- Completed `HARDWARE-FINDINGS.md`, `RESULTS.md`, `FINAL-REPORT.md`, `MANIFEST.json`, and `run_repro.sh`.
- Verified existing `1796921225_tenstorrent-grayskull-build-env_2026-12-10` directory remains completely untouched and clean, and all unit tests pass.
