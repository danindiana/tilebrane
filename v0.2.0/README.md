# TILEBRANE-CMS v0.2.0 — Independent Review Revision Package

> **Immutable `v0.1.0` Preservation:** Every file in the repository root (`../`, tag [`v0.1.0`](https://github.com/danindiana/tilebrane/releases/tag/v0.1.0), commit `06e0035`) is preserved **100% unchanged**. This `v0.2.0/` subfolder contains the complete revision program implementing `ADV-08`–`ADV-13`, `REV-01`–`REV-07`, and both independent review audit corrections.

---

## Key Deliverables

- **Full Revision Report:** [`docs/TILEBRANE-CMS-v0.2.0-REPORT.md`](docs/TILEBRANE-CMS-v0.2.0-REPORT.md)
- **Pre-Registered Protocols & Criteria:** [`PROTOCOLS-v0.2.0.md`](PROTOCOLS-v0.2.0.md)
- **Disjoint Seed Families:** [`SEEDS-v0.2.0.json`](SEEDS-v0.2.0.json) (`dev=[401..403]`, `val=[501..503]`, `hardware=[601..603]`, untouched `confirm=[701..705]`)
- **Integrity Manifest:** [`SHA256-MANIFEST.json`](SHA256-MANIFEST.json)
- **Unit & Mathematical Invariant Suite (`7/7` passing):** [`tests/test_v020_suite.py`](tests/test_v020_suite.py)

---

## Summary of Findings

### 1. Phase 1 Discriminating Experiments (`ADV-08`–`ADV-13`, `dev [401..403]`)

<p align="center">
  <img src="plots/01_adv08_adv11_adv13_discriminating.png" alt="Phase 1: ADV-08, ADV-11, ADV-13" width="98%" />
</p>

<p align="center">
  <img src="plots/02_adv09_adv10_adv12_topology_memory_geometry.png" alt="Phase 1: ADV-09, ADV-10, ADV-12" width="98%" />
</p>

- **`ADV-08` (Synaptic Sign Preservation):** Double Lock holds under strict Dale sign preservation (`0` violations) and preserved incoming L1 budget (`k=3: 26% → k=128: 100%`, `Rnd=28%`), with a newly discovered **Dale × Fan-In interaction** (`-12` to `-22 pp` at `k=9, 32`, vanishing at `k≥128`).
- **`ADV-09` (Actual Microcolumn Topology):** Block-sparse microcolumns (`block_diag` `8k` params / `0 f/tick`, `hilbert_3d_intercol` `24k` params / `512 f/tick`) beat `dense_full` (`65k` params / `1,792 f/tick`) across `T2`, `T2b_dist`, and `T4`.
- **`ADV-10` (Streaming Bounded-State Associative Memory, `128` floats state):** `StreamingLinearHebbian` leads on 4 rotated pairs (`83.2%`) but degrades under 6-pair capacity overflow (`53.5%`), whereas bounded-slot `StreamingHopfield (FIFO/SimOW)` holds **`84.4%–85.2%`** (`+31.7 pp` over Hebbian, `+42.6 pp` over `BPTT_GRU`).
- **`ADV-11` (Numerical Semantics):** At `η=5e-3`, exact integer `Q12` (`RNE`/`Stoch`: `88.7%`) tracks `FP32` (`89.8%`), while `Q12_trunc` (`75.4%`) and native `BF16` (`74.6%`, `79%` stall) drop `14–15 pp`.
- **`ADV-12` (True 3D Hilbert vs. Morton Geometry on `512=8³`):** Exact Skilling 3D Hilbert satisfies `100%` unit steps (`max L1=1.0`) vs. Morton `50.1%` (`max L1=15.0`) and cuts `curve_1d_local` physical hop-weighted traffic **`2.54×`** (`1.67 KB` vs `4.25 KB/tick`).
- **`ADV-13` (True Recurrent Lateral Inhibition):** Common-mode normalization yields **`0.00%`** argmax flips; recurrent lateral inhibition flips `8.2%` (static asymmetric) and `22.0%` (distractor Poisson vs. sum), beating final-tick readout `+24.1 pp` (`43.0%` vs `18.9%`).

---

### 2. Phase 2 Untouched 5-Seed Confirmation (`[701..705]`)

<p align="center">
  <img src="plots/03_v020_confirmation_heatmap.png" alt="Untouched 5-Seed Confirmation Heatmap" width="98%" />
</p>

- **`Tilebrane_v020`** (`hilbert_3d_intercol` `8×32`, zero BPTT, zero hardcoded channels under Haar-random $Q \in O(32)$, strictly streaming circular FIFO memory, 8 overlapping contexts + online consolidation): **`7/7` aggregate criteria passed**, **`4/5` simultaneous all-7 per-seed passes** (`T1_rot=99.9%`, `T1_OOD=25.8%`, `T2=100.0%`, `T2b_dist=86.2±19.1% [4/5]`, `T3_stream=92.9±1.3% [5/5]`, `T4=100.0%`, `T5=99.6%`, `T6_overlap=100.0/100.0% [5/5]`).
- **`v020_DenseRec` collapses `-51.8 pp` on `T2b_dist` (`34.4% [0/5]`)** despite `2.67×` more recurrent parameters; **`v020_no_Cons` drops `-9.4 pp`** on 8-context overlapping retention (`90.6%` vs `100.0%`); matched per-tick **`BPTT_GRU_XdG`** reaches `96.6%` retention (`6/7 agg`, `0/5` on `T3_stream=26.3%`); retained **`CausalAvg_Linear/MLP`** solve `T2_delay` (`95.7%`/`94.2%`) and collapse to chance (`25.2%`/`26.2%`) on exact-canceling `T2b_dist`.

---

### 3. Phase 3 Physical Dual-Grayskull Verification (`[601..603]`)

<p align="center">
  <img src="plots/04_v020_grayskull_l1_dual_e4.png" alt="Physical Dual-Grayskull v0.2.0 Verification" width="98%" />
</p>

- **`E2` Full Gradient Agreement (`e150 = e75`):** `logits_pcc=0.9969–0.9977`, `g_out_pcc=0.9963–0.9967`, **`g_in_pcc=0.9953–0.9958`**, **`g_rec_pcc=0.9935–0.9938`**.
- **`E3` Verified `L1_MEMORY_CONFIG` SRAM Residency & Fair Solo/Dual Scaling:** Confirmed `BufferType.L1` residency on `e150` across `D=128..1024` (`0.116%–2.394%` of `1 MB/core` L1; `1.135 ms` L1 vs `1.221 ms` DRAM at `D=1024`); shared `_enqueue_episode()` dual scaling reaches **`1.66× e150` (`89.8%` efficiency)** at `D=2048`.
- **`E4` True Zero-Roundtrip On-Device Training (`0 B/step` inner-loop PCIe):** Preloaded dataset + on-device `ttnn.softmax`, error `δ`, DFA, and `bf16` updates achieve **`100.0 ± 0.0%` (`3/3` seeds)** on `T1_rot` & `T4_ctx_rot` in **`1.06 ms/step` (`e150` L1 SRAM)**, **`1.07 ms/step` (`e150` DRAM)**, and **`1.47 ms/step` (`e75` DRAM)** (`0` NaN/Inf, peak `33.92 °C` `e150` / `42.30 °C` `e75`).

---

## Reproducing `v0.2.0`

```bash
cd v0.2.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Unit & mathematical invariant tests (7/7)
python3 -m pytest tests/test_v020_suite.py -v

# 2. Phase 1 discriminating experiments (ADV-08..ADV-13, dev [401..403])
python3 -u src/exp_adv08_adv11_adv13.py
python3 -u src/exp_adv09_adv10_adv12.py

# 3. Phase 2 validation [501..503] & untouched 5-seed confirmation [701..705]
python3 -u src/run_v020_benchmark.py --split val
python3 -u src/run_v020_benchmark.py --split confirm

# 4. Phase 3 physical dual-Grayskull experiments (requires tt-metal v0.55.0)
python3 -u src/run_stage_e_v020_grayskull.py

# 5. Regenerate plots
python3 src/plot_v020_results.py
```
