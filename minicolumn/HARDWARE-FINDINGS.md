# HARDWARE-FINDINGS — Grayskull residency analysis (round 1)

> **Status: nothing in this file was measured on a Tenstorrent device.**
> * The accelerators were not opened this round, following the brief's sequence:
>   CPU first, hardware only after a functioning primitive.
> * Every number below is one of:
>   * (a) transcribed from tt-metal v0.55.0 source headers;
>   * (b) an analytic estimate;
>   * (c) a CPU emulation of bf16 tile arithmetic.

## 1. Inventory (from the read-only stress-test repository, not re-measured)

| Device | Card | Tensix grid | AICLK | PCIe |
|---|---|---|---|---|
| 0 | e150 | 12×9 = 108 cores | 1202 MHz | Gen4 ×16 |
| 1 | e75 | 11×8 = 88 cores | power-capped, ~665 MHz sustained | Gen3 ×4, slot-limited |

**Software:** tt-metal / ttnn v0.55.0, TT-KMD 1.33, firmware 80.17.0.0.

**Constraints already established by the stress tests** — these are inherited, not re-tested:
* `fp32_dest_acc_en` is silently ignored on Grayskull.
* Two OS processes cannot use the two cards concurrently in v0.55.0. One process with
  `CreateDevices([0,1])` works.
* Python-thread telemetry starves during long C++ calls. Use the out-of-process recorder.

## 2. Usable L1 per Tensix core (a: from source)

The memory map comes from `tt_metal/hw/inc/grayskull/dev_mem_map.h`,
`hostdevcommon/common_runtime_address_map.h` and `llrt/grayskull/gs_hal.cpp`:

| Region | Bytes |
|---|---:|
| `MEM_L1_SIZE` | 1,048,576 |
| Firmware, mailboxes and NoC counters (`MEM_MAP_END`) | 29,344 |
| Kernel-config region (`L1_KERNEL_CONFIG_SIZE` = 69 KiB) | 70,656 |
| **Unreserved: allocatable for CBs and L1 buffers** | **948,576 (926 KiB)** |

* Aggregate unreserved L1 is about 102 MB on the e150 and 83 MB on the e75. That aggregate is
  **not** usable per-column memory.
* A minicolumn's state must fit in one core's 926 KiB, minus its circular buffers. Otherwise it
  has to be split across cores, which costs NoC traffic every step.
* **Not yet verified:**
  * whether kernel binaries live inside the 69 KiB kernel-config ring (assumed here);
  * how much the allocator reserves for L1-small or sharded buffers.
* Both must be read back from the runtime (allocator statistics) on hardware before any claim is
  made.

## 3. Per-minicolumn budget (b: analytic, `src/tenstorrent/sram_budget.py`, `results/sram_budget.json`)

**Assumptions:**
* d = d_in = 32 and k = 4 neighbours.
* bf16 tiles of 2,048 B.
* 12 circular-buffer tiles per core.
* 5 % allowance for fragmentation.
* "Packed" means 32 columns' d-vectors share one tile, one row each.

| Configuration (own weights per column) | Tiles / column | Columns / core (bf16) | e150 total | fp32 / core |
|---|---:|---:|---:|---:|
| Inference with memory reads and writes | 16.2 | 26 | 2,808 | 12 |
| Local Hebbian learning, SGD, no gate trace | 20.2 | 21 | 2,268 | 10 |
| Local Hebbian learning **with exact gate trace E_G** | 116.2 | 3 | 324 | 1 |
| e-prop-like local learning + Adam | 52.3 | 8 | 864 | 3 |
| Same + consolidation (ω, W*) | 82.3 | 5 | 540 | 2 |
| Same + exact gate trace | 178.3 | 2 | 216 | 1 |

What the table shows:
* **Per-column weights dominate.**
  * With its own weights, a column needs 13 tiles of weights against only 1 tile of
    fast memory M.
  * If parameters are **shared** across the columns on a core (VSML-style, LITERATURE D12),
    the per-column cost drops to about 1.2 tiles. That is roughly 350 columns per core in bf16.
  * Sharing changes the scientific question: functional specialisation (Q8) would then have to
    come from *state* rather than weights.
* **Exact local credit for the gate is the most expensive item.**
  * $E_G$ holds $d_vd_k(D+1)$ values: 96 tiles at d = 32.
  * In MC-02 the gate turned out to be **unnecessary** — see RESULTS.
  * Dropping it cuts learning state about 6× (116 → 20 tiles).
* **Everything above is a single core.** Inter-column messages ($B_{ij}o_j$) between cores need
  NoC transfers. Per-step traffic is estimated at k·d·2 B = 256 B per column per step (bf16).
  That figure is an estimate, not measured.

## 4. Tile-aligned bf16 emulation (c: CPU, `experiments/mc01b_bf16_tile.py`, dev seeds)

**Setup:**
* 32 columns × d = 32, packed into tiles.
* Products are accumulated in fp32 and the M tile is stored in bf16, to imitate the missing
  fp32 destination accumulation.
* Compared against the float64 reference.

**Results:**
* Retrieved vectors agree with float64: PCC 1.0000 to 4 decimals, at loads 0.25–1 and for all
  η ∈ {1, 0.5, 0.1, 0.02}.
* Recall accuracy is identical to float64 in every cell.
* **2–4 % of M-entry updates were lost to bf16 rounding on each write.** This is the P6 dead
  zone. It was harmless at these short streams (≤ 32 writes).
* Long streams, or small η on large stored entries, are where P6 predicts damage. **Not tested
  yet.**

## 5. What this round does NOT establish

Hardware steps 3–10 have **not** been performed:
* device inference;
* DRAM residency;
* persistent L1 residency;
* on-device memory and learning updates;
* inter-core messaging;
* dual-device execution.

The first hardware experiment should be:
1. A single-core custom kernel that keeps one M tile and one packed h tile resident in L1 across
   T steps.
2. Verify the result against `src/reference/memory_ref.py`.
3. Read back allocator statistics to replace the estimates in §2 and §3.
