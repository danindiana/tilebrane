# RESEARCH-LOG (chronological, 2026-12-10)

## R1 — Orientation (read-only)

### Tilebrane-CMS v0.1.0
Read `ADVERSARIAL-AUDIT.md`, `DATA-AND-SIGNAL-PROVENANCE.md`, `BASELINE-ACCOUNTING.md` and
`HOST-VS-DEVICE-EXECUTION.md`. The design decisions that follow from them:

| Tilebrane finding | Decision here |
|---|---|
| ADV-01: hard-coded channel indices and amplitude thresholds | No flags. A transformed interface is run for every learned model. |
| ADV-02: disjoint XdG masks made T6 trivial | MC-06 is deferred; it must vary overlap ρ. |
| ADV-03: "100 % on-device" training was actually hybrid host/device, with tensors in device DRAM | HARDWARE-FINDINGS separates analytic L1 estimates from measurements. Nothing on hardware is claimed this round. |
| ADV-04: unequal budgets (12.5× sample presentations, different optimisers) | One optimiser and one episode stream for every learned model. |
| ADV-06: a confirmation seed failed the frozen criterion | Every replicate is reported, never only means. |

### Hilbertbrane workspace
* Read `FINAL-REPORT.md`.
* Main lessons: credit assignment and fan-in form a "double lock", and two distinct memory
  mechanisms are needed.

### Grayskull memory map (tt-metal v0.55.0 headers, read-only)
* L1 is 1 MiB per Tensix core.
* `MEM_MAP_END` = 29,344 B.
* The kernel-config region is 69 KiB.
* The unreserved base is 100,000 B, leaving **948,576 B** usable before circular buffers.

### Earlier stress tests
* Grayskull silently ignores `fp32_dest_acc_en`.
* The e75 is power-capped at about 665 MHz.
* Two OS processes cannot open the two cards concurrently in v0.55.0. One process with
  `CreateDevices([0,1])` works.

## R2 — Infrastructure
* Created the workspace, a local git repository, seed families and run provenance.
* Wrote the float64 NumPy reference memories and the torch primitive.
* Wrote the exact-trace learner (P3).
* 18 known-answer tests pass. Among them:
  * orthonormal-key recall is exact for both rules;
  * the delta rule converges to the least-squares fixed point;
  * slot memory evicts in FIFO order;
  * P1 holds over 5,000 writes;
  * the torch primitive matches the NumPy reference;
  * **P3 trace gradients equal autograd to 1e-9**.

## R3 — MC-01 (dev seeds 1000–1004)
* **Surprise:** single-pass delta (η = 1) has *lower* nearest-value accuracy than Hebbian at
  load ≥ 1.
  * Breaking accuracy down by item age explains it: the delta rule overwrites old items
    (oldest-quarter 0.09 vs newest 0.995 at d = 64, load 2).
  * This is consistent with H2.
* **Normalised linear attention** (elu+1) is near chance for d ≥ 16.
  * The positive feature map makes all keys positively correlated.
  * This is consistent with the capacity criticism in Schlag et al. (2021).
* **Reservoir with optimal ridge readout** sits at chance even when given d² state floats.
  * This matches H1's prediction that fixed recurrence cannot bind.
* **P4's closed form** matches the measured Hebbian cosine to within 0.003.

## R4 — Literature
* Checked 32 references by web search. Corrections:
  * Lillicrap et al.'s full title;
  * the DeltaNet venue is unconfirmed;
  * the Mordvintsev author list.
* **Prior-art finding:** Irie et al. (2021, recurrent fast-weight programmers) already compose
  "query/key from recurrent state + delta-rule fast weights".
* MINICOLUMN's single-column primitive is therefore **not novel**. What remains open is the
  population, local learning and hardware residency.

## R5 — L1 budget (analytic)
* A bf16 inference column with its own weights takes about 16 tiles, so about 26 columns per
  core (2,808 per e150).
* The exact gate trace E_G (d·⌈(D+1)/32⌉ tiles) dominates learning state: 116 tiles per column,
  3 per core.
* Sharing weights across columns would leave state as the dominant cost (about 1.1 tiles per
  column). See HARDWARE-FINDINGS.

## R6 — MC-02, MC-03
* See RESULTS.md. Entries were appended as runs finished.
