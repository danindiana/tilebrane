# Round-2 results

**Status of evidence.**
- **R2-01** is a *confirmatory* run:
  - the protocol was frozen before the run (hashes in `manifests/FROZEN-PROTOCOLS.json`);
  - it used the round-1 reserved confirmation family, data seeds 3000–3004, with independent init seeds 3050–3054;
  - n = 5.
- **R2-02 to R2-06** are *exploratory*: dev2 seeds 5000–5001, two seeds each, no acceptance thresholds.
- **R2-07** is a single-device hardware measurement (hw2 seed 8000).
- **R2-08** (slot skip-write follow-up) is exploratory: dev2, paired against the R2-02 and R2-04 baselines. Its hypotheses and thresholds were registered before running.

Negative and null results are retained.

## R2-01 — reproduction of the principal round-1 comparisons (CONFIRMATORY)

Source files:
- results: `results/r2_01_confirm.json`;
- verdicts: `results/r2_01_confirm_verdicts.json`, produced by `tools/r2_01_verdicts.py` using the frozen thresholds verbatim;
- 45 checkpoints in `checkpoints/r2_01/`, with their sha256 recorded in the results file;
- wall time 992 s.

| claim | comparison | result (mean; per-seed range or paired diffs) | verdict |
|---|---|---|---|
| C1 | reservoir (n_h = d²) vs delta memory, load 0.5 | reservoir 0.23–0.29 / 0.08–0.14 / 0.06–0.09 (chance 0.25 / 0.125 / 0.0625) vs memory 0.89–0.91 / 0.93–0.94 / 0.96–0.99 at d = 8 / 16 / 32 | **ACCEPT** |
| C2 | local exact traces vs BPTT (Hebbian) | paired diff 0.000 on every seed, both interfaces; accuracy 0.981–0.989 | **ACCEPT** |
| C3 | mc_delta vs GRU (MC-03 base) | min mc 0.850 vs max GRU 0.326; diff +0.548 [0.536, 0.558] | **ACCEPT** |
| C4 | GRU+attention vs mc_delta | +0.144 [0.139, 0.148]; attention 0.9999 | **CONFIRMED: attention ≥ minicolumn** |
| C5 | fastweight_only vs clue-B-only reference | +0.031 [0.016, 0.046] (0.446 vs 0.415) | **ACCEPT** (fastweight_only ≈ forgetting clue A) |
| C6a | intact vs cross-unit lesion (A·h = 0 at test) | drop 0.025 [0.019, 0.032] | **ACCEPT**: cross-unit recurrence contributes little |
| C6b | retention lesion (h := 0 every step) | 0.424 vs clue-B-only 0.415 (diff +0.009 [−0.011, 0.027]); intact 0.856 | **ACCEPT**: without temporal retention, performance falls to the forget-clue-A level |
| C6c | trained with A ≡ 0 vs mc_delta | −0.004 [−0.008, 0.000] | **ACCEPT**: A is not needed |

Paired sign-flip p = 0.0625 for C3–C6a. With n = 5 that is the minimum attainable two-sided p, so these tests are reported as all-5-seeds-same-sign, not as conventional significance. The bootstrap CIs exclude 0 for C3, C4, C5 and C6a.

**Reported, not tested** (mc_delta, mean over 5 seeds):

| lesion | accuracy | drop from intact |
|---|---|---|
| leak lesion (drop (1−a)h, keep A·h) | 0.510 | −0.346 |
| memory lesion | 0.185 | — |

**Interpretation.**
- **Cross-unit recurrence vs temporal retention.** The round-1 lesion confounded these two; R2-01 separates them.
  - Mixing units through A is dispensable: the test-time lesion costs 0.025, and training without A costs 0.004.
  - Retaining a state over time is essential: the retention lesion falls to the clue-B-only reference, −0.432. Removing only the leaky carry-over while keeping A·h costs 0.346.
  - So the working state must persist across the delay to hold clue A. It does not need to be a cross-coupled recurrent network.
- **C2 caveat.** Identical accuracies are expected because the traces are mathematically exact (P3): the two learners follow the same trajectory up to float rounding. C2 therefore re-confirms the implementation at a ceiling task. It does not test locality under harder conditions; R2-05 does that.
- **C4.** Attention on this task is at ceiling. The minicolumn's 0.14 gap reproduces.

## R2-07 — e150 hardware pilot (one memory primitive)

Source files: `results/r2_07_hw_e150.json`, `results/r2_07_l1_fill_supplement.json` and `logs/r2_07_hw.log`.
- Device 0 (e150), single process, tt-metal/ttnn v0.55.0. The e75 was not touched.
- Temperature: 30.8 °C at start, 35.3 °C at end; limit 75 °C.
- Persistent state was ttnn **interleaved L1** (128 banks reported). Pages are striped over banks, so this is **not** a single-core residency measurement.
- Each tick processes a W = 32-row block: 32 reads and 32 writes (P9).
- Inputs were pre-staged in DRAM, and reads are written to DRAM.

| d | primitive | state (bf16) | synced latency median / p95 (µs/tick) | read-only (µs) | update cost (µs) | read rel. err vs fp32 | state rel. err | retrieval device / fp32 |
|---|---|---|---|---|---|---|---|---|
| 64 | delta | 8 KiB | 1535 / 1666 | 113 | 1422 | 0.0095 | 0.011 | 0.999 / 0.999 |
| 64 | slots (n = 32) | 8 KiB | 1037 / 1104 | 887 | 150 | 0.0043 | 0.0016 | 1.000 / 1.000 |
| 128 | delta | 32 KiB | 1461 / 1618 | 129 | 1332 | 0.0114 | 0.014 | 1.000 / 1.000 |
| 128 | slots (n = 64) | 32 KiB | 1627 / 1757 | 897 | 730 | 0.0052 | 0.0017 | 1.000 / 1.000 |
| 256 | delta | 128 KiB | 1731 / 1854 | 149 | 1582 | 0.0145 | 0.018 | 1.000 / 1.000 |
| 256 | slots (n = 128) | 128 KiB | 1510 / 1761 | 905 | 605 | 0.0060 | 0.0017 | 1.000 / 1.000 |

Reference points:
- An fp32 reference fed the **bf16-rounded inputs** has read error 0.0017–0.0027. The rest of the device error comes from bf16 arithmetic and bf16 state.
- **Reference op:** one synchronised 32×32 element-wise `add` takes 290 µs median (p95 298 µs).

**Sustained run** (d = 256, 3000 ticks per primitive; about 5 s each, so short):
- 250-tick window medians: delta 1713–1745 µs, slots 1582–1791 µs.
- Read error per window was flat:
  - delta 0.0146–0.0147;
  - slots 0.0060–0.0061.
- No drift over 3000 ticks.
- Retrieval was 1.000 on both.

**L1 measurements** (allocator view and greedy fill):
- The allocator reports 128 banks × 948,576 B. Allocations below address 524,320 are refused, so about 522 KB per bank is usable: **66.8 MB** for buffers of 128 tiles or more.
- Small interleaved buffers start at bank 0. A fill with 1-tile buffers reaches only 0.52 MB, and with 32-tile buffers 16.7 MB.
- The main results file's `usable_l1` field used 32-tile chunks and under-reports. The supplement corrects it.
- Live state per bank rose by 2 KiB (delta) or 4 KiB (slots) during runs; the idle baseline was 2048 B.

**Findings.**
1. **The primitive is overhead-bound at these sizes, not compute-bound.** Latency per tick is 1.0–1.7 ms and nearly flat in d (64 → 256, a 16× state increase). Latency is set by **how many ops a tick dispatches and of which type**:
   - a delta read (1 matmul) takes 113–149 µs per tick;
   - one synchronised 32×32 element-wise `add` takes 290 µs;
   - the 6-op delta update (2 matmuls + 4 element-wise: subtract, 2 × scale, add) takes 1.33–1.58 ms;
   - the 4-op slots read (matmul, scale, softmax, matmul) takes ≈ 0.89 ms.

   Per-op cost is *not* uniform: element-wise ops and softmax cost more than a small matmul here. The earlier draft summary "≈ ops × 290 µs" was corrected (deviation 6). Per-op costs were not isolated beyond these two reference points. The compute cost of the state is not visible. This directly contradicts any throughput estimate from theoretical core occupancy.
2. **Read vs update cost has opposite profiles.**
   - Delta: cheap read, expensive update.
   - Slots: expensive read (softmax), cheap FIFO write.
3. **Numerical agreement.**
   - bf16 slots stay within 0.6 % of fp32; delta stays within 1.5 %, rising slowly with d.
   - Neither drifts over 3000 ticks with λ = 0.95. The retrieval task here is easy (keys from the previous tick), so this is an agreement test, not a capacity test.
4. **Usable L1 is about 55 % of the per-bank figure.** Usable capacity also depends on buffer shape, so it must be measured, not computed.

Not done:
- per-core sharded placement;
- fused kernels;
- the e75;
- long (minutes) sustained runs.

## R2-02 — memory representations at a matched budget (EXPLORATORY, dev2 5000–5001)

Full tables are in `results/R2-TABLES-dev2.md`.
- Every model is the same Column2 (d = 32) holding 1056 persistent floats; only the memory differs.
- `unbounded` is the not-matched reference.
- The task is assoc2 (8 labels; chance 0.125).

| finding | evidence (seed means) |
|---|---|
| Slots are exact up to capacity (16), then collapse | P = 16: 0.91; P = 24: 0.66–0.68; P = 32: 0.52–0.56 (all slot variants) |
| Matrix memories degrade more gracefully with load | delta 0.93 / 0.84 / 0.74 and hybrid 0.92 / 0.84 / 0.74 at P = 16 / 24 / 32 |
| The delta rule resists key correlation; Hebbian does not (H2-2 supported) | ρ = 0.6: delta 0.95, Hebbian 0.78; ρ = 0.8: 0.83 vs 0.54. Slots: 0.91–0.99 at ρ = 0.8 |
| The learned write gate rejects irrelevant-source items in matrix memories (H2-3 supported for matrices) | gate rel / irr: Hebbian 0.57 / 0.05, delta 0.48 / 0.06, hybrid 0.43 / 0.05; accuracy flat to irrelevant = 16 |
| The replacement policy matters under distractors | irrelevant = 16: weakest-gate eviction 1.00 vs FIFO 0.72 |
| FIFO forgets oldest; matrices forget uniformly | P = 24 by age 0–7 / 8–15 / 16–23: FIFO 1.00 / 0.80 / 0.19; delta 0.84 / 0.83 / 0.84 |
| Hard-NN ≈ softmax slots on partial cues (H2-4 not supported) | partial = 0.5: hardnn 0.92 vs slots 0.91–0.92 |
| **Slot memories collapse with long delays**; matrices do not | delay 16 / 32 (outside training): slots 0.24–0.28; Hebbian 0.97, delta 0.98, hybrid 0.98 |

**Negative results and their mechanism.**
1. **`slots_gated` failed everywhere** (0.21–0.43, even at P = 4).
   - Its write decision `g.detach() > 0.5` receives no gradient. The gate drifted below threshold and most items were never written.
   - This is a defect of the hard-threshold design, not evidence against gated slots in general.
2. **The slot delay collapse is a replacement-policy failure.**
   - Every tick claims a slot, including filler ticks, and the learned slot gates are near-uniform (≈ 0.02). So "weakest" eviction behaves as age-based eviction.
   - Delay therefore consumes capacity with time instead of content.
   - Matrix memories scale each write by the gate, which is ≈ 0 for fillers, so idle ticks cost nothing.
   - **Design implication:** a bounded slot store for persistent modules needs a trainable *skip-write* path. Not run this round.
3. **Unexplained:** hard-NN at P = 24 retrieves *older* items better: 0.48 / 0.64 / 0.87 by age.

## R2-03 — candidate preservation in delayed ambiguity (EXPLORATORY; instruments the R2-04 d = 32 models)

Method:
- Linear ridge probes are fitted on 2048 episodes and tested on 1024.
- Every probe is repeated on the **untrained** model with the same initialisation (control).
- Write fidelity uses an oracle read: the memory at t_B − 1 is queried with each item's own write key.

| model (trained) | clue-A row from h at t_B−1 (untrained) | candidate-set Jaccard from h (chance 0.235; untrained ≈ 0.40) | target item intact in memory | clue-B read → label | loss at writes / at read | accuracy with each candidate's b substituted |
|---|---|---|---|---|---|---|
| slots | 0.97 (0.66) | 0.57 | 1.00 | 0.975 | 0.00 / 0.03 | 0.98 |
| slots_cand | 0.88 (0.57) | **1.00** | 1.00 | 1.00 | 0.00 / 0.00 | 1.00 |
| hardnn | 0.97 (0.58) | 0.74 | 1.00 | 0.97 | 0.00 / 0.03 | 0.96 |
| hebbian | 0.63 (0.73) | 0.57 | 0.69 | 0.49 | **0.32 / 0.19** | 0.51 |
| delta | 0.76 (0.68) | 0.91 | **1.00** | 0.86 | **0.00 / 0.14** | 0.85 |
| hybrid | 0.48 (0.59) | 0.49 | 0.71 | 0.46 | 0.29 / 0.25 | 0.46 |
| unbounded | 0.99 (0.66) | **0.41** | 1.00 | 0.99 | 0.00 / 0.01 | 1.00 |
| recurrent (h = 1024) | 0.98 (0.99) | 0.51 | — | — | — | 0.31 |

**Findings.**
1. **The delta-rule column's deficit is lost at the read, not the write** (H2-5 supported).
   - The target item survives in memory (oracle-read fidelity 0.999).
   - Probes recover the candidate set (Jaccard 0.91 from h, 0.95 from h + memory).
   - The actual clue-B read recovers the label only 0.86 of the time.
2. **Hebbian and hybrid lose information on both sides.** Writes lose about 0.3 (interference) and reads lose a further 0.2–0.25. Both sit near the clue-B-only reference (0.42).
3. **Candidate preservation is not necessary.**
   - Unbounded attention reaches 0.99 while its working state carries *no more* candidate-set information than an untrained model (0.41 vs 0.42).
   - It keeps clue A (0.99) and performs a joint (A, B) retrieval at read time.
   - So "intersection" can be implemented by a conjunctive read over exact items instead of an explicit candidate set.
4. **The explicit candidate register works mechanistically** (Jaccard 0.999, accuracy 1.00), and it is the only model invariant to clue order:

   | order | slots_cand | others |
   |---|---|---|
   | B before A | 1.00 | ≤ 0.40 |
   | clue A before the items | 0.44 | — |

   With clue A first, the register has nothing to attend to yet.
5. **Probe controls are essential.** Untrained models decode clue A at t_A *better* than trained ones (0.90–0.96 vs 0.63–0.84). What training adds is **persistence** of clue A to t_B − 1 (slots 0.97 vs 0.66 untrained).
6. **Timing.** Delay 16 hurts slot models (0.34–0.44) for the R2-02 replacement reason. Delta (0.86) and unbounded (1.00) are delay-invariant.

H2-6: the candidate register improves accuracy over plain slots: 1.00 vs 0.98 at base, 0.89 vs 0.84 at delay 8, 0.88 vs 0.75 with 8 distractors (R2-04). Two seeds only.

## R2-04 — matched-resource scaling (EXPLORATORY)

Setup:
- MC-03 task family; d ∈ {16, 24, 32, 48}; 8 primitives; 2 seeds; 4000 steps.
- Costs are analytic (`r2/memory.ops_per_tick`): persistent bytes (bf16), FLOPs per tick, state bytes touched per tick, and measured training wall time.
- Frontiers are listed in `results/R2-TABLES-dev2.md`.

| finding | evidence |
|---|---|
| Recurrent state of S floats stays at the GRU level at every budget (H2-7, recurrent part supported) | 0.29–0.32 for S = 256 … 2304 floats; it is on a frontier only as the cheapest point |
| Delta saturates at ≈ 0.86 from d = 32 | d = 16 / 24 / 32 / 48: 0.50 / 0.83 / 0.86 / 0.87; delay-invariant to 48 |
| Hebbian never leaves the clue-B-only level | 0.45–0.50 at every d |
| Hybrid is unstable across seeds | d = 24: 0.52 / 0.78; d = 48: 0.60 / 0.86; d = 32: 0.45 |
| Slots win at short delay but collapse as delay grows **inside** the training range (H2-7 slot part **not supported**) | d = 32: delay 2 / 8 / 16 = 0.96 / 0.83 / 0.32; d = 48: 0.98 / 1.00 / 0.83 |
| The explicit candidate register shifts the slot curve up | d = 32: delay 8 0.89 vs 0.83; distractors 8 0.88 vs 0.75; load 8 0.80 vs 0.72 |
| Unrestricted attention dominates accuracy, and its cost grows with T (H2-8: advantage grows with length — supported) | ≥ 0.93 everywhere; persistent bytes at d = 16 grow from 896 (T = 13) to 3840 (T = 59) |

**Frontier summary.**
- **Short sequences** (delay 2): slots and slots_cand form the persistent-byte frontier up to 0.999.
- **Long or loaded sequences** (delay ≥ 16, load 8): the frontier is recurrent → delta/d16 → delta/d24 (0.83) → unbounded.
- In the **bounded-state** regime, the delta matrix is the best primitive above ~1.2 kB, because it does not spend capacity on time.
- No bounded primitive here exceeds 0.87 on long delays. Unbounded attention reaches 0.99 at ≥ 1.8 kB *and growing*.

## R2-05 — forward-local gradient compression (EXPLORATORY)

Setup:
- Memory-only round-1 column; d_k = d_v = 16.
- assoc2 with 8 irrelevant-source items; 3000 steps; 2 seeds.

| learner | trace floats | accuracy (irr 8 / 0 / 16 ood) | gate-gradient cosine to autograd (init / end) | gate rel / irr |
|---|---|---|---|---|
| Hebbian BPTT | — | 0.990 / 0.989 / 0.986 | — | 0.52 / 0.04 |
| exact traces | 9472 | identical to BPTT | 1.00 / 1.00 | identical |
| no_gate | 1024 | **0.906** / 0.988 / **0.802** | 0 | 0.88 / 0.88 (frozen) |
| meanx | 1314 | 0.986 / 0.989 / 0.977 | 0.84 / 0.52 | 0.30 / 0.10 |
| sketch r = 1 | 1280 | 0.988 / 0.990 / 0.980 | 0.13 / 0.16 | 0.62 / 0.18 |
| sketch r = 4 | 2048 | 0.990 / 0.989 / 0.985 | 0.23 / 0.31 | 0.56 / 0.09 |
| sketch r = 8 | 3072 | 0.990 / 0.990 / 0.984 | 0.40 / 0.40 | 0.50 / 0.07 |
| delta BPTT | — | 0.990 / 0.989 / 0.989 | — | 0.28 / 0.02 |
| delta approx traces | 9472 | 0.986 / 0.984 / 0.985 | 0.59 / 0.85 (W_K: 0.70) | 0.51 / 0.02 |

**Findings.**
1. Non-gate gradients are exact in every compressed mode (P8, tests). All learning differences therefore come from the gate.
2. **Freezing the gate costs accuracy only when distractors exist** (H2-9 supported): −0.08 at 8 irrelevant items, −0.18 at 16, none at 0.
3. **Gate-gradient fidelity barely matters for learning.**
   - Rank-1 sketches carry 1280 floats, against 9472 exact (≈ 7× less). Their gate cosine is only 0.13–0.16, yet they learn the gate (0.62 vs 0.18) and reach within 0.006 of exact.
   - The gate needs the *sign/direction* of a small number of features, which an unbiased noisy estimate provides.
4. **Delta-rule approximate traces work** (H2-10 supported, the gap is small): 0.986 vs 0.990. W_K cosine is only 0.70, so the approximation is crude but sufficient here.
5. **Caveat:** the task is still near ceiling (0.99), so it discriminates poorly. A harder local-learning task is needed before treating learners as equivalent.

**Hardware suitability.**
- exact = 10 bf16 tiles per column;
- no_gate = 1 tile;
- meanx and sketch-1 = 2 tiles;
- sketch-8 = 3 tiles.

The E_G 3-tensor dominates. The tile-friendly options are sketch-r (a matmul per step) and meanx (outer product plus vector).

## R2-06 — collective-computation pilot (EXPLORATORY)

Layout:
- 8 columns on a ring.
- Column 4 sees only the write phase. Column 2 sees only clue A. Column 6 sees only clue B.
- Column 0 is the only decision port and sees no input.
- Messages take one tick per hop, and 8 think ticks follow clue B.
- Persistent state is 2176 floats in total in every condition. Centralised = one column seeing everything with the same total state.
- 3000 steps, 2 seeds. Chance = 0.125; the forget-clue-A reference ≈ 0.42.

| routing | memory | msg floats/tick | base | 2×2 | delay 8 (ood) | comm lesion | msgs permuted |
|---|---|---|---|---|---|---|---|
| none | slots / delta | 0 | 0.116 / 0.116 | 0.13 | 0.12 | — | — |
| oracle (2→4, 6→4, 4→0) | slots | 48 | 0.517 | 0.786 | 0.401 | 0.136 | 0.128 |
| oracle | delta | 48 | 0.538 (0.30 / 0.77) | 0.677 | 0.541 | 0.125 | 0.148 |
| learned content routing | slots | 128 | 0.410 | 0.552 | 0.417 | 0.136 | 0.131 |
| learned content routing | delta | 128 | 0.301 | 0.401 | 0.291 | 0.128 | 0.144 |
| local ring | slots | 256 | 0.272 | 0.361 | 0.265 | 0.132 | 0.127 |
| local ring | delta | 256 | 0.207 | 0.261 | 0.201 | 0.114 | 0.125 |
| centralised (1 column, same total state) | slots | 0 | 0.428 | 0.542 | 0.444 | — | — |
| centralised | delta | 0 | **0.835** | **0.981** | 0.755 | — | — |

**Findings.**
1. **The no-communication control is at chance**, as designed: no module alone has the information.
2. **Every communicating variant falls to chance when messages are lesioned or permuted across episodes.** Their above-chance accuracy is therefore genuinely produced by inter-module messages carrying episode-specific content. This is the clearest positive result of the pilot.
3. **The positive control is NOT solved at 3000 steps.**
   - Oracle routing reaches 0.52–0.54, far below the centralised delta column (0.835).
   - Oracle delta is seed-unstable (0.30 vs 0.77).
   - Under the brief's "positive control first" rule, the routing comparison below is **not interpretable as a statement about routing capability**. It reflects how hard the distributed system is to optimise at this budget.
4. With that caveat, the ordering is oracle > learned (128 floats/tick) > local ring (256 floats/tick), and slots > delta in every distributed condition. Delta is the reverse winner when centralised.
   - Learned content routing beats fixed local routing while sending half the message floats.
   - Only the oracle exceeds the forget-clue-A reference (0.42). The distributed systems mostly fail to deliver clue A *and* combine it.
5. **Matched-resource centralisation wins clearly** (0.835 vs ≤ 0.54). At this scale, distributing the same state across modules costs accuracy. Distribution must earn its cost through other properties (locality, bandwidth, fault isolation), none of which were measured here.

**Follow-up: oracle positive control at 9000 steps** (protocol deviation 4; `results/r2_06_dev2_s9000_oracle-slots_oracle-delta_evalonly.json`)

| routing | memory | steps | base | 2×2 | delay 8 (ood) | comm lesion | msgs permuted |
|---|---|---|---|---|---|---|---|
| oracle | delta | 9000 | **0.836** (0.831 / 0.840) | 0.975 | 0.829 | 0.123 | 0.132 |
| oracle | slots | 9000 | 0.535 (0.563 / 0.506) | 0.785 | 0.403 | 0.126 | 0.124 |
| centralised | delta | 3000 | 0.835 | 0.981 | 0.755 | — | — |

6. **The positive control is reachable with delta memory.**
   - With 3× the training, oracle-routed delta modules match the centralised delta column at the same total state: 0.836 vs 0.835. They exceed it out of distribution (delay 8: 0.83 vs 0.76).
   - Seed 5000 went from 0.30 to 0.83, so the 3000-step deficit was **optimisation speed**, not capacity.
   - Oracle-routed slots did not improve (0.52 → 0.54). The distributed slot system is capacity- or design-limited, consistent with the slot replacement problem in R2-02 and R2-04.
   - Messages remain necessary: lesion or permutation → chance.
7. **Revision of finding 5.** At matched total state, distribution cost *training time*, not final accuracy, for oracle-routed delta modules. Fixed-local and learned routing were **not** re-trained at 9000 steps, so the routing comparison (finding 4) remains confounded by unequal convergence.

How this result was obtained:
- The 9000-step training run finished, but its results file failed to save because of a path-concatenation bug.
- The saved checkpoints were therefore evaluated with `--eval_only`, using the identical evaluation code.
- That path was validated by re-evaluating the 3000-step oracle-delta checkpoints: every metric and the checkpoint sha256 matched the recorded values exactly (`results/r2_06_dev2_s3000_oracle-delta_evalonly.json`).
- The training curves and wall time of the 9000-step run were lost.

## R2-08 — slot memory with a trainable skip-write (EXPLORATORY follow-up)

**Motivation.** In R2-02 and R2-04, slot memories collapsed with delay because every tick claimed a slot.

**What was tested.** Two new write policies (`r2/memory.py`), each with the same state as plain slots (1056 floats at d = 32):
- **skip_st**: an exact write-or-skip in the forward pass, with a straight-through gradient to the gate;
- **skip_soft**: a continuous blend, slot ← (1−g)·slot + g·new.

Both evict the weakest slot.

**Method.**
- The R2-02 and R2-04 job functions were reused unchanged, with the same seeds and evaluation episodes, so all comparisons are paired.
- Hypotheses H2-13a–d and their thresholds were registered in `HYPOTHESES-R2.md` before any R2-08 code ran.
- Files:
  - results: `results/r2_08_dev2.json`;
  - tables: `results/R2-08-TABLES-dev2.md`;
  - verdicts: `results/r2_08_dev2_verdicts.json` (from `tools/r2_08_report.py`);
  - checkpoints: `checkpoints/r2_02/slots_skip_*` and `checkpoints/r2_04/slots_skip_*`.

### Pre-registered verdicts: the predicted winner was wrong

| id | prediction | result | verdict |
|---|---|---|---|
| H2-13a | skip_st removes the assoc2 delay collapse | delay 16 / 32: 0.65 / 0.31; P ≤ 16 drops to 0.59 | **INCONCLUSIVE** (fails the "supported" bar; above the "contradicted" bar at delay 16) |
| H2-13b | skip_st on MC-03, d = 32, delay 16 ≥ 0.80 | 0.331 (plain slots 0.321) | **CONTRADICTED** |
| H2-13c | skip_st write weight: items − fillers ≥ 0.5 | 0.12 (assoc2), 0.19 (MC-03) | **CONTRADICTED** |
| H2-13d | skip_soft worse than skip_st by ≥ 0.05 | skip_soft **better** by 0.35 (assoc2) and 0.67 (MC-03) | **CONTRADICTED** (opposite direction) |

### What actually happened (seed means; paired diffs list both seeds)

**`skip_soft` removes the delay collapse.**

| task | setting | skip_soft | baseline | paired diff |
|---|---|---|---|---|
| assoc2 | delay 16 | **1.000** | slots_weakest 0.250 | +0.743 / +0.758 |
| assoc2 | delay 32 | **1.000** | slots_weakest 0.244 | — |
| assoc2 | P = 4 / 8 / 16 | **1.000** | — | — |
| assoc2 | P = 24 | 0.691 | slots_weakest 0.676 | +0.016 |
| assoc2 | irrelevant = 16 | 1.000 | — | — |
| MC-03, d = 32 | delay 16 | **0.998** | plain slots 0.321 | +0.685 / +0.668 |
| MC-03, d = 32 | delay 16 | 0.998 | delta 0.854 | +0.149 / +0.139 |
| MC-03, d = 32 | delay 16 | 0.998 | unbounded attention 0.998 | — |
| MC-03, d = 24 | delay 48 | 0.955 | delta 0.831 | +0.119 / +0.130 |

- At P = 24 capacity still binds (0.691 vs 0.676), as it should.
- **Mechanism (from checkpoints, MC-03, d = 32, delay 16):** skip_soft writes **100 %** of item ticks and 100 % of clue-A ticks with g > 0.5, but only **0.1–0.3 %** of filler ticks. The gate learned exactly "store content, skip time". So the H2-13c mechanism holds, but for the soft variant.
- **New long-horizon frontier:**
  - At delay 48, skip_soft with d = 24 (1216 B, 0.955) and d = 32 (2112 B, 0.979) dominate delta at equal bytes (0.831 / 0.856).
  - Unbounded attention is still higher (0.996), but needs ≥ 3840 B and grows with T.
  - This revises the R2-04 conclusion that "slots leave the long-horizon frontier". That was a property of write-every-tick slots, not of slot memory.

**`skip_st` collapses to "never write".**
- From the same checkpoints: only **10–13 %** of item ticks and 5–13 % of clue-A ticks are written, against ≤ 1 % of fillers.
- The hard skip learned to skip, but it also skips the content. Accuracy stays at or below plain slots: MC-03 0.25–0.48; assoc2 0.31–0.78 with large seed spread.
- Likely reason (not tested): at w = 0 the straight-through gradient sees only the local cost of displacing the evicted slot. The benefit of storing an item is realised many ticks later through the read, so the gradient is biased toward skipping. The soft blend delivers that benefit continuously.

### Unexplained regression (open)

skip_soft at **d = 48** collapses at delays 32 and 48: 0.191 / 0.161 and 0.228 / 0.181 per seed. Both delays are outside the 1–16 training range. d = 24 and 32 stay ≥ 0.95.

Hypothesis, *not* tested: with 24 slots, about 14 slots remain empty after the write phase. Small-weight filler blends (g ≈ 0.09) accumulate in many of them, diluting the read. Smaller memories have fewer empty slots to absorb junk. Test this by reading the attention mass on filler-written slots.

### Status

- Two seeds; exploratory.
- skip_soft emerged as the winner **post hoc**, against the registered prediction. Any claim for it needs a fresh confirmation run (confirm2) with its own frozen thresholds.

## Protocol deviations

1. **R2-07 script corrections after a failed first device run** (log overwritten; numbers in the first run matched the second for every entry that was valid):
   - The first run hit an L1 out-of-memory error in the sustained phase, because intermediate tensors were not deallocated and reads were held in L1.
   - Slots at d = 64 gave invalid results: a zero-width slice when n = W.
   - The L1 view was read after the state had been freed.

   All three were fixed before the reported run.
2. **R2-07 `usable_l1`** in the main file used 32-tile chunks and under-reports. It was re-measured with 1/32/128/256-tile chunks (supplement file).
3. **R2-04 sequence-length cost.** The `unbounded` reference sizes its store to the sequence actually presented (one slot per step), so its state cost grows with T. This is the intended "unrestricted attention" baseline; it is not budget-matched.
4. **R2-06 oracle positive control re-trained at 9000 steps.**
   - This happened *after* the 3000-step results showed it unsolved.
   - `--configs` was added to the script to run that subset. The checkpoints are suffixed `_s9000` so the 3000-step checkpoints (sha256 recorded) are not overwritten.
   - The results save failed (path `+` str bug, `logs/r2_06_dev2_oracle_s9000.log`). Results were recovered by `--eval_only` evaluation of the saved checkpoints, validated as exact on the 3000-step checkpoints. Training curves for this run are lost.
5. **R2-03 instruments R2-04 checkpoints.** No separate R2-03 training was done, so R2-03 inherits R2-04's training mixture and seeds.
6. **R2-07 interpretation corrected after publication of the first draft.** "Latency ≈ ops × 290 µs" contradicted the 113–149 µs single-matmul read tick. The text now states only what was measured: flat in d, dependent on op count and type. The claim that 1-tile buffers all land in bank 0 is an inference from 0.52 MB ≈ one bank's usable range; it was not observed directly.
