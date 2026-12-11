# Round-2 hypotheses

**Status of these hypotheses.**
- Written before any dev2 result of R2-02 to R2-06 was inspected (2026-12-10, while those runs were in progress).
- dev2 runs are **exploratory**: two seeds, no acceptance thresholds. Nothing here is confirmed until it is re-tested on the reserved confirm2 family (7000–7099) under a frozen protocol.
- R2-01 is the exception: it was run under a frozen protocol on the reserved round-1 confirmation family.

| id | experiment | hypothesis | what would contradict it |
|---|---|---|---|
| H2-1 | R2-02 | At a matched 1024-float budget, slot memories retain exact items up to their slot count. Accuracy collapses with load beyond it, and how it collapses depends on the replacement policy: FIFO loses oldest, weakest loses lowest-gate. | Slot accuracy degrades smoothly below capacity, or the policies are indistinguishable at P = 24. |
| H2-2 | R2-02 | Matrix memories (hebbian, delta) degrade gradually with load and with key correlation ρ. Delta beats Hebbian at ρ ≥ 0.6 because its error-correcting write decorrelates. | Hebbian ≥ delta at high ρ. |
| H2-3 | R2-02 | Irrelevant-source distractors are rejected by the learned write gate (gate_irr ≪ gate_rel) in every gated memory. | gate_irr ≈ gate_rel while accuracy still holds; that would mean the rejection happens at read, not write. |
| H2-4 | R2-02 | Hard nearest-neighbour reads match softmax slots on clean cues and lose on partial or noisy cues. | hardnn ≥ slots at partial = 0.5. |
| H2-5 | R2-03 | The round-1 mc_delta deficit relative to attention arises at the **read**, not the write. The final memory still holds the target item (high write fidelity), but the clue-B read does not isolate it. | Low write fidelity for the target item. |
| H2-6 | R2-03 | An explicit candidate register (slots_cand) improves delayed-ambiguity accuracy over plain slots at the same d. | No improvement, or a gain within seed noise. |
| H2-7 | R2-04 | At equal persistent bytes, bounded slot attention is Pareto-dominant over matrix memories on delayed ambiguity. A purely recurrent state of S floats is dominated by every fast-memory primitive. | Recurrent on the frontier, or matrix memory dominating slots. |
| H2-8 | R2-04 | Unbounded attention's advantage grows with sequence length and load, while its state cost grows linearly with T. | No accuracy advantage over bounded slots within the training range. |
| H2-9 | R2-05 | Every compressed trace keeps non-gate gradients exact (true by construction). Learning differs only through the gate, so `no_gate` loses accuracy only when irrelevant-source distractors are present. | `no_gate` equal to exact with irrelevant = 8. |
| H2-10 | R2-05 | Delta-rule approximate traces learn, but below delta BPTT. | approx ≥ BPTT, or approx at chance. |
| H2-11 | R2-06 | With no communication the port is at chance, by construction. Oracle routing solves the task (positive control). Local ring routing can learn the 2-hop and 4-hop relay within 8 think ticks. Lesioning communication or permuting messages returns accuracy to chance. | Above-chance accuracy without communication (a leak), or permuted messages that preserve accuracy. |
| H2-12 (**post hoc**: written after the R2-07 run had been inspected; descriptive only) | R2-07 | On the e150, per-tick latency of a single small memory primitive is dominated by host dispatch, not by d, for d ≤ 256. bf16 state agrees with an fp32 reference of the same rule to ≈1 % relative error and does not drift over thousands of ticks. | Latency that scales with d², or error that grows with ticks. |

## Follow-up (R2-08, slot skip-write), registered 2026-12-10 before any R2-08 code was run

R2-08 is exploratory: dev2 seeds 5000–5001, the same evaluation streams as R2-02 and R2-04, so comparisons are paired. The thresholds below were fixed before running. They are decision aids, not confirmatory tests.

| id | hypothesis | supported if | contradicted if |
|---|---|---|---|
| H2-13a | A slot memory whose write can be **skipped**, with a straight-through gradient to the gate (`skip_st`), removes the delay collapse on assoc2 at no budget cost. | R2-02 delay 16 and 32 accuracy ≥ 0.90 (baseline slots_weakest: 0.25 / 0.24), while P ≤ 16 accuracy stays ≥ 0.90 | delay 16 < 0.50 |
| H2-13b | The same holds on delayed ambiguity (MC-03). | R2-04 d = 32, delay 16 ≥ 0.80 (baseline slots: 0.32) | d = 32, delay 16 < 0.50 |
| H2-13c | The mechanism is gating, not something else: the learned write weight is high on item ticks and low on filler and delay ticks. | mean write weight on items − on fillers ≥ 0.5 | difference < 0.2 |
| H2-13d | A soft (blending) skip (`skip_soft`) is worse than the hard straight-through skip, because partial writes corrupt the evicted slot. | skip_soft < skip_st by ≥ 0.05 at delay 16 (either task) | skip_soft ≥ skip_st |
