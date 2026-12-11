# Round-2 adversarial audit

Each item gives the threat, where it applies, its status, and what would resolve it. Status values:
- **open**: unresolved;
- **mitigated**: partly addressed;
- **closed**: addressed in this round.

| id | threat | applies to | status |
|---|---|---|---|
| B-01 | **Two seeds only** for R2-02 to R2-06; no acceptance thresholds. Seed ranges are reported, but two points do not estimate variance. Every R2-02 to R2-06 statement is a dev2 observation. | R2-02…06 | **open**: needs confirm2 (7000–7099) under a frozen protocol |
| B-02 | **Hard-threshold gated slots never trained** (gradient-free `g.detach() > 0.5`). "Gated replacement" was therefore not fairly evaluated. | R2-02 | **open**: needs a straight-through or soft-skip write |
| B-03 | **Slot write-every-tick design** produces the delay collapse. A different slot design (skip-write) may remove it, so the R2-04 frontiers are conditional on this design. | R2-02, R2-03, R2-04 | **mitigated by R2-08**: the soft skip-write removes the collapse (1.00 / 0.998). The R2-04 slot frontier statements apply to write-every-tick slots only. |
| B-04 | **Matched persistent floats ≠ matched everything.** Parameter counts differ slightly: hybrid +515 params. The recurrent arm's S-float state also enlarges its input/recurrent weights (12.8 k params vs 6.8 k at d = 16). | R2-02, R2-04 | **mitigated**: parameter counts are recorded per run |
| B-05 | **The `unbounded` reference is sized to the presented sequence.** It is not budget-matched, and its byte cost depends on T. It is labelled as a reference in every table. | R2-02, R2-04 | **closed** (disclosed) |
| B-06 | **Cost model is analytic**, not measured. FLOPs per tick and bytes touched come from `ops_per_tick`. The training wall times were measured on a contended 16-core CPU (load up to ~40). | R2-04 | **open** for absolute timings; the orderings are robust |
| B-07 | **Linear probes on 32-d states vs a 1024-d recurrent state.** Probe capacity differs. Untrained controls bound this, but do not equalise it. | R2-03 | **mitigated** |
| B-08 | **Write fidelity uses an oracle read with each item's own *write* key.** It measures whether the item is recoverable by the model's own key path, not by an arbitrary decoder. A lossy memory could still hold the item under a different query. | R2-03 | **mitigated** (stated) |
| B-09 | **Order and timing variants are out of distribution.** Models were trained A-then-B only, so the B-then-A collapse is generalisation failure, not an inability to represent the order. | R2-03 | **closed** (disclosed) |
| B-10 | **R2-05 task near ceiling (0.99).** Learners are hard to separate; "equivalent" claims are weak. | R2-05 | **open** |
| B-11 | **Sketch gate cosine is low (0.13–0.40), yet learning matched.** Possible explanation: the gate gradient is a small part of the loss landscape on this task. This does not generalise to tasks where gating is the bottleneck. | R2-05 | **open** |
| B-12 | **Hardware latency is host-dispatch-bound.** Per-op cost varies by type (single matmul tick 113–149 µs, element-wise add 290 µs). Measured per-tick latency says nothing about fused or persistent kernels, and nothing about device-side compute cost. | R2-07 | **closed** (disclosed); fused kernel not attempted |
| B-13 | **Interleaved L1 ≠ per-core residency.** All R2-07 tensors are striped over 128 banks, so no single-core claim is made. | R2-07 | **closed** (disclosed) |
| B-14 | **"Sustained" = 3000 ticks ≈ 5 s.** Not a thermal or long-run test: temperature rose only from 31 to 35 °C. | R2-07 | **open** |
| B-15 | **R2-07 retrieval task is trivial** (queries are keys from the previous tick). The retrieval figures confirm numerical agreement only. | R2-07 | **closed** (disclosed) |
| B-16 | **Block-parallel delta (P9)** differs from the sequential rule trained on CPU. Device and CPU training results are not interchangeable. | R2-07 | **closed** (disclosed) |
| B-17 | **R2-07 script edited after a failed first device run.** A memory leak, the n = W slice, and when the L1 view was read were all fixed. The first run's log was overwritten; its valid numbers matched the second run's. | R2-07 | **closed** (protocol deviation 1) |
| B-18 | **R2-01 used the round-1 confirmation family.** These seeds are now spent and must not be reused for further confirmation. | R2-01 | **closed**: confirm2 remains untouched |
| B-19 | **R2-01 C2 is trivially satisfied** when the traces are exact: identical trajectories. It confirms implementation, not a learning claim. | R2-01 | **closed** (disclosed) |
| B-20 | **Code changes after freeze.** `r2/memory.py` and `r2/column.py` gained `extra_bias` and `cand` after the R2-01 freeze. R2-01 imports neither; it uses round-1 code and `r2/common.py`, both unchanged, and the frozen hashes verified at run time. | R2-01 | **closed** |
| B-21 | **R2-06 collective pilot uses one fixed spatial layout and 8 think ticks.** Routing results may depend on hop distance vs tick budget. | R2-06 | **open** |
| B-22 | **HYPOTHESES-R2 timing.** H2-1 to H2-11 were written before the dev2 results were inspected. H2-12 is post hoc and labelled so. | all | **closed** |
| B-23 | **R2-06 9000-step oracle results recovered by checkpoint evaluation.** The training run's results file failed to save (script bug), so its training curves and wall time are lost. The evaluation path was validated as exact on the 3000-step checkpoints. Only the oracle routings were trained longer, so the routing comparison is unconverged. | R2-06 | **mitigated** |
| B-24 | **R2-08 winner is post hoc.** The pre-registered prediction (hard straight-through skip > soft skip) was contradicted. skip_soft's advantage was not a registered hypothesis, and has 2 seeds. | R2-08 | **open**: needs confirm2 with frozen thresholds |
| B-25 | **R2-08 skip_soft d = 48 collapse** at delays 32 and 48 (outside the training range, ≈ 0.2) is unexplained. | R2-08 | **open** |
| B-26 | **R2-08 straight-through failure may be tuning-specific.** Gate bias init (+2), threshold 0.5 and learning rate were not varied. The skip_st result is "failed under the R2-02/R2-04 training recipe", not "straight-through cannot work". | R2-08 | **open** |
