# MINICOLUMN Round 2 — final report

**Question.** Which memory and learning primitives suit distributed adaptive modules?

**Evidence standards.**
- **R2-01** is confirmatory: frozen protocol, reserved seeds, n = 5.
- **R2-02 to R2-06** are exploratory: dev2, two seeds, no thresholds.
- **R2-07** is a single-device measurement.

Details are in `RESULTS-R2.md`, threats in `AUDIT-R2.md`, and theory in `FORMAL-MODELS-R2.md`.

## What is now established (R2-01, confirmatory)

All 8 pre-registered round-1 claims reproduce with independent initialisation seeds:
- the reservoir fails at binding;
- exact local traces equal BPTT;
- the minicolumn beats the GRU by +0.55;
- attention beats the minicolumn by +0.14;
- the fast-weight-only column ≈ forgetting clue A.

The round-1 "recurrence lesion" is now split into two separate effects:
- **cross-unit recurrence is dispensable**: −0.025 when lesioned at test, −0.004 when trained without it;
- **temporal retention of the working state is essential**: removing it drops accuracy to the forget-clue-A level, −0.43.

## What round 2 suggests (exploratory, needs confirm2)

1. **No single bounded primitive wins.** The failure modes are complementary:
   - **Bounded slots** are exact up to capacity, robust to key correlation, and good at short horizons. They collapse when time (delay ticks) consumes capacity, because every tick claims a slot.
     - **R2-08 follow-up:** a *soft* skip-write (slot ← (1−g)·slot + g·new) removes this collapse at no state cost. It reaches 1.00 at delays 16 and 32 on assoc2 and 0.998 on MC-03 (d = 32, delay 16). That beats delta (0.854) and matches unbounded attention, with a fixed 2 KB state. The learned gate stores 100 % of items and ≤ 0.3 % of idle ticks.
     - The pre-registered favourite, a hard straight-through skip, instead collapsed to almost never writing (10–13 % of items).
     - Caveats: the soft variant was the winner post hoc; it regresses at d = 48 for delays beyond training (≈ 0.2); 2 seeds.
   - **Delta matrices** degrade gracefully with load, resist correlation far better than Hebbian, and are delay-invariant (gated writes make idle ticks free). They saturate at ≈ 0.86 on delayed ambiguity.
   - **Hebbian and the tested hybrid** were weakest; the hybrid was also seed-unstable.
   - **A purely recurrent state** of the same size never left the GRU level (≈ 0.31) at any budget.
2. **The delta column's deficit relative to attention is lost at the read, not the write.** The target item stays fully recoverable in memory (0.999), and the candidate set is decodable (0.91). The single clue-B read extracts the label only 0.86 of the time. → Improve the *read*, for example with a conjunctive / two-stage query. Do not enlarge the store.
3. **Explicit candidate preservation is sufficient but not necessary.** Unbounded attention solves the task with no decodable candidate set by doing a conjunctive read over exact items. An explicit candidate register over slots reaches 1.00 and is the only clue-order-invariant model.
4. **Sharpening a matrix read cannot emulate attention** (P7, a two-item counterexample). Slot attention and matrix memories are different primitives, not points on one temperature axis.
5. **Local learning can be compressed cheaply.**
   - Non-gate trace gradients are exact in every compressed mode.
   - A rank-1 random sketch of the gate trace (≈ 7× smaller, 2 bf16 tiles) learns as well as the exact 10-tile trace, despite poor gradient agreement.
   - Approximate delta-rule traces learn to within 0.004 of BPTT.
   - The task is near ceiling, so these equivalences are weak.
6. **Distribution costs optimisation time, not (necessarily) accuracy.**
   - In the 8-column pilot, messages demonstrably carry episode information: lesion or permutation → chance.
   - At 3000 steps every distributed variant trailed a centralised column with the same total state (≤ 0.54 vs 0.835).
   - With 3× training, oracle-routed delta modules matched it (0.836) and generalised better to a longer delay (0.83 vs 0.76).
   - Oracle-routed slot modules did not improve (0.54).
   - Learned content routing beat fixed local routing at 3000 steps with half the message traffic. Neither was re-trained longer, so that comparison is unconverged.
7. **Hardware (e150).**
   - A single small memory primitive is **overhead-bound, not compute-bound**: 1.0–1.7 ms per tick, flat from d = 64 to 256. Latency depends on op count and type: 113–149 µs for a single-matmul read tick, 290 µs for one synchronised element-wise add.
   - bf16 state agrees with fp32 to ≤ 1.5 % without drift over 3000 ticks.
   - Usable interleaved L1 is ≈ 522 KB per bank, about 55 % of the reported figure, and depends on buffer shape.
   - Throughput claims from theoretical core occupancy would be wrong by orders of magnitude at this granularity.

## Recommended next steps

1. Re-test findings 1, 2, 3 and 5 on confirm2 under a frozen protocol (n ≥ 5).
2. **Done (R2-08):** the soft skip-write fixes the slot delay collapse; the straight-through variant does not. Next steps:
   - confirm soft skip-write on confirm2 under a frozen protocol;
   - explain the d = 48 out-of-range regression (attention mass on filler-blended slots);
   - test skip-write slots in the R2-06 distributed pilot, where oracle slots stalled at 0.54.
3. A delta column with a two-stage / conjunctive read, aimed at the read-side loss in finding 2.
4. A harder local-learning benchmark, where gating is the bottleneck, before treating trace approximations as equivalent.
5. R2-06: the oracle positive control is now solved for delta at 9000 steps. Re-train local and learned routing to the same budget before comparing routing schemes. Vary hop distance vs think ticks.
6. Hardware: a fused or persistent kernel per primitive, a sharded single-core L1 placement, and a minutes-long sustained run with telemetry.
