# HYPOTHESES — competing hypotheses and their falsifiers

Written on 2026-12-10, **before** any confirmation-family run. Development results that informed a
hypothesis are cited. A hypothesis is only "supported" by a confirmation run under a frozen
protocol in `protocols/`. Each one has a rival and an observation that would falsify it.

Classification tags (see SPEC.md §6): **[T]** mathematical theorem, **[P]** published finding,
**[R]** independently reproduced here, **[C]** confirmatory result, **[E]** exploratory
observation, **[H]** mechanistic hypothesis, **[S]** speculation.

---

## H1 — Binding needs multiplicative fast state (Q2, Q3)
* **H1:** One-shot storage of novel key→value bindings needs state that is updated
  *multiplicatively* (an outer-product / fast-weight memory, or slots). A fixed recurrent state
  with a linear readout cannot do it at any state size we can afford.
* **Rival H1′:** A large enough recurrent state with an optimal linear readout matches a memory
  holding the same number of floats.
* **Falsifier of H1:** At equal state floats (n_h = d²), a reservoir with an optimal ridge
  readout reaches ≥ 80 % of the delta-memory accuracy for any load ≥ 0.25·d.
* **Scope limit:** A *trained* RNN (GRU) is tested in MC-03, not here. H1 covers only fixed
  random recurrence.

## H2 — Delta rule versus Hebbian trade recency against interference (Q2)
* **H2:** With single-pass writes of random keys:
  * the delta rule (η = 1) favours recent items and overwrites older ones;
  * the Hebbian rule spreads interference evenly;
  * neither dominates at every load.
* **Falsifier:** Delta (η = 1) has oldest-quarter accuracy ≥ newest-quarter accuracy at
  load ≥ 1, *or* one rule is at least as good as the other on both age groups at every
  d and every load.

## H3 — Write projections can be learned with information local to the column (Q4)
* **H3:** For a Hebbian memory column, forward-only eligibility traces give the *exact*
  gradient for W_K, W_V, W_Q and the write gate ([T], Proposition P3). So "local" learning
  matches BPTT on the same architecture, up to optimiser noise.
* **Rival H3′:** Local learning matches BPTT only when the error reaches the column through
  transported weights. With random feedback (DFA) it falls clearly short.
* **Falsifier of H3:** local_transport ends > 5 pp below hebbian-BPTT on in-distribution test
  accuracy, averaged over seeds. This would mean an implementation bug, because the gradients are
  equal by P3.
* **Falsifier of the strong DFA claim:** local_dfa reaches ≥ 95 % of local_transport accuracy.

## H4 — The write decision can be learned from content alone (Q5, Q6)
* **H4:** Given no write or query flags, a learned scalar gate learns to write on item steps and
  to suppress writes on distractor steps.
* **Falsifier:** The learned gate's mean on distractor steps is no lower than on item steps, or
  accuracy with 6 distractors is no better than the frozen-gate control.

## H5 — Disambiguating across a delay needs both recurrence and memory (Q3, Q7 precursor)
* **H5:** On MC-03, a minicolumn with h and M beats both of its lesions (memory-only,
  recurrence-only) and a parameter-matched GRU. Lesioning M or h at test time drops it towards the
  clue-B-only reference.
* **Rival H5a:** A parameter-matched GRU solves MC-03 as well, so the primitive adds nothing.
* **Rival H5b:** Conventional unbounded attention (GRU + softmax over all past inputs) matches or
  beats the minicolumn. The bounded fast-weight memory is then a compression with a cost, not an
  advantage.
* **Falsifier of H5:** The minicolumn's mean base-condition accuracy is not above the best
  learned baseline by more than the seed-to-seed spread.
* **Always reported:** A privileged algorithm (candidate intersection) solves MC-03 perfectly.
  None of the learned systems is competitive with it on these toy tasks.

## H6 — Separate recurrent state is redundant when memory is persistent (Q3)
* **H6:** A memory-only column (no h) can do MC-03 if clue A is written into M and recalled by
  clue B.
* **Rival H6′:** Without h, the query at clue B sees only b. The read is therefore ambiguous among
  `rows` items, giving clue-B-only accuracy.
* **Falsifier of H6:** fastweight_only accuracy is at or below the clue-B-only reference plus
  5 pp.

## H7 — Per-core L1 residency of minicolumns is feasible (Q11) [estimate only]
* **H7:** With bf16 tiles, at least one fully learning 32-wide minicolumn fits in one Grayskull
  Tensix core's usable L1. This includes its own weights, traces, Adam state and consolidation.
* **Falsifier:** A measured allocation on hardware fails, or the per-core usable L1 reported by
  the runtime is below the analytic per-column requirement. This has **not been tested on
  hardware**.

---

## Deferred hypotheses (no experiment this round)
* **H8 (MC-04):** Eight columns with partial observations solve, through learned local
  messages, a task none can solve alone.
  * The readout must not see every column.
  * Falsifier: the no-communication control matches the communicating variant.
* **H9 (MC-05):** Hilbert-ordered lattices beat ring or random-regular graphs at matched degree
  only through physical locality (communication cost), not through computation.
  * Falsifier: an accuracy advantage that persists under randomised physical placement.
* **H10 (MC-06):** Forgetting is reduced by fast-memory replay without disjoint parameter
  partitions.
  * Falsifier: retention gains vanish when context overlap ρ ≥ 0.5.
