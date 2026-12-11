# FINAL REPORT — Project MINICOLUMN, round 1 (2026-12-10)

## Central question

> Can a persistent, locally learning attention head become a composable unit of artificial
> cognition, and can a spatial population of such units acquire useful computational
> capabilities through interaction and experience?

**Round-1 answer: partly, for a single unit; untested for populations.**

* Only the single-unit half was investigated, on CPU, with development seeds.
* No population, no communication and no hardware execution were attempted.
* The strongest result is negative: on a delayed-ambiguity task, ordinary softmax attention over
  past inputs beats the proposed primitive at comparable state.
* Evidence tags follow SPEC §6. Nothing here is [C].

## What was found

| # | Finding | Class |
|---|---|---|
| 1 | Delta-rule memory norm is bounded under decay (P1). The working state is bounded and contractive under stated norm conditions (P2). | [T] |
| 2 | For a memory-only Hebbian column, forward-only traces give the **exact** gradient for W_K, W_V, W_Q and the write gate (P3). Verified against autograd to 1e-9. Not exact for the delta rule. The underlying identity is elementary and implicit in prior fast-weight work. | [T] + [R] |
| 3 | Hebbian retrieval cosine follows $(1+(P-1)/d)^{-1/2}$ to within 0.003. | [T] + [R] |
| 4 | Fixed random recurrence with an optimal linear readout cannot do one-shot binding, even with d² state. The memory side was given privileged key/value parsing (A-02). | [E] |
| 5 | The single-pass delta rule overwrites old items, Hebbian spreads interference evenly, and small η interpolates between them. Neither dominates. | [E] |
| 6 | Normalised linear attention with an elu+1 feature map fails at random-key binding. | [R] of a known limitation |
| 7 | The write path (Q/K/V and gate) is learnable from local information. Exact traces equal BPTT, and DFA feedback works through a single readout. MC-02 is at ceiling (A-05). | [E] |
| 8 | Channel-parsing designs collapse under an orthogonal remix (0.99 → 0.55). Learned columns are invariant. This is the Tilebrane ADV-01 hazard, measured directly. | [E] |
| 9 | Without flags, the column learned *what to store* through its value projection (distractor values ≈ 0), not through its gate. The gate question (Q5/Q6) remains open. | [E] |
| 10 | MC-03 results (base condition, 3 seeds each). | [E] |
| 11 | The dense recurrence matrix A appears redundant: zeroing it costs ≤ 0.04. Per-unit leaky integration carries the clue. | [E] / [H] |
| 12 | Per-core L1 (from tt-metal source) is 948,576 B usable before circular buffers. Per-column budgets in bf16: 26 columns per core with private weights; about 350 with shared weights; 3 with the exact gate trace. | Estimate |
| 13 | bf16 tile emulation matches float64 retrieval (PCC ≥ 0.99998). 2–4 % of individual M updates are lost to rounding (P6 dead zone), harmlessly at ≤ 32 writes. | [E], CPU emulation |

**MC-03 scores behind finding 10:**

| Model | Base accuracy |
|---|---|
| Minicolumn (h + delta memory) | 0.86 |
| Parameter-matched GRU | 0.31 |
| Memory-less leaky RNN | 0.31 |
| Memory without h | 0.45 (≈ clue-B-only reference, 0.42) |
| **GRU + softmax attention** | **1.00** |
| Privileged intersection algorithm | 1.00 |

## Answers to the first-principles questions (round-1 evidence only)

| Q | Answer so far |
|---|---|
| 1. Smallest sufficient state | For MC-03: a d×d fast memory plus a *leaky diagonal* working vector. The dense A was not needed [E]. Smaller d was not swept for learned models. |
| 2. Memory as both retrieval and recurrent state | Not shown. The memory alone could not carry clue A to the query time (finding 10). |
| 3. Is separate recurrent state necessary? | **Yes, for queries that combine information across time** [E]. Possibly not for pure recall (MC-02 needed none). |
| 4. Local signals train Q/K/V/O | Yes for a memory-only Hebbian column, exactly [T + E]. Unshown for the full recurrent primitive. |
| 5–6. Discovering what to store and when to read | Partly. The column learned to neutralise distractors without flags, via W_V rather than a write decision. A task with misleading distractors is needed. |
| 7–10 | Not investigated (MC-04/05/06). |
| 11. Hardware-native implementation | Every operation is a matmul, elementwise op or outer product, which suit tiles. L1 residency looks feasible analytically. **Unmeasured.** |
| 12. Necessary versus redundant | Necessary in MC-03: fast memory, working state, delta rule (over Hebbian). Redundant in MC-03: dense A; in MC-02, the gate. Softmax read: the attention baseline suggests a *sharper read* may matter more than the fast-weight form [H]. |

## Honest assessment
* **The single-unit primitive is not novel.** Recurrent fast-weight programmers (Irie et al.
  2021) and gated delta networks (Yang et al. 2025) already compose these parts.
* **It is also not better than conventional attention** at the one cognitive task tested, at
  comparable state.
* MINICOLUMN's remaining distinctive claims are:
  * **bounded per-unit state with constant per-step cost**, which suits L1 residency;
  * **local learnability**;
  * **composability into spatial populations**.
* All three are about *resources and organisation*, and none was measured in round 1.
* An ordinary algorithm (candidate intersection) solves every task here perfectly. The tasks are
  useful probes of mechanism, not demonstrations of capability.

## Recommended round 2, in order
1. **Freeze and run** `protocols/PROTOCOL-R2-CONFIRM-DRAFT.md` on confirm seeds.
2. **Fix the audit gaps:**
   * A-02: learned projections in MC-01C;
   * A-04: a full h-lesion and a model trained without A;
   * A-05: MC-02 with misleading-content distractors, to test the gate;
   * A-08: a long-T sweep and matched-state slot attention.
3. **Close the gap with attention.** Try:
   * a softmax-slot memory inside the column;
   * a sharpened delta read;
   * then measure whether the bounded-state advantage appears once T ≫ training length.
4. **Hardware steps 3–5** (single core):
   * keep one M tile and one packed h tile resident in L1 across T steps;
   * check numerical agreement against `src/reference/memory_ref.py`;
   * read back allocator statistics to replace the estimates. Run in-process per the
     stress-test constraints.
5. **Only then MC-04** (eight columns with partial observations and a readout that cannot see
   every column).

## Deliverables in this round
`README.md`, `SPEC.md`, `FORMAL-MODELS.md`, `HYPOTHESES.md`, `LITERATURE.md` (32 checked
references), `RESEARCH-LOG.md`, `EXPERIMENTS.md`, `RESULTS.md`, `HARDWARE-FINDINGS.md`,
`ADVERSARIAL-AUDIT.md`, `protocols/`, `src/`, `tests/` (18 passing), `experiments/`, `results/`
(raw JSON plus generated SUMMARY-TABLES), `logs/`, `manifests/` (SHA-256), and the reproduction
archive `minicolumn-round1-repro.tar.gz` (in the parent directory, next to the workspace, with
its SHA-256 alongside).

`checkpoints/` is empty: trained weights were not saved this round. The results contain
learning curves and evaluations but **no model weights**. This is a gap for anyone who wants to
re-evaluate without retraining.
