# EXPERIMENTS — what was run, how, and what was deferred

| ID | Script | Status | Seeds | Wall time (16-core CPU) |
|---|---|---|---|---|
| Fixtures | `tests/` (18 tests) | pass | fixture 9000–9009 | ~1 s |
| MC-01 | `experiments/mc01_atomic.py` | done | dev 1000–1004 (C: 1000–1002) | 64 s |
| MC-01b | `experiments/mc01b_bf16_tile.py` | done | dev 1000–1002 | ~3 min |
| MC-02 | `experiments/mc02_projections.py` | done | dev 1000–1002 | 725 s, 12 workers |
| MC-03 | `experiments/mc03_ambiguity.py` | done | dev 1000–1002 | 554 s, 14 workers |
| L1 budget | `src/tenstorrent/sram_budget.py` | analytic | — | <1 s |
| MC-04 … MC-07 | — | **deferred** | — | — |
| Hardware steps 3–10 | — | **deferred** | — | — |
| Confirmation runs | — | **none** (protocol drafted, not frozen) | — | — |

## Positive controls run before scaling (brief §8)
* **Known-answer fixtures:**
  * exact recall with orthonormal keys;
  * the least-squares fixed point;
  * FIFO slots;
  * agreement between the torch primitive and the NumPy reference;
  * P3 gradients equal to autograd.
* **Trivial learnability:** MC-02's BPTT reaches 0.99. A column that could not learn MC-02 would
  not have gone on to MC-03.

## Controls present

| Control (brief §8) | Where it appears |
|---|---|
| Chance | Every table |
| Simple algorithmic solution | MC-03 `intersection` / `nearest_neighbor` (PRIVILEGED); MC-02 `hand_designed` |
| Linear readout of recurrent state | MC-01C reservoir + ridge |
| GRU | MC-03 `gru` (parameter-matched) |
| Conventional attention | MC-03 `gru_attention`; MC-01 softmax slots |
| Recurrent fast-weight memory | MC-03 `mc_hebbian`, `fastweight_only` |
| Shuffled supervision | MC-02 |
| Frozen weights | MC-02 `frozen`, `fixed_random` |
| Memory lesion | MC-03 `lesion_memory` (test-time), `recurrent_only` (trained without M) |
| Recurrence lesion | MC-03 `lesion_recurrence` (test-time, A only), `fastweight_only` (trained without h) |
| Communication lesions; centralised versions | **Not applicable until MC-04** |
| Displacement-matched random parameter changes | **Not run** (relevant to MC-06/07) |

## Matching

### Within MC-02
* Every learner uses the same architecture, optimiser (Adam 3e-3, clip 1.0), batch (128), step
  count (3,000) and episode stream (same seed).
* Learners differ only in the gradient source or in which parameters are trainable.

### Within MC-03
* Learned models are within −23 % / +29 % of mc_delta's parameter count:

  | Model | Parameters |
  |---|---:|
  | mc_delta | 10,897 |
  | gru | 10,928 |
  | gru_attention | 13,512 |
  | recurrent_only | 14,024 |
  | fastweight_only | 4,145 |

* fastweight_only cannot be enlarged without changing what it is: it has no h.
* Training budget was the same for all models: 4,000 × 128 episodes.
* **Memory capacity was NOT matched.**
  * gru_attention keeps all T past inputs: 64·T floats, 960 at base and up to 1,472 at
    extra_load 8.
  * mc_delta keeps 1,056 floats regardless of T.
  * These are comparable at base, but gru_attention grows with T.

## Deferred items (deliberately bounded round)
* MC-04 (collective cognition), MC-05 (topology), MC-06 (continual learning), MC-07
  (morphogenesis).
* Local learning for the recurrent parts (e-prop/RFLO for A, C, D). P3 covers only the
  memory-only column.
* All device execution.
