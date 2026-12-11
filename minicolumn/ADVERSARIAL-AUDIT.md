# ADVERSARIAL-AUDIT — red-team review of round 1 (self-audit)

**Posture:** attack every claim in RESULTS.md and FINAL-REPORT.md.
* Findings are **not** silently repaired in results that were already produced.
* Where code was fixed afterwards, the fix is listed here and the affected artifacts are named.

| ID | Severity | Finding | Effect on claims | Status |
|---|---|---|---|---|
| A-01 | **High** | **Nothing is confirmatory.** All learned results use 3 dev seeds (MC-01: 5) and no frozen protocol. | Every learned-model claim is [E]. | Protocol drafted (`protocols/PROTOCOL-R2-CONFIRM-DRAFT.md`), not frozen |
| A-02 | **High** | **MC-01C privileges the memory.** The delta memory is told which channels are key and which are value (identity projections). The reservoir must discover that through a linear readout. | H1 "fixed recurrence cannot bind" is fair only as "a reservoir with a linear readout cannot". The memory side used privileged parsing. MC-02 partly mitigates this (learned projections reach 0.99 without parsing), but on a different task. | Open: rerun MC-01C with learned memory projections |
| A-03 | Medium | **Reservoir hyperparameters only partly tuned.** Spectral radius 0.9 and input gain 1.5 were fixed; only the ridge penalty was swept. | A better-tuned reservoir might rise above chance. The H1 claim is limited to this configuration. | Open |
| A-04 | **High** | **The "recurrence lesion" is not a recurrence lesion.** `lesion_recurrence` zeroes only the cross-unit matrix A·h. The leaky self-recurrence (1−a)⊙h stays intact. | The finding is "dense A is redundant", **not** "recurrence is redundant". The full-h claim rests on `fastweight_only`, which is a different trained model, not a lesion. | Wording fixed in RESULTS. A full h-lesion and a model trained without A are still to do |
| A-05 | **High** | **MC-02 is at ceiling** (0.98–0.99), and its distractors carry no value content. | Cannot rank BPTT vs local vs DFA. H4 (gate learns what to store) was **not tested**: the value projection made the gate unnecessary. | Open: harder task with misleading-content distractors |
| A-06 | Medium | **DFA success is shallow.** The error passes through a single linear readout. | Not evidence that random feedback trains recurrent or multi-layer credit paths. | Stated in RESULTS |
| A-07 | Medium | **Local learning covers only the memory-only Hebbian column.** All MC-03 models used BPTT. | Q4 ("locally available signals train Q/K/V") is shown only without h and without the delta rule. The full primitive is not shown to learn locally. | Open: e-prop/RFLO for A, C, D, and approximate traces for the delta rule — with the approximation named |
| A-08 | Medium | **Memory capacity is not matched in MC-03.** gru_attention's state grows as 64·T floats, against a fixed 1,056 for mc_delta. They are comparable at base (T = 15, 960 floats). The attention baseline also reads raw input projections. | The "attention wins" conclusion holds at matched base state. At long T, attention has more memory. Resource advantages of a bounded memory were **not measured**. | Open: sweep T far beyond the training range; matched-state slot attention |
| A-09 | Medium | **MC-03 test conditions overlap training.** Most axis values are inside the training distribution; OOD values are marked *. | In-range numbers measure interpolation, not generalisation. | Flagged in tables |
| A-10 | Low | **Nearest-stored-value decoding favours Hebbian.** MC-01 decodes against the episode's own P stored values. | Hebbian "accuracy" overstates retrieval fidelity. The cosine is reported next to it (P4). | Stated |
| A-11 | Medium | **Provenance defects in round-1 result files.** (a) `git_commit` records the literal string `"HEAD"`, because the repository has no commits and `rev-parse HEAD` echoes its argument. (b) `code_sha256` hashes the whole tree, so files added between runs give each result a different hash even where the code it used is unchanged. | Cannot tie a result to a commit. The code those runs used (`src/primitives`, `src/tasks.py`, `src/learning`, the experiment scripts) was **not edited after the runs**, except `src/provenance.py` itself — checked by timestamps, not hashes. | Fixed for future runs: `--verify --quiet`, per-file hashes. Round-1 JSON is left as produced |
| A-12 | Low | **The workspace is not committed.** Per operating rules, no commit was made without the user asking. | Provenance relies on SHA-256 manifests. | Manifest generated |
| A-13 | Medium | **The bf16 emulation may be optimistic.** MC-01b accumulates products in fp32 and rounds once. A Tensix kernel accumulating 32 terms with bf16 destination behaves differently, given that Grayskull ignores `fp32_dest_acc_en`. | The "bf16 is harmless" result is an upper bound until measured on hardware. | Open (hardware step 3) |
| A-14 | Low | **Shared Python environment.** Experiments used the interpreter of the tt-metal venv. It was not modified; nothing was installed. | Another process upgrading that venv could change results. Versions are recorded per run. | Accepted |
| A-15 | Low | **Gate initialisation bias.** The gate bias starts at +2, so σ ≈ 0.88. The delta-rule gate ended near 0.33 (effective η). | MC-02's delta-vs-Hebbian comparison mixes the rule with a learned step size. | Stated |
| A-16 | Info | **Privileged references are clearly separated.** `intersection`, `nearest_neighbor`, `clue_B_only`, `hand_designed` and `oracle_unrotated` are labelled and never ranked against learned models. | — | OK |
| A-17 | Info | **Leakage checks.** Tests confirm that query and clue steps carry no label, bindings are fresh per episode, train and test RNG streams are disjoint, and the transformed interface is an exact rotation. | No leakage found. | OK (`tests/test_tasks.py`) |
| A-18 | Info | **No inappropriate biological claims.** "Minicolumn" is a project name. Mountcastle and Hawkins are cited as context, not evidence. | — | OK |

## Results that survive this audit (at [E] strength)
1. **P1–P6 are proofs.** P3 is additionally checked numerically.
2. **A memory lesion destroys MC-03 performance**, and models without memory (GRU, leaky RNN) sit
   below the clue-B-only level. A multiplicative fast memory is necessary in this task family.
3. **A working state is necessary when the query must combine information across time**
   (fastweight_only ≈ clue-B-only).
4. **Ordinary softmax attention over past inputs beats the minicolumn on MC-03, at comparable
   base state.** This negative result for MINICOLUMN is the most important outcome of the
   round.
5. **Exact local learning of the write path is possible** for a Hebbian memory column, but its
   gate trace is the dominant L1 cost.
