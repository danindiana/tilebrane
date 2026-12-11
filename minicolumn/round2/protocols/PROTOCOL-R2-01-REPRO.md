# PROTOCOL R2-01 — Reproduction of round-1 principal comparisons (FROZEN)

* **Freezing:** this file's SHA-256 and the SHA-256 of `round2/experiments/r2_01_reproduction.py`
  are recorded in `round2/manifests/FROZEN-PROTOCOLS.json` **before** any confirm-family seed is
  used.
* **Enforcement:** the script refuses `--family confirm` if either hash differs.

## Review of the round-1 draft (`protocols/PROTOCOL-R2-CONFIRM-DRAFT.md`, sha256 20f8980e…)
The draft is preserved unchanged. Amendments made while reviewing it, before any confirm seed was
touched:
1. **Independent initialization seeds.**
   * In round 1, one seed controlled both weight initialization and the episode stream.
   * Here, data seed s ∈ {3000…3004} controls the training and test episodes only.
   * Initialization seed s + 50 (3050…3054) controls the weights only.
2. **Saved checkpoints.** Every trained model is saved to `round2/checkpoints/r2_01/`, and its
   SHA-256 is recorded in the results file.
3. **Paired evaluation.**
   * All models of one data seed are evaluated on the identical 2,048 test episodes: eval stream
     `[s + 100000, 2]`, 16 batches of 128.
   * Comparisons are paired by data seed.
   * Statistics:
     * mean difference;
     * bootstrap 95 % CI over seeds (10,000 resamples);
     * exact two-sided sign-flip permutation p. With n = 5 the smallest attainable p is 0.0625.
   * Acceptance therefore uses pre-set **effect-size thresholds**; p-values are reported only.
4. **New claim C6** separates a lesion of cross-unit recurrence from a lesion of temporal state
   retention. This answers audit item A-04.
5. **C1 reservoir weights** are drawn from the init seed; episodes come from the data seed.

## Code
* Round-1 code is used unchanged: `src/primitives/minicolumn.py`, `src/learning/traces.py`,
  `src/tasks.py`, and the constants of `experiments/mc02_projections.py` and
  `experiments/mc03_ambiguity.py`.
* Lesions round 1 lacked are added by subclassing (`MinicolumnR1Lesions`).
* Training: Adam with lr 3e-3, gradient-norm clip 1.0. MC-02 uses 3,000 steps; MC-03 uses 4,000
  steps on the round-1 training mixture. Batch 128.

## Claims and acceptance criteria (fixed in advance)

| Claim | Comparison | Accept if | Reject if | Otherwise |
|---|---|---|---|---|
| C1 (H1) | Reservoir (n_h = d²) vs delta memory, d ∈ {8, 16, 32}, load 0.5 | every reservoir seed ≤ chance + 0.05 **and** every memory seed ≥ 0.85 | any reservoir seed ≥ 0.8 × that seed's memory accuracy | inconclusive |
| C2 (P3/H3) | local_transport vs bptt, Hebbian, structured and transformed | \|mean paired diff\| ≤ 0.02 on both interfaces | \|diff\| > 0.05 on either | inconclusive |
| C3 (H5 vs GRU) | mc_delta vs gru, base condition | min(mc_delta) − max(gru) ≥ 0.30 | min(mc_delta) ≤ max(gru) | inconclusive |
| C4 (H5b) | gru_attention vs mc_delta, base | "attention ≥ minicolumn" confirmed if mean diff ≥ 0.05; refuted if ≤ −0.05 | — | inconclusive between |
| C5 (H6′) | fastweight_only vs clue_B_only | \|mean diff\| ≤ 0.08 | fastweight_only ≥ clue_B_only + 0.15 | inconclusive |
| C6a | mc_delta intact vs **cross-unit lesion** (A·h = 0) at test | mean drop ≤ 0.05 | mean drop ≥ 0.15 | inconclusive |
| C6b | **retention lesion** (h := 0 before each step) at test | lesioned accuracy ≤ clue_B_only + 0.10 (mean) | lesioned accuracy ≥ intact − 0.05 | inconclusive |
| C6c | Model **trained** with A ≡ 0 (`mc_delta_noA`) vs mc_delta | \|mean diff\| ≤ 0.05 | mc_delta_noA ≤ mc_delta − 0.15 | inconclusive |

Reported but not acceptance-tested:
* the leak lesion (drop (1 − a)h, keep A·h);
* the memory lesion;
* per-seed values of everything.

## Reporting rules
* Every seed is reported.
* No exclusions.
* A crashed run is re-run once with the same seeds and flagged.
* Results go to `round2/results/r2_01_confirm.json`.
* This protocol is not modified after freezing. Any deviation is recorded in
  `round2/RESULTS-R2.md` under "Protocol deviations".
