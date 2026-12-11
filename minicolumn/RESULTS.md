# RESULTS — round 1 (CPU only, development seeds)

Every number here comes from `results/*.json`. Every replicate is listed in
`results/SUMMARY-TABLES.md`, which `tools/summarize.py` generates and which should not be
hand-edited. All learned-model results are **[E] exploratory**: dev seeds 1000–1002 (MC-01 used
1000–1004), with no frozen protocol. **No result in this round is confirmatory.**

---

## MC-01 — atomic primitive (float64 reference, `results/mc01_dev.json`)

### 1. Fixed recurrence cannot do one-shot binding [E]
A random tanh reservoir with an *optimal* ridge readout stays at chance for every d ≤ 32 and
load ≥ 0.5. This holds even with n_h = d² state floats, the same as the matrix memory:
* d = 32, load 0.5: reservoir 0.051 / 0.065, chance 0.0625.
* Delta memory on the same test episodes: 0.97–0.98.

**H1 is not falsified.** Scope: this covers random, untrained recurrence only. A trained GRU is
tested in MC-03.

### 2. The delta rule trades old items for new ones [E, consistent with H2]
Single pass of random unit keys, d = 64:

| Rule | Load | Oldest-quarter acc. | Newest-quarter acc. | Cosine |
|---|---:|---:|---:|---:|
| Delta (η = 1) | 1 | 0.712 | 1.000 | 0.674 |
| Delta (η = 0.5) | 1 | 0.981 | 1.000 | 0.745 |
| Hebbian | 1 | 0.999 | 0.999 | 0.713 |
| Delta (η = 1) | 2 | 0.093 | 0.995 | 0.446 |
| Delta (η = 0.5) | 2 | 0.527 | 1.000 | 0.573 |
| Hebbian | 2 | 0.982 | 0.985 | 0.580 |

* Delta (η = 0.5) sits in between the two extremes.
* Neither rule dominates. Delta has the higher cosine at load ≤ 1 for η = 0.5. Hebbian has the
  more uniform nearest-value accuracy.

### 3. Hebbian retrieval cosine follows theory [T + R]
The Hebbian cosine matches P4's closed form $(1+(P-1)/d)^{-1/2}$ to within 0.003 (0.713 vs 0.71
and 0.580 vs 0.58 at d = 64).

### 4. Normalised linear attention fails [R]
Normalised linear attention (elu+1 feature map) falls to near chance for d ≥ 16, even at
load 0.25. This reproduces the known capacity problem of positive feature maps (Schlag et al.
2021).

### 5. Slot memories behave exactly as constructed [E]
* State-matched slots (d/2 slots) give accuracy min(1, slots/P), with FIFO eviction: oldest
  quarter 0.
* Iterating Hopfield retrieval three times changed nothing at these separations.

### 6. Stability [T + E]
* P1 held in every run with λ < 1.
* Without decay, the Hebbian norm grows without limit: ‖M‖_F ≈ 50 at d = 128 after 2,560
  writes. Recent-item recall drops to 0.56–0.75.
* The delta rule without decay stays bounded empirically (‖M‖_F ≈ 11.4) with perfect
  recent-quarter recall.

## MC-01b — bf16 tile emulation (`results/mc01b_bf16_dev.json`; CPU emulation, not hardware) [E]

* 32 columns packed per tile, with M stored in bf16.
* Retrieval PCC against float64 is ≥ 0.9999 and accuracy is identical in every cell.
* 2–4 % of M-entry updates are lost to rounding on each write (the P6 dead zone). This was
  harmless for streams of ≤ 32 writes. Long streams were not tested.
* Small η (0.1) avoids delta-rule overwriting: accuracy 0.990 vs 0.795 at load 1.

## MC-02 — learning Q/K/V and the write gate (`results/mc02_dev_s3000.json`) [E]

**Setup:**
* Task: 6 key→label pairs, then 2 distractors, then a corrupted query (σ = 0.3).
* Fresh bindings in every episode; no flags.
* d_k = d_v = 16; chance is 0.125.
* All seeds 1000–1002 are shown below as min–max.

| Learner | Structured, Hebbian | Structured, delta | Transformed, Hebbian | Transformed, delta |
|---|---|---|---|---|
| frozen (control) | 0.12–0.13 | 0.12–0.13 | 0.12–0.13 | 0.11–0.13 |
| shuffled supervision (control) | 0.13–0.14 | 0.12–0.14 | 0.12–0.13 | 0.12–0.13 |
| fixed random Q/K/V (readout + gate trained) | 0.15–0.24 | 0.17–0.22 | 0.17–0.24 | 0.18–0.23 |
| hand-designed (PRIVILEGED channel layout) | 0.99 | 0.95–0.96 | **0.54–0.56** | **0.45–0.47** |
| oracle_unrotated (PRIVILEGED: knows Q) | — | — | 0.99 | 0.95–0.96 |
| BPTT | 0.98–0.99 | 0.99 | 0.98–0.99 | 0.99 |
| **local, exact traces, transported error** | 0.98–0.99 | n/a | 0.98–0.99 | n/a |
| **local, exact traces, DFA random feedback** | 0.98–0.99 | n/a | 0.98–0.99 | n/a |

### Findings
1. **[T + E] Write and read projections can be learned from information local to the column.**
   * Local trace learning equals BPTT on the same Hebbian column to within seed noise. This is
     expected: P3 shows the gradients are identical (tested to 1e-9).
   * **H3 is not falsified.**
2. **[E] Random feedback works here as well.** DFA reaches ≥ 99 % of transported-error accuracy.
   * This **falsifies the rival H3′** *in this setting*.
   * Likely reason [H]: the error crosses only one linear readout, so feedback alignment has to
     align just one matrix.
   * This is not evidence for DFA in deeper or recurrent credit paths.
3. **[E] Learned projections are essential.** Fixed random projections reach 0.15–0.24.
   * The random key projection mixes the label block into the stored key, so the label-free
     query no longer matches it. [H]
4. **[E] Channel conventions do not transfer.**
   * The hand-designed column drops from 0.99 to 0.55 under the orthogonal mix.
   * The learned columns are unaffected.
   * This is the ADV-01 failure mode of Tilebrane, measured directly.
5. **[E] H4 was not tested as intended — a negative result.**
   * The learned scalar gate barely separates items from distractors: Hebbian 0.97 vs 0.94;
     delta 0.35 vs 0.31.
   * Accuracy with 6 distractors is nonetheless 0.98–0.99.
   * The column learned to make **distractor values ≈ 0** through W_V. Writing them is then
     harmless, so the gate was not needed.
   * "What to remember" was solved by the value projection rather than by a write decision.
   * The task does not force a write decision. A harder task is needed: distractors with
     non-zero, misleading value content.
   * The delta-rule gate settled at about 0.33 on every step. This acts as an effective η ≈ 0.33,
     consistent with MC-01 (small η avoids overwriting).
6. **[E] The task is near ceiling** (0.98–0.99), so it cannot rank the trained learners. This is
   the same weakness as Tilebrane ADV-06. **Hebbian and delta are indistinguishable at
   P = 6, d = 16.**

## MC-03 — delayed ambiguity resolution (`results/mc03_dev_s4000.json`) [E]

**Setup:**
* Base condition: 3 × 3 items, delay 4, no distractors or corruption; T = 15.
* Chance is 0.125.
* Clue B alone (PRIVILEGED algorithm) gives 0.42; the intersection algorithm gives 1.00.
* Mean of 3 seeds is shown, with the base condition per seed.

| Model | Params | Base | Base per seed | cols = 6* | delay 32* | sim 0.8* | extra load 8* |
|---|---:|---:|---|---:|---:|---:|---:|
| intersection / nearest neighbour (PRIVILEGED) | 0 | 1.00 | — | 1.00 | 1.00 | 1.00 | 1.00 |
| **gru_attention** (softmax over all past inputs) | 13,512 | **1.00** | 1.00, 1.00, 1.00 | 1.00 | 1.00 | 0.94 | 1.00 |
| **mc_delta** (h + delta memory) | 10,897 | **0.86** | 0.855, 0.874, 0.848 | 0.64 | 0.83 | 0.75 | 0.76 |
| ↳ memory lesion at test | — | 0.16 | | 0.16 | 0.12 | 0.16 | 0.15 |
| ↳ recurrence lesion (A·h = 0) at test | — | 0.85 | | 0.63 | 0.81 | 0.74 | 0.72 |
| mc_hebbian | 10,897 | 0.67 | 0.662, 0.611, 0.722 | 0.53 | 0.42 | 0.51 | 0.57 |
| fastweight_only (no h) | 4,145 | 0.45 | 0.448, 0.452, 0.440 | 0.43 | 0.45 | 0.44 | 0.44 |
| clue_B_only (PRIVILEGED reference) | 0 | 0.42 | — | 0.42 | 0.40 | 0.42 | 0.41 |
| recurrent_only (no M, d_h = 96) | 14,024 | 0.31 | 0.299, 0.321, 0.316 | 0.24 | 0.22 | 0.31 | 0.25 |
| gru | 10,928 | 0.31 | 0.309, 0.316, 0.307 | 0.25 | 0.28 | 0.31 | 0.27 |

\* = outside the training range. Transformed-interface results match structured to within 0.02
for every model.

### Findings
1. **[E] Conventional attention beats the minicolumn — rival H5b wins.**
   * At the base condition the attention memory holds about the same state as the minicolumn:
     15 steps × 64 = 960 floats, against 1,024 + 32.
   * Even so, GRU + softmax attention over past inputs solves MC-03 (1.00, including every OOD
     condition except similarity 0.8, at 0.94).
   * The minicolumn reaches 0.86.
   * **On this evidence, the bounded fast-weight primitive has no accuracy advantage over
     ordinary attention.** Its potential advantages (bounded state, constant per-step cost,
     locality) are *resource* claims that this round did not measure.
2. **[E] The minicolumn clearly beats parameter-matched memory-less learners.**
   * GRU 0.31 and recurrent-only 0.31 both score *below* clue-B-only (0.42): they cannot even
     store the bindings.
   * mc_delta's lowest seed (0.848) exceeds the highest baseline seed (0.321) by far more than the
     seed spread.
   * Against memory-less learners, H5 holds. Against attention, it does not.
3. **[E] A separate recurrent state is necessary (H6 falsified, H6′ holds).**
   * fastweight_only (0.45) sits at the clue-B-only level (0.42). Without h, clue A cannot be
     carried to the query.
   * This answers Q3 *for this task*: persistent associative memory alone does not replace
     working state when the query must combine information across time.
4. **[E] The dense recurrent matrix A is redundant; the leak is what matters.**
   * Zeroing A·h at test time costs ≤ 0.04.
   * The lesion leaves the per-unit leaky self-recurrence (1−a)h intact. **Diagonal leaky
     integration is what carries clue A.**
   * This suggests removing A (Q12). It would save one tile per column on hardware.
   * Not yet established: a model *trained* without A, and a full h-lesion at test time.
5. **[E] The delta rule beats Hebbian inside the minicolumn** (0.86 vs 0.67).
   * Hebbian collapses at long OOD delays (0.42 at delay 32). Its undecayed memory keeps
     accumulating the filler steps (MC-01 §6).
6. **[E] The minicolumn's failure is not a capacity limit.**
   * 9 items in a 32 × 32 delta memory is load 0.28, which gives ≈ 1.0 in MC-01.
   * Accuracy falls with candidate-set size (0.94 → 0.64) and with item similarity.
   * Training curves are noisy and plateau around 0.8–0.9.
   * [H] Candidate explanations:
     * the linear read cannot sharpen like softmax (β = 8);
     * the write key ([a;b] seen together) and the query key (h-carried a plus current b) must
       be aligned by learning;
     * optimisation difficulty.
   * None of these has been tested yet.
7. **[R] Interface invariance.** Every learned model scores the same on the rotated interface.
   None of them depends on the channel layout.

## Analytic hardware estimate (`results/sram_budget.json`) [estimate, not measured]

See HARDWARE-FINDINGS §3:
* 26 bf16 inference columns per core with private weights;
* about 350 per core if weights are shared;
* 3 per core if the exact gate trace is kept.
