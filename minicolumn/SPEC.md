# SPEC — Project MINICOLUMN workspace (round 1)

## 1. Scope of round 1
* The brief asks for a bounded first investigation. This round therefore covers:
  * **MC-01** (atomic primitive), **MC-02** (learning Q/K/V and the write gate) and **MC-03**
    (delayed ambiguity), all **on CPU**;
  * an **analytic** Tensix L1 budget.
* No accelerator was opened this round.
* **Deferred:**
  * MC-04 to MC-07;
  * the hardware implementation sequence beyond step 1 (CPU reference) and step 2
    (tile-aligned analysis).

## 2. Isolation and preservation
* **Workspace:** `<workspace>/`. It has its own git repository, local
  only. A copy (absolute home paths replaced by `<workspace>` and `<grayskull-build-env>`) is published as the `minicolumn/` sub-folder of github.com/danindiana/tilebrane; the existing Tilebrane files there are unchanged.
* **Read-only, never modified:** `TILEBRANE-CMS-v0.1.0/`, `TILEBRANE-CMS-v0.2.0/`, the
  Hilbertbrane workspace, the Grayskull build environment, its stress tests and tt-metal.
* **Python:** experiments run with the interpreter of the existing tt-metal venv
  (`repos/tt-metal/python_env/bin/python`: torch 2.2.1+cpu, numpy 1.26.4, pytest 7.2.2).
  * That environment was **not** modified: nothing was installed.
  * The system `python3` has a NumPy-2 / torch ABI mismatch, so it is not used.
* **Prohibited:** no firmware, driver or system-configuration change was made or is needed.

## 3. Primitive
* The definition is in FORMAL-MODELS.md §0.
* Code:
  * `src/primitives/minicolumn.py`: the batched torch primitive, baselines and lesion flags;
  * `src/reference/memory_ref.py`: the independent float64 NumPy reference.

## 4. Interfaces and anti-shortcut rules
These rules respond to the Tilebrane ADV-01 and ADV-02 findings.
1. **No flag channels.** Write, query and context are never flagged. The model must infer them
   from content.
2. **No channel parsing in learned models.** Every learned model sees the same input vector.
   * Each experiment also runs a *transformed* interface: a fixed random orthogonal mix
     $Q\in O(D)$, seeded independently of the episodes.
   * Any model that is not invariant to it is relying on channel layout.
3. **Fresh bindings in every episode.** Keys, clue vectors and key→label assignments are redrawn
   per episode. Test episodes come from a different RNG stream than training episodes.
4. **Algorithmic references are labelled PRIVILEGED.** `intersection`, `nearest_neighbor`,
   `clue_B_only` and `hand_designed` / `oracle_unrotated` parse channels or know which step is
   which. They bound what is achievable; they are not competitors.
5. **Matched budgets per experiment.** All learned models share:
   * the optimiser (Adam, lr 3e-3, gradient-norm clip 1.0);
   * batch size and step count;
   * the episode stream (same RNG seed);
   * parameter counts within about ±25 %. Exact counts are reported per run.

## 5. Seed hygiene
* Seed families are defined in `src/seeds.py`:

  | Family | Seeds |
  |---|---|
  | dev | 1000–1099 |
  | val | 2000–2099 |
  | confirm | 3000–3099 |
  | hardware | 4000–4099 |
  | fixture | 9000–9009 |

* **This round used only the dev and fixture families.**
* Every result file records its family, seeds, git commit, a dirty flag, a code SHA-256 and the
  library versions (`src/provenance.py`).
* No confirmation seed has been touched. A confirmation run needs a protocol in `protocols/`
  frozen by its SHA-256 in `manifests/` *before* it runs.

## 6. Evidence classes
Every finding in RESULTS.md and FINAL-REPORT.md carries exactly one tag:

| Tag | Meaning |
|---|---|
| [T] | Mathematical theorem, proved in FORMAL-MODELS |
| [P] | Published empirical finding (LITERATURE) |
| [R] | Independently reproduced here (a published result re-measured) |
| [C] | Confirmatory: frozen protocol plus confirm seeds (**none yet**) |
| [E] | Exploratory observation (dev seeds) |
| [H] | Mechanistic hypothesis |
| [S] | Speculation |

## 7. Reproduction
```bash
cd <workspace>
PY=<grayskull-build-env>/repos/tt-metal/python_env/bin/python
$PY -m pytest -q                                            # known-answer fixtures (~1 s)
$PY experiments/mc01_atomic.py --family dev                 # ~1 min
$PY experiments/mc02_projections.py --family dev --steps 3000 --seeds 3   # ~20-30 min, 12 procs
$PY experiments/mc03_ambiguity.py  --family dev --steps 4000 --seeds 3    # ~30-45 min, 12 procs
$PY src/tenstorrent/sram_budget.py > results/sram_budget.json
$PY tools/make_manifest.py                                  # SHA-256 of every artifact
```
