# MINICOLUMN Round 2 — Memory Representation and Collective Computation

Round 1 (`../`) is preserved unchanged. `manifests/ROUND1-SNAPSHOT-SHA256SUMS` checks its 48 files:

```
sha256sum -c round2/manifests/ROUND1-SNAPSHOT-SHA256SUMS
```

Round 2 imports round-1 code read-only and never writes into round-1 directories.

## Layout

| path | content |
|---|---|
| `r2/memory.py` | slot memory (FIFO / weakest / gated replacement, soft or hard-NN read), Hebbian and delta matrix, hybrid, unbounded; budget-matched factory; analytic op counts |
| `r2/column.py` | `Column2`, a matched minicolumn with lesion switches (cross / leak / retention / memory), state recording, and an optional explicit candidate register; `RecurrentOnly` |
| `r2/tasks2.py` | `assoc2` (load, key correlation, partial cues, irrelevant-source distractors, delay, item age); ambiguity order variants |
| `r2/traces2.py` | exact and compressed forward-only traces (exact / no_gate / meanx / sketch_r; delta approximation) |
| `r2/population.py` | vectorised N-column population with none / oracle / local / learned routing, communication lesion, message permutation |
| `r2/common.py` | seed families, provenance header, training loop, paired statistics, checkpoints |
| `experiments/r2_0X_*.py` | one script per study (R2-01 … R2-07) |
| `protocols/PROTOCOL-R2-01-REPRO.md` | frozen R2-01 protocol; hashes in `manifests/FROZEN-PROTOCOLS.json` |
| `tools/r2_01_verdicts.py`, `tools/summarize_r2.py` | verdicts under the frozen thresholds; summary tables |
| `diagrams/` | 12 dark Graphviz diagrams (.dot / .png / .svg) explaining the architecture, the findings, and the hardware tick |
| `results/`, `checkpoints/`, `logs/`, `manifests/` | outputs (checkpoint sha256 values are recorded in the result files) |
| `FORMAL-MODELS-R2.md`, `HYPOTHESES-R2.md`, `RESULTS-R2.md`, `AUDIT-R2.md`, `FINAL-REPORT-R2.md` | documents |

## Seed families

| family | seeds |
|---|---|
| dev2 | 5000–5099 |
| val2 | 6000–6099 |
| confirm2 | 7000–7099 (untouched) |
| hw2 | 8000–8099 |
| fixture2 | 9100–9109 |

- The init seed is always the data seed + 50.
- R2-01 used the round-1 reserved confirmation family 3000–3004, as its frozen protocol specifies.

## Reproduce

Run from the workspace root with the tt-metal `python_env` interpreter (torch 2.2.1 CPU):

```
python -m pytest -q round2/tests
python round2/experiments/r2_01_reproduction.py --family confirm --n 5   # refuses if protocol/script hash changed
python round2/tools/r2_01_verdicts.py round2/results/r2_01_confirm.json
python round2/experiments/r2_04_matched_resources.py --family dev2 --n 2   # before R2-03 (R2-03 analyses its d=32 checkpoints)
python round2/experiments/r2_02_memory_representations.py --family dev2 --n 2
python round2/experiments/r2_03_candidate_preservation.py --family dev2 --n 2
python round2/experiments/r2_05_trace_compression.py --family dev2 --n 2
python round2/experiments/r2_06_collective_pilot.py --family dev2 --n 2
python round2/experiments/r2_06_collective_pilot.py --family dev2 --n 2 --steps 9000 --workers 4 --configs oracle:slots,oracle:delta   # positive-control re-run
python round2/experiments/r2_06_collective_pilot.py --family dev2 --n 2 --steps 9000 --configs oracle:slots,oracle:delta --eval_only    # evaluate saved checkpoints
python round2/experiments/r2_08_skip_write.py --family dev2 --n 2          # slot skip-write follow-up (needs R2-02/R2-04 results)
python round2/tools/r2_08_report.py dev2
python round2/tools/summarize_r2.py dev2
# hardware (e150 = device 0, single process; set TT_METAL_HOME and PYTHONPATH to tt-metal):
python round2/experiments/r2_07_hw_pilot.py
```

## Published copy

In the published copy (tilebrane `minicolumn/round2/`), absolute paths in four text files are replaced by `<workspace>`, `<grayskull-build-env>` and `<home>`:
- `experiments/r2_07_hw_pilot.py`
- `results/r2_07_hw_e150.json`
- `logs/r2_07_hw.log`
- `logs/r2_06_dev2_oracle_s9000.log`

Checksums:
- `manifests/R2-LOCAL-SHA256SUMS.txt` lists the pre-sanitisation files.
- `manifests/PUBLISHED-SHA256SUMS.txt` lists the published files.

The frozen R2-01 protocol and script contain no paths, so their hashes are identical in both.
