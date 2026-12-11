# MINICOLUMN — attention as a persistent, locally learning unit (round 1)

This is an isolated research workspace. Round 1 is **CPU-only** and uses **development seeds
only**. Nothing has run on Tenstorrent hardware yet.

* **Start with** [FINAL-REPORT.md](FINAL-REPORT.md).
* **Then read** [ADVERSARIAL-AUDIT.md](ADVERSARIAL-AUDIT.md) for what not to believe yet.

| Document | Contents |
|---|---|
| [SPEC.md](SPEC.md) | Scope, isolation, anti-shortcut rules, seed hygiene, evidence classes, reproduction |
| [FORMAL-MODELS.md](FORMAL-MODELS.md) | The primitive and propositions P1–P6 (stability, exact local traces, capacity, scaling, bf16 dead zone) |
| [HYPOTHESES.md](HYPOTHESES.md) | Competing hypotheses H1–H10 with falsifiers, written before results |
| [LITERATURE.md](LITERATURE.md) | 32 checked references (12 direct, 10 adjacent, 10 orthogonal) |
| [EXPERIMENTS.md](EXPERIMENTS.md) | What ran, controls, matching, what was deferred |
| [RESULTS.md](RESULTS.md) | Findings with evidence tags; every replicate in [results/SUMMARY-TABLES.md](results/SUMMARY-TABLES.md) |
| [HARDWARE-FINDINGS.md](HARDWARE-FINDINGS.md) | Grayskull L1 map from source, per-column budget estimates, bf16 tile emulation |
| [RESEARCH-LOG.md](RESEARCH-LOG.md) | Chronological log |

## Headline (exploratory, 3 dev seeds)

| Model | MC-03 delayed-ambiguity accuracy |
|---|---:|
| GRU + softmax attention | **1.00** |
| Minicolumn (leaky h + delta memory) | **0.86** |
| Fast memory without h | 0.45 (clue-B-only reference: 0.42) |
| GRU, memory-less RNN | 0.31 |

* Local exact-trace learning of the write path matches backpropagation (MC-02).

## Reproduce
See SPEC §7. In short: `$PY -m pytest -q`, then `$PY experiments/mc0{1,2,3}_*.py --family dev`,
then `$PY tools/summarize.py` and `$PY tools/make_manifest.py`.

## Preservation
The Tilebrane, Hilbertbrane and Grayskull stress-test trees were only read. No firmware, driver,
system or environment change was made.
