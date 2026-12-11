# Round-2 diagrams

Each diagram ships as `.dot` source, `.png` (160 dpi) and `.svg`. The SVG is the best format for slides and editing.

Every number comes from the result files in `../results/`. Exploratory results (R2-02 to R2-06: dev2, 2 seeds) are labelled as such inside the diagrams.

| file | what it explains | evidence |
|---|---|---|
| `01_round2_study_map` | the seven studies, their dependencies, and confirmatory / exploratory / hardware status | — |
| `02_column2_architecture` | the matched minicolumn: projections, write gate, swappable memory, leaky working state, readout; the four lesion cut points; the optional candidate register | code (`r2/column.py`) |
| `03_r2_01_lesion_dissection` | cross-unit recurrence (dispensable) vs temporal retention (essential), against the clue-B-only, GRU and attention references | confirmatory, n = 5 |
| `04_memory_primitives_failure_modes` | strengths and failure modes of slots, delta, Hebbian, hybrid, recurrent and unbounded at a matched budget; the skip-write implication | exploratory |
| `05_p7_matrix_vs_attention` | the two-store counterexample: one matrix, two different attention answers | proof (FORMAL-MODELS-R2 P7) |
| `06_r2_03_information_flow` | where the answer is lost (delta: at the read; Hebbian: write and read) and the two routes that keep it (candidate register, conjunctive read); probe-control caveat | exploratory |
| `07_r2_04_pareto_frontiers` | persistent-byte frontiers at short vs long horizon: slots → delta / unbounded | exploratory, analytic costs |
| `08_r2_05_trace_dependencies` | which gradient dependencies are exact, how the gate trace is compressed, tile cost vs accuracy, and why the delta rule needs approximation | exploratory + proof (P8) |
| `09_r2_06_collective_pilot` | the 8-column ring: who sees what, and the oracle edges | design |
| `09b_r2_06_results` | routing results, the 3000-step failed positive control, the 9000-step oracle delta matching centralised, lesion / permutation controls | exploratory |
| `10_r2_07_hardware_tick` | per-tick op chain on the e150, latency by op type (flat in d), bf16 agreement, measured usable L1 | single-device measurement |
| `11_r2_08_skip_write` | the slot skip-write follow-up: the pre-registered hard straight-through skip collapses to never writing; the soft blend stores content, skips time, and fixes the delay collapse; the revised long-horizon frontier; open issues | exploratory, paired, pre-registered |

To re-render all diagrams:

```
for f in *.dot; do b="${f%.dot}"; dot -Tpng -Gdpi=160 "$f" -o "$b.png" && dot -Tsvg "$f" -o "$b.svg"; done
```

`09_r2_06_collective_pilot.dot` uses `layout=neato` with pinned node positions; `dot` honours the layout attribute.
