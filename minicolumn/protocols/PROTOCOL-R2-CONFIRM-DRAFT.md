# PROTOCOL R2 — confirmation of round-1 claims (DRAFT, NOT FROZEN)

**Status: DRAFT.**
* This protocol is frozen only when its SHA-256 is written to
  `manifests/FROZEN-PROTOCOLS.json` *before* any confirm-family seed (3000–3099) is used.
* Until then, nothing in this workspace may be called confirmatory.

## Claims to confirm and their acceptance criteria (fixed in advance)

| Claim | Run | Seeds | Accept if | Reject if |
|---|---|---|---|---|
| C1 (MC-01C, H1) | Reservoir n_h = d² vs delta memory, d ∈ {8, 16, 32}, load 0.5 | 3000–3004 | every reservoir seed ≤ chance + 0.05 and every memory seed ≥ 0.85 | any reservoir seed ≥ 0.8 × memory accuracy |
| C2 (MC-02, P3/H3) | local_transport vs bptt, Hebbian, both interfaces | 3000–3004 | \|mean difference\| ≤ 0.02 | difference > 0.05 |
| C3 (MC-03, H5 vs GRU) | mc_delta vs gru, base condition | 3000–3004 | min(mc_delta) − max(gru) ≥ 0.3 | min(mc_delta) ≤ max(gru) |
| C4 (MC-03, H5b) | gru_attention vs mc_delta, base condition | 3000–3004 | **reported either way**; "attention ≥ minicolumn" is confirmed if mean(gru_attention) − mean(mc_delta) ≥ 0.05 | — |
| C5 (MC-03, H6′) | fastweight_only vs clue_B_only | 3000–3004 | \|fastweight_only − clue_B_only\| ≤ 0.08 | fastweight_only ≥ clue_B_only + 0.15 |

## Fixed settings
* Code: the commit recorded in the frozen manifest. No hyperparameter changes after freezing.
* Training: Adam 3e-3, clip 1.0, batch 128. MC-02 uses 3,000 steps; MC-03 uses 4,000.
* **Report every seed.** No seed may be excluded. A crashed run is re-run once with the same seed
  and reported as such.
