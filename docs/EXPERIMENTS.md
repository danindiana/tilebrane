# Frozen Experimental Protocols (`EXPERIMENTS.md`)

**Protocol Freeze Timestamp:** `2026-12-10 17:48 CST` *(frozen prior to executing any Stage A, D, or E code)*.  
Acceptance criteria, seed splits, and task definitions below are **frozen** and will not be altered post-hoc. All negative results will be reported verbatim in `RESULTS.md`.

---

## 1. Seed Discipline & Anti-Overfitting Guardrails

To prevent overfitting to a single evaluation dataset or seed:
- **Development seeds:** `[101, 102, 103]` — used solely for unit checks, learning-rate sanity checks, and debugging.
- **Validation seeds:** `[201, 202, 203]` — used for architectural ablations and hyperparameter selection.
- **Untouched Confirmation seeds:** `[301, 302, 303]` — executed **once** with frozen hyperparameters after development/validation are complete; all final comparisons in `RESULTS.md` and `FINAL-REPORT.md` report mean ± std across the untouched confirmation seeds `[301, 302, 303]`.

Each seed generates an **independent** random task realization (orthogonal/random class prototypes, fresh noise draws, independent network weight initialization, independent train/test splits).

---

## 2. Part I — Stage A Discriminating Micro-Experiments (`D-H01` through `D-H10`)

Executed on a fast, faithful scaled replica of Hilbertbrane (`Hilbertbrane-Mini`: $N = 512$ neurons: $64$ sensory, $384$ associative interior, $64$ motor; sparse E/I 80/20 connectivity; $d_{ij} \in \{1..8\}$; Q12 quantization; median motor fan-in $k_m = 3$ default) on seeds `[201, 202, 203]` unless otherwise specified:

| Exp ID | Target Hypothesis | Controlled Manipulation | Falsification Threshold |
|---|---|---|---|
| `D-H01` | **H01** (Scalar 3-factor SNR collapse) | Same graph: shuffled 3-factor vs. true scalar 3-factor vs. motor-local vector delta vs. DFA vector credit (4-class T1, 600 train trials, 200 test trials) | H01 falsified if vector credit fails to beat shuffled 3-factor by $>10$ pp |
| `D-H02` | **H02** (Low motor fan-in & unaligned readout) | Freeze `Hilbertbrane-Mini` interior (verify $>65\%$ linear interior decoding); sweep motor fan-in $k_m \in \{3, 6, 9, 32, 128, 384\}$ under (a) fixed random weights (constant total weight), (b) trained sparse/dense readout | H02 falsified if trained $k_m=3$ matches trained dense ($k_m=384$) within $5$ pp |
| `D-H03` | **H03** (Q12 quantization dead-zone stall) | Take working local motor-delta/DFA learner; sweep $\eta \in \{10^{-4}, 5\times 10^{-4}, 2\times 10^{-3}, 10^{-2}, 5\times 10^{-2}\}$ across `{FP32, BF16, Q12-det, Q12-SR}`; record dead-zone fraction & test accuracy | H03 falsified if Q12-det matches FP32 within $3$ pp at $\eta \le 2\times 10^{-3}$ |
| `D-H04` | **H04** (Subcritical leak / spectral memory deficit) | Measure held-out linear decoding vs. post-stimulus delay $\tau \in \{0, 4, 8, 16, 24\}$ across $\lambda \in \{0.70, 0.85, 0.95, 0.985\}$ on `Hilbertbrane-Mini` vs. multi-timescale LRU (`Tilebrane` recurrence) | H04 falsified if raising $\lambda \to 0.985$ fails to improve $\tau=16$ decoding by $>10$ pp |
| `D-H05` | **H05** (Weak nonlinear context mixing) | Frozen `Hilbertbrane-Mini` interior + dense linear readout on T1 (4-class stimulus ID) vs. T4 (context-dependent inverted mapping) compared against context-gated microcolumns | H05 falsified if frozen sparse LIF + linear readout exceeds $85\%$ on T4 |
| `D-H06` | **H06** (Delay dispersion & trace mismatch) | Inside `EProp-ALIF` on T1 & T2: compare uniform $d=1$ vs. $d \in \{1..8\}$ with delay-unaware traces vs. $d \in \{1..8\}$ with delay-aware traces | H06 falsified if delay-unaware $d \in \{1..8\}$ matches $d=1$ within $2$ pp |
| `D-H07` | **H07** (Missing fast-weight associative primitive) | Compare `EProp-ALIF` (no fast weights) vs. `Tilebrane-CMS` (Hopfield / fast outer-product memory) on T3 novel partial-cue recall at distractor lengths $\{0, 4, 12\}$ | H07 falsified if `EProp-ALIF` matches `Tilebrane-CMS` within $5$ pp on T3 |
| `D-H08` | **H08** (Stability-plasticity interference) | Compare unconstrained `BPTT-GRU` vs. `BPTT-GRU+EWC` vs. `Tilebrane-CMS` (`XdG + consolidation`) on T5 (adaptation) and T6 (retention without replay) | H08 falsified if unconstrained `BPTT-GRU` achieves $>85\%$ on BOTH T5 and T6 |
| `D-H09` | **H09** (Motor competition / WTA margin) | On noisy spiking motor outputs with high common-mode background drive: raw spike-count argmax vs. baseline-subtracted / divisive WTA readout | H09 falsified if WTA gives $<2$ pp gain under high common-mode drive |
| `D-H10` | **H10** (Hilbert spatial locality path length) | Fixed $N=512, E, k_m=6$: 3D Hilbert-local clustered graph vs. small-world shortcut graph ($p_{\text{rewire}} = 0.25$) vs. random Erdős–Rényi; compare $L_{S \to M}$ and motor linear decoding | H10 falsified if shortening $L_{S \to M}$ at fixed $(E, k_m)$ gives $\le 0$ gain in motor decoding |

---

## 3. Part II — Stage D Six-Task Behavioral Suite (`T1`–`T6`)

All 6 tasks share a common sensorimotor interface: sensory dimension $d_{\text{in}} = 32$ (plus 4-D context channels where used, total `32` or `36` channels; padded to `32` or `64` for tile alignment), discrete action space $K = 4$ classes/actions, and discrete ticks $t = 0, \dots, T-1$.

| Task | Specification | Chance | Success Criterion (Frozen) |
|---|---|---|---|
| **T1 — 4-Class Stimulus Classification** | 4 noisy sensory class prototypes ($d=32$, Gaussian noise $\sigma=0.65$) presented for $T=8$ ticks; classify at $t=T-1$. 400 train / 200 held-out test trials. | 25.0% | Held-out test accuracy $\ge 90\%$ |
| **T2 — Delayed Stimulus Identity** | 4 noisy stimuli presented for ticks $0..3$, followed by $\tau=16$ pure-noise delay ticks ($4..19$, $\sigma=0.35$), response cue at tick $20$ ($T=21$). 600 train / 200 held-out test trials. | 25.0% | Held-out delayed accuracy $\ge 85\%$ |
| **T3 — Associative Recall from Partial Cues** | Episodic in-context binding: each trial draws **4 novel random orthogonal-ish key-value pairs** $(k_m, v_m)$ ($v_m \in \{0,1,2,3\}$ one-hot), presents them sequentially (ticks $0..3$), adds $4$ distractor noise ticks ($4..7$), then presents a **50%-masked noisy partial cue** $\tilde{k}_{m^*}$ at tick $8$ ($T=9$). Query target $v_{m^*}$ cannot be memorized statically across trials! 600 train / 200 held-out test episodes. | 25.0% | Held-out novel partial-cue recall $\ge 85\%$ |
| **T4 — Context-Dependent Action Selection** | Same 4 noisy stimuli ($d=28$) + 2-context one-hot cue ($c \in \{0,1\}$) presented for $T=8$ ticks. Context 0 maps $s \mapsto s$; Context 1 applies cyclic shift $s \mapsto (s + 2) \bmod 4$ (purely non-linearly-separable interaction!). 600 train / 200 held-out test trials. | 25.0% | Held-out context-conditional accuracy $\ge 90\%$ |
| **T5 — Adaptation After Mapping Reversal** | Phase 1: train 4-class Mapping A ($s \mapsto s$, 400 trials) to convergence. Phase 2: **abruptly reverse** mapping to Mapping B ($s \mapsto (s + 1) \bmod 4$, same sensory inputs, NO context cue!) and adapt for a fixed budget of **120 trials**; evaluate on 200 held-out Mapping B test trials. | 25.0% | Post-reversal Mapping B accuracy $\ge 85\%$ within 120 trials |
| **T6 — Continual Retention After New Behavior** | Phase 1: train Context 0 ($s \mapsto s$, 400 trials) → evaluate Context 0 held-out ($\text{Acc}_{A,\text{before}}$). Phase 2: train Context 1 ($s \mapsto (s+2)\bmod 4$, 400 trials) with **zero Context 0 replay** → evaluate Context 1 held-out ($\text{Acc}_B$) AND re-evaluate Context 0 held-out ($\text{Acc}_{A,\text{after}}$). | 25.0% | BOTH $\text{Acc}_B \ge 85\%$ AND $\text{Acc}_{A,\text{after}} \ge 85\%$ (forgetting $\le 10$ pp) |

### Models Evaluated Across All 6 Tasks (`T1`–`T6`, Untouched Confirmation Seeds `[301, 302, 303]`)
1. `Chance` (trivial baseline)
2. `LinearRidge` (non-neuromorphic linear control)
3. `MLP-2Layer` (non-neuromorphic nonlinear feedforward control)
4. `Hilbertbrane-Mini` (faithful existing substrate replica: sparse LIF, Q12, $k_m=3$, 3-factor reward)
5. `BPTT-GRU` (Candidate 1a — conventional recurrent positive control)
6. `BPTT-GRU+EWC` (Candidate 1b — conventional continual-learning control)
7. `EProp-ALIF` (Candidate 2 — biologically local spiking recurrent control)
8. `Tilebrane-CMS` (Candidate 3 — hardware-native tile microcolumn + fast Hopfield memory + `XdG` + `DFA-eprop` + consolidation)
9. `Tilebrane-CMS` Ablations (`-Hopfield`, `-XdG`, `-Consolidation`, `-MultiTimescale`) on validation/confirmation seeds to prove every component earns its keep!

---

## 4. Part III — Stage E Physical Tenstorrent Grayskull Hardware Protocols (`E1`–`E4`)

All hardware scripts source `../env.sh`, reuse the fail-closed `hwmon` thermal watchdog (`72.0 °C` soft limit, `75.0 °C` hard limit), verify live `sysfs ↔ ttnn` core-grid mapping, never write into `../stress_tests/`, and always close devices in `finally`.

- **`E1` — Device Descriptor & Neuromorphic Primitive Audit:** Query exact `ttnn` device properties on `e150` and `e75` (`compute_with_storage_grid_size`, L1 size, DRAM size, tile shape), and measure native micro-op latencies (`matmul`, `tanh`, `softmax`, `mul`, `add`, outer-product `W -= lr * dW`) in `bfloat16 / HiFi2` vs `HiFi4`.
- **`E2` — Independent Reference Numerical Agreement:** Run exact same initial weights and input episodes on (a) CPU PyTorch FP32 reference, (b) Grayskull `e150` (`bf16 / HiFi2`), and (c) Grayskull `e75` (`bf16 / HiFi2`) for `Tilebrane-CMS` forward + Hopfield associative recall + local `DFA-eprop` weight updates. **Frozen acceptance criterion:** Forward & update agreement `PCC >= 0.995` vs FP32 reference and held-out task accuracy within `<= 2.0 pp` of FP32 on `T1`, `T2`, `T3`, `T4`!
- **`E3` — Scaling, Memory, Communication & Dual-Card Throughput Benchmark:** Sweep microcolumn count $M \in \{4, 8, 16, 32, 64, 128\}$ ($D = 128 \dots 4096$, batch $B = 64$, $T = 20$ ticks + online `DFA-eprop` update step) comparing:
  1. Host CPU PyTorch FP32 (16 threads)
  2. Grayskull `e150` **host-stepped** (crossing PCIe every tick — demonstrating the impedance penalty)
  3. Grayskull `e150` **resident on-device** (entire $T$-tick rollout + local outer-product update on silicon)
  4. Grayskull `e75` **resident on-device**
  5. **Dual-card `CreateDevices([0, 1])` asymmetric `3:2` lockstep** (`e150 + e75`)
  Measure actual wall time, ticks/sec, effective TFLOP/s, tensor memory bytes (weights + states + traces), PCIe bytes transferred, and live `hwmon` power/temp/AICLK.
- **`E4` — Live On-Device Continual Learning & `bf16` Numerical Stability:** Train `Tilebrane-CMS` **completely on-device** (all forward rollouts + local `DFA-eprop` updates in native `bfloat16 / HiFi2` on physical Grayskull `e150`) across 500 live training steps on T1, T4, and T6 (with zero NaN/Inf, tracking weight norms, accuracy trajectory, and comparison against CPU FP32).
