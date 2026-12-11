# Stage A — First-Principles Competing Hypotheses (`H01`–`H12`)

This document constructs **12 substantially distinct, falsifiable hypotheses** explaining why the current Hilbertbrane substrate achieves 65–78% linear interior decoding yet stalls at ~30% motor decoding, 25–29% action selection, zero advantage over shuffled reward, and no post-stimulus memory.

Each hypothesis explicitly maps onto one or more of the seven functional dimensions:
**(1) Information Accessibility**, **(2) Information Preservation**, **(3) Information Transformation**, **(4) Credit Assignment**, **(5) Behavioral Expression**, **(6) Persistent Memory**, and **(7) Continual Adaptation**.

---

## Notation for the Existing Hilbertbrane Substrate

Let $N = 32{,}768$ neurons be partitioned into sensory $S$ ($|S|=4{,}096$), associative interior $A$ ($|A|=26{,}624$), and motor $M$ ($|M|=2{,}048$), with $E \approx 518{,}144$ sparse directed synapses ($w_{ij} \in 2^{-12}\mathbb{Z}$, transmission delays $d_{ij} \in \{1,\dots,8\}$). Discrete LIF dynamics are:
$$v_i(t+1) = \lambda\, v_i(t)\,(1 - s_i(t)) + \sum_{j \in \mathcal{N}_{\text{in}}(i)} w_{ij}\, s_j(t - d_{ij}) + I_i^{\text{ext}}(t), \qquad s_i(t) = \mathbb{I}[v_i(t) \ge \theta].$$
Eligibility traces evolve as $e_{ij}(t+1) = \gamma_e e_{ij}(t) + \phi(s_j(t-d_{ij}), s_i(t))$, with three-factor reward updates $\Delta w_{ij} = \mathcal{Q}_{12}\!\left(\eta\, (R - \bar{R})\, e_{ij}\right)$, where $\mathcal{Q}_{12}$ denotes Q12 fixed-point quantization (step $\Delta_q = 2^{-12} \approx 2.44\times 10^{-4}$).

---

## Hypothesis Catalog

### H01 — Scalar Three-Factor Credit-Assignment Variance Collapse
- **Primary Dimension:** Credit Assignment (Explains Obs. 5, 6, 7).
- **Mathematical Formulation:** Broadcasting a scalar reward $r = R - \bar{R} \in \mathbb{R}$ across $E_{\text{el}}$ eligible synapses implements a noisy zeroth-order / REINFORCE estimator $\hat{g}_{ij} = r \cdot e_{ij}$. By Williams (1992) and Werfel, Xie & Seung (2005), when $E_{\text{el}}$ synapses perturb activity concurrently, the signal-to-noise ratio of a single-trial scalar update obeys:
  $$\text{SNR}_{\text{3-factor}} = \frac{\|\mathbb{E}[\hat{g}]\|_2^2}{\text{Tr}(\text{Cov}(\hat{g}))} = \mathcal{O}\!\left(\frac{1}{E_{\text{el}}}\right) \quad \text{vs.} \quad \text{SNR}_{\text{vector}} = \mathcal{O}(1).$$
  For $E_{\text{el}} \sim 10^4\text{–}5\times 10^5$, a 1-bit scalar reward delivers $\le 2$ bits/trial across $10^4+$ degrees of freedom, making the expected step indistinguishable from shuffled-reward random walk over realistic trial budgets $T \ll E_{\text{el}}$.
- **Predicted Observations:** Replacing scalar reward $r \in \mathbb{R}$ with a $K$-dimensional vector error signal $e^{\text{vec}} = y^* - \hat{y} \in \mathbb{R}^K$ routed via Direct Feedback Alignment (DFA) or motor-local delta rule — holding the **exact same spiking graph** fixed — will immediately lift motor accuracy far above chance and break the shuffled-reward tie.
- **Competing Explanations:** H02 (motor fan-in/projection bottleneck), H03 (Q12 dead-zone quantization).
- **Falsification Criteria:** Falsified if replacing scalar 3-factor reward with exact vector motor-delta / DFA on the same frozen graph fails to beat shuffled reward by $>10$ percentage points on a 4-class task.
- **Minimal Discriminating Experiment (`D-H01`):** On a matched Hilbertbrane-Mini graph ($N=512$, 4 classes), compare (a) shuffled 3-factor, (b) true scalar 3-factor, (c) motor-local vector delta rule, and (d) DFA vector credit across $500$–$2000$ trials.

### H02 — Ultra-Low Motor Fan-In & Unaligned Readout Subspace Cancellation
- **Primary Dimension:** Behavioral Expression & Information Accessibility (Explains Obs. 4, 5, 6, 8, 9).
- **Mathematical Formulation:** Let interior class-discriminative signal reside along a unit vector $u \in \mathbb{R}^{N_a}$ with interior SNR $\sigma_{\text{int}}^2$. A motor neuron $m \in M$ receiving $k$ random sparse synapses from $A$ forms projection $z_m = w_m^\top h_A$ with $\|w_m\|_0 = k$. For balanced random weights normalized to fixed total weight $\|w_m\|_1 = C$ (Obs. 9), the expected per-neuron class margin scales as $\mathbb{E}[|w_m^\top u|^2] \propto \frac{k}{N_a} \cdot \frac{C^2}{k^2} = \frac{C^2}{k N_a}$ for independent signs, while fixed population averaging across $N_m/K$ unaligned motor neurons sums random signs ($\mathbb{E}[\sum_m w_m^\top u] = 0$), cancelling class signal back to chance even when individual motor neurons hold weak ~30% decodable signal. Increasing $k$ from $3 \to 6 \to 9$ with fixed total weight keeps $k/N_a < 3.4 \times 10^{-4}$ and preserves sign cancellation!
- **Predicted Observations:** (1) On a frozen interior representation with 70%+ linear decodability, sparse random $k \in \{3, 6, 9\}$ fixed-weight motor readouts remain near 25–30%; (2) increasing motor fan-in to $k \ge 64$ **without** sign-aligned learning still stays near chance under fixed sum readout; (3) combining **high fan-in ($k \ge 64$) + sign-aligned readout learning + lateral inhibition (WTA)** lifts motor action selection directly to match interior decodability (65–95%).
- **Competing Explanations:** H01 (credit assignment), H05 (interior representation is nonlinearly entangled).
- **Falsification Criteria:** Falsified if a trained $k=3$ motor layer matches a trained dense ($k=N_a$) readout on the exact same frozen interior states.
- **Minimal Discriminating Experiment (`D-H02`):** Freeze interior states of Hilbertbrane-Mini (confirming >70% linear interior decoding) and sweep motor fan-in $k \in \{3, 6, 9, 32, 128, \text{full}\}$ under (i) fixed random readout, (ii) constant-weight-sum random readout, and (iii) trained linear/WTA motor readout.

### H03 — Q12 Fixed-Point Quantization Dead-Zone Stall
- **Primary Dimension:** Credit Assignment & Continual Adaptation (Explains Obs. 7).
- **Mathematical Formulation:** With Q12 quantization step $\Delta_q = 2^{-12} \approx 2.44 \times 10^{-4}$, any deterministic weight update with $|\eta \cdot \delta \cdot e_{ij}| < \frac{1}{2}\Delta_q \approx 1.22 \times 10^{-4}$ rounds to **exact zero**:
  $$\mathcal{Q}_{12}(w_{ij} + \Delta w_{ij}) = w_{ij} \quad \forall\, |\Delta w_{ij}| < 2^{-13}.$$
  Because biological/RL learning rates for $E \sim 10^5$ synapses must stay small ($\eta \sim 10^{-4}\text{–}10^{-3}$) to prevent divergence, the effective learning rate collapses to zero under deterministic rounding; raising $\eta$ above the quantization threshold induces limit-cycle weight thrashing.
- **Predicted Observations:** Under an otherwise working local learning rule, switching from FP32 to deterministic Q12 causes abrupt learning collapse below a critical $\eta^*$, whereas adding **stochastic rounding** $\mathbb{E}[\mathcal{Q}^{\text{SR}}_{12}(x)] = x$ or moving to `bfloat16` / FP32 master weights restores learning.
- **Competing Explanations:** H01 (scalar reward variance kills learning even in FP32).
- **Falsification Criteria:** Falsified if deterministic Q12 matches FP32 across $\eta \in [10^{-5}, 10^{-1}]$ on a working local learning rule.
- **Minimal Discriminating Experiment (`D-H03`):** Take a working local-credit network (from `D-H01`) and sweep $\eta$ across `{FP32, BF16, Q12-deterministic, Q12-stochastic-rounding}`, measuring dead-zone fraction ($\mathbb{P}[\Delta w_{\text{quant}} = 0]$) and final accuracy.

### H04 — Subcritical Leak-Dominated Fading Memory (Spectral Deficit)
- **Primary Dimension:** Information Preservation & Persistent Memory (Explains Obs. 3, 10).
- **Mathematical Formulation:** Linearizing the LIF recurrence around its driven operating point yields effective Jacobian $J = \lambda I + D(\bar{v}) W_{\text{rec}}$. For stability against runaway epileptiform bursting in unnormalized E/I graphs, $\rho(J) < 1$ with typical effective decay $\rho_{\text{eff}} \le \lambda \approx 0.8\text{–}0.9$. Mutual information between a stimulus at $t=0$ and network state at delay $\tau$ decays at least exponentially:
  $$I(X_0; H_\tau) \le C\, \rho_{\text{eff}}^{2\tau}.$$
  At $\rho_{\text{eff}} = 0.85$ and delay $\tau = 20$ ticks, $\rho_{\text{eff}}^{2\tau} \approx 1.5 \times 10^{-3}$ — wiping out post-stimulus memory (Obs. 10), while slower membrane leak $\lambda \uparrow$ increases $\rho_{\text{eff}}$ and improves deeper-interior stimulus alignment (Obs. 3).
- **Predicted Observations:** Post-stimulus decoding decays exponentially with delay $\tau$ at a rate predicted by $\lambda$ in Hilbertbrane-Mini, whereas introducing **multi-timescale near-unit-modulus states** ($\lambda_i \in [0.95, 0.995]$ or adaptive thresholds $a_i(t)$ with $\tau_a \gg \tau_m$) or **short-term synaptic facilitation (STP)** extends delayed decoding accuracy from chance to >85% at $\tau = 20\text{–}40$ ticks.
- **Competing Explanations:** H06 (chaotic interference rather than contraction destroys memory).
- **Falsification Criteria:** Falsified if increasing $\lambda \to 0.98$ (with balanced spectral normalization $\rho(J) \approx 0.98$) fails to improve delayed-match accuracy at $\tau = 20$ ticks.
- **Minimal Discriminating Experiment (`D-H04`):** Measure held-out linear decoding accuracy vs. post-stimulus delay $\tau \in \{0, 5, 10, 20, 40\}$ across $\lambda \in \{0.7, 0.85, 0.95, 0.985\}$ and with/without slow adaptive traces & STP facilitation.

### H05 — Weak Nonlinear Separability & Context-Insensitive Interior Mixing
- **Primary Dimension:** Information Transformation (Explains Obs. 4, and predicts failure on Context-Dependent Action Selection).
- **Mathematical Formulation:** In a sparse E/I LIF network with $\bar{k} \approx 16$, sensory input $x$ and context cue $c$ enter disjoint ports; if inter-port overlap is small, interior activity is approximately additive $h(x, c) \approx f_1(x) + f_2(c)$, which allows linear decoding of $x$ (Obs. 4) yet fails XOR-like context-dependent action selection $y = x \oplus c$ (zero linear separability of interaction terms $x \otimes c$).
- **Predicted Observations:** Even with a dense supervised linear readout, Hilbertbrane-Mini achieves high accuracy on 4-class stimulus ID ($x$) yet drops toward chance on context-dependent XOR action selection ($x, c \mapsto a(x, c)$) unless multiplicative/gated interaction or trained hidden weights create mixed selectivity.
- **Competing Explanations:** H02 (readout fan-in bottleneck alone).
- **Falsification Criteria:** Falsified if a fixed random sparse LIF interior with dense linear readout solves context-dependent action selection ($>90\%$ accuracy) without hidden plasticity or gating.
- **Minimal Discriminating Experiment (`D-H05`):** Compare dense linear readout accuracy on (a) 4-class stimulus ID vs. (b) context-dependent action switching (same 4 stimuli, 2 contexts inverting the mapping) on frozen sparse LIF vs. gated/multiplicative microcolumns.

### H06 — Synaptic Delay Dispersion & Eligibility-Trace Phase Desynchronization
- **Primary Dimension:** Credit Assignment & Information Transformation (Explains Obs. 7).
- **Mathematical Formulation:** With heterogeneous delays $d_{ij} \in \{1,\dots,8\}$ across multi-hop paths of length $L$, arrival times of stimulus-evoked spikes spread with variance $\sigma_t^2 \propto L\,\text{Var}(d_{ij})$. If the pre-post STDP/eligibility kernel has narrow coincidence window $\tau_{\text{stdp}} < \sigma_t$, causal multi-hop spike pairs fall outside the eligibility window or trigger anti-causal depression, decorrelating $e_{ij}$ from true causal impact $\partial \hat{y}/\partial w_{ij}$.
- **Predicted Observations:** On a task where 3-factor or e-prop works at uniform delay $d_{ij}=1$, introducing random delays $d_{ij} \sim \text{Uniform}\{1..8\}$ degrades learning unless eligibility traces explicitly integrate delayed pre-synaptic spikes $s_j(t - d_{ij})$ with matched post-synaptic surrogate derivatives.
- **Competing Explanations:** H01 (scalar reward variance dominates regardless of delay).
- **Falsification Criteria:** Falsified if $d_{ij} \sim \text{Uniform}\{1..8\}$ causes $<2\%$ accuracy change relative to $d_{ij}=1$ under properly delay-indexed eligibility traces.
- **Minimal Discriminating Experiment (`D-H06`):** Ablate $d_{ij}=1$ vs. $d_{ij} \in \{1..8\}$ (both delay-unaware and delay-aware eligibility traces) inside `EProp-ALIF` on 4-class and delayed-identity tasks.

### H07 — Absence of Activity-Silent / Fast-Weight Associative Memory Primitive
- **Primary Dimension:** Persistent Memory & Associative Recall (Explains Obs. 10).
- **Mathematical Formulation:** Single-timescale recurrent networks trying to hold arbitrary cue-target associations purely in firing rates $h(t) \in \mathbb{R}^N$ must either overwrite ongoing sensory drive or rely on pre-trained attractors. By contrast, a fast outer-product associative memory $M(t+1) = \gamma_M M(t) + \alpha\, v(t)\, k(t)^\top$ (Mongillo et al. 2008; Miconi et al. 2018; Ramsauer et al. 2021) stores key-value pairs in $O(d^2)$ fast state orthogonal to firing activity, enabling one-shot partial-cue recall $r = \text{softmax}(\beta\, q^\top K)\, V$ or $r = M q$.
- **Predicted Observations:** Standard LIF/ALIF networks fail one-shot associative recall of novel cue-value pairs presented within an episode, whereas adding a fast outer-product / modern Hopfield memory primitive solves partial-cue recall (>90% accuracy) even after distractor steps.
- **Competing Explanations:** H04 (simply raising membrane leak $\lambda \to 1$ suffices).
- **Falsification Criteria:** Falsified if an ALIF network without fast synaptic/associative weights matches fast-weight / Hopfield recall accuracy on novel partial-cue pairs after distractors.
- **Minimal Discriminating Experiment (`D-H07`):** Compare ALIF ($\lambda=0.98$) vs. fast-Hebbian / Hopfield associative memory on novel partial-cue recall with 0, 5, and 15 distractor ticks.

### H08 — Stability-Plasticity Interference Under Unconstrained Continual Updates
- **Primary Dimension:** Continual Adaptation (Predicts failure on Tasks 5 & 6).
- **Mathematical Formulation:** In a shared parameter matrix $W$, minimizing loss $\mathcal{L}_B(W)$ after acquiring task $A$ moves weights along $-\nabla \mathcal{L}_B$, increasing task-$A$ loss by $\Delta \mathcal{L}_A \approx \frac{1}{2}\Delta W^\top F_A \Delta W$, where $F_A$ is the Fisher information matrix (Kirkpatrick et al. 2017). Conversely, freezing $W$ prevents rapid reversal adaptation (Task 5).
- **Predicted Observations:** Unconstrained BPTT-GRU and plain DFA-eprop adapt quickly to mapping reversal (Task 5) but suffer severe catastrophic forgetting ($>40$ pp retention drop on Task 6). Decoupling **context-gated subspaces (XdG, Masse et al. 2018) + synaptic importance consolidation (SI/EWC)** or **fast plastic vs. slow consolidated weights** simultaneously achieves high Task-5 adaptation AND high Task-6 retention.
- **Competing Explanations:** Simple low learning rate suffices for both adaptation and retention.
- **Falsification Criteria:** Falsified if plain unconstrained gradient descent with tuned learning rate achieves $>85\%$ on BOTH Task 5 (fast adaptation) and Task 6 (old-task retention without replay).
- **Minimal Discriminating Experiment (`D-H08`):** Train Task A → switch to Task B (measure adaptation speed = Task 5) → re-evaluate Task A without retraining (measure retention = Task 6) across plain vs. XdG+consolidated vs. dual-timescale architectures.

### H09 — Lack of Motor Competition (Winner-Take-All & Action-Margin Amplification)
- **Primary Dimension:** Behavioral Expression (Explains Obs. 5, 6, 8).
- **Mathematical Formulation:** When $K=4$ motor pools fire independently with rates $r_k = r_0 + \epsilon_k$ ($|\epsilon_k| \ll r_0$), Poisson-like spike count noise has standard deviation $\sigma \propto \sqrt{r_0 T}$. Without divisive normalization or lateral inhibition $W_{\text{lat}} = -\beta (11^\top - I)$, common-mode background drive $r_0$ swamps small class margins $\epsilon_k$, causing noisy argmax selection (~25–29%) even when linear regression (which subtracts common mode via signed weights) decodes higher accuracy.
- **Predicted Observations:** Adding divisive/softmax lateral inhibition + zero-mean baseline subtraction across motor pools improves action-selection accuracy and learning stability on noisy spiking motor outputs.
- **Competing Explanations:** H02 (even with WTA, low fan-in & untuned input signs cap accuracy near chance).
- **Falsification Criteria:** Falsified if adding motor lateral inhibition produces no improvement in action selection when motor input margin is small and common-mode rate $r_0$ is high.
- **Minimal Discriminating Experiment (`D-H09`):** Ablate motor lateral inhibition / baseline subtraction on matched spiking motor pools under low vs. high background firing rates.

### H10 — Hilbert-Lattice Spatial Locality Bottlenecks Long-Range Credit & Routing
- **Primary Dimension:** Information Transformation & Accessibility (Explains Obs. 2, 3, 8).
- **Mathematical Formulation:** Ordering 32,768 neurons along a 3D Hilbert space-filling curve minimizes wire length for local 3D neighbors across 64 partitions, which biases synaptic connectivity toward local clusters (high clustering coefficient $C$, high average path length $L_{S \to M}$ from sensory ports $S$ to motor ports $M$). Signal attenuation across $L$ leaky hops scales as $\alpha^L$ ($\alpha < 1$), so large $L_{S \to M}$ starves motor neurons of stimulus signal unless skip/shortcut or modular all-to-all highway routing exists.
- **Predicted Observations:** Holding total synapse budget $E$ fixed, rewiring local Hilbert-clustered synapses into a small-world / modular block-shortcut topology with shorter $L_{S \to M}$ increases motor decodability even before plasticity.
- **Competing Explanations:** H02 (fan-in onto motor neurons matters more than sensory-to-motor hop count).
- **Falsification Criteria:** Falsified if reducing mean path length $L_{S \to M}$ (at fixed $E$ and fixed motor fan-in $k_m$) does not increase motor decodability.
- **Minimal Discriminating Experiment (`D-H10`):** Hold $N, E, k_m$ strictly fixed; compare Hilbert-local 3D lattice vs. small-world / modular shortcut graph on interior & motor decodability.

### H11 — Structural Hardware-Algorithm Impedance Mismatch on Tenstorrent Grayskull
- **Primary Dimension:** Hardware-Informed Discovery (Explains why 1:1 point-neuron simulation underutilizes Grayskull).
- **Mathematical Formulation:** Tenstorrent Grayskull executes native matrix operations on $32 \times 32$ tiles across $108$ (`e150`) / $88$ (`e75`) Tensix cores (`1 MB` L1 SRAM/core), with host PCIe transfer $8.7\text{–}22.6\times$ slower than compute (`stress_tests` Exp 02/06). A sparse point-neuron graph with density $\rho = E/N^2 \approx 5.18\times 10^5 / 32768^2 \approx 4.8 \times 10^{-4}$ wastes $>99.9\%$ of tile FPU ops if densified and stalls on host-CPU gather/scatter if kept sparse. Conversely, reformulating the substrate as $M$ **tile-native 32-channel cortical microcolumns** with block-dense $32\times 32$ tile couplings and resident on-device state keeps utilization high and eliminates per-tick PCIe traffic.
- **Predicted Observations:** On physical Grayskull `e150`/`e75`, a resident tile-native microcolumn network (`Tilebrane-CMS`) achieves orders-of-magnitude higher effective state-update & local-learning throughput (and numeric agreement `PCC > 0.995` vs FP32 reference in `bf16 / HiFi2`) than host-stepped sparse simulation, and scales cleanly across `e150 + e75` via single-process `CreateDevices([0, 1])` async lockstep.
- **Competing Explanations:** Dense/block-dense tile updates lose biological/computational expressivity compared to sparse graphs, or `bfloat16` precision ruins local learning stability.
- **Falsification Criteria:** Falsified if `Tilebrane-CMS` on physical Grayskull either (a) diverges from its FP32 reference (`PCC < 0.99` or $>5$ pp task accuracy loss), or (b) fails to outperform CPU reference throughput at scale (`N >= 1024`).
- **Minimal Discriminating Experiment (`E-H11`):** Stage E physical Grayskull benchmark measuring numerical agreement vs. FP32, resident tick+learning latency, memory footprint, PCIe volume, and dual-card scaling (`e150` solo, `e75` solo, `e150 + e75` lockstep).

### H12 — Dual-Timescale Emergent Morphogenesis (Coupled Fast Local Activity + Slow Structural Routing)
- **Primary Dimension:** Information Transformation, Persistent Memory & Continual Adaptation.
- **Mathematical Formulation:** A single synaptic matrix cannot simultaneously support (i) rapid 1-trial working memory / associative binding ($\tau_{\text{fast}} \sim 10^0\text{–}10^1$ trials), (ii) medium-timescale reversal adaptation ($\tau_{\text{med}} \sim 10^1\text{–}10^2$ trials), and (iii) long-term skill retention ($\tau_{\text{slow}} \to \infty$). Decomposing effective microcolumn coupling into:
  $$W_{\text{eff}}(t) = W_{\text{slow}} + \alpha\, H_{\text{fast}}(t), \qquad H_{\text{fast}}(t+1) = \gamma_H H_{\text{fast}}(t) + \eta_H\, u_{\text{post}}(t)\, u_{\text{pre}}(t)^\top,$$
  paired with context-gated slow updates via DFA-eprop + synaptic consolidation, yields a unified hardware-native primitive (pure tiled `matmul` + outer-product updates) that resolves all 6 tasks simultaneously.
- **Predicted Observations:** `Tilebrane-CMS` outperforms both single-timescale `EProp-ALIF` (especially on associative recall & continual retention) and unconstrained `BPTT-GRU` (on continual retention & fast reversal without catastrophic forgetting), while mapping 1-to-1 onto Grayskull `32×32` tile GEMMs.
- **Competing Explanations:** Single-timescale `BPTT-GRU` with EWC suffices equally well, or fast Hebbian memory interferes with slow DFA credit assignment.
- **Falsification Criteria:** Falsified if ablating $H_{\text{fast}}$ or context gating fails to improve Tasks 3, 5, and 6 over single-timescale baselines across untouched confirmation seeds.
- **Minimal Discriminating Experiment (`D-H12`):** Full 6-task comparison + component ablation (`-H_fast`, `-XdG`, `-consolidation`, `-multi-timescale-leak`) on untouched confirmation seeds `[301, 302, 303]`.

---

## Ranking by Expected Information Gain per Unit Computational Cost

| Rank | Hypothesis | Info Gain (bits / structural impact) | Compute Cost (Stage D/E) | Why Ranked Here |
|---:|---|---|---|---|
| **1** | **H01** (Scalar 3-factor SNR collapse) | **Very High** — directly explains Obs. 7 (the primary learning failure) | **Very Low** (~15 s CPU) | Single switch from scalar reward to vector credit discriminates credit-assignment vs. substrate-capacity immediately. |
| **2** | **H02** (Low motor fan-in & unaligned readout) | **Very High** — directly explains Obs. 4 vs. 5, 6, 8, 9 | **Very Low** (~10 s CPU) | Frozen-interior fan-in sweep (`k = 3..full`) cleanly isolates behavioral expression from learning. |
| **3** | **H03** (Q12 quantization dead-zone stall) | **High** — quantifies exact hardware/fixed-point learning floor | **Very Low** (~15 s CPU) | Direct precision sweep (`FP32 / BF16 / Q12 / Q12-SR`) on a working learner takes seconds. |
| **4** | **H04** (Subcritical leak / spectral memory deficit) | **High** — explains Obs. 3 & Obs. 10 (no post-stimulus memory) | **Low** (~20 s CPU) | Delay-decay curve vs. $\lambda$ and slow traces gives immediate quantitative horizon law. |
| **5** | **H05** (Weak nonlinear context mixing) | **High** — tests whether frozen interior can even represent XOR/context tasks | **Low** (~15 s CPU) | Frozen-interior stimulus vs. context-switch linear probe cleanly separates accessibility from transformation. |
| **6** | **H09** (Lack of motor competition / WTA) | **Medium-High** — explains Obs. 5 vs. 6 margin loss | **Very Low** (~10 s CPU) | One-line ablation of lateral inhibition / baseline subtraction on motor readout. |
| **7** | **H06** (Delay dispersion & trace mismatch) | **Medium** — tests whether 1–8 tick delays hurt or help | **Low** (~20 s CPU) | Controlled $d=1$ vs. $d \in \{1..8\}$ ablation inside `EProp-ALIF`. |
| **8** | **H10** (Hilbert locality path-length penalty) | **Medium** — tests topology vs. fan-in at fixed $E$ | **Low** (~25 s CPU) | Fixed-$E$, fixed-$k_m$ topology swap (3D Hilbert vs. small-world shortcut). |
| **9** | **H07** (Missing fast-weight associative memory) | **High** — essential for Task 3 (partial-cue recall) & Task 2 | **Medium** (~45 s CPU) | Requires episodic partial-cue + distractor benchmark across architectures. |
| **10** | **H08** (Stability-plasticity interference) | **High** — governs Tasks 5 & 6 (adaptation + retention) | **Medium** (~60 s CPU) | Requires sequential multi-task reversal & retention protocol. |
| **11** | **H12** (Dual-timescale Tilebrane-CMS synthesis) | **Very High** — full architecture validation & ablation | **Medium-High** (~2–3 min CPU) | Best tested after H01–H10 establish the individual bottlenecks. |
| **12** | **H11** (Tenstorrent Grayskull tile-native acceleration) | **Very High** — validates real physical silicon viability & scaling | **High** (~3–5 min live dual-Grayskull) | Executed in Stage E once Stage D identifies winning computational primitives. |
