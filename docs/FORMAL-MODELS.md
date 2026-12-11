# Stage C — Formal Mathematical Models & Competing Architectures

This document provides exact symbolic formulations for:
1. The **Existing Hilbertbrane Substrate** (and analytical bounds explaining its failure modes).
2. **Non-Neuromorphic & Trivial Baselines** (Chance, Linear/Ridge, 2-Layer MLP).
3. **Candidate 1 (Positive Control):** `BPTT-GRU` (and `BPTT-GRU + EWC`).
4. **Candidate 2 (Biologically Local Spiking Control):** `EProp-ALIF` (Adaptive LIF + delay-indexed forward eligibility traces + vector DFA broadcast + WTA motor readout).
5. **Candidate 3 (Hardware-Native Assumption-Challenging Discovery):** `Tilebrane-CMS` (Tenstorrent Tile-Native Cortical Microcolumn Substrate with multi-timescale diagonal recurrence, `XdG` context gating, fast Hopfield/Hebbian associative memory, and forward-local `DFA-eprop` with synaptic consolidation).

---

## 1. Existing Hilbertbrane Substrate (`Hilbertbrane-Mini` Scaled Reference)

### 1.1 Graph & Dynamics
Let $\mathcal{G} = (V, E)$ be a directed sparse graph with $V = S \cup A \cup M$ (sensory, associative interior, motor), E/I sign assignment $\sigma_j \in \{+1, -1\}$ (80% excitatory, 20% inhibitory), synaptic transmission delays $d_{ij} \in \{1, \dots, 8\}$, and Q12 fixed-point weights $w_{ij} \in \mathcal{Q}_{12}(\mathbb{R}) = 2^{-12}\mathbb{Z}$. At discrete tick $t \in \{0, \dots, T-1\}$:
$$I_i(t) = \sum_{j \in \mathcal{N}_{\text{in}}(i)} w_{ij}\, s_j(t - d_{ij}) + I_i^{\text{ext}}(t),$$
$$v_i(t+1) = \lambda\, v_i(t)\,(1 - s_i(t)) + I_i(t), \qquad s_i(t+1) = \mathbb{I}[v_i(t+1) \ge \theta],$$
with membrane leak $\lambda \in (0, 1)$ and threshold $\theta > 0$.

### 1.2 Eligibility Traces & Scalar Three-Factor Rule
$$e_{ij}(t+1) = \gamma_e\, e_{ij}(t) + \left(\bar{s}_j(t - d_{ij})\, s_i(t) - c_{\text{ltd}}\, s_j(t - d_{ij})\, \bar{s}_i(t)\right),$$
$$\Delta w_{ij} = \mathcal{Q}_{12}\!\left(\eta\, (R - \bar{R})\, e_{ij}(T)\right), \qquad \bar{R} \leftarrow (1 - \alpha_R)\bar{R} + \alpha_R R,$$
where $\bar{s}_i(t+1) = \gamma_s \bar{s}_i(t) + s_i(t)$ and $\mathcal{Q}_{12}(x) = 2^{-12}\operatorname{round}(2^{12} x)$.

### 1.3 Analytical Failure Bounds (Demonstrated Mathematical Results)
1. **Scalar Credit SNR Collapse (Williams 1992; Werfel et al. 2005):** Let $g = \nabla_w \mathbb{E}[R] \in \mathbb{R}^{E_{\text{el}}}$ be the true policy gradient over $E_{\text{el}}$ active synapses and $\hat{g} = (R - \bar{R}) e$ be the 1-trial 3-factor estimate with isotropic noise covariance $\Sigma_e \approx \sigma_e^2 I$. Since $\hat{g}$ projects a $1$-D scalar along a random $E_{\text{el}}$-D vector, the cosine alignment satisfies:
   $$\mathbb{E}\!\left[\frac{\langle \hat{g}, g \rangle^2}{\|\hat{g}\|_2^2 \|g\|_2^2}\right] = \mathcal{O}\!\left(\frac{1}{E_{\text{el}}}\right).$$
2. **Low Motor Fan-In Subspace Loss:** Let interior class-discriminative vector $u \in \mathbb{R}^{|A|}$ ($\|u\|_2 = 1$) be densely distributed ($u_j \sim \mathcal{O}(|A|^{-1/2})$). A motor neuron $m$ with random sparse support $\Omega_m \subset A$, $|\Omega_m| = k$, and fixed total incoming weight $\sum_{j \in \Omega_m} |w_{mj}| = C$ achieves expected squared projection:
   $$\mathbb{E}\!\left[(w_m^\top u)^2\right] = \frac{\|w_m\|_2^2}{|A|} \approx \frac{C^2}{k\, |A|}.$$
   Preserving $C$ while increasing $k$ from $3 \to 6 \to 9$ *reduces* per-synapse magnitude as $C/k$, keeping motor SNR at $\mathcal{O}(k^{-1}|A|^{-1}) \ll 1$ unless weights align with $u$!
3. **Q12 Deterministic Dead Zone:** Any synaptic update with $|\eta (R - \bar{R}) e_{ij}| < 2^{-13} \approx 1.22 \times 10^{-4}$ produces $\mathcal{Q}_{12}(\Delta w_{ij}) = 0$ identically.
4. **Spectral Fading Horizon:** In the subcritical driven regime ($\rho_{\text{eff}} < 1$), post-stimulus Fisher/mutual information decays as $\mathcal{O}(\rho_{\text{eff}}^{2\tau})$, collapsing for $\tau \gg (2|\ln \rho_{\text{eff}}|)^{-1}$.

---

## 2. Non-Neuromorphic & Trivial Controls

1. **Chance / Majority Baseline:** Predicts uniform random or empirical modal class ($\text{Acc} \approx 25\%$ on 4-class tasks).
2. **Linear / Ridge Readout Baseline:** $\hat{y} = \arg\max_k (W_{\text{lin}} \bar{x} + b)_k$, fitted in closed form $(X^\top X + \alpha I)^{-1} X^\top Y$ on temporal mean sensory inputs $\bar{x} = \frac{1}{T}\sum_t x(t)$. Tests whether a task requires nonlinear mixing or temporal memory.
3. **Feedforward 2-Layer MLP Baseline:** $\hat{y} = W_2 \operatorname{ReLU}(W_1 \bar{x} + b_1) + b_2$, trained via Adam + cross-entropy on temporally pooled inputs. Solves static nonlinear tasks (T1, T4) but lacks recurrent memory (T2, T3).

---

## 3. Candidate 1 (Positive Control): `BPTT-GRU` & `BPTT-GRU + EWC`

Standard gated recurrent unit trained end-to-end with exact Backpropagation Through Time (BPTT) and Adam:
$$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z), \qquad r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r),$$
$$\tilde{h}_t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h), \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t,$$
$$\hat{y}_t = W_{\text{out}} h_t + b_{\text{out}}.$$
For Task 6 continual retention control (`BPTT-GRU + EWC`), after Task A finishes we estimate diagonal empirical Fisher information $F_i = \mathbb{E}_{(x,y)\sim \mathcal{D}_A}\!\left[\left(\frac{\partial \mathcal{L}_A}{\partial \theta_i}\right)^2\right]$ and minimize $\mathcal{L}_B(\theta) + \frac{\lambda_{\text{ewc}}}{2}\sum_i F_i (\theta_i - \theta_{A,i}^*)^2$.

---

## 4. Candidate 2 (Biologically Local Spiking Control): `EProp-ALIF`

Retains **discrete spiking neurons** and **strictly forward-in-time local eligibility traces** (zero BPTT, zero weight transport), while fixing Hilbertbrane's four diagnosed pathologies (H01–H04):

### 4.1 Adaptive LIF (ALIF) Dynamics (Bellec et al. 2020)
For $N_{\text{hid}}$ spiking neurons with membrane decay $\alpha = e^{-\Delta t / \tau_m}$ and slow threshold adaptation $\rho_a = e^{-\Delta t / \tau_a}$ ($\tau_a \gg \tau_m$ for long-horizon working memory):
$$a_j(t+1) = \rho_a\, a_j(t) + z_j(t), \qquad A_j(t) = v_{\text{th}} + \beta_a\, a_j(t),$$
$$v_j(t+1) = \alpha\, v_j(t) + \sum_i W^{\text{in}}_{ji} x_i(t) + \sum_{k} W^{\text{rec}}_{jk} z_k(t - d_{jk}) - z_j(t) v_{\text{th}},$$
$$z_j(t+1) = H\!\left(v_j(t+1) - A_j(t+1)\right),$$
with piecewise-linear surrogate pseudo-derivative $\psi_j(t) = \gamma_{\psi} \max\!\left(0, 1 - \left|\frac{v_j(t) - A_j(t)}{v_{\text{th}}}\right|\right)$.

### 4.2 Forward-Only Delay-Aware Eligibility Traces & Local DFA Broadcast
Filtered pre-synaptic trace (delay-indexed): $\bar{z}_{jk}(t) = \alpha \bar{z}_{jk}(t-1) + z_k(t - d_{jk})$.  
Slow-adaptation eligibility component:
$$\epsilon^a_{jk}(t+1) = \left(\rho_a - \psi_j(t)\beta_a\right)\epsilon^a_{jk}(t) + \psi_j(t)\bar{z}_{jk}(t),$$
$$e_{jk}(t) = \psi_j(t)\!\left(\bar{z}_{jk}(t) - \beta_a \epsilon^a_{jk}(t)\right).$$
Motor readout uses high fan-in $W^{\text{out}} \in \mathbb{R}^{K \times N_{\text{hid}}}$ with leaky motor integration $y_k(t+1) = \kappa y_k(t) + (W^{\text{out}} z(t))_k + b_k$ and softmax/WTA competition $p(t) = \operatorname{softmax}(y(t))$. Output error $\delta^{\text{out}}(t) = p(t) - y^*(t) \in \mathbb{R}^K$ broadcasts directly via fixed random feedback $B \in \mathbb{R}^{N_{\text{hid}} \times K}$:
$$L_j(t) = \sum_{k=1}^{K} B_{jk}\, \delta^{\text{out}}_k(t), \qquad \Delta W^{\text{rec}}_{jk} = -\eta \sum_{t} L_j(t)\, e_{jk}(t), \qquad \Delta W^{\text{out}}_{kj} = -\eta \sum_{t} \delta^{\text{out}}_k(t)\, \bar{z}^{\text{out}}_j(t).$$
Note: Every update is strictly forward-in-time and local to synapse $(j, k)$ plus one $K$-dimensional broadcast signal!

---

## 5. Candidate 3 (Hardware-Native Assumption-Challenging Discovery): `Tilebrane-CMS`

**Design Principle:** Abandon the 1:1 point-neuron ↔ scalar-synapse assumption. Map **one cortical microcolumn** (32 coupled continuous channels) to **one native `32`-wide Tenstorrent Grayskull tile dimension**. Total state dimension $D = 32 M$ ($M$ microcolumns, e.g., $M = 4 \Rightarrow D = 128$ in Stage D; $M = 4 \dots 128 \Rightarrow D = 128 \dots 4096$ in Stage E on physical Grayskull).

### 5.1 Multi-Timescale Normalized Microcolumn Recurrence (LRU-Inspired)
Each channel $d \in \{1,\dots,D\}$ has a fixed log-spaced decay constant $\lambda_d \in [0.50, 0.995]$ spanning fast sensory transients to long working-memory horizons, with exact variance-preserving input gain $\gamma_d = \sqrt{1 - \lambda_d^2}$ (Orvieto et al. 2023):
$$u(t) = W_{\text{in}}\, x(t) + W_{\text{rec}}\, h(t-1) + W_{\text{mem}}\, r(t-1) + b,$$
$$s(t) = \lambda \odot s(t-1) + \gamma \odot u(t), \qquad h(t) = g^{(c)} \odot \tanh(s(t)),$$
where $g^{(c)} \in [0, 1]^D$ is an optional **Context-Dependent Gating (`XdG`)** mask (Masse et al. 2018) active when a context cue $c$ is present (default $g \equiv 1$ when no context cue exists, or learned/hashed orthogonal sparse mask with $50\%$ active microcolumns per context!).

### 5.2 Fast Outer-Product / Continuous Hopfield Associative Memory (`M_fast`)
To solve one-shot associative recall (Task 3) and distractor-resistant working memory (Task 2) natively via Grayskull tile GEMMs (Mongillo et al. 2008; Miconi et al. 2018; Ramsauer et al. 2021), each episode maintains a resident on-device key-value memory bank $(K_{\text{mem}}, V_{\text{mem}}) \in \mathbb{R}^{S_{\text{slots}} \times d_k} \times \mathbb{R}^{S_{\text{slots}} \times d_v}$ (or fixed-size outer-product matrix $H_{\text{fast}} \in \mathbb{R}^{d_v \times d_k}$):
- **Write (during encoding / associative binding steps):**
  - *Continuous Hopfield Slot Mode (exponential capacity):* Stores normalized projected key $k_t = \operatorname{norm}(P_K x_t)$ and value $v_t = P_V x_t$ into slot buffer $(K_{\text{mem}}, V_{\text{mem}})$.
  - *Pure Outer-Product Fast-Weight Mode (fixed $d \times d$ SRAM tile):* $H_{\text{fast}}(t) = \gamma_H H_{\text{fast}}(t-1) + \eta_H\, v_t\, k_t^\top$.
- **Read (single-step tiled `matmul` + `softmax` on Grayskull FPU/SFPU):**
  $$q_t = \operatorname{norm}(P_Q\, [x_t;\, h(t-1)]), \qquad r(t) = \operatorname{softmax}\!\left(\beta\, q_t^\top K_{\text{mem}}^\top\right) V_{\text{mem}} \quad \text{(or } r(t) = H_{\text{fast}}(t)\, q_t\text{)}.$$
  Both modes execute entirely as native `ttnn.matmul` (+ `ttnn.softmax` for Hopfield mode) with **zero BPTT** and **zero host PCIe round-trips**!

### 5.3 Forward-Local `DFA-eprop` Plasticity + Online Synaptic Importance Consolidation
At response tick $t$, readout logits are $\hat{y}(t) = W_{\text{out}} h(t) + W_{\text{read}} r(t) + b_{\text{out}}$ with softmax probabilities $p(t) = \operatorname{softmax}(\hat{y}(t))$ and vector error $\delta(t) = p(t) - y^*(t) \in \mathbb{R}^K$.
Forward eligibility traces track multi-timescale presynaptic contributions:
$$e_{\text{in}}(t) = \lambda \odot e_{\text{in}}(t-1) + \gamma \odot x(t)^\top \quad \text{(outer product form)},$$
$$e_{\text{rec}}(t) = \lambda \odot e_{\text{rec}}(t-1) + \gamma \odot h(t-1)^\top.$$
Local learning signal via fixed random broadcast matrix $B \in \mathbb{R}^{D \times K}$:
$$L(t) = \left(B\, \delta(t)\right) \odot g^{(c)} \odot \left(1 - \tanh^2(s(t))\right).$$
Purely local tiled outer-product updates with **Synaptic Importance Consolidation** (protecting synapses important to previous contexts/tasks):
$$\Delta W_{\text{out}} = -\eta_{\text{out}} \left(\delta(t)\, h(t)^\top + \lambda_{\text{cons}}\, \Omega_{\text{out}} \odot (W_{\text{out}} - W_{\text{out}}^*)\right),$$
$$\Delta W_{\text{in}} = -\eta_{\text{hid}} \left(\left(L(t) \otimes \bar{x}_\lambda(t)\right) + \lambda_{\text{cons}}\, \Omega_{\text{in}} \odot (W_{\text{in}} - W_{\text{in}}^*)\right),$$
$$\Delta W_{\text{rec}} = -\eta_{\text{hid}} \left(\left(L(t) \otimes \bar{h}_\lambda(t)\right) + \lambda_{\text{cons}}\, \Omega_{\text{rec}} \odot (W_{\text{rec}} - W_{\text{rec}}^*)\right),$$
where $\Omega$ accumulates squared local gradient magnitudes $\Omega \leftarrow \Omega + (\nabla_{\text{local}} W)^2$ at task/context consolidation boundaries (an online local analogue of Kirkpatrick et al. 2017 / Zenke et al. 2017 requiring no Hessian or BPTT!).

### 5.4 Hardware Mapping to Physical Tenstorrent Grayskull (`e150` + `e75`)
- **Tile alignment:** Every weight matrix $W_{\text{in}}, W_{\text{rec}}, W_{\text{out}}, B, H_{\text{fast}}$ and batched state $H \in \mathbb{R}^{B_{\text{batch}} \times D}$ has dimensions multiples of `32` (`TILE_LAYOUT`, `bfloat16`, `MathFidelity.HiFi2` — chosen based on verified `stress_tests` Exp 07 showing `HiFi2` beats `HiFi4` accuracy on `bf16` in/out while running faster and cooler!).
- **Memory budget (analytical):** At $D = 2048$ ($M = 64$ microcolumns), $W_{\text{rec}}$ is $2048 \times 2048 \times 2\text{ B} = 8\text{ MB}$ (`bf16`), easily fitting inside Grayskull's 108 MB (`e150`) / 88 MB (`e75`) on-chip L1 SRAM or 8 GB DRAM; even $D = 4096$ ($M = 128$ microcolumns) is only $32\text{ MB}$.
- **PCIe amortization:** Entire episode trajectories ($T$ ticks) + local outer-product weight updates stay **100% resident on device**, transferring only compact sensory batch inputs and scalar metrics over PCIe (avoiding the measured `8.7–22.6×` single-GEMM PCIe penalty from `stress_tests` Exp 02/06).
- **Dual-card scaling:** Single host process using `ttnn.CreateDevices([0, 1])` with asymmetric `3:2` / `6:4` micro-batch dispatch across `e150` and `e75` (based on `stress_tests` Exp 05/08/14).
