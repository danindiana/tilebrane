# FORMAL-MODELS

Notation follows SPEC.md. Every statement carries a tag:
* **[T]** theorem, with a proof here;
* **[P]** published result;
* **[R]** reproduced numerically in this workspace;
* **[H]** hypothesis.

## 0. The primitive actually implemented

For one minicolumn, with input $x_t\in\mathbb R^{D}$ and $z_t=[x_t;h_t]$:

$$k_t=W_Kz_t,\quad v_t=W_Vz_t,\quad q_t=W_Qz_t,\quad g_t=\sigma(w_g^\top z_t+b_g)$$
$$r_t=M_tq_t\qquad\text{(read before write)}$$
$$h_{t+1}=(1-a)\odot h_t+a\odot\tanh(Ah_t+Cx_t+Dr_t+b),\qquad a=\sigma(\alpha)\in(0,1)^{d_h}$$
$$M_{t+1}=\lambda M_t+\eta g_t\,(v_t-c\,M_tk_t)\,k_t^\top,\qquad c\in\{0\ (\text{Hebbian}),\,1\ (\text{delta})\}$$

* For the delta rule, $k_t$ and $q_t$ are normalised to unit length.
* $\mathcal N_i$, $B_{ij}$ and $d_{ij}$ (communication) are specified but **not yet exercised**;
  that is MC-04.

Differences from the formulation in the brief:
1. **Read happens before write.** This keeps a query step from retrieving its own write.
2. **The gate is scalar and learned from content.** There are no flags.
3. **$\phi$ is a leaky tanh with per-unit, log-spaced time constants**
   ($\tau\in[1,32]$, learnable). This follows the multi-timescale finding D-H04 of the
   Hilbertbrane/Tilebrane programme, which the Tilebrane adversarial audit lists as surviving.

---

## P1 — Delta-rule memory norm is bounded under decay [T], checked numerically [R]

**Claim.** Assume unit keys, $s_t=\eta g_t\in[0,s_{\max}]$, $\|v_t\|\le V$ and $M_0=0$. Then

$$\|M_{t+1}\|_F\le\rho\,\|M_t\|_F+s_{\max}V,\qquad \rho=\max(\lambda,|\lambda-s_{\max}|).$$

Hence if $\rho<1$, $\sup_t\|M_t\|_F\le s_{\max}V/(1-\rho)$.

**Proof.**
* Write $M_{t+1}=M_t(\lambda I-s_tk_tk_t^\top)+s_tv_tk_t^\top$.
* The matrix $\lambda I-skk^\top$ is symmetric. Its eigenvalue is $\lambda-s$ on $k$ and
  $\lambda$ on $k^\perp$, so its spectral norm is $\max(\lambda,|\lambda-s|)\le\rho$.
* Using $\|XY\|_F\le\|X\|_F\|Y\|_2$ and $\|vk^\top\|_F=\|v\|\,\|k\|$ gives the recursion.
* Unrolling it gives the geometric bound. ∎

**Remarks.**
* With $\lambda=1$ the bound is vacuous, because $\rho=1$. This is not a defect of the bound.
  In MC-01B, without decay the Hebbian norm grows without limit (‖M‖_F = 50 at d = 128 after
  2,560 writes). The delta rule without decay stayed at ‖M‖_F ≈ 11 empirically.
* MC-01B checks P1 at λ ∈ {0.99, 0.95} for every d. It holds in every run:
  `results/mc01_dev.json`, field `p1_holds`.

## P2 — Working-state boundedness and contraction [T]

**(a) Boundedness.** If $h_0\in[-1,1]^{d_h}$, then $h_t\in[-1,1]^{d_h}$ for all $t$.
* Each coordinate is a convex combination of the previous value and a $\tanh$ output.

**(b) Contraction with $r$ held fixed.** The Jacobian of $h\mapsto h'$ is
$\mathrm{diag}(1-a)+\mathrm{diag}(a\odot\tanh')A$. Its $\infty$-norm is at most
$1-a_{\min}(1-\|A\|_\infty)$. So the state map is a contraction in $\|\cdot\|_\infty$ when
$\|A\|_\infty<1$.

**(c) Contraction including the read path.** With the read included, $r$ depends on $h$
through $q=W_Q[x;h]$.
* For the Hebbian (linear) read, the effective recurrence is $A+DMW_Q^{(h)}$.
* A sufficient condition for contraction is
  $\|A\|_\infty+\|D\|_\infty\|M\|_\infty\|W_Q^{(h)}\|_\infty<1$.
* Combined with P1, this gives a *data-independent* stability certificate, provided
  $\lambda<1$.
* For the delta rule, query normalisation is 1-Lipschitz only away from $q=0$, so the
  certificate requires $\|W_Qz\|$ to be bounded below. **[H]** We have not verified in practice
  that trained models satisfy it. Training does not enforce it.

## P3 — Exact forward-only gradients for a Hebbian memory column [T], verified to 1e-9 [R]

**Setting.** A memory-only column ($d_h=0$) with Hebbian writes, decay $\lambda$ and a query at
step $T$:

$$r=M_Tq=\sum_{t<T}c_t g_t\,v_t\,(k_t^\top q),\qquad c_t=\eta\lambda^{T-1-t}.$$

Let $\delta=\partial L/\partial r$. Because $r$ is bilinear in $(v_t,k_t)$ and linear in $g_t$,

$$\frac{\partial L}{\partial W_V}=\delta\,(q^\top E_V),\quad E_V=\sum_t c_tg_t\,k_tx_t^\top,\qquad
\frac{\partial L}{\partial W_K}=q\,(\delta^\top E_K),\quad E_K=\sum_t c_tg_t\,v_tx_t^\top,$$

$$\frac{\partial L}{\partial [w_g;b_g]}=\sum_t c_tg_t(1-g_t)\,(\delta^\top v_t)(k_t^\top q)\,[x_t;1]
=\delta^\top E_G\,q,\quad E_G=\sum_t c_t g_t(1-g_t)\,v_tk_t^\top\otimes[x_t;1],$$

and $\partial L/\partial W_Q=(M_T^\top\delta)x_T^\top$.

**What this buys.**
* All traces obey $E\leftarrow\lambda E+(\cdot)$ and can be kept online.
* The gradient is **exact**, not an approximation.
* `tests/test_traces.py` checks it against autograd at λ ∈ {1, 0.8}, to rtol 1e-9.

**What it does not cover.**
* It does **not** hold for the delta rule, because $M_T$ depends on earlier keys through
  $M_tk_t$. A test asserts that the formula disagrees with autograd there.
* It does not hold when keys depend on $h$, or when $q$ is normalised.
* For those cases an e-prop-style truncation would be an *approximation*, and must be labelled
  as one.

**Cost.**
* $E_V$ and $E_K$ hold $d\,D$ floats each.
* $E_G$ holds $d_vd_kD$ floats. This dominates the L1 budget (see HARDWARE-FINDINGS).

**Prior art.**
* The underlying identity — the gradient of a bilinear read through an additive outer-product
  memory — is elementary. It is implicit in the fast-weight literature (Schlag et al. 2021;
  Irie et al. 2021, who also derive forward-mode/RTRL-style updates for fast-weight programmers).
* We do **not** claim the identity as novel. The claim here is that it *makes the write path of
  this primitive trainable from local information*.

## P4 — Hebbian retrieval quality versus load [T], reproduced [R]

**Claim.** For i.i.d. uniformly random unit keys and values in $\mathbb R^d$:

$$r_m=v_m+\sum_{j\ne m}v_j(k_j^\top k_m),\qquad \mathbb E\|\text{crosstalk}\|^2=(P-1)/d,$$

**so** $\cos(r_m,v_m)\approx(1+(P-1)/d)^{-1/2}$.

**Check against MC-01A** (d = 64): predicted cosines 0.71 at P = 64 and 0.58 at P = 128;
measured 0.713 and 0.580.

**Interpretation.**
* This is the classical linear associative-memory result. Compare the Hopfield-network capacity
  $\alpha_c\approx0.14$ (Amit, Gutfreund & Sompolinsky 1985) for the attractor version
  **[P]**.
* Nearest-stored-value decoding stays correct far beyond cos ≈ 0.5, because the decision only
  needs the right value to beat the other P − 1 values. That is why Hebbian "accuracy" in
  MC-01A looks better than its cosine.

## P5 — Parameter and communication scaling [T]

**Parameters.** Take $N$ columns of width $d$, input width $d_{in}$, neighbourhood degree $k$
and per-column parameters. Then

$$P_{\text{col}}=\underbrace{3d(d_{in}+d)}_{Q,K,V}+\underbrace{d^2}_{A}+\underbrace{d\,d_{in}}_{C}+\underbrace{d^2}_{D}+\underbrace{k\,d^2}_{B_{ij}}+O(d),\qquad P_{\text{total}}=N\,P_{\text{col}}=O(N(k+c)d^2).$$

* Dense recurrence across columns is $O(N^2d^2)$.
* Messages per step are $Nkd$ floats, versus $N^2d$ dense.
* Fast-weight state is $Nd^2$ floats, independent of $k$.
* If parameters are **shared across columns** (as in VSML, Kirsch & Schmidhuber 2021),
  parameters become $O((k+c)d^2)$ and only state scales with $N$.
  * This matters for L1 residency: see HARDWARE-FINDINGS §3.

**Status.** Whether practical execution reaches these asymptotics depends on scheduling and
NoC overhead. That is **untested** and requires MC-05 plus hardware runs.

## P6 — bf16 update dead zone [T]

**Claim.** With round-to-nearest bf16 (8 significant bits), an update $w\leftarrow w+\Delta$ is
lost whenever $|\Delta|<2^{-9}|w|$, i.e. half a unit in the last place.

**Consequences.**
* **Slow weights.** SGD with $\mu|g|/|w|<0.00195$ does nothing. A typical late-training step
  ($\mu=10^{-3}$, $|g|\approx|w|$) is inside the dead zone.
* **Fast weights.** A delta-rule update that only nudges an existing association by
  $\eta\,e\,k_i$ is lost once the stored entries are 2⁹ times larger than the residual.

**Hardware implication.** Grayskull does not support fp32 destination accumulation; it is
silently ignored (stress-test audit, factor D). Device-resident learning will therefore need one
of the following:
* fp32 master copies in L1;
* stochastic rounding;
* accumulated-update buffers flushed above threshold.

This is the same mechanism as the "Q12 dead zone" observed in the Tilebrane work.
