# Formal models — Round 2 additions

Round-1 propositions P1–P6 are in `../FORMAL-MODELS.md` and are unchanged. Tags:
- **[T]** derived here;
- **[R]** checked by a test or experiment;
- **[E]** empirical only.

## P7 — Sharpening a matrix-memory read is not equivalent to sharpening attention over keys [T]

**Setup.**
- Matrix memory: M = Σᵢ vᵢ kᵢᵀ (Hebbian, no decay, for clarity). Its read is r = Mq = Σᵢ (kᵢᵀq) vᵢ.
- Attention over the individual keys: r_β = Σᵢ softmax(β s)ᵢ vᵢ, where sᵢ = kᵢᵀq.

**Claim.** No function g(M, q) equals r_β for every store, for any β > 0.
- This includes any nonlinearity applied to Mq, any normalisation, and any iteration on M.

**Proof by counterexample.**
- Store A = {(k, v), (−k, −v)} has M_A = v kᵀ + (−v)(−k)ᵀ = 2 v kᵀ.
- Store B = {(k, 2v)} has M_B = 2 v kᵀ, the same matrix.
- Query q = k with ‖k‖ = 1:
  - attention on A gives softmax(β, −β)·(v, −v) = tanh(β)·v;
  - attention on B gives 2v.
- These differ for every β, but M_A = M_B. So any g(M, q) must return the same value for both. ∎

**Consequences.**
- A matrix memory stores only the superposition. The per-item similarities sᵢ are not recoverable from M, so a read-side nonlinearity cannot reweight items individually.
- Sharpening is possible only by changing **what is stored**:
  - higher-order key features φ(k) with M = Σ v φ(k)ᵀ, which needs a larger state (as in polynomial or "dense associative memory" kernels);
  - or **how it is written**: the delta rule's error-correcting write removes the component already predicted, which is a write-side, not a read-side, operation.
- In R2-02 and R2-04, "bounded softmax attention" (slots) and "matrix memory" (hebbian / delta) are therefore different primitives, not one primitive at different temperatures. Results are reported per primitive and are not interpolated between them.

## P8 — What the exact forward-only traces cover [T], checked [R]

For the round-1 memory-only Hebbian column (d_h = 0, learned gate), P3 gives exact gradients for every parameter. R2-05 splits the cost by dependency:

| dependency | carried by | floats | exact? |
|---|---|---|---|
| W_O, W_Q (read side) | final M only | 0 | yes |
| W_V (value written at t) | E_V = Σ λ^{T−t} η gₜ kₜ xₜᵀ | d_k D | yes |
| W_K (key written at t) | E_K = Σ λ^{T−t} η gₜ vₜ xₜᵀ | d_v D | yes |
| gate w_g, b_g | E_G = Σ λ^{T−t} η gₜ′ (vₜ kₜᵀ) ⊗ x̃ₜ | d_v d_k (D+1) | yes; dominates the memory cost |
| gate, `meanx` approximation | E_vk ⊗ (Σ gₜ′ x̃ₜ)/(Σ gₜ′) | d_v d_k + D + 2 | no: exact only if x̃ₜ is constant over writes |
| gate, `sketch_r` approximation | E_G R^T with E[R^T R] = I | d_v d_k r | unbiased, variance ∝ 1/r |
| gate, `no_gate` | — | 0 | gate frozen at initialisation |

**Why the factorisation works for Hebbian writes.** The loss depends on M only through the bilinear read d_rᵀ M q. M is a *sum* of independent rank-1 writes, so each parameter's gradient is a sum over writes of (a scalar from the read) × (one outer product per write). That sum can be accumulated forward.

**Why it fails for the delta rule.**
- The update is M_{t+1} = M_t(λI − η gₜ kₜ kₜᵀ) + η gₜ vₜ kₜᵀ.
- The right factor (λI − η g k kᵀ) mixes key dimensions, so the sensitivity ∂M/∂θ is propagated by a product of these matrices.
- Exact forward-mode (RTRL) for W_K therefore needs a d_v × d_k × (d_k D) tensor, versus d_v × D for Hebbian.
- The `approx` delta learner in R2-05 applies Hebbian-form traces with the written vector uₜ = vₜ − Mₜkₜ. It ignores the propagation factor and the normalisation Jacobians.
- `tests/test_r2_traces.py::test_delta_traces_are_approximate` checks that these gradients are not exact. R2-05 measures their cosine to autograd.

## P9 — Block-parallel delta rule used on hardware [T]

- The e150 pilot (R2-07) writes W = 32 items per tick, one tile row each: M ← λM + η Kᵀ(V − K M).
- This equals the sequential delta rule only when the 32 keys are mutually orthogonal. Otherwise it is the first-order (Jacobi) approximation of 32 sequential writes.
- The fp32 CPU reference in R2-07 implements the **same** block rule, so the numerical-agreement figures measure bf16 hardware error only, not the block approximation.
