# LITERATURE

## How the references were checked

* Every entry below was looked up by web search on **2026-12-10**. Title, authors, venue, year
  and identifier were matched against the arXiv, publisher, PMLR/NeurIPS/ICLR or PubMed record.
* Corrections found during checking are noted inline as **(corr.)**.
* Equations are written in this workspace's notation, as summaries. They are not quotations.
* "Failure modes" are those reported by the authors or well documented in later work. Where the
  failure mode is our own inference, it is marked **[ours]**.

Groups:
* **Directly related:** the same object — an attention or fast-weight memory used as recurrent
  state.
* **Adjacent:** mechanisms MINICOLUMN needs, such as local credit assignment, long-memory
  recurrence or capacity theory.
* **Orthogonal:** other traditions that address modular, spatial or collective computation.

---

## A. Directly related (12)

| # | Reference (verified) | Mechanism & key equation | Assumptions | Demonstrated | Failure modes | Relevance to MINICOLUMN |
|---|---|---|---|---|---|---|
| D1 | Schmidhuber, J. (1992). *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks.* Neural Computation 4(1):131–139. doi:10.1162/neco.1992.4.1.131 | Slow net emits fast-weight changes, $W^{fast}\leftarrow W^{fast}+\Delta(x)$ (outer-product FROM/TO) | Gradient through fast weights | Variable binding with unknown delays | Small-scale tasks only | Origin of "slow net programs fast net" — MINICOLUMN's $W$ vs $M$ split is this idea |
| D2 | Ba, J., Hinton, G., Mnih, V., Leibo, J. Z., Ionescu, C. (2016). *Using Fast Weights to Attend to the Recent Past.* NIPS 29. arXiv:1610.06258 | $A_t=\lambda A_{t-1}+\eta h_th_t^\top$; inner-loop settling $h_{s+1}=f(Wh+Cx+A_th_s)$ | Hebbian, decaying fast matrix over the RNN's *own* states | Associative retrieval, attention-like recall without storing copies | Hebbian crosstalk at load ≈ d; [ours] no selective write | Closest ancestor of "persistent attention head with recurrent state"; MC-01 reproduces its crosstalk scaling (P4) |
| D3 | Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F. (2020). *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML, PMLR 119:5156–5165. arXiv:2006.16236 | $r=\frac{S\phi(q)}{z^\top\phi(q)}$, $S\!\leftarrow\!S+v\phi(k)^\top$, $z\!\leftarrow\!z+\phi(k)$, $\phi=\text{elu}+1$ | Positive feature map | Linear-time attention, large speedups | Capacity limit (see D4) | We implement it as `normlinear`; it **fails** on random-key binding in MC-01 [R] |
| D4 | Schlag, I., Irie, K., Schmidhuber, J. (2021). *Linear Transformers Are Secretly Fast Weight Programmers.* ICML, PMLR 139:9355–9366. arXiv:2102.11174 | Proves linear attention = additive FWP; proposes delta update $W\!\leftarrow\!W+\beta(v-W\phi(k))\phi(k)^\top$ | Feature map; learned β | Better capacity than additive; LM and synthetic recall | Additive memory saturates when #items > d | Our "Write" equation 3.4 *is* this delta rule; not novel |
| D5 | Irie, K., Schlag, I., Csordás, R., Schmidhuber, J. (2021). *Going Beyond Linear Transformers with Recurrent Fast Weight Programmers.* NeurIPS 2021. arXiv:2106.06295 | Recurrence in slow and/or fast nets (RFWP), e.g. keys/queries computed from the previous output | BPTT | Code execution, ListOps, WikiText-103, Atari RL gains over LSTM | Training cost | MINICOLUMN's $q=W_Q[x;h]$ (query from recurrent state) is an RFWP variant; **prior art for the composition** |
| D6 | Yang, S., Wang, B., Zhang, Y., Shen, Y., Kim, Y. (2024). *Parallelizing Linear Transformers with the Delta Rule over Sequence Length.* arXiv:2406.06484 (venue not confirmed by our search; widely cited as NeurIPS 2024) | Chunkwise-parallel DeltaNet via WY representation of products of $(I-\beta kk^\top)$ | Unit keys, β∈(0,1) | 1.3B LM beating Mamba/GLA on perplexity | — | Hardware-friendly delta rule: a tile-matmul formulation directly relevant to Tensix execution |
| D7 | Yang, S., Kautz, J., Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025. arXiv:2412.06464 | $S_t=S_{t-1}\alpha_t(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ | Data-dependent decay α and write strength β | LM, retrieval, length extrapolation | — | Exactly our write rule with learned λ (=α) and gate g (=β); P1 is the norm bound for it |
| D8 | Ramsauer, H. et al. (2021). *Hopfield Networks is All You Need.* ICLR 2021. arXiv:2008.02217 | $\xi^{new}=X\,\text{softmax}(\beta X^\top\xi)$; energy-based continuous Hopfield | Stored patterns well separated | Exponential storage capacity; one-step retrieval; equivalence to attention | Metastable states when patterns are similar | Our `slots_softmax`/`slots_hopfield3`; capacity in MC-01 is the slot count (state-matched FIFO), not the exponential bound |
| D9 | Sun, Y. et al. (2024). *Learning to (Learn at Test Time): RNNs with Expressive Hidden States.* arXiv:2407.04620 | Hidden state = model $W$; update $W_t=W_{t-1}-\eta\nabla\ell(W_{t-1};x_t)$, $\ell=\|W\theta_Kx-\theta_Vx\|^2$ | Self-supervised inner loss | 125M–1.3B LM; TTT-Linear ≈ delta rule | Inner-loop cost | With linear $W$ and squared loss, one TTT step *is* a delta-rule write — another name for the same object |
| D10 | Behrouz, A., Zhong, P., Mirrokni, V. (2024/2025). *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663 (NeurIPS 2025 poster) | Neural memory updated by "surprise" (gradient of associative loss) with momentum and forgetting | Deep memory MLP | > 2M-token contexts; LM, needle-in-haystack | Complexity; reported by authors only | Surprise-gated writing is a candidate for our gate $g$ (Q5) |
| D11 | Goyal, A. et al. (2021). *Recurrent Independent Mechanisms.* ICLR 2021. arXiv:1909.10893 | $k$ of $N$ small RNN modules activated by input attention, communicate via sparse attention | Top-k competition | Better OOD generalisation when few factors change | Training instability; module collapse | Closest prior art for a *population* of attention-coupled recurrent units (MC-04/05) |
| D12 | Kirsch, L., Schmidhuber, J. (2021). *Meta Learning Backpropagation And Improving It.* NeurIPS 2021. arXiv:2012.14905 | VSML: every weight replaced by a tiny LSTM with **shared** parameters; learning emerges in forward state | Meta-training over tasks | Meta-learned learners generalising OOD | Meta-training cost | Shows shared-parameter, stateful micro-units can implement learning; motivates the shared-weights L1 layout |

## B. Adjacent (10)

| # | Reference (verified) | Mechanism & key equation | Assumptions | Demonstrated | Failure modes | Relevance |
|---|---|---|---|---|---|---|
| A1 | Bellec, G. et al. (2020). *A solution to the learning dilemma for recurrent networks of spiking neurons.* Nature Communications 11:3625. doi:10.1038/s41467-020-17236-y | e-prop: $\frac{dE}{dW_{ji}}\approx\sum_tL_j^t\,e_{ji}^t$, eligibility $e$ forward, learning signal $L$ broadcast | Drops non-local terms of the true gradient | Approaches BPTT on several tasks | Slower learning; weaker on long-range credit | Candidate for training $A,C$ online; **an approximation**, unlike P3 |
| A2 | Murray, J. M. (2019). *Local online learning in recurrent networks with random feedback.* eLife 8:e43299. doi:10.7554/eLife.43299 | RFLO: drop non-local Jacobian terms + random feedback | Leaky rate units | Trains RNNs on a range of tasks | Struggles when timescales are long (reviewers) | Same family as A1; lower memory cost |
| A3 | Lillicrap, T. P., Cownden, D., Tweed, D. B., Akerman, C. J. (2016). *Random synaptic feedback weights support error backpropagation for deep learning.* Nature Communications 7:13276. doi:10.1038/ncomms13276 **(corr.: full title)** | Feedback alignment: $\delta_\ell=B_\ell\delta_{\ell+1}\odot f'$, $B$ fixed random | Forward weights align to $B$ | ≈ BP on several tasks | Degrades in deep conv / bottlenecks | Used as `local_dfa` feedback in MC-02 |
| A4 | Nøkland, A. (2016). *Direct Feedback Alignment Provides Learning in Deep Neural Networks.* NIPS 2016. arXiv:1609.01596 | $\delta_\ell=(B_\ell e)\odot f'(a_\ell)$ directly from the output error | Fixed random $B_\ell$ | MNIST/CIFAR near BP | Theorem corrected in later arXiv versions | DFA variant tested in MC-02 |
| A5 | Rao, R. P. N., Ballard, D. H. (1999). *Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects.* Nature Neuroscience 2(1):79–87. doi:10.1038/4580 | Top-down predictions, feedforward residual errors $e=x-Ur$ | Hierarchical generative model | Explains extra-classical RF effects | Precision weighting absent (later work) | Candidate message type: prediction errors (3.6) |
| A6 | Gu, A., Goel, K., Ré, C. (2022). *Efficiently Modeling Long Sequences with Structured State Spaces.* ICLR 2022. arXiv:2111.00396 | $x'=Ax+Bu$, $y=Cx$, HiPPO-initialised structured $A$ | LTI dynamics | Long Range Arena | Fixed (input-independent) dynamics | Long-memory working state without attention; rival to $h$ |
| A7 | Orvieto, A. et al. (2023). *Resurrecting Recurrent Neural Networks for Long Sequences.* ICML, PMLR 202:26670–26698. arXiv:2303.06349 | LRU: diagonal complex linear recurrence $h_t=\Lambda h_{t-1}+Bx_t$, stable exponential parametrisation | Linear recurrence + MLP | Matches SSMs on LRA | — | Our log-spaced leaky $h$ is a real-diagonal cousin; P2-style stability by construction |
| A8 | Krotov, D., Hopfield, J. J. (2016). *Dense Associative Memory for Pattern Recognition.* NIPS 29:1172–1180. arXiv:1606.01164 | Energy $E=-\sum_\mu F(\xi_\mu^\top\sigma)$ with rectified polynomial $F$ | Binary/continuous states | Capacity ∝ $d^{n-1}$; XOR, MNIST | Retrieval cost per query ∝ #patterns | Capacity theory for slot vs matrix memories |
| A9 | Masse, N. Y., Grant, G. D., Freedman, D. J. (2018). *Alleviating catastrophic forgetting using context-dependent gating and synaptic stabilization.* PNAS 115(44):E10467–E10475. doi:10.1073/pnas.1803839115 | XdG: random, mostly non-overlapping unit masks per context + EWC/SI | **Context identity given** | 100 sequential tasks with little forgetting | Needs task ID; masks partition capacity | Tilebrane's disjoint masks trivialised T6 (ADV-02); MC-06 must vary overlap ρ |
| A10 | Miconi, T., Clune, J., Stanley, K. O. (2018). *Differentiable plasticity: training plastic neural networks with backpropagation.* ICML 2018 (PMLR 80). arXiv:1804.02464 | $y=\sigma(\sum(w+\alpha\odot\text{Hebb})x)$, $\text{Hebb}\leftarrow\eta xy^\top+(1-\eta)\text{Hebb}$ | BPTT through plastic traces | Image memorisation, Omniglot, maze RL | BPTT cost | Learns *how plastic* each weight is — candidate for learning λ, η per column |

## C. Orthogonal (10)

| # | Reference (verified) | Mechanism | Assumptions | Demonstrated | Failure modes | Relevance |
|---|---|---|---|---|---|---|
| O1 | Chua, L. O., Yang, L. (1988). *Cellular Neural Networks: Theory.* IEEE Trans. Circuits and Systems 35(10):1257–1272. doi:10.1109/31.7600 | Grid of analog cells, $\dot x_{ij}=-x_{ij}+\sum_{kl\in N_r}A\,y_{kl}+\sum B\,u_{kl}+I$ | Local, space-invariant templates | Image processing in analog VLSI | Templates hand-designed; limited expressiveness | Original "spatial lattice of locally coupled stateful units"; maps naturally to a Tensix grid |
| O2 | Maass, W., Natschläger, T., Markram, H. (2002). *Real-time computing without stable states.* Neural Computation 14(11):2531–2560. doi:10.1162/089976602760407955 | Liquid state machine: fixed random recurrent circuit + trained readout | Fading memory, separation property | Universal for fading-memory filters | No one-shot binding | Our reservoir control in MC-01C is this paradigm; it **fails** at binding [R] |
| O3 | Mordvintsev, A., Randazzo, E., Niklasson, E., Levin, M. (2020). *Growing Neural Cellular Automata.* Distill. doi:10.23915/distill.00023 | Every cell runs the same learned update from its neighbourhood perception | Shared parameters, stochastic updates | Growth and regeneration of patterns | Anisotropy; training instability | Shared-rule spatial substrate; morphogenesis baseline for MC-07 |
| O4 | Verschure, P. F. M. J., Voegtlin, T., Douglas, R. J. (2003). *Environmentally mediated synergy between perception and behaviour in mobile robots.* Nature 425:620–624. doi:10.1038/nature02024 | Distributed Adaptive Control layers (reactive/adaptive/contextual) | Embodied loop | Perceptual learning structures behaviour | Robot-specific | Layered memory systems (working/associative/consolidated) in an embodied architecture |
| O5 | Mountcastle, V. B. (1997). *The columnar organization of the neocortex.* Brain 120(4):701–722. PMID 9153131 | Review: cortex built from repeated local circuits (mini/macro-columns) | Anatomical | Modular organisation as design principle | Functional role of minicolumns debated | The biological metaphor in the project name; **not evidence** for computational claims |
| O6 | Hawkins, J., Ahmad, S., Cui, Y. (2017). *A Theory of How Columns in the Neocortex Enable Learning the Structure of the World.* Frontiers in Neural Circuits 11:81. doi:10.3389/fncir.2017.00081 | Each column learns objects with a location signal; long-range lateral voting reaches consensus | Sensorimotor movement | Multi-column networks recognise with fewer touches | Theory; limited ML benchmarks | Template for MC-04: columns with partial views voting |
| O7 | Sukhbaatar, S., Szlam, A., Fergus, R. (2016). *Learning Multiagent Communication with Backpropagation.* NIPS 29:2244–2252. arXiv:1605.07736 | CommNet: agents average continuous messages, trained end-to-end | Full cooperation | Agents learn to communicate, beat non-communicating ones | Mean-pooling ≈ centralisation | The "centralised aggregation" and "fully connected" controls in MC-04 |
| O8 | Graves, A., Wayne, G., et al. (2016). *Hybrid computing using a neural network with dynamic external memory.* Nature 538:471–476. doi:10.1038/nature20101 | Controller + external memory with content and temporal-link addressing, usage-based allocation | Differentiable addressing | Graph reasoning (London Underground) | Hard to train; slow | Explicit write allocation and forgetting — what our scalar gate lacks |
| O9 | Kirkpatrick, J. et al. (2017). *Overcoming catastrophic forgetting in neural networks.* PNAS 114(13):3521–3526. doi:10.1073/pnas.1611835114 | EWC: $L=L_B+\sum_i\frac{\lambda}{2}F_i(\theta_i-\theta^*_{A,i})^2$ | Diagonal Fisher; task boundaries | Sequential MNIST, Atari | Needs boundaries; λ sensitive | Consolidation control for MC-06 (Tilebrane audit: unswept λ was an unfair baseline) |
| O10 | Amit, D. J., Gutfreund, H., Sompolinsky, H. (1985). *Storing infinite numbers of patterns in a spin-glass model of neural networks.* Physical Review Letters 55(14):1530–1533. doi:10.1103/PhysRevLett.55.1530 | Replica analysis of the Hebbian Hopfield model | Random patterns, $N\to\infty$ | Capacity $\alpha_c\approx0.14$ | Spurious/spin-glass states | Theory baseline for P4 |

---

## What is established versus what is composed here

* **Established, not ours:**
  * delta-rule and fast-weight memories (D1, D4, D6, D7);
  * recurrent fast-weight programmers whose queries come from recurrent state (D5);
  * softmax/Hopfield slot retrieval (D8);
  * test-time-learning memories (D9, D10);
  * populations of attention-coupled modules (D11);
  * local eligibility/feedback learning (A1–A4);
  * context gating and consolidation (A9, O9).
* **Composed here, novelty not claimed:**
  * a *single* unit holding all of $h,M,W,E$;
  * write gates trained from local exact traces (P3);
  * spatial populations of such units on a Tensix lattice.
* **Gap in this review:** we searched for prior combinations and found D5 and D11 as the
  closest. We have **not** done a systematic search that would justify any novelty claim.

## Not yet reviewed (named in the brief)

The following are on the list for the next round and are **not** cited as support anywhere:
* ESN (Jaeger 2001 technical report);
* neural Turing machines;
* complementary learning systems;
* modern recurrent memory (xLSTM);
* Hopfield (1982);
* Kanerva's sparse distributed memory;
* decentralised multi-agent RL beyond CommNet.

Sources consulted for checking (one per entry, the primary record):
arxiv.org/abs/{2102.11174, 2006.16236, 2008.02217, 1610.06258, 1909.10893, 2501.00663,
2407.04620, 2406.06484, 1804.02464, 2012.14905, 1609.01596, 2303.06349, 2111.00396, 1606.01164,
1802.01569, 2106.06295, 1605.07736, 2412.06464, 1612.00796};
doi.org/{10.1038/s41467-020-17236-y, 10.1038/ncomms13276, 10.7554/eLife.43299, 10.1038/4580,
10.1162/neco.1992.4.1.131, 10.1103/PhysRevLett.55.1530, 10.1162/089976602760407955,
10.1109/31.7600, 10.23915/distill.00023, 10.1038/nature02024, 10.3389/fncir.2017.00081,
10.1038/nature20101, 10.1073/pnas.1611835114, 10.1073/pnas.1803839115}; PubMed 9153131.
