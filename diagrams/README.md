# Tilebrane-CMS v0.1.0 — Diagrams Gallery

High-resolution (`180 DPI`) visual diagrams and reproducible Mermaid specifications for **`TILEBRANE-CMS-v0.1.0`**. All PNG diagrams are programmatically generated from [scripts/generate_diagrams.py](../scripts/generate_diagrams.py).

---

## 1. Tilebrane-CMS v0.1.0 Cortical Microcolumn Architecture

![Tilebrane-CMS v0.1.0 Architecture](01_tilebrane_cms_architecture.png)

*Maps the four coupled computational primitives — multi-timescale LRU recurrence, fast episode-local Hopfield KV memory, context-dependent subspace gating (XdG), and forward-local vector DFA-eprop credit assignment + consolidation — onto native `32×32` Tenstorrent Grayskull tile operations.*

<details>
<summary><b>Mermaid Source: Architecture Dataflow</b></summary>

```mermaid
flowchart LR
    X["Sensory Input x(t)<br/>D_IN = 32 (1 Tile)"] -->|W_in| LRU["Microcolumn Recurrence (LRU)<br/>s(t) = λ⊙s(t-1) + γ⊙u(t)<br/>λ ∈ [0.50, 0.992]"]
    LRU --> XDG["Context Gate (XdG)<br/>h(t) = g^(c) ⊙ tanh(s(t))"]
    XDG -->|W_out| MOT["Motor Readout (WTA)<br/>ŷ = W_out h(T) + W_mem r_mem + b"]
    XDG -.->|"h(t-1) → W_rec"| LRU
    X -->|"K, V, q"| HOP["Fast Hopfield Memory<br/>r = softmax(β q K^T) V"]
    HOP -->|W_mem_out| MOT
    MOT -.->|"δ = p − y*"| DFA["Forward-Local DFA-eprop + Consolidation<br/>L = (δ B_dfa^T) ⊙ (1 − tanh² s) ⊙ g^(c)"]
    DFA -.->|"L(t) Broadcast"| LRU
    DFA -.-> HOP
```

</details>

---

## 2. Stage A Empirical Bottleneck Diagnosis (Double Lock vs. Falsified Hypotheses)

![Stage A Seven-Bottleneck Diagnosis](02_seven_bottleneck_diagnosis.png)

*Summarizes all 10 controlled discriminating micro-experiments (`D-H01`–`D-H10`, seeds `[201, 202, 203]`) separating the confirmed primary **Double Lock** (`H01` scalar three-factor SNR collapse + `H02` low fan-in unaligned motor readout) and memory/continual bottlenecks (`H04`, `H05`, `H07`, `H08`) from the three falsified hypotheses (`H06` synaptic delays, `H09` motor WTA alone, `H10` Hilbert locality) and regime-dependent `H03` (Q12 dead-zone).*

---

## 3. Stage E Honest Host CPU vs. Grayskull Device DRAM & Tensix L1 Execution Map

![Stage E Host vs. Device Execution Map](03_host_vs_device_execution_map.png)

*Explicitly audits every host-side vs. device-side tensor operation in [src/run_stage_e_grayskull.py](../src/run_stage_e_grayskull.py) (corresponding to [HOST-VS-DEVICE-EXECUTION.md](../HOST-VS-DEVICE-EXECUTION.md) and `ADV-03`). Highlights both the real resident-DRAM speedup (`11.98×` CPU, `241×` less PCIe at `D = 4096`) and the two critical `v0.1.0` caveats: (1) weights and traces live in interleaved **Device DRAM** (`ttnn.DRAM_MEMORY_CONFIG`), not persistent L1 SRAM; and (2) `E4` executes `softmax`, `δ`, and `_context_gate` on the host CPU with per-step PCIe round-trips.*

<details>
<summary><b>Mermaid Source: Host ↔ PCIe ↔ DRAM ↔ Tensix Boundary</b></summary>

```mermaid
flowchart LR
    subgraph HOST["Host CPU (Ryzen 7 7700)"]
        B["Batch Slicing & _context_gate()"]
        SM["E4 Softmax & Error δ = (p - y)/B"]
        TH["Thermal Guard (72°C / 75°C)"]
    end
    subgraph DRAM["Grayskull Device DRAM (LPDDR4)"]
        WT["Persistent W_in, W_rec, W_out, B_dfa<br/>s(t), h(t), x_bar, h_bar (bf16)"]
        UP["On-Device bf16 SGD Weight Update<br/>W_new = W - lr * g"]
    end
    subgraph TENSIX["Tensix Cores (108 e150 / 88 e75)"]
        FPU["32x32 FPU Matmul (HiFi2)<br/>bmm_large_block_zm"]
        SFPU["SFPU Vector Unit<br/>tanh / mul / add / softmax"]
    end
    B -->|"H2D x, gate"| WT
    WT -->|"D2H logits (E4)"| SM
    SM -->|"H2D δ (E4)"| UP
    WT -->|"CB stream"| FPU
    FPU --> SFPU
    SFPU -->|"Writeback"| UP
```

</details>

---

## 4. Frozen `v0.1.0` Adversarial Audit → Falsifiable `v0.2.0` Revision Roadmap

![Adversarial Audit to Revision Roadmap](04_v010_to_v020_roadmap.png)

*Maps every unrepaired defect surfaced in [ADVERSARIAL-AUDIT.md](../ADVERSARIAL-AUDIT.md) (`ADV-01` through `ADV-07`) to its corresponding falsifiable `v0.2.0` revision experiment (`REV-01` through `REV-07`).*

---

## Regenerating Diagrams

```bash
python3 scripts/generate_diagrams.py
```

For empirical data plots (`01_stage_a_diagnostics.png` through `04_stage_e_grayskull_scaling.png`), see [plots/](../plots/).
