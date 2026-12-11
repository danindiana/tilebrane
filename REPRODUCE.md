# `TILEBRANE-CMS-v0.1.0` — Frozen Independent Reproduction Package

**Release Tag:** `TILEBRANE-CMS-v0.1.0`  
**Frozen Date:** `2026-12-10`  
**Source Commit:** `f6d5736` (`danindiana/tenstorrent-grayskull-build-env`, `hilbertbrane_research/`)  
**Freeze Policy:** All model, task, benchmark, and test files in `src/` and `tests/` are copied **byte-for-byte unmodified** from commit `f6d5736`. Known defects discovered during the adversarial audit are **NOT repaired** in this release; see [`ADVERSARIAL-AUDIT.md`](ADVERSARIAL-AUDIT.md).

---

## 1. CPU-Only Reproduction Commands (No Tenstorrent Hardware Required)

Requires Python `3.10+` with `torch>=2.2`, `numpy<2`, `matplotlib`, and `pytest` (exact frozen versions in [`hardware/DEPENDENCIES.txt`](hardware/DEPENDENCIES.txt)):

```bash
# Optional: create a clean Python venv
python3 -m venv .venv && source .venv/bin/activate
pip install "torch==2.2.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=1.24.4,<2" "matplotlib==3.7.1" "pytest==7.2.2"

# Run full CPU-only reproduction (unit tests + Stage A + Stage D val/conf + checkpoints + plots)
./repro_cpu.sh
```

Or step-by-step:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Unit & correctness tests (~2 s)
python3 -m pytest tests/test_suite.py -v

# 2. Stage A discriminating hypothesis experiments D-H01..D-H10 (seeds [201,202,203], ~5 min)
python3 -u src/run_stage_a_discriminating.py

# 3. Stage D validation [201,202,203] and confirmation [301,302,303] (~16 min total)
python3 -u src/run_stage_d_benchmark.py --split validation
python3 -u src/run_stage_d_benchmark.py --split confirmation

# 4. Verify saved confirmation seed 301 checkpoints
python3 -c '
import torch, sys; sys.path.insert(0, "src")
from models import TilebraneCMSModel, TilebraneConfig
from tasks import make_t1_classification, make_t4_context_action
ckpt = torch.load("checkpoints/tilebrane_cms_T4_seed301.pt", map_location="cpu")
m = TilebraneCMSModel(TilebraneConfig(n_microcolumns=4, seed=301))
for k in ("W_in", "W_rec", "W_out", "b_out", "W_mem_out", "B_dfa", "lam", "gamma"):
    setattr(m, k, ckpt[k])
_, te4 = make_t4_context_action(301)
print("Reloaded T4 checkpoint acc:", m.evaluate(te4), "expected:", ckpt["test_acc"])
'

# 5. Regenerate plots from results/
python3 src/plot_research_results.py
```

---

## 2. Physical Dual-Grayskull Reproduction Commands

Requires Ubuntu 22.04 LTS with Tenstorrent Grayskull (`e150` + `e75`), `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`, and `tt-metal v0.55.0` + `SFPI v6.0.0` (full build guide in [`hardware/BUILD-INSTRUCTIONS.md`](hardware/BUILD-INSTRUCTIONS.md)):

```bash
# If tt-metal v0.55.0 is not yet built:
cd hardware && ./setup.sh && cd ..

# Run Stage E (E1-E4) on live silicon using bundled read-only telemetry.py
# (point TT_ENV_SH to your existing tt-metal env.sh if built elsewhere)
TT_ENV_SH=/path/to/env.sh ./repro_grayskull.sh
```

---

## 3. Package Directory Map

```text
TILEBRANE-CMS-v0.1.0/
├── REPRODUCE.md                         # This guide (CPU & Grayskull reproduction commands)
├── ADVERSARIAL-AUDIT.md                 # Red-team audit exposing v0.1.0 flaws & v0.2.0 proposals
├── DATA-AND-SIGNAL-PROVENANCE.md        # Exact origin & availability of every tensor/signal
├── HOST-VS-DEVICE-EXECUTION.md          # Host vs device breakdown & DRAM vs L1 SRAM residency
├── BASELINE-ACCOUNTING.md               # Params, memory, steps, FLOPs & supervision per model
├── SEEDS.json                           # Frozen dev/val/confirmation seeds & hygiene audit
├── SHA256-MANIFEST.json                 # Complete SHA-256 checksums for every packaged file
├── repro_cpu.sh                         # Standalone CPU-only reproduction script
├── repro_grayskull.sh                   # Standalone Physical Grayskull reproduction script
├── src/                                 # FROZEN, UNMODIFIED Python implementation (f6d5736)
├── tests/                               # FROZEN unit test suite (7/7 passing)
├── scripts/                             # Read-only checkpoint & accounting export script
├── checkpoints/                         # 10 trained seed-301 checkpoints + CHECKPOINT-INDEX.json
├── results/                             # Frozen raw JSON/CSV results (Stages A, D, E)
├── plots/                               # 4 rendered 180-DPI plots
├── logs/                                # Sanitized benchmark & verification logs
├── docs/                                # Frozen Stage A-E research documents
└── hardware/                            # Build scripts, SFPI patch, TT-Metal C++ kernels,
                                         # DEPENDENCIES.txt, DEVICE-DESCRIPTORS.json, telemetry.py
```
