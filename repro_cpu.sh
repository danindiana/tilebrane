#!/usr/bin/env bash
# Standalone CPU-only reproduction for TILEBRANE-CMS-v0.1.0 (no Tenstorrent hardware required).
# Requires Python 3.10+ with torch, numpy<2, matplotlib, pytest.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== 1. Unit & correctness tests (7 tests, ~2s) ==="
python3 -m pytest tests/test_suite.py -v

echo "=== 2. Stage A discriminating hypothesis experiments (D-H01..D-H10, seeds [201..203], ~5 min) ==="
python3 -u src/run_stage_a_discriminating.py

echo "=== 3. Stage D validation [201..203] & untouched confirmation [301..303] (~16 min) ==="
python3 -u src/run_stage_d_benchmark.py --split both

echo "=== 4. Re-export frozen checkpoints & baseline accounting ==="
python3 -u scripts/export_frozen_checkpoints_and_metrics.py

echo "=== 5. Regenerate CPU plots (01-03; 04 uses existing or fresh stage_e_grayskull.json) ==="
python3 src/plot_research_results.py

echo "=== CPU-only reproduction complete! ==="
