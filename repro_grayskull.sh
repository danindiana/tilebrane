#!/usr/bin/env bash
# Standalone Physical Dual-Tenstorrent Grayskull (e150 + e75) reproduction for TILEBRANE-CMS-v0.1.0.
# Runs frozen, unmodified src/run_stage_e_grayskull.py using the bundled read-only telemetry.py.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Point TT_ENV_SH to your built tt-metal v0.55.0 env.sh if not built under hardware/
TT_ENV_SH="${TT_ENV_SH:-${SCRIPT_DIR}/hardware/env.sh}"
if [ -f "${TT_ENV_SH}" ]; then
    # shellcheck disable=SC1090
    source "${TT_ENV_SH}"
fi

# Expose bundled read-only telemetry.py without modifying frozen src/run_stage_e_grayskull.py
export PYTHONPATH="${SCRIPT_DIR}/hardware/stress_tests_readonly:${PYTHONPATH:-}"

echo "=== 1. Verify live Grayskull silicon ==="
if [ -f "${SCRIPT_DIR}/hardware/verify_hardware.py" ]; then
    python3 "${SCRIPT_DIR}/hardware/verify_hardware.py"
fi

echo "=== 2. Run Stage E hardware experiments (E1-E4, ~40s, fail-closed 72 C guard) ==="
python3 -u src/run_stage_e_grayskull.py

echo "=== 3. Regenerate Stage E hardware scaling plot ==="
python3 src/plot_research_results.py

echo "=== Physical Grayskull reproduction complete! ==="
