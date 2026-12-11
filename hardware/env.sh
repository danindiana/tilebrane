#!/usr/bin/env bash
# Tenstorrent Grayskull (e150 + e75) Legacy Build & Runtime Environment
# Usage: source /path/to/tenstorrent-grayskull-build-env/env.sh

_TT_ENV_SOURCE="${BASH_SOURCE[0]:-$0}"
export TT_SESSION_DIR="$(cd "$(dirname "${_TT_ENV_SOURCE}")" && pwd)"
unset _TT_ENV_SOURCE

export ARCH_NAME="grayskull"
export TT_METAL_HOME="${TT_SESSION_DIR}/repos/tt-metal"
export TT_FIRMWARE_DIR="${TT_SESSION_DIR}/repos/tt-firmware"
export TT_KMD_DIR="${TT_SESSION_DIR}/repos/tt-kmd"
export PYTHONPATH="${TT_METAL_HOME}:${TT_METAL_HOME}/ttnn${PYTHONPATH:+:${PYTHONPATH}}"

# Activate tt-metal Python 3.10 virtual environment if present
if [ -f "${TT_METAL_HOME}/python_env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${TT_METAL_HOME}/python_env/bin/activate"
fi

# Expose Grayskull-compatible tt-smi (3.0.34) and tt-flash (3.4.3)
if [ -d "${TT_SESSION_DIR}/tools-venv/bin" ]; then
    case ":${PATH}:" in
        *":${TT_SESSION_DIR}/tools-venv/bin:"*) ;;
        *) export PATH="${PATH}:${TT_SESSION_DIR}/tools-venv/bin" ;;
    esac
fi

# Convenience helpers
tt-status() {
    "${TT_SESSION_DIR}/tools-venv/bin/tt-smi" -ls
}

tt-verify-hw() {
    python3 "${TT_SESSION_DIR}/verify_hardware.py"
}

tt-rebuild-metal() {
    (
        cd "${TT_METAL_HOME}" || exit 1
        ./build_metal.sh --build-programming-examples --enable-ccache "$@"
    )
}

echo "Tenstorrent Grayskull build environment loaded:"
echo "  ARCH_NAME       = ${ARCH_NAME}"
echo "  TT_METAL_HOME   = ${TT_METAL_HOME}"
echo "  TT_FIRMWARE_DIR = ${TT_FIRMWARE_DIR} (fw_pack-80.17.0.0.fwbundle)"
echo "  Commands        = tt-status | tt-verify-hw | tt-rebuild-metal | tt-smi | tt-flash"
