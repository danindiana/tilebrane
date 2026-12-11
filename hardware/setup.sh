#!/usr/bin/env bash
# Reproducible setup script for Tenstorrent Grayskull (e75 / e150) legacy stack on Ubuntu 22.04.
# Installs dependencies, clones pinned legacy repos, extracts authentic SFPI v6.0.0 from the
# archived tt-metal v0.55.0 wheel (upstream SFPI < 7.15 release assets were removed), builds
# tt-metal + ttnn Python bindings, and installs Grayskull-compatible tt-smi / tt-flash.

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.10}"

mkdir -p "${SCRIPT_DIR}/repos" "${SCRIPT_DIR}/downloads" "${SCRIPT_DIR}/logs"

echo "=== 1. Installing system build dependencies (Ubuntu 22.04) ==="
if ! command -v clang-17 >/dev/null 2>&1; then
    echo "Installing LLVM 17 toolchain via apt.llvm.org..."
    TMP_LLVM="$(mktemp -d)"
    curl -fsSL https://apt.llvm.org/llvm.sh -o "${TMP_LLVM}/llvm.sh"
    chmod +x "${TMP_LLVM}/llvm.sh"
    sudo "${TMP_LLVM}/llvm.sh" 17
    rm -rf "${TMP_LLVM}"
fi

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git git-lfs build-essential cmake ninja-build ccache pkg-config \
    clang-17 lld-17 libc++-17-dev libc++abi-17-dev \
    libhwloc-dev libtbb-dev libcapstone-dev graphviz \
    python3-dev python3-venv python3-pip curl

echo "=== 2. Installing Grayskull-compatible tt-smi (3.0.34) & tt-flash (3.4.3) ==="
if [ ! -d "${SCRIPT_DIR}/tools-venv" ]; then
    "${PYTHON_BIN}" -m venv "${SCRIPT_DIR}/tools-venv"
fi
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/tools-venv/bin/activate"
pip install --upgrade pip -q
pip install "tt-smi==3.0.34" "tt-flash==3.4.3" "pyluwen==0.7.12" -q
deactivate

echo "=== 3. Cloning pinned last-working Grayskull repositories ==="
cd "${SCRIPT_DIR}/repos"

if [ ! -d tt-firmware ]; then
    git clone --depth 1 --branch v80.17.0.0 https://github.com/tenstorrent/tt-firmware.git tt-firmware
fi

if [ ! -d tt-kmd ]; then
    git clone --depth 1 --branch ttkmd-1.33 https://github.com/tenstorrent/tt-kmd.git tt-kmd
fi

if [ ! -d tt-metal ]; then
    git clone --depth 1 --branch v0.55.0 https://github.com/tenstorrent/tt-metal.git tt-metal
    (
        cd tt-metal
        git submodule sync --recursive
        git submodule update --init --recursive --jobs 8
    )
fi

echo "=== 4. Extracting authentic SFPI v6.0.0 toolchain from archived v0.55.0 wheel ==="
TT_METAL="${SCRIPT_DIR}/repos/tt-metal"
WHL_PATH="${SCRIPT_DIR}/downloads/ttnn-0.55.0-cp38-linux_x86_64.whl"
if [ ! -x "${TT_METAL}/runtime/sfpi/compiler/bin/riscv32-unknown-elf-g++" ]; then
    if [ ! -f "${WHL_PATH}" ]; then
        curl -fSL -o "${WHL_PATH}" \
            "https://github.com/tenstorrent/tt-metal/releases/download/v0.55.0/ttnn-0.55.0%2Bany-cp38-cp38-linux_x86_64.whl"
    fi
    "${PYTHON_BIN}" - "${WHL_PATH}" "${TT_METAL}" << 'EOF'
import os, sys, zipfile

whl, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl) as z:
    for info in z.infolist():
        if not info.filename.startswith("runtime/sfpi/"):
            continue
        target = os.path.join(dest, info.filename)
        if info.is_dir():
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as src, open(target, "wb") as dst:
            dst.write(src.read())
        mode = info.external_attr >> 16
        if mode:
            os.chmod(target, mode)
EOF
fi

echo "=== 5. Applying SFPI pre-installed guard patch to tt-metal ==="
if ! grep -q "Using pre-installed SFPI toolchain" "${TT_METAL}/tt_metal/hw/CMakeLists.txt"; then
    git -C "${TT_METAL}" apply "${SCRIPT_DIR}/patches/tt-metal-v0.55.0-sfpi-guard.patch"
fi

echo "=== 6. Creating Python 3.10 venv and building tt-metal v0.55.0 for Grayskull ==="
if [ ! -d "${TT_METAL}/python_env" ]; then
    "${PYTHON_BIN}" -m venv "${TT_METAL}/python_env"
fi
# shellcheck disable=SC1091
source "${TT_METAL}/python_env/bin/activate"

export ARCH_NAME=grayskull
export TT_METAL_HOME="${TT_METAL}"
export PYTHONPATH="${TT_METAL}:${TT_METAL}/ttnn"

(
    cd "${TT_METAL}"
    ./build_metal.sh --build-programming-examples --enable-ccache 2>&1 | tee "${SCRIPT_DIR}/logs/build_metal.log"
)

echo "=== 7. Installing Python runtime dependencies into python_env ==="
cat > "${TT_METAL}/python_env/pip.conf" << 'EOF'
[global]
extra-index-url = https://download.pytorch.org/whl/cpu
EOF

pip install --upgrade pip -q
pip install -q \
    "setuptools==69.5.1" \
    "setuptools-scm==7.1.0" \
    wheel \
    "pyyaml>=5.4" \
    "numpy>=1.24.4,<2" \
    "loguru==0.6.0" \
    "toolz==0.12.0" \
    "matplotlib==3.7.1" \
    "Pillow==10.3.0" \
    "torch==2.2.1+cpu" \
    "torchvision==0.17.1+cpu" \
    "networkx==3.1" \
    "graphviz==0.20.3" \
    "bokeh==3.1.1" \
    "click==8.1.7" \
    "dash==2.15.0" \
    "pandas==2.0.3" \
    "plotly==5.18.0" \
    "seaborn==0.13.2" \
    "pytest==7.2.2" \
    "pytest-timeout==2.2.0" \
    "tqdm==4.66.3" \
    "tabulate==0.9.0" \
    "einops==0.6.1"

SITE_PKG="$("${TT_METAL}/python_env/bin/python3" -c "import site; print(site.getsitepackages()[0])")"
printf "%s\n%s/ttnn\n" "${TT_METAL}" "${TT_METAL}" > "${SITE_PKG}/tt_metal.pth"

echo ""
echo "Setup complete! Activate the environment and verify your cards:"
echo "  source ${SCRIPT_DIR}/env.sh"
echo "  tt-status"
echo "  tt-verify-hw"
