# Physical Tenstorrent Grayskull Build Instructions (`TILEBRANE-CMS-v0.1.0`)

These instructions reproduce the exact legacy `tt-metal v0.55.0` + `SFPI v6.0.0` software environment required to run Stage E on physical Tenstorrent Grayskull (`e150` / `e75`) cards on Ubuntu 22.04 LTS.

> **CPU-Only Reviewers:** You do **not** need Tenstorrent hardware or `tt-metal` to reproduce Stage A, Stage D, checkpoint verification, or unit tests. Use `../repro_cpu.sh` with Python 3.10 + `torch>=2.2`, `numpy<2`, `matplotlib`, and `pytest`.

---

## 1. Host Hardware & Driver Prerequisites (Grayskull Only)
- **OS / Kernel:** Ubuntu 22.04 LTS (`x86_64`, Linux 6.8 verified).
- **Kernel Driver (`TT-KMD`):** `ttkmd-1.31` through `ttkmd-1.33` installed via DKMS (`ls /dev/tenstorrent/*`). Do **not** upgrade to `tt-kmd >= 2.2.0` (Grayskull deprecated).
- **Group Permissions:** User in `tenstorrent` group (`sudo usermod -aG tenstorrent "$USER"`).
- **Hugepages:** `tenstorrent-hugepages.service` active with `/dev/hugepages-1G` mounted (at least 1× 1G hugepage per card; 2× per card recommended for heavy multi-channel DMA).
- **Card Firmware:** `80.14.0.0`–`80.17.0.0` (`fw_pack-80.17.0.0.fwbundle`). Do **not** flash `v80.18.x` or `v19.x`.

## 2. Automated Source Build (`setup.sh`)
All build files are included in this `hardware/` directory (`setup.sh`, `env.sh`, `verify_hardware.py`, `patches/tt-metal-v0.55.0-sfpi-guard.patch`):

```bash
cd hardware/
./setup.sh
source env.sh
tt-status
tt-verify-hw
```

### What `setup.sh` Does
1. Installs LLVM 17 (`clang-17`, `lld-17`, `libc++-17-dev`, `libc++abi-17-dev`), `cmake`, `ninja-build`, `ccache`, `libhwloc-dev`, `libtbb-dev`, `libcapstone-dev`, `graphviz`, and Python 3.10 dev packages.
2. Installs Grayskull-compatible `tt-smi==3.0.34`, `tt-flash==3.4.3`, and `pyluwen==0.7.12` in `tools-venv/`.
3. Clones pinned legacy repositories: `tt-metal` (`v0.55.0` + recursive submodules), `tt-firmware` (`v80.17.0.0`), and `tt-kmd` (`ttkmd-1.33`).
4. Recovers authentic `SFPI v6.0.0` (`0ede90d4`, RISC-V GCC `12.2.0 -mcpu=tt-gs`) from the archived `ttnn-0.55.0+any-cp38-cp38-linux_x86_64.whl` wheel (since upstream purged pre-`7.15` SFPI GitHub release assets) and applies `patches/tt-metal-v0.55.0-sfpi-guard.patch`.
5. Builds `tt-metal v0.55.0` Release (`ARCH_NAME=grayskull`, ~8 min on 16 cores) and installs Python runtime dependencies (`DEPENDENCIES.txt`).

## 3. Included TT-Metal v0.55.0 Device Kernel Sources
Exact C++ compute kernels from `tt-metal v0.55.0` (`dc5def7e786c283d26ccdea9d14d4d793c751bca`) invoked by `src/run_stage_e_grayskull.py` are archived in `hardware/tt_metal_kernels/`:
- `bmm_large_block_zm_fused_bias_activation.cpp` (`ttnn.matmul`, FPU matrix tile engine)
- `eltwise_binary_kernel.cpp` (`ttnn.add`, `ttnn.sub`, `ttnn.mul`)
- `eltwise_sfpu.cpp` (`ttnn.tanh`, SFPU vector unit)
- `softmax.cpp` (`ttnn.softmax`, Hopfield associative attention)
- `transpose_wh.cpp` (`ttnn.transpose`, outer-product `DFA-eprop` gradients)
