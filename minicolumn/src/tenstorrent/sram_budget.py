#!/usr/bin/env python3
"""Analytic per-core L1 budget for 32-wide minicolumns on Grayskull (ESTIMATE, not measured).

Memory-map constants are transcribed from the installed tt-metal v0.55.0 sources (read-only):
  tt_metal/hw/inc/grayskull/dev_mem_map.h                      (MEM_* constants)
  tt_metal/hostdevcommon/api/hostdevcommon/common_runtime_address_map.h
      L1_KERNEL_CONFIG_BASE = MEM_MAP_END, L1_KERNEL_CONFIG_SIZE = 69 KiB
  tt_metal/llrt/grayskull/gs_hal.cpp
      UNRESERVED base = align(L1_KERNEL_CONFIG_BASE + L1_KERNEL_CONFIG_SIZE), size = MEM_L1_SIZE - base
Assumptions (each one an explicit, checkable approximation):
  * tiles are 32x32; bf16 tile = 2048 B, bfloat8_b tile = 1088 B, fp32 tile = 4096 B
  * a d=32 VECTOR costs a whole tile unless 32 columns' vectors are packed as the rows of one
    tile ('packed' layout) -> per-column vector cost = 1/32 tile
  * circular buffers: CB_TILES double-buffered tiles of the compute dtype for operands/outputs
  * allocator fragmentation / alignment slack: FRAG_FRACTION of the unreserved region
  * kernel binaries are assumed to live in the 69 KiB kernel-config region (to be verified on HW)
"""
from __future__ import annotations

import json
import math

KiB = 1024
MEM_L1_SIZE = 1024 * KiB
# dev_mem_map.h chain -> MEM_MAP_END
MEM_MAILBOX_BASE, MEM_MAILBOX_SIZE = 16, 12256
MEM_ZEROS_BASE = ((MEM_MAILBOX_BASE + MEM_MAILBOX_SIZE + 31) & ~31)
MEM_BRISC_FW = MEM_ZEROS_BASE + 512
SIZES_AFTER = [5 * KiB + 624, 1536 + 128, 1536, 1536 + 128]  # BRISC, TRISC0..2 firmware
MEM_NCRISC_INIT_IRAM_L1_BASE = MEM_BRISC_FW + sum(SIZES_AFTER)
MEM_NOC_COUNTER_BASE = MEM_NCRISC_INIT_IRAM_L1_BASE + 1824 + 4 * KiB
MEM_MAP_END = MEM_NOC_COUNTER_BASE + 16
L1_KERNEL_CONFIG_SIZE = 69 * KiB
L1_ALIGNMENT = 16  # DRAM/L1 alignment on GS is <= 32; we round to 32 conservatively
UNRESERVED_BASE = ((MEM_MAP_END + L1_KERNEL_CONFIG_SIZE - 1) | 31) + 1
UNRESERVED = MEM_L1_SIZE - UNRESERVED_BASE

TILE_BYTES = {"bf16": 2048, "bfp8_b": 1088, "fp32": 4096}
CB_TILES = 12          # e.g. 6 operand/output CBs x double buffering
FRAG_FRACTION = 0.05
CORES = {"e150": 108, "e75": 88}


def column_tiles(d: int = 32, d_in: int = 32, k_neighbors: int = 4, learn: str = "none",
                 gate_trace: bool = False, optimizer: str = "none", consolidation: bool = False,
                 packed: bool = True):
    """Return dict of tile counts per minicolumn, by category."""
    t = lambda r, c: math.ceil(r / 32) * math.ceil(c / 32)  # noqa: E731
    vec = (1 / 32) if packed else 1
    dz = d_in + d
    weights = {
        "W_Q": t(d, dz), "W_K": t(d, dz), "W_V": t(d, dz), "W_O": t(32, 2 * d),
        "A": t(d, d), "C": t(d, d_in), "D": t(d, d), "B_neighbors": k_neighbors * t(d, d),
        "w_g": vec,
    }
    state = {"h": vec, "o_out": vec, "inbox": k_neighbors * vec}
    memory = {"M": t(d, d)}
    traces = {}
    if learn in ("local_hebbian", "local_full"):
        traces.update({"E_V": t(d, dz), "E_K": t(d, dz)})
        if gate_trace:
            traces["E_G"] = d * t(d, dz + 1)  # d_v x d_k x (D+1): d slices of (d_k x D+1)
    if learn == "local_full":  # e-prop-like recurrent traces for A and C (one tile-shaped trace each)
        traces.update({"e_A": t(d, d), "e_C": t(d, d_in)})
    n_w = sum(weights.values())
    opt = {"none": 0, "sgd": 0, "rmsprop": 1, "adam": 2}[optimizer] * n_w
    cons = 2 * n_w if consolidation else 0  # importance omega + anchor W*
    return {"weights": weights, "state": state, "memory": memory, "traces": traces,
            "optimizer": opt, "consolidation": cons,
            "total": n_w + sum(state.values()) + sum(memory.values()) + sum(traces.values()) + opt + cons}


CONFIGS = {
    "inference_with_memory_writes": dict(learn="none"),
    "local_hebbian_no_gate_trace_sgd": dict(learn="local_hebbian", optimizer="sgd"),
    "local_hebbian_gate_trace_sgd": dict(learn="local_hebbian", gate_trace=True, optimizer="sgd"),
    "local_full_adam": dict(learn="local_full", optimizer="adam"),
    "local_full_adam_consolidation": dict(learn="local_full", optimizer="adam", consolidation=True),
    "local_full_adam_gate_trace_consolidation": dict(learn="local_full", gate_trace=True, optimizer="adam", consolidation=True),
}


def budget():
    rows = []
    for name, kw in CONFIGS.items():
        for dtype in ("bf16", "bfp8_b", "fp32"):
            for packed in (True, False):
                ct = column_tiles(packed=packed, **kw)
                tb = TILE_BYTES[dtype]
                per_col = ct["total"] * tb
                fixed = CB_TILES * tb + FRAG_FRACTION * UNRESERVED
                avail = UNRESERVED - fixed
                n = int(avail // per_col) if per_col > 0 else 0
                rows.append(dict(config=name, dtype=dtype, vectors_packed=packed,
                                 tiles_per_column=round(ct["total"], 3), bytes_per_column=int(per_col),
                                 cb_bytes=CB_TILES * tb, columns_per_core=n,
                                 columns_e150=n * CORES["e150"], columns_e75=n * CORES["e75"]))
    return rows


def memory_map():
    return dict(MEM_L1_SIZE=MEM_L1_SIZE, MEM_MAP_END=MEM_MAP_END, L1_KERNEL_CONFIG_SIZE=L1_KERNEL_CONFIG_SIZE,
                UNRESERVED_BASE=UNRESERVED_BASE, UNRESERVED_BYTES=UNRESERVED,
                note="derived from tt-metal v0.55.0 headers; usable bytes per core before CBs/fragmentation")


if __name__ == "__main__":
    out = {"status": "ANALYTIC ESTIMATE - not measured on hardware", "memory_map": memory_map(),
           "assumptions": dict(TILE_BYTES=TILE_BYTES, CB_TILES=CB_TILES, FRAG_FRACTION=FRAG_FRACTION, CORES=CORES),
           "per_column_breakdown_bf16_packed": {k: column_tiles(packed=True, **v) for k, v in CONFIGS.items()},
           "budget": budget()}
    print(json.dumps(out, indent=1))
