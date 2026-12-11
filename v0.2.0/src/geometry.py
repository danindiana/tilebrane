"""Exact 3D spatial geometry primitives for TILEBRANE-CMS v0.2.0 (ADV-09 & ADV-12).

Implements:
- True 3D Hilbert space-filling curve via Skilling's (2004) transpose algorithm
  with strict unit-step verification (Manhattan distance == 1 for every adjacent pair).
- 3D Morton (Z-order) bit-interleaving curve (for controlled comparison against v0.1.0).
- 3D Cartesian row-major grid and randomized placement controls.
- Decoupled graph topology, transmission delay, and worker-partition metrics.
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


def hilbert_index_to_3d(h: int, bits: int) -> Tuple[int, int, int]:
    """Convert 1D Hilbert index h in [0, 8^bits - 1] to 3D coords (x, y, z) in [0, 2^bits - 1]^3.

    Uses John Skilling's (2004) 'Programming the Hilbert curve' (AIP Conf. Proc. 707, 381)
    exact inverse Gray-to-axes transpose algorithm for N=3 dimensions.
    """
    n_dim = 3
    # Unpack interleaved bits into X[0..2] (Skilling transpose representation)
    x = [0, 0, 0]
    for b in range(bits):
        for d in range(n_dim):
            bit_pos = b * n_dim + (n_dim - 1 - d)
            if (h >> bit_pos) & 1:
                x[d] |= (1 << b)

    # Gray decode by H ^ (H/2) in transposed form
    t = x[n_dim - 1] >> 1
    for i in range(n_dim - 1, 0, -1):
        x[i] ^= x[i - 1]
    x[0] ^= t

    # Undo excess work (Skilling inverse transform)
    q = 2
    limit = 1 << bits
    while q != limit:
        p = q - 1
        for i in range(n_dim - 1, -1, -1):
            if x[i] & q:
                x[0] ^= p  # invert
            else:
                t = (x[0] ^ x[i]) & p
                x[0] ^= t
                x[i] ^= t
        q <<= 1

    return (x[0], x[1], x[2])


def morton_index_to_3d(m: int, bits: int) -> Tuple[int, int, int]:
    """Convert 1D Morton (Z-order) index m to 3D coords (x, y, z)."""
    x = y = z = 0
    for b in range(bits):
        x |= ((m >> (3 * b + 0)) & 1) << b
        y |= ((m >> (3 * b + 1)) & 1) << b
        z |= ((m >> (3 * b + 2)) & 1) << b
    return (x, y, z)


def generate_3d_curve_coords(n: int, curve: str, seed: int = 0) -> np.ndarray:
    """Return (n, 3) float32 coordinates in [0, side - 1]^3 for a power-of-8 n (e.g., 8, 64, 512).

    Supported curves:
    - 'hilbert_3d': True 3D Hilbert curve (guaranteed Manhattan step == 1 everywhere).
    - 'morton_3d': 3D Morton Z-order curve (what v0.1.0 HilbertbraneMini actually used).
    - 'grid_rowmajor': Standard lexicographic (x, y, z) scanline order.
    - 'random_placement': Random permutation of the 3D lattice points.
    """
    side = int(round(n ** (1.0 / 3.0)))
    assert side ** 3 == n, f"n={n} must be a perfect cube"
    bits = int(round(np.log2(side)))
    assert (1 << bits) == side, f"side={side} must be a power of 2"

    if curve == "hilbert_3d":
        coords = np.array([hilbert_index_to_3d(i, bits) for i in range(n)], dtype=np.int32)
        # Mathematical invariant: every adjacent pair on a true Hilbert curve has L1 distance == 1
        diffs = np.abs(np.diff(coords, axis=0)).sum(axis=1)
        assert int(diffs.min()) == 1 and int(diffs.max()) == 1, (
            f"Hilbert unit-step invariant violated: min={diffs.min()}, max={diffs.max()}"
        )
        return coords.astype(np.float32)

    if curve == "morton_3d":
        coords = np.array([morton_index_to_3d(i, bits) for i in range(n)], dtype=np.int32)
        return coords.astype(np.float32)

    if curve == "grid_rowmajor":
        coords = np.array(
            [(i // (side * side), (i // side) % side, i % side) for i in range(n)],
            dtype=np.float32,
        )
        return coords

    if curve == "random_placement":
        base = np.array(
            [(i // (side * side), (i // side) % side, i % side) for i in range(n)],
            dtype=np.float32,
        )
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        return base[perm]

    raise ValueError(f"Unknown curve: {curve}")


def curve_locality_stats(coords: np.ndarray) -> Dict[str, float]:
    """Compute step-length diagnostics along a 1D-ordered sequence of 3D coordinates."""
    diffs = np.abs(np.diff(coords, axis=0))
    l1 = diffs.sum(axis=1)
    l2 = np.sqrt((diffs ** 2).sum(axis=1))
    return {
        "mean_l1_step": float(l1.mean()),
        "max_l1_step": float(l1.max()),
        "frac_unit_steps": float((l1 == 1).mean()),
        "mean_l2_step": float(l2.mean()),
        "max_l2_step": float(l2.max()),
    }


def build_column_connectivity_mask(
    n_cols: int,
    col_width: int,
    topology: str,
    inter_col_degree: int = 2,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build a (D, D) binary recurrent mask for M=n_cols microcolumns of width col_width.

    All sparse inter-column topologies have IDENTICAL nonzero count (matched parameter budget)
    and IDENTICAL inter-column block fan-out (matched communication budget) except:
    - 'dense_full': all M x M blocks active.
    - 'block_diag': only diagonal M blocks active (zero inter-column comms).
    - 'block_sparse_local_remote': diagonal + 1 local neighbor + 1 remote shortcut per column.
    - 'hilbert_3d_intercol': diagonal + inter_col_degree nearest columns along 3D Hilbert curve.
    - 'morton_3d_intercol': diagonal + inter_col_degree nearest columns along 3D Morton curve.
    - 'grid_3d_intercol': diagonal + inter_col_degree 3D Cartesian nearest-neighbor columns.
    - 'random_placement': diagonal + inter_col_degree random distinct columns.

    Returns (mask_D_x_D, stats_dict).
    """
    D = n_cols * col_width
    rng = np.random.default_rng(seed)
    block_adj = np.zeros((n_cols, n_cols), dtype=np.int32)

    if topology == "dense_full":
        block_adj[:, :] = 1
    elif topology == "block_diag":
        np.fill_diagonal(block_adj, 1)
    else:
        np.fill_diagonal(block_adj, 1)
        if topology == "block_sparse_local_remote":
            for i in range(n_cols):
                # 1 local ring neighbor + (inter_col_degree - 1) remote jump neighbors
                neighbors = [(i + 1) % n_cols]
                for r in range(1, inter_col_degree):
                    neighbors.append((i + n_cols // 2 + r - 1) % n_cols)
                for nb in neighbors[:inter_col_degree]:
                    if nb != i:
                        block_adj[i, nb] = 1
        elif topology in ("hilbert_3d_intercol", "morton_3d_intercol", "grid_3d_intercol"):
            # Map n_cols onto a cube (e.g., 8 = 2x2x2)
            curve_name = {
                "hilbert_3d_intercol": "hilbert_3d",
                "morton_3d_intercol": "morton_3d",
                "grid_3d_intercol": "grid_rowmajor",
            }[topology]
            coords = generate_3d_curve_coords(n_cols, curve_name, seed=seed)
            if topology == "grid_3d_intercol":
                # Connect by 3D Euclidean nearest neighbors (breaks ties deterministically)
                for i in range(n_cols):
                    dists = np.linalg.norm(coords - coords[i], axis=1)
                    dists[i] = 1e9
                    order = np.argsort(dists, kind="stable")
                    for nb in order[:inter_col_degree]:
                        block_adj[i, int(nb)] = 1
            else:
                # Connect to neighbors along the 1D space-filling curve (cyclic +-1, +-2, ...)
                offsets = []
                step = 1
                while len(offsets) < inter_col_degree:
                    offsets.append(step)
                    if len(offsets) < inter_col_degree:
                        offsets.append(-step)
                    step += 1
                for i in range(n_cols):
                    for off in offsets:
                        nb = (i + off) % n_cols
                        block_adj[i, nb] = 1
        elif topology == "random_placement":
            for i in range(n_cols):
                cands = [j for j in range(n_cols) if j != i]
                chosen = rng.choice(cands, size=inter_col_degree, replace=False)
                for nb in chosen:
                    block_adj[i, int(nb)] = 1
        else:
            raise ValueError(f"Unknown topology: {topology}")

    # Expand block_adj (M, M) -> element mask (D, D)
    mask = np.kron(block_adj, np.ones((col_width, col_width), dtype=np.float32))
    off_diag_blocks = int(block_adj.sum() - np.trace(block_adj))
    # Inter-column communication volume: each active off-diagonal block (i, j) sends
    # col_width floats from column j to column i per tick (if column j sends once per dest col).
    inter_col_floats_per_tick = off_diag_blocks * col_width
    stats = {
        "D": D,
        "n_cols": n_cols,
        "col_width": col_width,
        "active_blocks": int(block_adj.sum()),
        "off_diag_blocks": off_diag_blocks,
        "nonzero_params": int(mask.sum()),
        "density": float(mask.mean()),
        "inter_col_floats_per_tick": int(inter_col_floats_per_tick),
        "inter_col_bf16_bytes_per_tick": int(inter_col_floats_per_tick * 2),
    }
    return mask.astype(np.float32), stats
