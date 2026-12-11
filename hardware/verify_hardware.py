#!/usr/bin/env python3
"""Verify live compute execution on both Tenstorrent Grayskull cards (e150 + e75)."""

import sys
import torch
import ttnn


def verify_device(device_id: int, label: str) -> None:
    print(f"\n=== Verifying device_id={device_id} ({label}) ===")
    dev = ttnn.open_device(device_id=device_id)
    try:
        grid = dev.compute_with_storage_grid_size()
        print(f"  Compute grid: {grid.x}x{grid.y} ({grid.x * grid.y} worker cores)")

        torch.manual_seed(42 + device_id)
        a_pt = torch.randn((128, 128), dtype=torch.bfloat16)
        b_pt = torch.randn((128, 128), dtype=torch.bfloat16)

        a_tt = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b_tt = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        c_tt = ttnn.matmul(a_tt, b_tt)
        c_out = ttnn.to_torch(c_tt)

        ref = a_pt @ b_pt
        pcc = torch.corrcoef(torch.stack([c_out.float().flatten(), ref.float().flatten()]))[0, 1].item()
        print(f"  128x128 bfloat16 matmul PCC: {pcc:.6f}")
        if pcc <= 0.999:
            raise AssertionError(f"Low PCC ({pcc:.6f}) on device {device_id}")
        print(f"  STATUS: PASSED")
    finally:
        ttnn.close_device(dev)


def main() -> int:
    num = ttnn.get_num_devices()
    print(f"Detected {num} Tenstorrent device(s).")
    if num < 1:
        print("ERROR: No Tenstorrent devices detected.", file=sys.stderr)
        return 1

    labels = {0: "Grayskull e150 @ 0000:01:00.0", 1: "Grayskull e75 @ 0000:10:00.0"}
    for dev_id in range(num):
        verify_device(dev_id, labels.get(dev_id, f"Grayskull #{dev_id}"))

    print("\nAll detected Tenstorrent devices passed verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
