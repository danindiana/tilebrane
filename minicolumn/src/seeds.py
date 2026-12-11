"""Disjoint seed families (SPEC.md section 'Seed hygiene').

Development seeds may be used freely while designing. Validation seeds are used to choose
hyperparameters. Confirmation seeds are used ONLY by a frozen protocol in protocols/, once.
Hardware seeds are reserved for Tenstorrent runs. Ranges never overlap.
"""
DEV = range(1000, 1100)
VAL = range(2000, 2100)
CONFIRM = range(3000, 3100)
HARDWARE = range(4000, 4100)
FIXTURE = range(9000, 9010)

FAMILIES = {"dev": DEV, "val": VAL, "confirm": CONFIRM, "hardware": HARDWARE, "fixture": FIXTURE}


def family_of(seed: int) -> str:
    for name, rng in FAMILIES.items():
        if seed in rng:
            return name
    raise ValueError(f"seed {seed} belongs to no registered family")
