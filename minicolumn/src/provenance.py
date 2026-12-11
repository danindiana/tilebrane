"""Run provenance: every results file records code state, environment, seeds and family."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def code_sha256() -> str:
    """Hash of every tracked-or-not .py file under src/ and experiments/ (content, sorted by path)."""
    h = hashlib.sha256()
    for p in sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "experiments").rglob("*.py"))):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def file_hashes() -> dict:
    """Per-file SHA-256 of src/ and experiments/, so a later file addition does not obscure
    which code produced a result."""
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "experiments").rglob("*.py")))}


def run_header(experiment: str, family: str, seeds) -> dict:
    import numpy
    try:
        import torch
        tv = torch.__version__
    except Exception:
        tv = None
    return {
        "experiment": experiment,
        "seed_family": family,
        "seeds": list(seeds),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        # --verify --quiet prints nothing when the repository has no commits yet (round-1 files
        # recorded the literal string "HEAD" because of this; see ADVERSARIAL-AUDIT A-11)
        "git_commit": _git("rev-parse", "--verify", "--quiet", "HEAD") or None,
        "file_sha256": file_hashes(),
        "git_dirty": bool(_git("status", "--porcelain")),
        "code_sha256": code_sha256(),
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "torch": tv,
        "platform": platform.platform(),
        "device": "CPU (no accelerator used)",
    }


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
