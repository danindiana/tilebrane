#!/usr/bin/env python3
"""Write manifests/SHA256-MANIFEST.json covering every file except .git, checkpoints/*.pt caches
and the manifest itself; also writes a sha256sum-compatible text file."""
import hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", "__pycache__"}
out = {}
for p in sorted(ROOT.rglob("*")):
    if p.is_dir() or any(s in p.parts for s in SKIP) or p.parent.name == "manifests" or p.suffix == ".tar":
        continue
    out[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
(ROOT / "manifests").mkdir(exist_ok=True)
(ROOT / "manifests" / "SHA256-MANIFEST.json").write_text(json.dumps(
    {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": out}, indent=1))
(ROOT / "manifests" / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in out.items()))
print(f"{len(out)} files hashed")
