"""Round-2 seeds, training with independent init/data seeds, checkpoints, paired statistics."""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]          # workspace root
R2 = ROOT / "round2"
sys.path.insert(0, str(ROOT))
from src.provenance import run_header as _r1_header  # noqa: E402  (read-only reuse)

# ----------------------------------------------------------------------------- seed families
# Round-1 families (src/seeds.py): dev 1000-1099, val 2000-2099, confirm 3000-3099 (used ONLY by
# the frozen R2-01 reproduction protocol), hardware 4000-4099, fixture 9000-9009.
# Round-2 families for the revised architecture (never overlap round 1):
R2_FAMILIES = {
    "dev2": range(5000, 5100),
    "val2": range(6000, 6100),
    "confirm2": range(7000, 7100),
    "hw2": range(8000, 8100),
    "fixture2": range(9100, 9110),
}
INIT_OFFSET = 50  # init seed = data seed + 50, inside the same family, never equal to a data seed used


def data_seeds(family, n):
    fam = R2_FAMILIES.get(family) or {"confirm": range(3000, 3100)}[family]
    return list(fam)[:n]


def init_seed(data_seed):
    return data_seed + INIT_OFFSET


def run_header(experiment, family, seeds, **extra):
    h = _r1_header(experiment, family, seeds)
    h.update(extra)
    return h


# ----------------------------------------------------------------------------- train / eval
def train(model, batch_fn, steps, data_seed, init_seed_, lr=3e-3, clip=1.0, log_every=0, params=None,
          grad_fn=None):
    """Model must already be constructed under torch.manual_seed(init_seed_) by the caller
    (see build()); the data stream depends only on data_seed."""
    rng = np.random.default_rng([data_seed, 1])
    params = [p for p in (model.parameters() if params is None else params) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    hist, t0 = [], time.time()
    for step in range(steps):
        x, y = batch_fn(rng)
        opt.zero_grad()
        if grad_fn is None:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
        else:
            grads, logits = grad_fn(model, x, y)
            named = dict(model.named_parameters())
            for n_, g_ in grads.items():
                if named[n_].requires_grad:
                    named[n_].grad = g_.reshape(named[n_].shape).to(named[n_].dtype).clone()
            loss = F.cross_entropy(logits.detach(), y)
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if log_every and step % log_every == 0:
            hist.append({"step": step, "loss": float(loss), "acc": float((logits.argmax(-1) == y).float().mean())})
    return {"history": hist, "train_s": time.time() - t0, "steps": steps}


def build(ctor, init_seed_):
    torch.manual_seed(init_seed_)
    return ctor()


@torch.no_grad()
def eval_correct(model, batch_fn, eval_seed, n_batches):
    """Per-episode correctness vector (for paired statistics). Same eval_seed -> same episodes."""
    rng = np.random.default_rng([eval_seed, 2])
    out = []
    for _ in range(n_batches):
        x, y = batch_fn(rng)
        out.append((model(x).argmax(-1) == y).numpy())
    return np.concatenate(out)


def save_checkpoint(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "meta": meta}, buf)
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


# ----------------------------------------------------------------------------- paired statistics
def paired(a, b, n_boot=10000, seed=0):
    """a, b: per-seed metrics (same data seeds, same test episodes). Returns mean difference
    a-b, bootstrap 95% CI, exact two-sided sign-flip permutation p (exact for n <= 16)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=n)))
    null = np.abs((flips * d).mean(1))
    p = float((null >= obs - 1e-12).mean())
    return {"n": n, "mean_diff": float(d.mean()), "diffs": d.tolist(), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "p_signflip_two_sided": p, "min_possible_p": float(2 / 2 ** n)}
