"""Shared training / evaluation loops. All learners of an experiment use the same optimiser,
batch size, step count and episode stream, so they differ only in the gradient source."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F


def train(model, batch_fn, steps: int, seed: int, lr: float = 3e-3, params=None, grad_fn=None,
          shuffle_labels: bool = False, log_every: int = 0, clip: float = 1.0):
    """batch_fn(rng) -> (x, y). grad_fn(model, x, y) -> (grads dict, logits) replaces autograd."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    params = list(model.parameters()) if params is None else list(params)
    opt = torch.optim.Adam(params, lr=lr) if params else None
    hist = []
    t0 = time.time()
    for step in range(steps):
        x, y = batch_fn(rng)
        if shuffle_labels:
            y = y[torch.randperm(len(y))]
        if opt is None:
            break
        opt.zero_grad()
        if grad_fn is None:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
        else:
            from src.learning.traces import apply_grads
            grads, logits = grad_fn(model, x, y)
            grads = {k: v for k, v in grads.items() if any(p is dict(model.named_parameters())[k] for p in params)}
            apply_grads(model, grads)
            loss = F.cross_entropy(logits.detach(), y)
        if clip:
            torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if log_every and step % log_every == 0:
            hist.append(dict(step=step, loss=float(loss), acc=float((logits.argmax(-1) == y).float().mean())))
    return dict(history=hist, train_s=time.time() - t0)


@torch.no_grad()
def evaluate(model, batch_fn, seed: int, n_batches: int = 16):
    rng = np.random.default_rng([seed, 2])
    correct = total = 0
    for _ in range(n_batches):
        x, y = batch_fn(rng)
        correct += int((model(x).argmax(-1) == y).sum())
        total += len(y)
    return correct / total
