"""Independent float64 NumPy reference implementations of associative memories.

Framework-free on purpose: these are the numerical ground truth that the torch
primitives (src/primitives) and any future Tenstorrent kernels are checked against.

Conventions
-----------
* Matrix memory M has shape (d_v, d_k); it maps keys to values: r = M q.
* All write rules have the general form  M <- lam * M + s * (v - c * M k) k^T
  with s = eta * g, and c = 0 (Hebbian / outer-product) or c = 1 (delta rule).
"""
from __future__ import annotations

import numpy as np


def unit(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), eps)


class MatrixMemory:
    """Fast-weight matrix memory with Hebbian or delta-rule writes."""

    def __init__(self, d_k: int, d_v: int, rule: str = "delta", lam: float = 1.0, eta: float = 1.0):
        if rule not in ("hebbian", "delta"):
            raise ValueError(rule)
        self.d_k, self.d_v, self.rule, self.lam, self.eta = d_k, d_v, rule, lam, eta
        self.M = np.zeros((d_v, d_k))

    def write(self, k: np.ndarray, v: np.ndarray, g: float = 1.0) -> None:
        s = self.eta * g
        if self.rule == "hebbian":
            self.M = self.lam * self.M + s * np.outer(v, k)
        else:
            self.M = self.lam * self.M + s * np.outer(v - self.M @ k, k)

    def read(self, q: np.ndarray) -> np.ndarray:
        return self.M @ q


class NormalizedLinearMemory:
    """Linear attention with the usual normalizer: r = (sum v k^T) phi(q) / (sum k)^T phi(q).

    Keys/queries pass through the positive feature map phi(x) = elu(x) + 1 (Katharopoulos et al., 2020).
    """

    def __init__(self, d_k: int, d_v: int, lam: float = 1.0):
        self.M = np.zeros((d_v, d_k))
        self.z = np.zeros(d_k)
        self.lam = lam

    @staticmethod
    def phi(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))

    def write(self, k: np.ndarray, v: np.ndarray, g: float = 1.0) -> None:
        fk = self.phi(k)
        self.M = self.lam * self.M + g * np.outer(v, fk)
        self.z = self.lam * self.z + g * fk

    def read(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        fq = self.phi(q)
        return (self.M @ fq) / (self.z @ fq + eps)


class SlotMemory:
    """Bounded key-value slots with FIFO replacement; softmax (modern Hopfield) retrieval.

    n_iter > 1 performs iterative Hopfield retrieval (Ramsauer et al., 2021):
        xi <- K^T softmax(beta K xi), then reads V^T softmax(beta K xi).
    """

    def __init__(self, n_slots: int, d_k: int, d_v: int, beta: float = 8.0, n_iter: int = 1):
        self.K = np.zeros((n_slots, d_k))
        self.V = np.zeros((n_slots, d_v))
        self.used = np.zeros(n_slots, dtype=bool)
        self.ptr = 0
        self.beta, self.n_iter = beta, n_iter

    def write(self, k: np.ndarray, v: np.ndarray, g: float = 1.0) -> None:
        if g < 0.5:
            return
        self.K[self.ptr], self.V[self.ptr], self.used[self.ptr] = k, v, True
        self.ptr = (self.ptr + 1) % len(self.K)

    def attention(self, q: np.ndarray) -> np.ndarray:
        if not self.used.any():
            return np.zeros(len(self.K))
        logits = np.where(self.used, self.beta * (self.K @ q), -np.inf)
        logits = logits - logits.max()
        a = np.exp(logits)
        return a / a.sum()

    def read(self, q: np.ndarray) -> np.ndarray:
        xi = q
        for _ in range(self.n_iter - 1):
            xi = self.K.T @ self.attention(xi)
        return self.V.T @ self.attention(xi)


def delta_rule_spectral_contraction(lam: float, s: float) -> float:
    """||lam*I - s*k k^T||_2 for unit k: the factor that multiplies ||M||_F in Proposition P1."""
    return max(abs(lam), abs(lam - s))


def delta_rule_frobenius_bound(lam: float, s_max: float, v_max: float) -> float:
    """sup_t ||M_t||_F under P1 (unit keys, 0 <= s <= s_max, ||v|| <= v_max, M_0 = 0).

    Valid when rho = max(lam, |lam - s|) < 1 for every admissible s; returns inf otherwise.
    """
    rho = max(abs(lam), abs(lam - s_max), abs(lam - 0.0))
    if rho >= 1.0:
        return float("inf")
    return s_max * v_max / (1.0 - rho)
