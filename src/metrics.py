"""Similarity measures between two equally-sized arrays. Higher is always better."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def ssd(a: np.ndarray, b: np.ndarray) -> float:
    """Negative mean squared difference (so that larger = more similar)."""
    d = a - b
    return -float(np.mean(d * d))


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation without mean removal: <a,b> / (|a| |b|)."""
    num = float(np.sum(a * b, dtype=np.float64))
    den = float(np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64)))
    return num / (den + EPS)


def zncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean NCC, invariant to a -> alpha*a + beta (alpha > 0)."""
    a = a - a.mean(dtype=np.float64)
    b = b - b.mean(dtype=np.float64)
    num = float(np.sum(a * b, dtype=np.float64))
    den = float(np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64)))
    return num / (den + EPS)


METRICS = {"ssd": ssd, "ncc": ncc, "zncc": zncc}
