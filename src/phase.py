"""Phase correlation implemented with NumPy's FFT (Kuglin & Hines, 1975).

If ref(p) = mov(p - u) then F_ref = F_mov * exp(-i w.u), so the normalised cross-power
spectrum C = F_ref conj(F_mov) / |F_ref conj(F_mov)| = exp(-i w.u) and IFFT(C) is a
delta at u. Returned shift follows the project convention (dx, dy applied to `mov`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .align import compute_feature


def hann2d(h: int, w: int) -> np.ndarray:
    """Separable Hann window 0.5 - 0.5 cos(2 pi n / (N - 1))."""
    wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(h) / max(h - 1, 1))
    wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(w) / max(w - 1, 1))
    return np.outer(wy, wx).astype(np.float32)


def _parabolic(sm1: float, s0: float, sp1: float) -> float:
    """Sub-pixel offset of a peak from three samples: (s-1 - s+1) / (2 (s-1 - 2 s0 + s+1))."""
    den = sm1 - 2.0 * s0 + sp1
    return 0.0 if abs(den) < 1e-12 else 0.5 * (sm1 - sp1) / den


@dataclass
class PhaseResult:
    dx: float
    dy: float
    peak: float
    surface: np.ndarray | None = None

    @property
    def shift(self):
        return self.dx, self.dy


def phase_correlation(mov, ref, feature="gradient", sigma_feat=1.5, window=True, subpixel=False,
                      keep_surface=False) -> PhaseResult:
    a = compute_feature(ref, feature, sigma_feat).astype(np.float64)
    b = compute_feature(mov, feature, sigma_feat).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    if window:
        win = hann2d(*a.shape)
        a *= win
        b *= win
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-12
    r = np.real(np.fft.ifft2(cross))
    h, w = r.shape
    py, px = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = py if py <= h // 2 else py - h  # indices above N/2 mean negative shifts
    dx = px if px <= w // 2 else px - w
    dyf, dxf = float(dy), float(dx)
    if subpixel:
        dyf += _parabolic(r[(py - 1) % h, px], r[py, px], r[(py + 1) % h, px])
        dxf += _parabolic(r[py, (px - 1) % w], r[py, px], r[py, (px + 1) % w])
    surf = np.fft.fftshift(r) if keep_surface else None
    return PhaseResult(dxf, dyf, float(r[py, px]), surf)
